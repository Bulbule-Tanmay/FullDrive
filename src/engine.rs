//! The running assistant: takes requests (typed or spoken), runs the agent, reports to the UI.

use crate::config::Config;
use anyhow::{bail, Result};
use fulldive_agent::{
    decision_schema, run_task, Action, Host, Limits, Observation, Outcome, Rect, SYSTEM_PROMPT,
};
use fulldive_control as control;
use fulldive_llm::{ChatMessage, LlmClient, ServerParams};
use fulldive_memory::{detect_memory_intent, now_unix, MemoryIntent, MemoryStore};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const HISTORY_TURNS: usize = 6;
const CONFIRM_TIMEOUT: Duration = Duration::from_secs(60);
const TAKEOVER_PIXELS: i32 = 60;

/// Everything the panel shows.
#[derive(Debug, Clone, Default, Serialize)]
pub struct View {
    pub state: &'static str,
    pub transcript: String,
    pub reply: String,
    pub steps: Vec<String>,
    pub confirm: Option<String>,
    pub muted: bool,
    pub hands_free: bool,
    pub voice_ready: bool,
    pub cloud: bool,
    pub hotkey: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub instructions: String,
    pub mouse_speed: String,
    pub speak_replies: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            instructions: String::new(),
            mouse_speed: "normal".into(),
            speak_replies: true,
        }
    }
}

impl Settings {
    fn glide(&self) -> Duration {
        Duration::from_millis(match self.mouse_speed.as_str() {
            "slow" => 700,
            "fast" => 90,
            _ => 280,
        })
    }
}

pub enum UiEvent {
    View(View),
    /// Highlight a spot on screen (physical pixels).
    Annotate {
        x: i32,
        y: i32,
        label: String,
        ms: u64,
    },
    /// The agent is about to use this point; the panel must not be on top of it.
    Avoid {
        x: i32,
        y: i32,
    },
    OpenPanel,
}

pub type Ui = Box<dyn Fn(UiEvent) + Send + Sync>;
type Speaker = Box<dyn Fn(Option<&str>) + Send>;

struct Task {
    goal: String,
    cancel: Arc<AtomicBool>,
}

/// State shared between the UI, the voice threads and the agent worker.
pub struct Engine {
    ui: Ui,
    view: Mutex<View>,
    settings: Mutex<Settings>,
    settings_path: PathBuf,
    pub memory: Mutex<MemoryStore>,
    cancel: Mutex<Arc<AtomicBool>>,
    tasks: mpsc::Sender<Task>,
    busy: AtomicBool,
    /// Set while synthetic input is being sent, so it is not mistaken for the user's.
    pub acting: AtomicBool,
    /// Set while the user is typing in the panel, so focus is not stolen mid-sentence.
    pub composing: AtomicBool,
    steering: Mutex<Vec<String>>,
    pending_confirm: Mutex<Option<mpsc::Sender<bool>>>,
    pub last_window: Mutex<Option<isize>>,
    /// Set by the voice layer: `Some(text)` speaks, `None` silences immediately.
    speaker: Mutex<Option<Speaker>>,
    history: Mutex<Vec<(String, String)>>,
    action_log: String,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn normalized(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn is_stop_phrase(text: &str) -> bool {
    matches!(
        normalized(text).as_str(),
        "stop"
            | "stop it"
            | "stop stop"
            | "please stop"
            | "cancel"
            | "abort"
            | "never mind"
            | "nevermind"
            | "forget it"
    )
}

fn yes_no(text: &str) -> Option<bool> {
    match normalized(text).as_str() {
        "yes" | "y" | "allow" | "go ahead" | "yes please" | "do it" => Some(true),
        "no" | "n" | "deny" | "dont" | "no thanks" => Some(false),
        _ => None,
    }
}

impl Engine {
    pub fn start(cfg: Arc<Config>, ui: Ui) -> Result<Arc<Self>> {
        let memory = MemoryStore::open(&cfg.memory.db_path)?;
        let settings_path = Path::new(&cfg.logging.dir).join("settings.json");
        let settings = fs::read_to_string(&settings_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let (tasks, rx) = mpsc::channel();
        let engine = Arc::new(Self {
            ui,
            view: Mutex::new(View {
                state: "loading",
                reply: "Starting the model...".into(),
                cloud: cfg.remote.enabled,
                hotkey: cfg.voice.hotkey.to_uppercase(),
                ..View::default()
            }),
            settings: Mutex::new(settings),
            settings_path,
            memory: Mutex::new(memory),
            cancel: Mutex::new(Arc::default()),
            tasks,
            busy: AtomicBool::new(false),
            acting: AtomicBool::new(false),
            composing: AtomicBool::new(false),
            steering: Mutex::default(),
            pending_confirm: Mutex::default(),
            last_window: Mutex::default(),
            speaker: Mutex::default(),
            history: Mutex::default(),
            action_log: cfg.safety.action_log.clone(),
        });
        let worker = Arc::clone(&engine);
        thread::spawn(move || worker.work(&cfg, rx));
        Ok(engine)
    }

    // ---- UI helpers

    pub fn update(&self, f: impl FnOnce(&mut View)) {
        let snapshot = {
            let mut view = lock(&self.view);
            f(&mut view);
            view.clone()
        };
        (self.ui)(UiEvent::View(snapshot));
    }

    pub fn emit(&self, event: UiEvent) {
        (self.ui)(event);
    }

    pub fn view(&self) -> View {
        lock(&self.view).clone()
    }

    pub fn settings(&self) -> Settings {
        lock(&self.settings).clone()
    }

    pub fn save_settings(&self, new: Settings) -> Result<()> {
        if let Some(dir) = self.settings_path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(&self.settings_path, serde_json::to_vec_pretty(&new)?)?;
        *lock(&self.settings) = new;
        Ok(())
    }

    pub fn set_speaker(&self, f: Speaker) {
        *lock(&self.speaker) = Some(f);
    }

    pub fn silence(&self) {
        if let Some(s) = lock(&self.speaker).as_ref() {
            s(None);
        }
    }

    fn say(&self, text: &str) {
        if !self.settings().speak_replies || self.view().muted {
            return;
        }
        if let Some(s) = lock(&self.speaker).as_ref() {
            s(Some(text));
        }
    }

    pub fn log(&self, kind: &str, detail: &str) {
        let path = Path::new(&self.action_log);
        if let Some(dir) = path.parent() {
            let _ = fs::create_dir_all(dir);
        }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "[{}] {kind}: {}", now_unix(), detail.replace('\n', " "));
        }
    }

    // ---- requests

    /// Entry point for typed and spoken input. While a task runs, new input redirects it.
    pub fn submit(&self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        self.update(|v| v.transcript = text.to_string());

        if let Some(reply) = lock(&self.pending_confirm).take() {
            match yes_no(text) {
                Some(answer) => {
                    let _ = reply.send(answer);
                    return;
                }
                None => {
                    let _ = reply.send(false);
                }
            }
        }
        if is_stop_phrase(text) {
            self.stop();
        } else if self.busy.swap(true, Ordering::SeqCst) {
            lock(&self.steering).push(text.to_string());
            self.update(|v| v.steps.push(format!("You: {text}")));
        } else {
            let cancel: Arc<AtomicBool> = Arc::default();
            *lock(&self.cancel) = Arc::clone(&cancel);
            let _ = self.tasks.send(Task {
                goal: text.to_string(),
                cancel,
            });
        }
    }

    pub fn stop(&self) {
        lock(&self.cancel).store(true, Ordering::SeqCst);
        lock(&self.steering).clear();
        if let Some(reply) = lock(&self.pending_confirm).take() {
            let _ = reply.send(false);
        }
        self.silence();
        self.log("stop", "stopped by user");
        self.update(|v| {
            v.confirm = None;
            v.state = "idle";
            v.reply = "Stopped.".into();
        });
    }

    pub fn answer_confirm(&self, allow: bool) {
        if let Some(reply) = lock(&self.pending_confirm).take() {
            let _ = reply.send(allow);
        }
    }

    pub fn new_chat(&self) {
        self.stop();
        lock(&self.history).clear();
        self.update(|v| {
            v.transcript.clear();
            v.steps.clear();
            v.reply = "New chat.".into();
        });
    }

    // ---- worker

    fn connect(cfg: &Config) -> Result<LlmClient> {
        if cfg.remote.enabled {
            let key = std::env::var(&cfg.remote.api_key_env).ok();
            if key.is_none() {
                bail!(
                    "set the {} environment variable to your API key",
                    cfg.remote.api_key_env
                );
            }
            return LlmClient::remote(&cfg.remote.base_url, &cfg.remote.model, key);
        }
        let model = cfg.model();
        fs::create_dir_all(&cfg.logging.dir)?;
        LlmClient::start_local(ServerParams {
            executable: &cfg.server.executable,
            model_path: &model.path,
            mmproj_path: &model.mmproj,
            host: &cfg.server.host,
            port: cfg.server.port,
            gpu_layers: cfg.server.gpu_layers,
            context_size: cfg.server.context_size,
            enable_thinking: cfg.server.enable_thinking,
            log_path: &format!("{}/llama-server.log", cfg.logging.dir),
        })
    }

    fn work(self: Arc<Self>, cfg: &Config, rx: mpsc::Receiver<Task>) {
        let llm = Self::connect(cfg).map_err(|e| format!("Model not available: {e:#}"));
        match &llm {
            Ok(_) => self.update(|v| {
                v.state = "idle";
                v.reply = "Ready. Type, or hold the hotkey to talk.".into();
            }),
            Err(err) => {
                tracing::error!("{err}");
                self.update(|v| {
                    v.state = "idle";
                    v.reply = err.clone();
                });
            }
        }

        for task in rx {
            lock(&self.steering).clear();
            self.update(|v| {
                v.state = "working";
                v.steps.clear();
                v.reply = "Thinking...".into();
            });
            self.log("request", &task.goal);

            let outcome = if let Some(intent) = detect_memory_intent(&task.goal) {
                Outcome::Finished(self.memory_reply(intent))
            } else {
                match &llm {
                    Ok(llm) => {
                        let mut session = Session {
                            engine: &self,
                            llm,
                            cfg,
                            cancel: &task.cancel,
                            system: self.system_prompt(),
                            cursor: control::cursor_position(),
                        };
                        let limits = Limits {
                            max_steps: cfg.agent.max_steps,
                            ..Limits::default()
                        };
                        run_task(&task.goal, limits, &task.cancel, &mut session)
                    }
                    Err(err) => Outcome::Failed(err.clone()),
                }
            };
            self.finish(&task.goal, &outcome);
        }
    }

    fn finish(&self, goal: &str, outcome: &Outcome) {
        let message = outcome.message().to_string();
        self.log("result", &message);
        if matches!(outcome, Outcome::Finished(_) | Outcome::Asked(_)) {
            let mut history = lock(&self.history);
            history.push((goal.to_string(), message.clone()));
            let excess = history.len().saturating_sub(HISTORY_TURNS);
            history.drain(..excess);
            let _ = lock(&self.memory).add("conversation", &format!("{goal} -> {message}"));
        }
        self.busy.store(false, Ordering::SeqCst);
        self.update(|v| {
            v.state = "idle";
            v.confirm = None;
            v.reply = message.clone();
        });
        if *outcome != Outcome::Cancelled {
            self.say(&message);
        }
        // Anything said just as the task ended becomes the next request.
        let late = std::mem::take(&mut *lock(&self.steering));
        if !late.is_empty() {
            self.submit(&late.join(". "));
        }
    }

    fn system_prompt(&self) -> String {
        let mut prompt = SYSTEM_PROMPT.to_string();
        let instructions = self.settings().instructions;
        if !instructions.trim().is_empty() {
            prompt.push_str(&format!(
                "\n\nThe user's preferences:\n{}",
                instructions.trim()
            ));
        }
        let facts = lock(&self.memory).facts(10).unwrap_or_default();
        if !facts.is_empty() {
            prompt.push_str(&format!(
                "\n\nThings the user asked you to remember:\n- {}",
                facts.join("\n- ")
            ));
        }
        prompt
    }

    fn memory_reply(&self, intent: MemoryIntent) -> String {
        let store = lock(&self.memory);
        let join = |items: Vec<fulldive_memory::MemoryItem>| {
            items
                .into_iter()
                .map(|m| m.content)
                .collect::<Vec<_>>()
                .join("; ")
        };
        let result = match intent {
            MemoryIntent::Remember(fact) => store
                .add("fact", &fact)
                .map(|_| format!("Remembered: {fact}")),
            MemoryIntent::RecallYesterday => {
                let now = now_unix();
                store
                    .between(now - 2 * 86_400, now - 86_400, 5)
                    .map(|items| {
                        if items.is_empty() {
                            "Nothing was recorded yesterday.".into()
                        } else {
                            format!("Yesterday: {}", join(items))
                        }
                    })
            }
            MemoryIntent::Forget(Some(t)) => store
                .delete_matching(&t)
                .map(|n| format!("Forgot {n} item(s) about {t}.")),
            MemoryIntent::Forget(None) => store.delete_latest_fact().map(|item| match item {
                Some(i) => format!("Forgot: {}", i.content),
                None => "There is nothing to forget.".into(),
            }),
            MemoryIntent::Search(q) => store.search(&q, 3).map(|items| {
                if items.is_empty() {
                    format!("I don't remember anything about {q}.")
                } else {
                    format!("I remember: {}", join(items))
                }
            }),
        };
        result.unwrap_or_else(|e| format!("Memory error: {e}"))
    }
}

/// One task's connection between the agent loop and the real computer.
struct Session<'a> {
    engine: &'a Engine,
    llm: &'a LlmClient,
    cfg: &'a Config,
    cancel: &'a AtomicBool,
    system: String,
    /// Where the pointer was last left by us.
    cursor: (i32, i32),
}

impl Session<'_> {
    /// Hands keyboard focus back to the app the user was working in.
    fn return_focus(&self) {
        while self.engine.composing.load(Ordering::Relaxed) && !self.cancel.load(Ordering::Relaxed)
        {
            thread::sleep(Duration::from_millis(100));
        }
        if control::own_window_is_foreground() {
            if let Some(hwnd) = *lock(&self.engine.last_window) {
                control::activate_window(hwnd);
            }
        }
    }

    fn moved_since_last_action(&self) -> bool {
        let (x, y) = control::cursor_position();
        (x - self.cursor.0).abs() + (y - self.cursor.1).abs() > TAKEOVER_PIXELS
    }
}

impl Host for Session<'_> {
    fn observe(&mut self) -> Result<Observation> {
        self.return_focus();
        let shot = fulldive_vision::capture_primary(self.cfg.agent.screenshot_width)?;
        let screen = Rect {
            left: 0,
            top: 0,
            right: shot.width,
            bottom: shot.height,
        };
        let hwnd = control::external_foreground_window().or(*lock(&self.engine.last_window));
        let (window_title, elements) = match hwnd {
            Some(h) => {
                let elements = control::scan_window(h, screen).unwrap_or_else(|err| {
                    tracing::warn!("could not read window controls: {err:#}");
                    Vec::new()
                });
                (control::window_title(h), elements)
            }
            None => ("Desktop".to_string(), Vec::new()),
        };
        Ok(Observation {
            window_title,
            elements,
            screen,
            image_data_url: Some(shot.data_url),
        })
    }

    fn plan(&mut self, context: &str, image: Option<&str>) -> Result<String> {
        let mut messages = vec![ChatMessage::text("system", self.system.clone())];
        for (user, assistant) in lock(&self.engine.history).iter() {
            messages.push(ChatMessage::text("user", user.clone()));
            let past = serde_json::json!({"action": "reply", "text": assistant});
            messages.push(ChatMessage::text("assistant", past.to_string()));
        }
        messages.push(match image {
            Some(url) => ChatMessage::user_with_image(context, url),
            None => ChatMessage::text("user", context),
        });
        let started = Instant::now();
        let stats = self
            .llm
            .chat(&messages, 600, Some(&decision_schema()), self.cancel)?;
        if stats.cancelled {
            bail!("stopped");
        }
        tracing::info!(ms = started.elapsed().as_millis() as u64, reply = %stats.full_text, "planned");
        Ok(stats.full_text)
    }

    fn execute(&mut self, action: &Action) -> Result<String> {
        let target = match action {
            Action::Click { x, y, .. } | Action::Point { x, y, .. } => Some((*x, *y)),
            Action::Type { at, .. } | Action::Scroll { at, .. } => *at,
            _ => None,
        };
        if let Some((x, y)) = target {
            self.engine.emit(UiEvent::Avoid { x, y });
            let (label, ms) = match action {
                Action::Point { label, .. } => (label.clone(), 6000),
                _ => (String::new(), 900),
            };
            self.engine.emit(UiEvent::Annotate { x, y, label, ms });
        }
        if self.cfg.control.dry_run && !matches!(action, Action::Point { .. }) {
            return Ok("dry run, nothing was done".into());
        }
        if matches!(
            action,
            Action::Type { .. }
                | Action::Keys { .. }
                | Action::Scroll { .. }
                | Action::Click { .. }
        ) {
            self.return_focus();
        }
        let glide = self.engine.settings().glide();
        self.engine.acting.store(true, Ordering::SeqCst);
        let result = control::execute(action, glide, self.cancel);
        self.engine.acting.store(false, Ordering::SeqCst);
        self.cursor = control::cursor_position();
        self.engine
            .log("action", &format!("{action:?} -> {result:?}"));
        result
    }

    fn confirm(&mut self, description: &str, reason: &str) -> bool {
        let (tx, rx) = mpsc::channel();
        *lock(&self.engine.pending_confirm) = Some(tx);
        let question = format!("{description}? This {reason}.");
        self.engine.update(|v| v.confirm = Some(question.clone()));
        self.engine.emit(UiEvent::OpenPanel);
        self.engine.say(&question);
        // Stop may have arrived just before the sender was stored.
        let allowed = !self.cancel.load(Ordering::SeqCst)
            && rx.recv_timeout(CONFIRM_TIMEOUT).unwrap_or(false);
        lock(&self.engine.pending_confirm).take();
        self.engine.update(|v| v.confirm = None);
        self.engine
            .log(if allowed { "allowed" } else { "denied" }, &question);
        // Moving the mouse to press Allow is not a takeover.
        self.cursor = control::cursor_position();
        allowed
    }

    fn take_steering(&mut self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.engine.steering))
    }

    fn wait_if_user_active(&mut self) -> bool {
        if !self.moved_since_last_action() {
            return false;
        }
        self.engine
            .update(|v| v.reply = "Paused while you use the mouse...".into());
        let mut last = control::cursor_position();
        let mut still_since = Instant::now();
        while still_since.elapsed() < Duration::from_secs(2) && !self.cancel.load(Ordering::Relaxed)
        {
            thread::sleep(Duration::from_millis(100));
            let now = control::cursor_position();
            if now != last {
                last = now;
                still_since = Instant::now();
            }
        }
        self.cursor = last;
        true
    }

    fn progress(&mut self, line: &str) {
        self.engine.update(|v| {
            v.steps.push(line.to_string());
            v.reply = format!("{line}...");
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_stop_and_yes_no() {
        assert!(is_stop_phrase("Stop."));
        assert!(is_stop_phrase("never mind"));
        assert!(!is_stop_phrase("stop the music in Spotify"));
        assert_eq!(yes_no("Yes."), Some(true));
        assert_eq!(yes_no("no"), Some(false));
        assert_eq!(yes_no("yes but use Chrome"), None);
    }
}
