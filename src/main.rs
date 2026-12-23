mod config;
mod engine;
mod logging;
mod voice;

use anyhow::{Context, Result};
use config::Config;
use engine::{Engine, Settings, UiEvent, View};
use fulldive_memory::MemoryItem;
use std::io::BufRead;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use tauri::menu::{MenuBuilder, MenuItemBuilder};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, WebviewWindow};

const TRAY_ICON_PNG: &[u8] = include_bytes!("../icons/icon.png");
const PANEL_WIDTH: f64 = 400.0;
const PANEL_TALL: f64 = 520.0;
const PANEL_SMALL: f64 = 172.0;
const MARGIN: i32 = 16;
const TASKBAR: i32 = 56;

type Shared<'a> = tauri::State<'a, Arc<Engine>>;

#[tauri::command]
fn submit(text: String, engine: Shared) {
    engine.composing.store(false, Ordering::Relaxed);
    engine.submit(&text);
}

#[tauri::command]
fn stop(engine: Shared) {
    engine.stop();
}

#[tauri::command]
fn confirm(allow: bool, engine: Shared) {
    engine.answer_confirm(allow);
}

#[tauri::command]
fn set_composing(composing: bool, engine: Shared) {
    engine.composing.store(composing, Ordering::Relaxed);
}

#[tauri::command]
fn toggle_hands_free(engine: Shared) {
    engine.update(|v| v.hands_free = !v.hands_free);
}

#[tauri::command]
fn new_chat(engine: Shared) {
    engine.new_chat();
}

#[tauri::command]
fn get_view(engine: Shared) -> View {
    engine.view()
}

#[tauri::command]
fn get_settings(engine: Shared) -> Settings {
    engine.settings()
}

#[tauri::command]
fn save_settings(settings: Settings, engine: Shared) -> Result<(), String> {
    engine.save_settings(settings).map_err(|e| e.to_string())
}

#[tauri::command]
fn set_expanded(expanded: bool, app: AppHandle) {
    if let Some(win) = app.get_webview_window("overlay") {
        let height = if expanded { PANEL_TALL } else { PANEL_SMALL };
        let _ = win.set_size(tauri::LogicalSize::new(PANEL_WIDTH, height));
        place(&win, true);
    }
}

#[tauri::command]
fn list_memories(query: String, engine: Shared) -> Result<Vec<MemoryItem>, String> {
    let store = engine.memory.lock().map_err(|e| e.to_string())?;
    let items = if query.trim().is_empty() {
        store.list(50)
    } else {
        store.search(&query, 50)
    };
    items.map_err(|e| e.to_string())
}

#[tauri::command]
fn delete_memory(id: i64, engine: Shared) -> Result<bool, String> {
    engine
        .memory
        .lock()
        .map_err(|e| e.to_string())?
        .delete(id)
        .map_err(|e| e.to_string())
}

/// Puts the panel in a bottom corner of its monitor.
fn place(win: &WebviewWindow, right: bool) {
    let Ok(Some(monitor)) = win.current_monitor() else {
        return;
    };
    let (screen, origin) = (monitor.size(), monitor.position());
    let size = win.outer_size().unwrap_or(PhysicalSize::new(400, 520));
    let x = if right {
        screen.width as i32 - size.width as i32 - MARGIN
    } else {
        MARGIN
    };
    let y = screen.height as i32 - size.height as i32 - TASKBAR;
    let _ = win.set_position(PhysicalPosition::new(
        origin.x + x.max(0),
        origin.y + y.max(0),
    ));
}

/// Moves the panel to the other side if it covers a point the agent needs.
fn avoid(win: &WebviewWindow, x: i32, y: i32) {
    let (Ok(pos), Ok(size)) = (win.outer_position(), win.outer_size()) else {
        return;
    };
    let inside =
        x >= pos.x && x < pos.x + size.width as i32 && y >= pos.y && y < pos.y + size.height as i32;
    if inside && win.is_visible().unwrap_or(false) {
        place(win, pos.x < MARGIN * 4);
        // Give Windows a moment before the click lands.
        thread::sleep(std::time::Duration::from_millis(80));
    }
}

fn handle_ui_event(app: &AppHandle, event: UiEvent) {
    let overlay = app.get_webview_window("overlay");
    match event {
        UiEvent::View(view) => {
            let _ = app.emit("view", view);
        }
        UiEvent::Annotate { x, y, label, ms } => {
            let _ = app.emit(
                "annotate",
                serde_json::json!({"x": x, "y": y, "label": label, "ms": ms}),
            );
        }
        UiEvent::Avoid { x, y } => {
            if let Some(win) = overlay {
                avoid(&win, x, y);
            }
        }
        UiEvent::OpenPanel => {
            if let Some(win) = overlay {
                let _ = win.show();
                let _ = win.set_focus();
                let _ = app.emit("open-panel", ());
            }
        }
    }
}

/// The full-screen, click-through layer used to point at things.
fn setup_annotation_layer(app: &tauri::App) -> Result<()> {
    let win = app
        .get_webview_window("annotate")
        .context("annotate window missing")?;
    if let Some(monitor) = win.primary_monitor()? {
        win.set_position(*monitor.position())?;
        win.set_size(*monitor.size())?;
    }
    win.set_ignore_cursor_events(true)?;
    // Keep our own drawings out of the screenshots the model sees.
    win.set_content_protected(true)?;
    win.show()?;
    Ok(())
}

fn setup_tray(app: &tauri::App, engine: Arc<Engine>) -> Result<()> {
    let show = MenuItemBuilder::with_id("toggle", "Show / hide panel").build(app)?;
    let mute = MenuItemBuilder::with_id("mute", "Mute / unmute").build(app)?;
    let quit = MenuItemBuilder::with_id("quit", "Quit").build(app)?;
    let menu = MenuBuilder::new(app)
        .items(&[&show, &mute, &quit])
        .build()?;
    TrayIconBuilder::new()
        .icon(tauri::image::Image::from_bytes(TRAY_ICON_PNG)?)
        .tooltip("FullDive")
        .menu(&menu)
        .on_menu_event(move |app, event| match event.id().as_ref() {
            "toggle" => {
                if let Some(win) = app.get_webview_window("overlay") {
                    if win.is_visible().unwrap_or(true) {
                        let _ = win.hide();
                    } else {
                        let _ = win.show();
                    }
                }
            }
            "mute" => {
                engine.silence();
                engine.update(|v| v.muted = !v.muted);
            }
            "quit" => {
                engine.stop();
                app.exit(0);
            }
            _ => {}
        })
        .build(app)?;
    Ok(())
}

/// Terminal mode: type requests, answer yes/no to approvals.
fn run_headless(cfg: Arc<Config>) -> Result<()> {
    // SAFETY: called once before any window or capture work; makes coordinates physical pixels.
    unsafe {
        windows_sys::Win32::UI::HiDpi::SetProcessDpiAwarenessContext(
            windows_sys::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        );
    }
    let last = std::sync::Mutex::new((String::new(), None::<String>));
    let ui = Box::new(move |event| {
        if let UiEvent::View(view) = event {
            let Ok(mut last) = last.lock() else { return };
            if view.confirm != last.1 {
                if let Some(q) = &view.confirm {
                    println!("[approve? yes/no] {q}");
                }
                last.1 = view.confirm.clone();
            }
            if view.reply != last.0 {
                println!("[{}] {}", view.state, view.reply);
                last.0 = view.reply.clone();
            }
        }
    });
    let engine = Engine::start(Arc::clone(&cfg), ui)?;
    let input = Arc::clone(&engine);
    thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            input.submit(&line);
        }
    });
    voice::run(engine, cfg)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config_path = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "config.toml".to_string());
    let cfg = Arc::new(Config::load(&config_path)?);
    let _log_guard = logging::init(&cfg.logging)?;
    // Fail early on a bad hotkey rather than inside a background thread.
    voice::parse_chord(&cfg.voice.hotkey)?;
    voice::parse_chord(&cfg.safety.stop_hotkey)?;

    if args.iter().any(|a| a == "--no-ui") {
        return run_headless(cfg);
    }

    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            submit,
            stop,
            confirm,
            set_composing,
            toggle_hands_free,
            new_chat,
            get_view,
            get_settings,
            save_settings,
            set_expanded,
            list_memories,
            delete_memory
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            let engine = Engine::start(
                Arc::clone(&cfg),
                Box::new(move |e| handle_ui_event(&handle, e)),
            )?;
            app.manage(Arc::clone(&engine));

            let overlay = app
                .get_webview_window("overlay")
                .context("overlay window missing")?;
            overlay.set_content_protected(true)?;
            place(&overlay, true);
            setup_annotation_layer(app)?;
            setup_tray(app, Arc::clone(&engine))?;

            let cfg = Arc::clone(&cfg);
            thread::spawn(move || {
                if let Err(err) = voice::run(Arc::clone(&engine), cfg) {
                    tracing::error!("hotkeys and voice stopped: {err:#}");
                    engine.update(|v| v.reply = format!("Hotkeys unavailable: {err}"));
                }
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .context("failed running the FullDive window")?;
    Ok(())
}
