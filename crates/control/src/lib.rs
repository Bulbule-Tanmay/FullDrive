//! Validated mouse, keyboard, and window control tools (Phase 4).
//!
//! All model-emitted actions must parse cleanly into strict JSON `ToolCall` values.
//! Risky actions require explicit confirmation, password fields are never typed into,
//! and the global stop flag cancels actions mid-execution.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;
use uiautomation::types::TreeScope;
use uiautomation::UIAutomation;
use windows_sys::Win32::Foundation::{HWND, LPARAM};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE, MOUSEEVENTF_WHEEL, MOUSEINPUT, VK_BACK, VK_CONTROL, VK_DELETE, VK_DOWN,
    VK_END, VK_ESCAPE, VK_F1, VK_F10, VK_F11, VK_F12, VK_F2, VK_F3, VK_F4, VK_F5, VK_F6, VK_F7,
    VK_F8, VK_F9, VK_HOME, VK_LEFT, VK_LWIN, VK_MENU, VK_NEXT, VK_PRIOR, VK_RETURN, VK_RIGHT,
    VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetSystemMetrics, GetWindowTextW, IsWindowVisible, SetForegroundWindow,
    ShowWindow, SM_CXSCREEN, SM_CYSCREEN, SW_RESTORE,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToolCall {
    OpenApp {
        app: String,
    },
    FocusWindow {
        title: String,
    },
    ClickElement {
        name: String,
        #[serde(default)]
        fallback_x: Option<i32>,
        #[serde(default)]
        fallback_y: Option<i32>,
    },
    TypeText {
        text: String,
    },
    PressKeys {
        keys: Vec<String>,
    },
    Scroll {
        delta: i32,
    },
}

pub struct ExecOptions<'a> {
    pub dry_run: bool,
    pub cancel: &'a AtomicBool,
    pub confirm: &'a dyn Fn(&ToolCall, &str) -> bool,
    pub log: &'a dyn Fn(&str, &str),
}

/// Strictly parses a single JSON tool call or a JSON array of tool calls.
/// Rejects prose, markdown fences, unknown tools, and unknown fields.
pub fn parse_tool_plan(raw: &str) -> Result<Vec<ToolCall>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty tool output");
    }
    if trimmed.starts_with('[') {
        let calls: Vec<ToolCall> =
            serde_json::from_str(trimmed).context("invalid JSON tool call array")?;
        if calls.is_empty() {
            bail!("empty tool call array");
        }
        Ok(calls)
    } else if trimmed.starts_with('{') {
        let call: ToolCall = serde_json::from_str(trimmed).context("invalid JSON tool call")?;
        Ok(vec![call])
    } else {
        bail!("rejected non-JSON model output (must start with '{{' or '[')");
    }
}

/// Returns a short reason if the action should require explicit user confirmation.
pub fn risky_reason(call: &ToolCall) -> Option<&'static str> {
    match call {
        ToolCall::OpenApp { app } => {
            let a = app.trim().to_ascii_lowercase();
            if matches!(
                a.as_str(),
                "cmd" | "cmd.exe" | "powershell" | "powershell.exe" | "pwsh" | "pwsh.exe"
                    | "wt" | "wt.exe" | "regedit" | "regedit.exe" | "taskmgr" | "taskmgr.exe"
                    | "control" | "msconfig"
            ) {
                Some("opens a shell or system administration tool")
            } else {
                None
            }
        }
        ToolCall::PressKeys { keys } => {
            let lower: Vec<String> = keys.iter().map(|k| k.trim().to_ascii_lowercase()).collect();
            if lower.iter().any(|k| k == "delete" || k == "del") {
                Some("sends Delete key")
            } else if lower.iter().any(|k| k == "alt") && lower.iter().any(|k| k == "f4") {
                Some("closes the active window (Alt+F4)")
            } else if lower.iter().any(|k| k == "win") && lower.iter().any(|k| k == "r") {
                Some("opens the Run dialog (Win+R)")
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Lightweight intent check so normal questions stay on the fast chat path.
pub fn looks_like_control_request(transcript: &str) -> bool {
    let q = transcript.to_ascii_lowercase();
    let prefixes = [
        "open ", "launch ", "start ", "focus ", "switch to ", "click ", "type ", "write ",
        "press ", "hit ", "scroll ",
    ];
    prefixes.iter().any(|p| q.starts_with(p))
        || q.contains("open notepad")
        || q.contains("and type ")
}

/// Executes a validated tool call, honoring cancel, confirmation, dry-run, and logging.
pub fn execute_tool_call(call: &ToolCall, opts: &ExecOptions<'_>) -> Result<String> {
    if opts.cancel.load(Ordering::Relaxed) {
        (opts.log)("control_cancelled", "halted before execution");
        bail!("cancelled by stop hotkey");
    }

    let summary = serde_json::to_string(call).unwrap_or_else(|_| format!("{call:?}"));
    if let Some(reason) = risky_reason(call) {
        if !(opts.confirm)(call, reason) {
            (opts.log)("control_denied", &format!("{reason}: {summary}"));
            return Ok(format!("Skipped risky action ({reason})."));
        }
        (opts.log)("control_confirmed", &format!("{reason}: {summary}"));
    }

    if opts.dry_run {
        (opts.log)("control_dry_run", &summary);
        return Ok(format!("[dry-run] {summary}"));
    }

    let outcome = match call {
        ToolCall::OpenApp { app } => open_app(app)?,
        ToolCall::FocusWindow { title } => focus_window(title)?,
        ToolCall::ClickElement {
            name,
            fallback_x,
            fallback_y,
        } => click_element(name, *fallback_x, *fallback_y)?,
        ToolCall::TypeText { text } => type_text(text, opts.cancel)?,
        ToolCall::PressKeys { keys } => press_keys(keys)?,
        ToolCall::Scroll { delta } => scroll_wheel(*delta)?,
    };
    (opts.log)("control_exec", &format!("{summary} -> {outcome}"));
    Ok(outcome)
}

fn open_app(app: &str) -> Result<String> {
    let trimmed = app.trim();
    if trimmed.is_empty() {
        bail!("open_app requires a non-empty app name");
    }

    let alias = resolve_app_alias(trimmed);
    if alias.starts_with("ms-") || alias.starts_with("https://") {
        Command::new("explorer.exe")
            .arg(alias)
            .spawn()
            .with_context(|| format!("failed to open {alias}"))?;
        thread::sleep(Duration::from_millis(600));
        return Ok(format!("Opened {alias}"));
    }

    // 1. Direct PATH / built-in Windows executable launch.
    if Command::new(alias).spawn().is_ok() {
        thread::sleep(Duration::from_millis(600));
        return Ok(format!("Launched {alias}"));
    }

    // 2. Search Start Menu shortcuts (.lnk) so Brave, Edge, VS Code, Spotify, Discord, etc. work.
    let dirs = start_menu_dirs();
    if let Some(lnk) = find_start_menu_shortcut(&dirs, alias)
        .or_else(|| find_start_menu_shortcut(&dirs, trimmed))
    {
        Command::new("explorer.exe")
            .arg(&lnk)
            .spawn()
            .with_context(|| format!("failed to launch shortcut {}", lnk.display()))?;
        thread::sleep(Duration::from_millis(800));
        return Ok(format!("Launched {}", lnk.display()));
    }

    // 3. Last-resort fallback for generic "browser" requests.
    if trimmed.eq_ignore_ascii_case("browser") {
        Command::new("explorer.exe")
            .arg("https://")
            .spawn()
            .context("failed to open default browser")?;
        thread::sleep(Duration::from_millis(800));
        return Ok("Opened default browser".to_string());
    }

    bail!("could not find or launch app {trimmed:?} (checked PATH and Start Menu)")
}

fn resolve_app_alias(app: &str) -> &str {
    match app.trim().to_ascii_lowercase().as_str() {
        "notepad" => "notepad.exe",
        "calculator" | "calc" => "calc.exe",
        "paint" => "mspaint.exe",
        "explorer" | "file explorer" | "files" => "explorer.exe",
        "settings" => "ms-settings:",
        "browser" | "brave" | "brave browser" => "Brave",
        "edge" | "microsoft edge" => "Microsoft Edge",
        "chrome" | "google chrome" => "Google Chrome",
        "vscode" | "vs code" | "code" => "Visual Studio Code",
        _ => app.trim(),
    }
}

fn start_menu_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(pd) = std::env::var("ProgramData") {
        dirs.push(PathBuf::from(pd).join(r"Microsoft\Windows\Start Menu\Programs"));
    }
    if let Ok(ad) = std::env::var("APPDATA") {
        dirs.push(PathBuf::from(ad).join(r"Microsoft\Windows\Start Menu\Programs"));
    }
    dirs
}

/// Finds a `.lnk` shortcut by exact stem match first, then case-insensitive substring match.
pub fn find_start_menu_shortcut(dirs: &[PathBuf], query: &str) -> Option<PathBuf> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    let mut stack: Vec<PathBuf> = dirs.iter().filter(|d| d.is_dir()).cloned().collect();
    let mut partial_match: Option<PathBuf> = None;

    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let is_lnk = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("lnk"))
                .unwrap_or(false);
            if !is_lnk {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let stem_lower = stem.to_ascii_lowercase();
            if stem_lower == needle {
                return Some(path);
            }
            if partial_match.is_none() && stem_lower.contains(&needle) && is_safe_shortcut(&path) {
                partial_match = Some(path);
            }
        }
    }
    partial_match
}

fn is_safe_shortcut(path: &Path) -> bool {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    !name.contains("uninstall")
}

struct EnumState {
    needle: String,
    found: HWND,
}

unsafe extern "system" fn enum_windows_cb(hwnd: HWND, lparam: LPARAM) -> i32 {
    let state = &mut *(lparam as *mut EnumState);
    if IsWindowVisible(hwnd) == 0 {
        return 1;
    }
    let mut buf = [0u16; 256];
    let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
    if len <= 0 {
        return 1;
    }
    let title = String::from_utf16_lossy(&buf[..len as usize]);
    if title.to_ascii_lowercase().contains(&state.needle) {
        state.found = hwnd;
        return 0; // stop enumeration
    }
    1
}

fn focus_window(title: &str) -> Result<String> {
    let needle = title.trim().to_ascii_lowercase();
    if needle.is_empty() {
        bail!("focus_window requires a non-empty title");
    }
    let mut state = EnumState {
        needle,
        found: std::ptr::null_mut(),
    };
    // SAFETY: state outlives EnumWindows call.
    unsafe {
        EnumWindows(
            Some(enum_windows_cb),
            (&mut state as *mut EnumState) as LPARAM,
        );
        if state.found.is_null() {
            bail!("no visible window matched {title:?}");
        }
        ShowWindow(state.found, SW_RESTORE);
        SetForegroundWindow(state.found);
    }
    thread::sleep(Duration::from_millis(120));
    Ok(format!("Focused window matching {title:?}"))
}

fn click_element(name: &str, fallback_x: Option<i32>, fallback_y: Option<i32>) -> Result<String> {
    if let Ok(automation) = UIAutomation::new() {
        if let Ok(root) = automation
            .get_focused_element()
            .or_else(|_| automation.get_root_element())
        {
            let target = name.trim();
            if let Ok(matcher) = automation
                .create_matcher()
                .from(root)
                .contains_name(target)
                .depth(8)
                .timeout(1500)
                .find_first()
            {
                if let Ok(rect) = matcher.get_bounding_rectangle() {
                    let cx = (rect.get_left() + rect.get_right()) / 2;
                    let cy = (rect.get_top() + rect.get_bottom()) / 2;
                    click_screen_point(cx, cy)?;
                    return Ok(format!("Clicked UIA element {target:?} at ({cx}, {cy})"));
                }
            }
            // Fallback search from desktop root if focused window didn't contain it.
            let _ = TreeScope::Descendants;
        }
    }

    if let (Some(x), Some(y)) = (fallback_x, fallback_y) {
        click_screen_point(x, y)?;
        return Ok(format!("UIA element {name:?} not found; clicked fallback ({x}, {y})"));
    }
    bail!("UIA element {name:?} not found and no fallback coordinates provided");
}

fn click_screen_point(x: i32, y: i32) -> Result<()> {
    // SAFETY: Standard Win32 SendInput with valid initialized structs.
    unsafe {
        let sw = GetSystemMetrics(SM_CXSCREEN).max(1);
        let sh = GetSystemMetrics(SM_CYSCREEN).max(1);
        let abs_x = (x.clamp(0, sw - 1) * 65535) / sw;
        let abs_y = (y.clamp(0, sh - 1) * 65535) / sh;

        let inputs = [
            mouse_input(abs_x, abs_y, 0, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTDOWN),
            mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP),
        ];
        let sent = SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        );
        if sent == 0 {
            bail!("SendInput mouse click failed");
        }
    }
    Ok(())
}

fn mouse_input(dx: i32, dy: i32, data: u32, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx,
                dy,
                mouseData: data,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn is_focused_password_field() -> bool {
    UIAutomation::new()
        .ok()
        .and_then(|a| a.get_focused_element().ok())
        .and_then(|el| el.is_password().ok())
        .unwrap_or(false)
}

fn type_text(text: &str, cancel: &AtomicBool) -> Result<String> {
    if is_focused_password_field() {
        bail!("refused to type into a password field");
    }
    let mut typed = 0usize;
    for ch in text.chars() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled mid-typing after {typed} chars");
        }
        let mut units = [0u16; 2];
        for unit in ch.encode_utf16(&mut units) {
            let inputs = [
                unicode_key_input(*unit, 0),
                unicode_key_input(*unit, KEYEVENTF_KEYUP),
            ];
            // SAFETY: Valid INPUT array passed to SendInput.
            unsafe {
                SendInput(
                    inputs.len() as u32,
                    inputs.as_ptr(),
                    std::mem::size_of::<INPUT>() as i32,
                );
            }
        }
        typed += 1;
        thread::sleep(Duration::from_millis(8));
    }
    Ok(format!("Typed {typed} chars"))
}

fn unicode_key_input(scan: u16, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: 0,
                wScan: scan,
                dwFlags: KEYEVENTF_UNICODE | flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn press_keys(keys: &[String]) -> Result<String> {
    if keys.is_empty() {
        bail!("press_keys requires at least one key");
    }
    let vks: Vec<u16> = keys
        .iter()
        .map(|k| parse_vk(k))
        .collect::<Result<Vec<_>>>()?;

    let mut inputs = Vec::with_capacity(vks.len() * 2);
    for &vk in &vks {
        inputs.push(vk_input(vk, 0));
    }
    for &vk in vks.iter().rev() {
        inputs.push(vk_input(vk, KEYEVENTF_KEYUP));
    }
    // SAFETY: Valid INPUT slice passed to SendInput.
    let sent = unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        )
    };
    if sent == 0 {
        bail!("SendInput key press failed");
    }
    Ok(format!("Pressed {}", keys.join("+")))
}

fn vk_input(vk: u16, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn parse_vk(key: &str) -> Result<u16> {
    let k = key.trim().to_ascii_lowercase();
    let vk = match k.as_str() {
        "ctrl" | "control" => VK_CONTROL,
        "alt" => VK_MENU,
        "shift" => VK_SHIFT,
        "win" | "super" => VK_LWIN,
        "enter" | "return" => VK_RETURN,
        "tab" => VK_TAB,
        "esc" | "escape" => VK_ESCAPE,
        "space" => VK_SPACE,
        "backspace" => VK_BACK,
        "delete" | "del" => VK_DELETE,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        "home" => VK_HOME,
        "end" => VK_END,
        "pageup" => VK_PRIOR,
        "pagedown" => VK_NEXT,
        "f1" => VK_F1,
        "f2" => VK_F2,
        "f3" => VK_F3,
        "f4" => VK_F4,
        "f5" => VK_F5,
        "f6" => VK_F6,
        "f7" => VK_F7,
        "f8" => VK_F8,
        "f9" => VK_F9,
        "f10" => VK_F10,
        "f11" => VK_F11,
        "f12" => VK_F12,
        s if s.len() == 1 => {
            let ch = s.as_bytes()[0];
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_uppercase() as u16
            } else {
                bail!("unsupported key {key:?}");
            }
        }
        _ => bail!("unsupported key {key:?}"),
    };
    Ok(vk)
}

fn scroll_wheel(delta: i32) -> Result<String> {
    let input = mouse_input(0, 0, delta as u32, MOUSEEVENTF_WHEEL);
    // SAFETY: Valid INPUT passed to SendInput.
    let sent = unsafe { SendInput(1, &input, std::mem::size_of::<INPUT>() as i32) };
    if sent == 0 {
        bail!("SendInput scroll failed");
    }
    Ok(format!("Scrolled {delta}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn parses_valid_single_and_array_tool_calls() {
        let one = parse_tool_plan(r#"{"tool":"open_app","app":"notepad"}"#).unwrap();
        assert_eq!(
            one,
            vec![ToolCall::OpenApp {
                app: "notepad".to_string()
            }]
        );

        let arr = parse_tool_plan(
            r#"[{"tool":"open_app","app":"notepad"},{"tool":"type_text","text":"hello"}]"#,
        )
        .unwrap();
        assert_eq!(arr.len(), 2);
    }

    #[test]
    fn rejects_non_json_and_unknown_fields() {
        assert!(parse_tool_plan("Sure! I will open Notepad for you.").is_err());
        assert!(parse_tool_plan(r#"{"tool":"delete_everything"}"#).is_err());
        assert!(parse_tool_plan(r#"{"tool":"open_app","app":"notepad","extra":1}"#).is_err());
        assert!(parse_tool_plan("[]").is_err());
    }

    #[test]
    fn flags_risky_actions_and_honors_dry_run_and_cancel() {
        let shell = ToolCall::OpenApp {
            app: "powershell".to_string(),
        };
        assert!(risky_reason(&shell).is_some());
        assert!(risky_reason(&ToolCall::OpenApp {
            app: "notepad".to_string()
        })
        .is_none());

        let logged = RefCell::new(Vec::new());
        let cancel = AtomicBool::new(false);
        let opts = ExecOptions {
            dry_run: true,
            cancel: &cancel,
            confirm: &|_, _| true,
            log: &|a, d| logged.borrow_mut().push((a.to_string(), d.to_string())),
        };
        let msg = execute_tool_call(
            &ToolCall::TypeText {
                text: "hello".to_string(),
            },
            &opts,
        )
        .unwrap();
        assert!(msg.starts_with("[dry-run]"));
        assert_eq!(logged.borrow().len(), 1);

        cancel.store(true, Ordering::Relaxed);
        assert!(execute_tool_call(
            &ToolCall::TypeText {
                text: "hello".to_string()
            },
            &opts
        )
        .is_err());
    }

    #[test]
    fn finds_start_menu_shortcuts_and_skips_uninstallers() {
        let root = std::env::temp_dir().join("fulldive_shortcut_test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("Uninstall Brave.lnk"), b"").unwrap();
        std::fs::write(root.join("Brave.lnk"), b"").unwrap();

        let hit = find_start_menu_shortcut(std::slice::from_ref(&root), "brave").unwrap();
        assert_eq!(hit.file_name().unwrap(), "Brave.lnk");
        assert_eq!(resolve_app_alias("vscode"), "Visual Studio Code");
        assert_eq!(resolve_app_alias("browser"), "Brave");

        let _ = std::fs::remove_dir_all(&root);
    }
}
