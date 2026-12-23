//! Windows mouse, keyboard, window and app control, plus reading the controls on screen.

use anyhow::{bail, Context, Result};
use fulldive_agent::{Action, Button, Element, Rect};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use uiautomation::types::{ControlType, Handle};
use uiautomation::{UIAutomation, UIElement};
use windows_sys::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

const MAX_ELEMENTS: usize = 60;
const MAX_VISITED: usize = 1500;
const SCAN_BUDGET: Duration = Duration::from_millis(2500);

// ---------------------------------------------------------------- windows

pub fn window_title(hwnd: isize) -> String {
    let mut buf = [0u16; 256];
    // SAFETY: buffer length is passed alongside the pointer.
    let len = unsafe { GetWindowTextW(hwnd as HWND, buf.as_mut_ptr(), buf.len() as i32) };
    String::from_utf16_lossy(&buf[..len.max(0) as usize])
}

fn is_own_window(hwnd: HWND) -> bool {
    let mut pid = 0u32;
    // SAFETY: pid is a valid out pointer.
    unsafe {
        GetWindowThreadProcessId(hwnd, &mut pid);
        pid == GetCurrentProcessId()
    }
}

/// The foreground window, unless it belongs to FullDive itself.
pub fn external_foreground_window() -> Option<isize> {
    // SAFETY: no preconditions.
    let hwnd = unsafe { GetForegroundWindow() };
    (!hwnd.is_null() && !is_own_window(hwnd)).then_some(hwnd as isize)
}

pub fn own_window_is_foreground() -> bool {
    // SAFETY: no preconditions.
    let hwnd = unsafe { GetForegroundWindow() };
    !hwnd.is_null() && is_own_window(hwnd)
}

pub fn activate_window(hwnd: isize) {
    let hwnd = hwnd as HWND;
    // SAFETY: invalid handles are rejected by the OS calls themselves.
    unsafe {
        if IsIconic(hwnd) != 0 {
            ShowWindow(hwnd, SW_RESTORE);
        }
        SetForegroundWindow(hwnd);
    }
    thread::sleep(Duration::from_millis(120));
}

struct Search {
    needle: String,
    found: isize,
}

unsafe extern "system" fn find_window_cb(hwnd: HWND, lparam: LPARAM) -> i32 {
    let state = &mut *(lparam as *mut Search);
    if IsWindowVisible(hwnd) != 0
        && !is_own_window(hwnd)
        && window_title(hwnd as isize)
            .to_lowercase()
            .contains(&state.needle)
    {
        state.found = hwnd as isize;
        return 0;
    }
    1
}

fn focus_window(title: &str) -> Result<String> {
    let mut state = Search {
        needle: title.trim().to_lowercase(),
        found: 0,
    };
    if state.needle.is_empty() {
        bail!("window title is empty");
    }
    // SAFETY: `state` outlives the synchronous enumeration.
    unsafe { EnumWindows(Some(find_window_cb), &mut state as *mut Search as LPARAM) };
    if state.found == 0 {
        bail!("no open window matches {title:?}");
    }
    activate_window(state.found);
    Ok(format!("switched to {}", window_title(state.found)))
}

// ---------------------------------------------------------------- reading the screen

fn kind_name(kind: ControlType) -> Option<&'static str> {
    Some(match kind {
        ControlType::Button | ControlType::SplitButton => "button",
        ControlType::Edit => "textbox",
        ControlType::Document => "document",
        ControlType::Hyperlink => "link",
        ControlType::CheckBox => "checkbox",
        ControlType::RadioButton => "radio",
        ControlType::ComboBox => "dropdown",
        ControlType::ListItem => "item",
        ControlType::MenuItem => "menu",
        ControlType::TabItem => "tab",
        ControlType::TreeItem => "node",
        ControlType::Text => "text",
        _ => return None,
    })
}

fn element_info(el: &UIElement, screen: Rect) -> Option<Element> {
    if el.is_offscreen().unwrap_or(true) {
        return None;
    }
    let kind = kind_name(el.get_control_type().ok()?)?;
    let r = el.get_bounding_rectangle().ok()?;
    let rect = Rect {
        left: r.get_left(),
        top: r.get_top(),
        right: r.get_right(),
        bottom: r.get_bottom(),
    };
    let (cx, cy) = rect.center();
    if rect.right - rect.left < 2 || rect.bottom - rect.top < 2 || !screen.contains(cx, cy) {
        return None;
    }
    let is_password = el.is_password().unwrap_or(false);
    let name = if is_password {
        "password field".into()
    } else {
        el.get_name().unwrap_or_default()
    };
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() && !matches!(kind, "textbox" | "document" | "dropdown") {
        return None;
    }
    Some(Element {
        id: 0,
        kind: kind.into(),
        name,
        rect,
        is_password,
    })
}

/// Lists the visible controls of one window, breadth first, within a time budget.
pub fn scan_window(hwnd: isize, screen: Rect) -> Result<Vec<Element>> {
    let automation = UIAutomation::new().context("UI Automation is unavailable")?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .context("cannot read this window")?;
    let walker = automation.get_control_view_walker()?;
    let started = Instant::now();
    let mut queue = VecDeque::from([root]);
    let mut out: Vec<Element> = Vec::new();
    let mut visited = 0;

    while let Some(el) = queue.pop_front() {
        visited += 1;
        if let Some(mut info) = element_info(&el, screen) {
            info.id = out.len() as u32 + 1;
            out.push(info);
        }
        if out.len() >= MAX_ELEMENTS || visited >= MAX_VISITED || started.elapsed() > SCAN_BUDGET {
            break;
        }
        let mut child = walker.get_first_child(&el).ok();
        while let Some(c) = child {
            child = walker.get_next_sibling(&c).ok();
            queue.push_back(c);
            if queue.len() > MAX_VISITED {
                break;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- input

fn send(inputs: &[INPUT]) -> Result<()> {
    // SAFETY: pointer and length describe the same initialized slice.
    let sent = unsafe {
        SendInput(
            inputs.len() as u32,
            inputs.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        )
    };
    if sent as usize != inputs.len() {
        bail!("Windows blocked the input (is the target app running as administrator?)");
    }
    Ok(())
}

fn mouse_event(data: i32, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx: 0,
                dy: 0,
                mouseData: data as u32,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn key_event(vk: u16, scan: u16, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

pub fn cursor_position() -> (i32, i32) {
    let mut p = POINT { x: 0, y: 0 };
    // SAFETY: valid out pointer.
    unsafe { GetCursorPos(&mut p) };
    (p.x, p.y)
}

/// Moves the pointer along an eased path so the user can follow what is happening.
pub fn glide_to(x: i32, y: i32, duration: Duration, cancel: &AtomicBool) -> Result<()> {
    let (sx, sy) = cursor_position();
    let steps = (duration.as_millis() / 10).max(1) as i32;
    for i in 1..=steps {
        if cancel.load(Ordering::Relaxed) {
            bail!("stopped");
        }
        let t = f64::from(i) / f64::from(steps);
        let eased = t * t * (3.0 - 2.0 * t);
        let px = sx + (f64::from(x - sx) * eased).round() as i32;
        let py = sy + (f64::from(y - sy) * eased).round() as i32;
        // SAFETY: no preconditions.
        unsafe { SetCursorPos(px, py) };
        if steps > 1 {
            thread::sleep(Duration::from_millis(10));
        }
    }
    Ok(())
}

fn click(button: Button, double: bool) -> Result<()> {
    let (down, up) = match button {
        Button::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        Button::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    };
    for _ in 0..if double { 2 } else { 1 } {
        send(&[mouse_event(0, down), mouse_event(0, up)])?;
        thread::sleep(Duration::from_millis(40));
    }
    Ok(())
}

fn focused_is_password() -> bool {
    UIAutomation::new()
        .and_then(|a| a.get_focused_element())
        .and_then(|el| el.is_password())
        .unwrap_or(false)
}

fn type_text(text: &str, cancel: &AtomicBool) -> Result<()> {
    if focused_is_password() {
        bail!("I never type into password fields; please enter it yourself");
    }
    for ch in text.chars().filter(|&c| c != '\r') {
        if cancel.load(Ordering::Relaxed) {
            bail!("stopped");
        }
        match ch {
            '\n' => press_keys(&["shift".into(), "enter".into()])?,
            '\t' => press_keys(&["tab".into()])?,
            _ => {
                let mut units = [0u16; 2];
                for &unit in ch.encode_utf16(&mut units).iter() {
                    send(&[
                        key_event(0, unit, KEYEVENTF_UNICODE),
                        key_event(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                    ])?;
                }
            }
        }
        thread::sleep(Duration::from_millis(4));
    }
    Ok(())
}

pub fn parse_key(key: &str) -> Result<u16> {
    Ok(match key {
        "ctrl" | "control" => VK_CONTROL,
        "alt" => VK_MENU,
        "shift" => VK_SHIFT,
        "win" | "super" | "meta" => VK_LWIN,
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
        "+" | "plus" | "=" => VK_OEM_PLUS,
        "-" | "minus" => VK_OEM_MINUS,
        "," => VK_OEM_COMMA,
        "." => VK_OEM_PERIOD,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
            u16::from(k.as_bytes()[0].to_ascii_uppercase())
        }
        k => match k.strip_prefix('f').and_then(|n| n.parse::<u16>().ok()) {
            Some(n @ 1..=12) => VK_F1 + n - 1,
            _ => bail!("unsupported key {key:?}"),
        },
    })
}

fn press_keys(keys: &[String]) -> Result<()> {
    let vks = keys
        .iter()
        .map(|k| parse_key(k))
        .collect::<Result<Vec<_>>>()?;
    let mut inputs: Vec<INPUT> = vks.iter().map(|&vk| key_event(vk, 0, 0)).collect();
    inputs.extend(
        vks.iter()
            .rev()
            .map(|&vk| key_event(vk, 0, KEYEVENTF_KEYUP)),
    );
    send(&inputs)
}

// ---------------------------------------------------------------- apps

fn start_menu_dirs() -> Vec<PathBuf> {
    ["ProgramData", "APPDATA"]
        .iter()
        .filter_map(std::env::var_os)
        .map(|base| PathBuf::from(base).join(r"Microsoft\Windows\Start Menu\Programs"))
        .collect()
}

/// Exact shortcut name first, then the shortest name containing the query.
pub fn find_shortcut(dirs: &[PathBuf], query: &str) -> Option<PathBuf> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    let mut best: Option<(usize, PathBuf)> = None;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for path in entries.flatten().map(|e| e.path()) {
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let is_lnk = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("lnk"));
            let Some(stem) = path.file_stem().map(|s| s.to_string_lossy().to_lowercase()) else {
                continue;
            };
            if !is_lnk || stem.contains("uninstall") {
                continue;
            }
            if stem == needle {
                return Some(path);
            }
            if stem.contains(&needle) && best.as_ref().is_none_or(|(len, _)| stem.len() < *len) {
                best = Some((stem.len(), path));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Built-in programs that may be started by name. Anything else must have a Start Menu entry,
/// so a model cannot run arbitrary executables or commands.
fn builtin(app: &str) -> Option<&'static str> {
    Some(match app {
        "notepad" => "notepad.exe",
        "calculator" | "calc" => "calc.exe",
        "paint" => "mspaint.exe",
        "explorer" | "file explorer" | "files" => "explorer.exe",
        "task manager" => "taskmgr.exe",
        "cmd" | "command prompt" => "cmd.exe",
        "powershell" => "powershell.exe",
        "settings" => "ms-settings:",
        _ => return None,
    })
}

fn alias(app: &str) -> &str {
    match app {
        "vscode" | "vs code" | "code" => "visual studio code",
        "chrome" => "google chrome",
        "edge" => "microsoft edge",
        "brave browser" => "brave",
        other => other,
    }
}

fn launch_via_shell(target: &std::ffi::OsStr) -> Result<()> {
    Command::new("explorer.exe")
        .arg(target)
        .spawn()
        .context("could not launch")?;
    Ok(())
}

/// Explorer mangles links containing `&` or `=`, so use the protocol handler directly.
fn open_in_browser(url: &str) -> Result<()> {
    Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", url])
        .spawn()
        .context("could not open the browser")?;
    Ok(())
}

fn open_app(app: &str) -> Result<String> {
    let name = app.trim().to_lowercase();
    let name = name.strip_suffix(".exe").unwrap_or(&name);
    if let Some(exe) = builtin(name) {
        if exe.ends_with(':') {
            launch_via_shell(exe.as_ref())?;
        } else {
            Command::new(exe)
                .spawn()
                .with_context(|| format!("could not start {exe}"))?;
        }
    } else if name == "browser" {
        open_in_browser("https://www.google.com")?;
    } else {
        let lnk = find_shortcut(&start_menu_dirs(), alias(name))
            .with_context(|| format!("{app:?} is not in the Start Menu"))?;
        launch_via_shell(Path::new(&lnk).as_os_str())?;
    }
    thread::sleep(Duration::from_millis(1500));
    Ok(format!("opened {app}"))
}

// ---------------------------------------------------------------- execution

/// Performs one resolved action. `Point` is drawn by the UI and needs nothing here.
pub fn execute(action: &Action, glide: Duration, cancel: &AtomicBool) -> Result<String> {
    if cancel.load(Ordering::Relaxed) {
        bail!("stopped");
    }
    let outcome = match action {
        Action::Click {
            x,
            y,
            button,
            double,
        } => {
            glide_to(*x, *y, glide, cancel)?;
            click(*button, *double)?;
            thread::sleep(Duration::from_millis(500));
            "clicked".into()
        }
        Action::Type { text, at, submit } => {
            if let Some((x, y)) = at {
                glide_to(*x, *y, glide, cancel)?;
                click(Button::Left, false)?;
                thread::sleep(Duration::from_millis(150));
            }
            type_text(text, cancel)?;
            if *submit {
                press_keys(&["enter".into()])?;
                thread::sleep(Duration::from_millis(800));
            }
            format!("typed {} characters", text.chars().count())
        }
        Action::Keys { keys } => {
            press_keys(keys)?;
            thread::sleep(Duration::from_millis(400));
            "pressed".into()
        }
        Action::Scroll { at, notches } => {
            let (x, y) = at.unwrap_or_else(screen_center);
            glide_to(x, y, glide, cancel)?;
            send(&[mouse_event(notches * WHEEL_DELTA as i32, MOUSEEVENTF_WHEEL)])?;
            thread::sleep(Duration::from_millis(400));
            "scrolled".into()
        }
        Action::OpenApp { app } => open_app(app)?,
        Action::OpenUrl { url } => {
            open_in_browser(url)?;
            thread::sleep(Duration::from_millis(2000));
            "opened in the browser".into()
        }
        Action::FocusWindow { title } => focus_window(title)?,
        Action::Wait { ms } => {
            thread::sleep(Duration::from_millis(*ms));
            "waited".into()
        }
        Action::Point { .. } => "highlighted".into(),
    };
    Ok(outcome)
}

/// Center of the window currently in front (falls back to the primary screen).
fn screen_center() -> (i32, i32) {
    let mut r = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: valid out pointer; a null window simply fails.
    unsafe {
        if GetWindowRect(GetForegroundWindow(), &mut r) != 0 {
            return ((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        }
        (
            GetSystemMetrics(SM_CXSCREEN) / 2,
            GetSystemMetrics(SM_CYSCREEN) / 2,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keys() {
        assert_eq!(parse_key("a").unwrap(), 0x41);
        assert_eq!(parse_key("f5").unwrap(), VK_F5);
        assert!(parse_key("f13").is_err());
        assert!(parse_key("launch").is_err());
    }

    #[test]
    fn prefers_exact_then_shortest_shortcut_and_skips_uninstallers() {
        let root = std::env::temp_dir().join(format!("fd_lnk_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        for f in [
            "Uninstall Brave.lnk",
            "Brave Browser Beta.lnk",
            "Brave.lnk",
            "Code Writer.lnk",
        ] {
            std::fs::write(root.join(f), b"").unwrap();
        }
        let dirs = [root.clone()];
        assert_eq!(
            find_shortcut(&dirs, "brave").unwrap().file_name().unwrap(),
            "Brave.lnk"
        );
        assert_eq!(
            find_shortcut(&dirs, "code").unwrap().file_name().unwrap(),
            "Code Writer.lnk"
        );
        assert!(find_shortcut(&dirs, "uninstall").is_none());
        assert!(find_shortcut(&dirs, "format c:").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
