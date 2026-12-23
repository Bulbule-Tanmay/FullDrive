# Progress

## Phase 0: Setup — Complete (`af134dd`)
- Verified Rust `1.100.1`, Windows SDK `10.0.26100.0`, VS Build Tools 2019, Git `2.52.0`, WebView2 `159.0.4402.72`, CMake `4.4.4`, CUDA Toolkit `13.2` (prebuilt `llama.cpp` CUDA 12.4).
- GPU verified: `0.8B` (`191.2 tok/s`, `2044 / 8188 MiB`), `4B` (`54.0 tok/s`, `4917 / 8188 MiB`).

## Phase 1: Voice chat — Complete (`cbcdb85`)
- Built `crates/llm` and `crates/audio`, hold-to-talk loop with overlapping TTS and per-step timings (`1161 ms` live release → 1st audio).

## Phase 2: Floating overlay — Complete (`35b5de1`, hotkey `f146b26`)
- Tauri v2 overlay with `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`, tray icon (Show/Hide, Mute, Quit), `--no-ui` mode, default hotkey `Ctrl+Space`.

## Phase 3: Screen understanding — Complete (`1b4dee4`, 4B default + opaque UI `e2d3910`)
- Built `crates/vision`, multimodal `crates/llm`, global stop hotkey (`ctrl+shift+escape`), `logs/actions.log`, and `scripts/compare-vision.ps1` (`4B` recommended: `1.68 s`, `5440 / 8188 MiB`).

## Phase 4: Mouse, keyboard and apps — Complete (`9865c53`)
- Built `crates/control`: strict JSON-only `ToolCall` validator, UIA-first `click_element`, confirmation prompt, `dry_run`, mid-typing stop.

## Phase 5: Autonomous tasks — Complete (`4e44fbb`)
- Built `crates/agent`: bounded plan → act → observe → retry loop (`max_steps = 6`, `max_retries = 2`), `classify_complexity` (simple → fast, multi-step → planner), strict `AgentDecision` JSON validator (`act`, `done`, `ask_user`).
- Wired multi-step voice commands in `src/main.rs` to `run_agent_loop` with active-window observation after every action.
- 5-task single-step decision eval against `Qwen3.5-4B`: `2/5` strict schema before prompt examples → **`5/5`** after adding exact JSON examples for all 6 tools.
- Switched default STT backend to Hex Parakeet (`stt_backend = "hex"`, `hex.com transcribe --json`, `transcribe_files: true` already enabled in Hex; `whisper` kept as fallback).
## Phase 6: Memory — Complete (awaiting live restart check)
- Built `crates/memory` (`rusqlite 0.44` bundled SQLite, MIT): stores `preference`, `fact`, `conversation`, and `task` items with search, date-window queries, edit, delete, and restart persistence (`logs/fulldive_memory.db`).
- Added voice intents: *"Remember this/that..."*, *"What did we do yesterday?"*, *"Forget that / Forget about..."*, and *"What do you remember about..."*.
- Auto-saves completed conversations and completed autonomous agent tasks to SQLite.
- Added a **Memories** screen in the overlay (search, edit, delete via Tauri IPC commands).
- `cargo build`, `cargo clippy --all-targets -- -D warnings`, and `cargo test --workspace` (27/27 passed) succeeded cleanly.
- Next: type `NEXT` for **Phase 7: Screen history**.

## 0.2.0: Agent rebuild
- One agent loop (screenshot + window controls + JSON-schema replies) replaces keyword routing.
- Typed input, hands-free voice, mid-task redirect, takeover pause, on-screen pointer, in-panel approvals.
- Optional OpenAI-compatible remote model (off by default).
- Unit tests pass when cross-compiled with MinGW and run under Wine. Still to verify on real Windows:
  MSVC build with Whisper, the overlay windows, UI Automation, microphone and speakers, real model quality.
