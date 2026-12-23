# FullDive

Local-first desktop AI assistant in Rust for Windows (RTX 4060 8 GB VRAM, 24 GB RAM). Runs strictly on `localhost` with no cloud calls and no telemetry during normal operation.

## Architecture

Rust workspace with:
- Root binary `fulldive` — loads `config.toml`, enforces localhost-only settings, initializes console + daily rolling file logging, runs the hold-to-talk voice loop (`Ctrl+Space`) inside a Tauri v2 floating overlay with system tray (Show/Hide, Mute, Quit). Pass `--no-ui` for headless console mode.
- `crates/audio` — `cpal` mic capture & speaker playback (with instant interrupt), linear resampler, `whisper-rs` CPU speech-to-text, warm `piper.exe` TTS subprocess.
- `crates/llm` — `llama-server.exe` lifecycle (localhost only, `-np 1`, `--reasoning off`), SSE streaming client with cancel flag, `SentenceSplitter`.
- `crates/ui` — shared overlay state model (`AssistantState`, `OverlaySnapshot`).
- `crates/vision` — Windows screen capture + UI Automation text extraction (Phase 3)
- `crates/control` — strict JSON tool calls for mouse/keyboard/window control with UIA-first clicking, confirmation prompts, dry-run mode, and mid-action stop (Phase 4)
- `crates/memory` — SQLite memory store (`rusqlite` bundled) for preferences, facts, conversations, and past tasks with search and overlay CRUD (Phase 6)
- `crates/agent` — autonomous planning/action loop (Phase 5)

## Verified Components

| Component | Version / File | License |
|---|---|---|
| `llama.cpp` | `b13639` Windows x64 CUDA 12.4 + `cudart` | MIT |
| Fast model | `unsloth/Qwen3.5-0.8B-GGUF` (`Qwen3.5-0.8B-Q4_K_M.gguf` + `mmproj-F16.gguf`) | Apache 2.0 |
| Planner model | `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-F16.gguf`) | Apache 2.0 |
| Parakeet STT (default) | Hex CLI `hex.com transcribe` (`parakeet-unified-en-0.6b-Q8_0.gguf` + `silero-vad-v6.2-F32.gguf`) | Local Hex install |
| Whisper STT (fallback) | `whisper-rs 0.16` + `ggml-base.en.bin` (`141.1 MB`, CPU; set `stt_backend = "whisper"`) | Unlicense / MIT |
| Piper TTS | `rhasspy/piper 2023.11.14-2` Windows x64 + `en_US-lessac-medium.onnx` (`60.3 MB`) | MIT (engine); Blizzard 2013 (voice) |
| Audio I/O | `cpal 0.18` | Apache 2.0 |
| HTTP / SSE | `reqwest 0.13` (`blocking`, `json`, no TLS) | MIT OR Apache-2.0 |
| Overlay UI / Tray | `tauri 2.13` (`tray-icon`, `image-png`) + static `ui/index.html` | Apache-2.0 OR MIT |

## Prerequisites (Windows)

- Git
- WebView2 Runtime
- CMake
- LLVM / `libclang` (required by `whisper-rs` `bindgen`): `winget install --id LLVM.LLVM`
- CUDA-capable NVIDIA GPU + driver (Phase 0 uses prebuilt `llama.cpp` CUDA 12.4 binaries, compatible with driver `591.74` / max CUDA `13.1`)
- Visual Studio C++ Build Tools **with a Windows 10/11 SDK**
- Rust (`rustup`, MSVC toolchain, `clippy`, `rustfmt`): `winget install Rustlang.Rustup`

## Commands

```powershell
# 1. Download llama.cpp CUDA 12.4, Qwen3.5 models, Whisper base.en, and Piper TTS
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download.ps1

# 2. Test both LLM models on the GPU (prints reply, speed, and VRAM used)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\test-gpu.ps1

# 3. Build, lint, and test (set LIBCLANG_PATH if LLVM is not on PATH)
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
cargo build
cargo clippy --all-targets -- -D warnings
cargo test

# 4. Run FullDive (hold Ctrl+Space to talk, release to send, press again to interrupt)
cargo run
```

## Phase 0 GPU Test Results

Run on NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, baseline `894 MiB`, `llama.cpp b13639` CUDA 12.4, `-ngl 99 -c 4096 --reasoning off`).

| Model | Prompt eval | Generation | Wall time | VRAM used (total / delta) | Status |
|---|---|---|---|---|---|
| `Qwen3.5-0.8B-Q4_K_M` + `mmproj-F16` | `226.4 tok/s` | `191.2 tok/s` | `0.33 s` | `2044 / 8188 MiB` (`+1150 MiB`) | Verified |
| `Qwen3.5-4B-Q4_K_M` + `mmproj-F16` | `207.5 tok/s` | `54.0 tok/s` | `0.84 s` | `4917 / 8188 MiB` (`+4023 MiB`) | Verified |

## Phase 1 Voice Chat — Benchmarks

- Warm Piper TTS (verified standalone): cold 1st sentence `596 ms`, warm 2nd sentence `149 ms`.
- End-to-end 10-question voice latency (release → first audio): _pending user mic test via `cargo run`._

## Phase 3 Vision Comparison (`scripts/compare-vision.ps1`)

Tested on a `960×360` Rust compiler error screenshot (`error[E0382]`, `362` prompt tokens, RTX 4060 Laptop GPU, baseline `1641 MiB`):

| Model | Wall time | Prompt eval | Generation | VRAM used (total / delta) | Quality |
|---|---|---|---|---|---|
| `Qwen3.5-0.8B` + `mmproj-F16` | `0.95 s` | `757.4 tok/s` | `141.9 tok/s` | `2732 / 8188 MiB` (`+1091 MiB`) | Muddled explanation; ignored 2-sentence limit |
| `Qwen3.5-4B` + `mmproj-F16` | `1.68 s` | `1038.0 tok/s` | `34.9 tok/s` | `5440 / 8188 MiB` (`+3799 MiB`) | Accurate root cause, exact fix, followed 2-sentence limit |

**Recommendation:** Use **`Qwen3.5-4B`** for vision/screen understanding (far more accurate and still under `1.7 s` total within `8 GB` VRAM), and keep **`Qwen3.5-0.8B`** for fast voice replies.
