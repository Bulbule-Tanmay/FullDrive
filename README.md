# FullDive

A desktop assistant for Windows that can see your screen and operate your PC. Type or talk;
it opens apps and websites, clicks, types, scrolls, and points at things. Runs on a local model
by default.

## Run

```powershell
# once: models and binaries (skip if you already have models\ and bin\)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download.ps1

# needs LLVM + CMake for the built-in Whisper speech-to-text
cargo run --release

# if you use Hex for speech-to-text, this skips LLVM/CMake entirely
cargo run --release --no-default-features
```

`cargo run --release -- --no-ui` runs it in the terminal.

## Use

| Do this | To |
|---|---|
| Tap `Ctrl+Space` | open the panel and type |
| Hold `Ctrl+Space` | talk, release to send |
| Click **Mic** | hands-free: just speak |
| Say or type something while it works | redirect it |
| Move the mouse while it works | pause it; it resumes when you stop |
| `Esc` twice, `Ctrl+Alt+X`, or "stop" | stop |

Try: "open notepad and write a leave application", "search youtube for lofi music",
"where is the save button?", "what is this error?", "remember that my browser is Brave".

## Safety

- You must approve: shells and system tools, typing into a terminal, Delete / Alt+F4, sending in
  chat apps, and buttons such as Send, Buy, Delete or Install.
  These checks are by name and can miss things, so watch what it does.
- It never types into password fields and can only start apps from the Start Menu or a short
  built-in list.
- Screen text is treated as untrusted, but no model is immune to tricks on a web page.
- Everything it does is written to `logs/actions.log`. Set `control.dry_run = true` to rehearse.

## Optional cloud model

The local 4B model handles simple tasks; long or fiddly ones will often fail. For much better
results, set `[remote]` in `config.toml` (`enabled = true`, `model = "..."`) and:

```powershell
setx OPENAI_API_KEY "your-key"   # then open a new terminal
```

**Screenshots of your screen are then sent to that provider, and usage is billed to you.**

## Limits

- Primary monitor only.
- Cannot control apps running as administrator unless FullDive also runs as administrator.
- Speech is English.
- Not a copy of ChatGPT Skydive: no live screen video, and the quality depends on the model.

## Troubleshooting

- Model fails to start: read `logs/llama-server.log`.
- Out of GPU memory: set `context_size = 4096` or `active_model = "fast"`.

## Layout

`src/` app, voice and engine · `crates/agent` decision loop and safety rules ·
`crates/control` mouse, keyboard, windows · `crates/vision` screenshot · `crates/llm` model ·
`crates/audio` mic, speech · `crates/memory` SQLite · `ui/` panel and pointer
