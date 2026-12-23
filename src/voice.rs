//! Hotkeys, hold-to-talk, hands-free listening, speech-to-text and text-to-speech.

use crate::config::{expand_env, Config};
use crate::engine::{Engine, UiEvent};
use anyhow::{bail, Result};
use fulldive_audio::{AudioPlayer, HexStt, MicRecorder, PiperTts, Segmenter, SttEngine};
use fulldive_control as control;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_ESCAPE};

const TAP: Duration = Duration::from_millis(350);

pub fn parse_chord(spec: &str) -> Result<Vec<i32>> {
    spec.split('+')
        .map(|name| {
            let name = name.trim().to_ascii_lowercase();
            Ok(match name.as_str() {
                "rctrl" => 0xA3,
                "lctrl" => 0xA2,
                "ralt" => 0xA5,
                "lalt" => 0xA4,
                "rshift" => 0xA1,
                "lshift" => 0xA0,
                other => i32::from(control::parse_key(other)?),
            })
        })
        .collect()
}

fn down(vk: i32) -> bool {
    // SAFETY: GetAsyncKeyState has no preconditions.
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

fn load_stt(cfg: &Config) -> Result<SttEngine> {
    let temp = format!("{}/_stt", cfg.logging.dir);
    let backend = cfg.voice.stt_backend.trim().to_ascii_lowercase();
    if backend == "hex" {
        let exe = expand_env(&cfg.voice.hex_executable);
        if Path::new(&exe).exists() {
            return Ok(SttEngine::Hex(HexStt::new(&exe, &temp)?));
        }
        tracing::warn!("Hex not found at {exe}; falling back to Whisper");
    } else if backend != "whisper" {
        bail!("voice.stt_backend must be \"hex\" or \"whisper\"");
    }
    #[cfg(feature = "whisper")]
    {
        Ok(SttEngine::Whisper(fulldive_audio::WhisperStt::load(
            &cfg.voice.whisper_model,
        )?))
    }
    #[cfg(not(feature = "whisper"))]
    bail!("this build has no Whisper; install Hex or build with default features")
}

/// Starts text-to-speech. Returns a flag that is true while audio is playing.
fn start_speaker(engine: &Arc<Engine>, cfg: &Config) -> Result<Arc<AtomicBool>> {
    let cancel: Arc<AtomicBool> = Arc::default();
    let player = Arc::new(AudioPlayer::start(Arc::clone(&cancel))?);
    let mut tts = PiperTts::start(
        &cfg.voice.piper_executable,
        &cfg.voice.piper_model,
        format!("{}/_tts", cfg.logging.dir),
    )?;
    // Silencing bumps the generation so sentences already queued are dropped.
    let generation: Arc<AtomicU64> = Arc::default();
    let playing: Arc<AtomicBool> = Arc::default();
    let (tx, rx) = mpsc::channel::<(u64, String)>();

    let (worker_player, worker_generation, worker_playing) = (
        Arc::clone(&player),
        Arc::clone(&generation),
        Arc::clone(&playing),
    );
    thread::spawn(move || loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok((id, text)) => {
                for sentence in text.split_inclusive(". ") {
                    if id != worker_generation.load(Ordering::SeqCst) {
                        break;
                    }
                    worker_playing.store(true, Ordering::SeqCst);
                    match tts.synthesize(sentence) {
                        Ok((samples, rate)) if id == worker_generation.load(Ordering::SeqCst) => {
                            worker_player.clear_cancel();
                            worker_player.enqueue(&samples, rate);
                        }
                        Ok(_) => {}
                        Err(err) => tracing::error!("speech synthesis failed: {err:#}"),
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        worker_playing.store(worker_player.is_playing(), Ordering::SeqCst);
    });

    engine.set_speaker(Box::new(move |text| match text {
        Some(text) => {
            let _ = tx.send((generation.load(Ordering::SeqCst), text.to_string()));
        }
        None => {
            generation.fetch_add(1, Ordering::SeqCst);
            player.interrupt();
        }
    }));
    Ok(playing)
}

/// Runs speech-to-text on its own thread so hotkeys stay responsive.
fn start_transcriber(engine: &Arc<Engine>, cfg: &Arc<Config>) -> mpsc::Sender<Vec<f32>> {
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let (engine, cfg) = (Arc::clone(engine), Arc::clone(cfg));
    thread::spawn(move || {
        let mut stt = match load_stt(&cfg) {
            Ok(stt) => stt,
            Err(err) => {
                tracing::warn!("voice input disabled: {err:#}");
                return;
            }
        };
        engine.update(|v| v.voice_ready = true);
        for samples in rx {
            match stt.transcribe(&samples) {
                Ok(text) => engine.submit(&text),
                Err(err) => {
                    engine.update(|v| v.reply = format!("Speech recognition failed: {err}"))
                }
            }
        }
    });
    tx
}

/// Polls hotkeys and the microphone. Blocks forever.
pub fn run(engine: Arc<Engine>, cfg: Arc<Config>) -> Result<()> {
    let talk = parse_chord(&cfg.voice.hotkey)?;
    let stop = parse_chord(&cfg.safety.stop_hotkey)?;
    let speaking = start_speaker(&engine, &cfg).unwrap_or_else(|err| {
        tracing::warn!("spoken replies disabled: {err:#}");
        Arc::default()
    });
    let transcriber = start_transcriber(&engine, &cfg);

    let mut held: Option<(Option<MicRecorder>, Instant)> = None;
    let mut ambient: Option<MicRecorder> = None;
    let mut segmenter = Segmenter::default();
    let (mut was_stop, mut was_esc) = (false, false);
    let mut last_esc: Option<Instant> = None;

    loop {
        if let Some(hwnd) = control::external_foreground_window() {
            if let Ok(mut slot) = engine.last_window.lock() {
                *slot = Some(hwnd);
            }
        }

        let stop_down = stop.iter().all(|&k| down(k));
        if stop_down && !was_stop {
            engine.stop();
        }
        was_stop = stop_down;

        // Esc twice within a second stops, ignoring Esc presses the agent sends itself.
        let esc = down(i32::from(VK_ESCAPE)) && !engine.acting.load(Ordering::SeqCst);
        if esc && !was_esc {
            if last_esc.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
                engine.stop();
                last_esc = None;
            } else {
                last_esc = Some(Instant::now());
            }
        }
        was_esc = esc;

        let view = engine.view();
        let talk_down = talk.iter().all(|&k| down(k));
        match (&held, talk_down) {
            (None, true) => {
                engine.silence();
                ambient = None;
                let recorder = if view.muted {
                    None
                } else {
                    MicRecorder::start().ok()
                };
                if recorder.is_some() {
                    engine.update(|v| v.state = "listening");
                }
                held = Some((recorder, Instant::now()));
            }
            (Some(_), false) => {
                if let Some((recorder, since)) = held.take() {
                    engine.update(|v| {
                        if v.state == "listening" {
                            v.state = "idle";
                        }
                    });
                    if since.elapsed() < TAP {
                        engine.emit(UiEvent::OpenPanel);
                    } else if let Some(rec) = recorder {
                        let _ = transcriber.send(rec.finish().0);
                    }
                }
            }
            _ => {}
        }

        if view.hands_free && !view.muted && held.is_none() {
            if ambient.is_none() {
                ambient = MicRecorder::start().ok();
                segmenter.reset();
            }
            if let Some(rec) = &ambient {
                let samples = rec.drain();
                if speaking.load(Ordering::SeqCst) && !cfg.voice.barge_in {
                    segmenter.reset();
                } else {
                    for utterance in segmenter.push(&samples) {
                        let _ = transcriber.send(utterance);
                    }
                }
            }
        } else {
            ambient = None;
        }

        thread::sleep(Duration::from_millis(15));
    }
}
