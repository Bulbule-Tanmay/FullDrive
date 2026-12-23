//! Audio capture (`cpal`), Whisper STT (`whisper-rs`), warm Piper TTS, and interruptible playback.

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(feature = "whisper")]
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

mod vad;
pub use vad::Segmenter;

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Captures mono `f32` audio from the default input device while alive.
pub struct MicRecorder {
    stream: Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    sample_rate: u32,
    started: Instant,
}

impl MicRecorder {
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .context("no default microphone found")?;
        let supported = device
            .default_input_config()
            .context("failed to query default microphone config")?;
        let sample_format = supported.sample_format();
        let sample_rate = supported.sample_rate();
        let channels = supported.channels() as usize;
        let config: StreamConfig = supported.into();

        let samples = Arc::new(Mutex::new(Vec::<f32>::with_capacity(
            sample_rate as usize * 5,
        )));
        let buf = Arc::clone(&samples);
        let err_fn = |err| tracing::error!(?err, "microphone stream error");

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                config,
                move |data: &[f32], _| push_mono(&buf, data, channels, |s| s),
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                config,
                move |data: &[i16], _| push_mono(&buf, data, channels, |s| s as f32 / 32768.0),
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                config,
                move |data: &[u16], _| {
                    push_mono(&buf, data, channels, |s| (s as f32 - 32768.0) / 32768.0)
                },
                err_fn,
                None,
            )?,
            other => bail!("unsupported microphone sample format: {other:?}"),
        };

        stream.play().context("failed to start microphone stream")?;
        Ok(Self {
            stream,
            samples,
            sample_rate,
            started: Instant::now(),
        })
    }

    /// Takes the audio captured since the last call, as 16 kHz mono.
    pub fn drain(&self) -> Vec<f32> {
        let raw = self
            .samples
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        resample_linear(&raw, self.sample_rate, WHISPER_SAMPLE_RATE)
    }

    /// Stops recording and returns 16 kHz mono samples plus recording duration.
    pub fn finish(self) -> (Vec<f32>, Duration) {
        let elapsed = self.started.elapsed();
        drop(self.stream);
        let raw = self
            .samples
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        let resampled = resample_linear(&raw, self.sample_rate, WHISPER_SAMPLE_RATE);
        (resampled, elapsed)
    }
}

fn push_mono<T: Copy>(
    out: &Arc<Mutex<Vec<f32>>>,
    data: &[T],
    channels: usize,
    to_f32: impl Fn(T) -> f32,
) {
    let ch = channels.max(1);
    if let Ok(mut buf) = out.lock() {
        for frame in data.chunks(ch) {
            let sum: f32 = frame.iter().map(|&s| to_f32(s)).sum();
            buf.push(sum / frame.len() as f32);
        }
    }
}

/// Simple linear resampler (sufficient for 16 kHz STT and 22.05->48 kHz voice playback).
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let last = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] * (1.0 - frac) + input[next] * frac);
    }
    out
}

/// Local Whisper speech-to-text engine backed by `whisper-rs` (CPU).
#[cfg(feature = "whisper")]
pub struct WhisperStt {
    _ctx: WhisperContext,
    state: WhisperState,
}

#[cfg(feature = "whisper")]
impl WhisperStt {
    pub fn load(model_path: &str) -> Result<Self> {
        if !Path::new(model_path).exists() {
            bail!("Whisper model not found at {model_path} (run scripts/download.ps1)");
        }
        let mut params = WhisperContextParameters::default();
        params.use_gpu(false);
        let ctx = WhisperContext::new_with_params(model_path, params)
            .with_context(|| format!("failed to load Whisper model {model_path}"))?;
        let state = ctx
            .create_state()
            .context("failed to create Whisper state")?;
        Ok(Self { _ctx: ctx, state })
    }

    pub fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String> {
        if samples_16k.len() < WHISPER_SAMPLE_RATE as usize / 5 {
            return Ok(String::new());
        }
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("en"));
        params.set_no_context(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        self.state
            .full(params, samples_16k)
            .context("Whisper transcription failed")?;

        let mut text = String::new();
        for segment in self.state.as_iter() {
            if let Ok(s) = segment.to_str_lossy() {
                text.push_str(&s);
            }
        }
        Ok(text.trim().to_string())
    }
}

/// Encodes mono `f32` samples (`-1.0..=1.0`) as a 16-bit PCM WAV buffer.
pub fn encode_wav_pcm_i16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

#[derive(Deserialize)]
struct HexReply {
    status: String,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    transcript: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

fn parse_hex_output(stdout: &str, exit_code: Option<i32>) -> Result<String> {
    let trimmed = stdout.trim();
    if let Ok(reply) = serde_json::from_str::<HexReply>(trimmed) {
        if reply.status == "error" {
            if reply.code.as_deref() == Some("no-speech") {
                return Ok(String::new());
            }
            let msg = reply
                .message
                .or(reply.code)
                .unwrap_or_else(|| "unknown hex error".to_string());
            bail!("hex transcribe failed: {msg}");
        }
        return Ok(reply
            .text
            .or(reply.transcript)
            .unwrap_or_default()
            .trim()
            .to_string());
    }
    if exit_code == Some(4) {
        return Ok(String::new());
    }
    if exit_code != Some(0) {
        bail!("hex transcribe exited with {exit_code:?}: {trimmed}");
    }
    Ok(trimmed.to_string())
}

/// Speech-to-text backend backed by Hex CLI (`hex.com transcribe`, using Parakeet + Silero VAD).
pub struct HexStt {
    executable: PathBuf,
    temp_dir: PathBuf,
    counter: u64,
}

impl HexStt {
    pub fn new(executable: impl AsRef<Path>, temp_dir: impl AsRef<Path>) -> Result<Self> {
        let executable = executable.as_ref().to_path_buf();
        if !executable.exists() {
            bail!("hex executable not found at {}", executable.display());
        }
        let temp_dir = temp_dir.as_ref().to_path_buf();
        fs::create_dir_all(&temp_dir)
            .with_context(|| format!("failed to create STT temp dir {}", temp_dir.display()))?;
        Ok(Self {
            executable,
            temp_dir,
            counter: 0,
        })
    }

    pub fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String> {
        if samples_16k.len() < WHISPER_SAMPLE_RATE as usize / 5 {
            return Ok(String::new());
        }
        self.counter += 1;
        let wav_path =
            self.temp_dir
                .join(format!("stt_{}_{}.wav", std::process::id(), self.counter));
        let wav_bytes = encode_wav_pcm_i16(samples_16k, WHISPER_SAMPLE_RATE);
        fs::write(&wav_path, &wav_bytes)
            .with_context(|| format!("failed writing temp WAV {}", wav_path.display()))?;

        let output = Command::new(&self.executable)
            .arg("transcribe")
            .arg(&wav_path)
            .arg("--json")
            .output();
        let _ = fs::remove_file(&wav_path);

        let output = output
            .with_context(|| format!("failed running {} transcribe", self.executable.display()))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_hex_output(&stdout, output.status.code())
    }
}

/// Selectable STT backend (Hex Parakeet CLI or local Whisper fallback).
pub enum SttEngine {
    Hex(HexStt),
    #[cfg(feature = "whisper")]
    Whisper(WhisperStt),
}

impl SttEngine {
    pub fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String> {
        match self {
            Self::Hex(h) => h.transcribe(samples_16k),
            #[cfg(feature = "whisper")]
            Self::Whisper(w) => w.transcribe(samples_16k),
        }
    }
}

/// Warm Piper TTS subprocess using `--json-input` so each sentence avoids model reload time.
pub struct PiperTts {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    temp_dir: PathBuf,
    counter: u64,
}

#[derive(Serialize)]
struct PiperRequest<'a> {
    text: &'a str,
    output_file: &'a str,
}

impl PiperTts {
    pub fn start(executable: &str, model_path: &str, temp_dir: impl AsRef<Path>) -> Result<Self> {
        if !Path::new(executable).exists() {
            bail!("Piper executable not found at {executable} (run scripts/download.ps1)");
        }
        if !Path::new(model_path).exists() {
            bail!("Piper voice model not found at {model_path} (run scripts/download.ps1)");
        }
        let temp_dir = temp_dir.as_ref().to_path_buf();
        fs::create_dir_all(&temp_dir)
            .with_context(|| format!("failed to create TTS temp dir {}", temp_dir.display()))?;
        let abs_temp = fs::canonicalize(&temp_dir).unwrap_or(temp_dir.clone());

        let mut child = Command::new(executable)
            .args(["-m", model_path, "--json-input", "-d"])
            .arg(&abs_temp)
            .arg("-q")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("failed to start Piper at {executable}"))?;

        let stdin = child.stdin.take().context("failed to open Piper stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("failed to open Piper stdout")?);

        let mut tts = Self {
            child,
            stdin,
            stdout,
            temp_dir: abs_temp,
            counter: 0,
        };
        // Pre-warm ONNX runtime so the user's first question gets warm synthesis speed.
        let _ = tts.synthesize("Ready.");
        Ok(tts)
    }

    /// Synthesizes text to `(mono_f32_samples, sample_rate_hz)`.
    pub fn synthesize(&mut self, text: &str) -> Result<(Vec<f32>, u32)> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok((Vec::new(), 22_050));
        }

        self.counter += 1;
        let wav_path = self.temp_dir.join(format!("utt_{}.wav", self.counter));
        let path_str = wav_path.to_string_lossy().to_string();
        let req = PiperRequest {
            text: trimmed,
            output_file: &path_str,
        };
        let line = serde_json::to_string(&req).context("failed to serialize Piper request")?;
        writeln!(self.stdin, "{line}").context("failed writing to Piper stdin")?;
        self.stdin.flush().context("failed flushing Piper stdin")?;

        let mut ack = String::new();
        let n = self
            .stdout
            .read_line(&mut ack)
            .context("failed reading Piper stdout")?;
        if n == 0 {
            bail!("Piper exited unexpectedly");
        }

        let bytes = fs::read(&wav_path)
            .with_context(|| format!("failed reading synthesized WAV {}", wav_path.display()))?;
        let _ = fs::remove_file(&wav_path);
        parse_wav_pcm_i16(&bytes)
    }
}

impl Drop for PiperTts {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Parses a PCM 16-bit mono WAV buffer into `(samples_f32, sample_rate_hz)`.
pub fn parse_wav_pcm_i16(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header");
    }
    let mut pos = 12;
    let mut sample_rate = 22_050u32;
    let mut channels = 1usize;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        let chunk = &bytes[pos..end];
        if id == b"fmt " && chunk.len() >= 16 {
            channels = u16::from_le_bytes([chunk[2], chunk[3]]) as usize;
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        } else if id == b"data" {
            pcm_data = Some(chunk);
            break;
        }
        // Chunks are padded to even byte boundaries.
        pos = end + (size % 2);
    }

    let data = pcm_data.context("WAV missing data chunk")?;
    let ch = channels.max(1);
    let mut out = Vec::with_capacity(data.len() / (2 * ch));
    for frame in data.chunks_exact(2 * ch) {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
            sum += s as f32 / 32768.0;
        }
        out.push(sum / ch as f32);
    }
    Ok((out, sample_rate))
}

/// Interruptible speaker output backed by `cpal`.
pub struct AudioPlayer {
    _stream: Stream,
    queue: Arc<Mutex<VecDeque<f32>>>,
    cancel: Arc<AtomicBool>,
    out_rate: u32,
}

impl AudioPlayer {
    pub fn start(cancel: Arc<AtomicBool>) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("no default speaker/output device found")?;
        let supported = device
            .default_output_config()
            .context("failed to query default output config")?;
        let sample_format = supported.sample_format();
        let out_rate = supported.sample_rate();
        let channels = supported.channels() as usize;
        let config: StreamConfig = supported.into();

        let queue = Arc::new(Mutex::new(VecDeque::<f32>::new()));
        let q = Arc::clone(&queue);
        let c = Arc::clone(&cancel);
        let err_fn = |err| tracing::error!(?err, "speaker stream error");

        let stream = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                config,
                move |out: &mut [f32], _| fill_output(&q, &c, out, channels, |s| s),
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_output_stream(
                config,
                move |out: &mut [i16], _| {
                    fill_output(&q, &c, out, channels, |s| {
                        (s.clamp(-1.0, 1.0) * 32767.0) as i16
                    })
                },
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_output_stream(
                config,
                move |out: &mut [u16], _| {
                    fill_output(&q, &c, out, channels, |s| {
                        ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16
                    })
                },
                err_fn,
                None,
            )?,
            other => bail!("unsupported output sample format: {other:?}"),
        };

        stream.play().context("failed to start speaker stream")?;
        Ok(Self {
            _stream: stream,
            queue,
            cancel,
            out_rate,
        })
    }

    pub fn enqueue(&self, samples: &[f32], src_rate: u32) {
        if samples.is_empty() || self.cancel.load(Ordering::Relaxed) {
            return;
        }
        let converted = resample_linear(samples, src_rate, self.out_rate);
        if let Ok(mut q) = self.queue.lock() {
            q.extend(converted);
        }
    }

    pub fn interrupt(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Ok(mut q) = self.queue.lock() {
            q.clear();
        }
    }

    pub fn clear_cancel(&self) {
        self.cancel.store(false, Ordering::Relaxed);
    }

    pub fn is_playing(&self) -> bool {
        self.queue.lock().map(|q| !q.is_empty()).unwrap_or(false)
    }
}

fn fill_output<T: Copy>(
    queue: &Arc<Mutex<VecDeque<f32>>>,
    cancel: &Arc<AtomicBool>,
    out: &mut [T],
    channels: usize,
    from_f32: impl Fn(f32) -> T,
) {
    let ch = channels.max(1);
    let silence = from_f32(0.0);
    if cancel.load(Ordering::Relaxed) {
        out.fill(silence);
        return;
    }
    if let Ok(mut q) = queue.lock() {
        for frame in out.chunks_mut(ch) {
            let sample = q.pop_front().map(&from_f32).unwrap_or(silence);
            frame.fill(sample);
        }
    } else {
        out.fill(silence);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_48k_to_16k_preserving_dc_level() {
        let input = vec![0.25f32; 480];
        let out = resample_linear(&input, 48_000, 16_000);
        assert_eq!(out.len(), 160);
        assert!((out[80] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn parses_minimal_wav_pcm16() {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&40u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&22_050u32.to_le_bytes());
        wav.extend_from_slice(&44_100u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&16_384i16.to_le_bytes());
        wav.extend_from_slice(&(-16_384i16).to_le_bytes());

        let (samples, rate) = parse_wav_pcm_i16(&wav).expect("valid WAV must parse");
        assert_eq!(rate, 22_050);
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 0.5).abs() < 1e-4);
        assert!((samples[1] + 0.5).abs() < 1e-4);
    }

    #[test]
    fn encodes_and_roundtrips_wav_pcm16() {
        let input = vec![0.0f32, 0.5, -0.5, 1.0, -1.0];
        let wav = encode_wav_pcm_i16(&input, WHISPER_SAMPLE_RATE);
        assert_eq!(wav.len(), 44 + input.len() * 2);
        let (decoded, rate) = parse_wav_pcm_i16(&wav).expect("encoded WAV must parse");
        assert_eq!(rate, WHISPER_SAMPLE_RATE);
        assert_eq!(decoded.len(), input.len());
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "expected {a}, got {b}");
        }
    }

    #[test]
    fn parses_hex_json_no_speech_and_text() {
        let silence = r#"{"version":4,"status":"error","code":"no-speech","message":"no speech"}"#;
        assert_eq!(parse_hex_output(silence, Some(4)).unwrap(), "");
        let ok = r#"{"version":4,"status":"ok","text":"Hello world"}"#;
        assert_eq!(parse_hex_output(ok, Some(0)).unwrap(), "Hello world");
    }
}
