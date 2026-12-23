//! Local llama.cpp server management, SSE streaming client, and sentence splitting.

use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: &'static str,
    pub content: ChatContent,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageUrl {
    pub url: String,
}

impl ChatMessage {
    pub fn text(role: &'static str, content: impl Into<String>) -> Self {
        Self {
            role,
            content: ChatContent::Text(content.into()),
        }
    }

    pub fn user_with_image(text: impl Into<String>, data_url: impl Into<String>) -> Self {
        Self {
            role: "user",
            content: ChatContent::Parts(vec![
                ContentPart::Text { text: text.into() },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: data_url.into(),
                    },
                },
            ]),
        }
    }
}

#[derive(Debug)]
pub struct StreamStats {
    pub full_text: String,
    pub first_token: Option<Duration>,
    pub total: Duration,
    pub cancelled: bool,
}

pub struct ServerParams<'a> {
    pub executable: &'a str,
    pub model_path: &'a str,
    pub mmproj_path: Option<&'a str>,
    pub host: &'a str,
    pub port: u16,
    pub gpu_layers: u32,
    pub context_size: u32,
    pub enable_thinking: bool,
}

/// Manages a localhost-only `llama-server.exe` child process.
pub struct LlamaServer {
    child: Child,
    base_url: String,
    client: Client,
}

impl LlamaServer {
    pub fn start(params: ServerParams<'_>) -> Result<Self> {
        if !Path::new(params.executable).exists() {
            bail!(
                "llama-server executable not found at {} (run scripts/download.ps1)",
                params.executable
            );
        }
        if !Path::new(params.model_path).exists() {
            bail!(
                "model file not found at {} (run scripts/download.ps1)",
                params.model_path
            );
        }

        let mut cmd = Command::new(params.executable);
        cmd.args([
            "-m",
            params.model_path,
            "--host",
            params.host,
            "--port",
            &params.port.to_string(),
            "-ngl",
            &params.gpu_layers.to_string(),
            "-c",
            &params.context_size.to_string(),
            "-np",
            "1",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null());

        if !params.enable_thinking {
            cmd.args(["--reasoning", "off"]);
        }
        if let Some(mmproj) = params.mmproj_path {
            if !Path::new(mmproj).exists() {
                bail!("mmproj file not found at {mmproj} (run scripts/download.ps1)");
            }
            cmd.args(["--mmproj", mmproj]);
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("failed to start {}", params.executable))?;

        let base_url = format!("http://{}:{}", params.host, params.port);
        let client = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .context("failed to build HTTP client")?;

        let mut server = Self {
            child,
            base_url,
            client,
        };
        server.wait_ready(Duration::from_secs(90))?;
        Ok(server)
    }

    fn wait_ready(&mut self, timeout: Duration) -> Result<()> {
        let health_url = format!("{}/health", self.base_url);
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(status) = self.child.try_wait().context("failed polling llama-server")? {
                bail!("llama-server exited early with status {status}");
            }
            if let Ok(resp) = self.client.get(&health_url).timeout(Duration::from_secs(2)).send() {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<HealthResponse>() {
                        if body.status == "ok" {
                            tracing::info!(url = %self.base_url, "llama-server ready");
                            return Ok(());
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        bail!("timed out waiting for llama-server at {}", self.base_url);
    }

    /// Streams chat completion deltas via SSE, invoking `on_delta` for each text chunk.
    /// Returns early with `cancelled = true` if `cancel` is set.
    pub fn stream_chat<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        enable_thinking: bool,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> Result<StreamStats>
    where
        F: FnMut(&str),
    {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let req = ChatRequest {
            messages,
            stream: true,
            temperature: 0.7,
            top_p: 0.8,
            max_tokens,
            chat_template_kwargs: TemplateKwargs { enable_thinking },
        };

        let start = Instant::now();
        let resp = self
            .client
            .post(&url)
            .json(&req)
            .send()
            .with_context(|| format!("failed to POST {url}"))?
            .error_for_status()
            .context("llama-server returned error status")?;

        let mut reader = BufReader::new(resp);
        let mut line = String::new();
        let mut full_text = String::new();
        let mut first_token = None;
        let mut cancelled = false;

        loop {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            line.clear();
            let bytes = reader.read_line(&mut line).context("failed reading SSE line")?;
            if bytes == 0 {
                break;
            }
            match parse_sse_line(&line) {
                SseEvent::Ignore => continue,
                SseEvent::Done => break,
                SseEvent::Delta(text) => {
                    if text.is_empty() {
                        continue;
                    }
                    if first_token.is_none() {
                        first_token = Some(start.elapsed());
                    }
                    full_text.push_str(&text);
                    on_delta(&text);
                }
            }
        }

        Ok(StreamStats {
            full_text,
            first_token,
            total: start.elapsed(),
            cancelled,
        })
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Deserialize)]
struct HealthResponse {
    status: String,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    messages: &'a [ChatMessage],
    stream: bool,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    chat_template_kwargs: TemplateKwargs,
}

#[derive(Serialize)]
struct TemplateKwargs {
    enable_thinking: bool,
}

#[derive(Deserialize)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize)]
struct StreamChoice {
    delta: StreamDelta,
}

#[derive(Deserialize)]
struct StreamDelta {
    content: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum SseEvent {
    Ignore,
    Done,
    Delta(String),
}

fn parse_sse_line(line: &str) -> SseEvent {
    let trimmed = line.trim();
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return SseEvent::Ignore;
    };
    let payload = payload.trim();
    if payload == "[DONE]" {
        return SseEvent::Done;
    }
    let Ok(chunk) = serde_json::from_str::<StreamChunk>(payload) else {
        return SseEvent::Ignore;
    };
    if let Some(content) = chunk.choices.into_iter().next().and_then(|c| c.delta.content) {
        SseEvent::Delta(content)
    } else {
        SseEvent::Ignore
    }
}

/// Buffers streamed LLM text and yields complete sentences as soon as they finish.
#[derive(Default)]
pub struct SentenceSplitter {
    buf: String,
}

impl SentenceSplitter {
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        while let Some(split_at) = find_sentence_boundary(&self.buf) {
            let sentence = self.buf[..split_at].trim().to_string();
            self.buf.drain(..split_at);
            if !sentence.is_empty() {
                out.push(sentence);
            }
        }
        out
    }

    pub fn flush(&mut self) -> Option<String> {
        let rem = self.buf.trim().to_string();
        self.buf.clear();
        if rem.is_empty() {
            None
        } else {
            Some(rem)
        }
    }
}

fn find_sentence_boundary(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            return Some(i + 1);
        }
        if matches!(b, b'.' | b'!' | b'?') {
            // Only split once whitespace follows so decimals (3.14) and streaming tokens stay intact.
            let &next = bytes.get(i + 1)?;
            if !next.is_ascii_whitespace() {
                continue;
            }
            if b == b'.' && is_common_abbrev(&text[..=i]) {
                continue;
            }
            return Some(i + 1);
        }
    }
    None
}

fn is_common_abbrev(prefix: &str) -> bool {
    let last_word = prefix
        .split_whitespace()
        .last()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        last_word.as_str(),
        "mr." | "mrs." | "ms." | "dr." | "st." | "e.g." | "i.e." | "vs."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sse_events() {
        assert_eq!(parse_sse_line(""), SseEvent::Ignore);
        assert_eq!(parse_sse_line("data: [DONE]\n"), SseEvent::Done);
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#),
            SseEvent::Delta("Hello".to_string())
        );
        assert_eq!(
            parse_sse_line(r#"data: {"choices":[{"delta":{}}]}"#),
            SseEvent::Ignore
        );
    }

    #[test]
    fn splits_sentences_without_breaking_decimals_or_abbrevs() {
        let mut s = SentenceSplitter::default();
        assert!(s.push("Dr. Smith said pi is 3.14").is_empty());
        let first = s.push(". That is cool! Next");
        assert_eq!(first, vec!["Dr. Smith said pi is 3.14.", "That is cool!"]);
        assert_eq!(s.flush(), Some("Next".to_string()));
        assert_eq!(s.flush(), None);
    }

    #[test]
    fn serializes_multimodal_user_message() {
        let msg = ChatMessage::user_with_image("What is this?", "data:image/png;base64,AAA=");
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains(r#""type":"text""#));
        assert!(json.contains(r#""type":"image_url""#));
        assert!(json.contains("data:image/png;base64,AAA="));
    }
}
