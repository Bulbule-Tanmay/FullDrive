//! Model access: a managed local llama.cpp server, or an OpenAI-compatible API.

use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
    pub cancelled: bool,
}

pub struct ServerParams<'a> {
    pub executable: &'a str,
    pub model_path: &'a str,
    pub mmproj_path: &'a str,
    pub host: &'a str,
    pub port: u16,
    pub gpu_layers: u32,
    pub context_size: u32,
    pub enable_thinking: bool,
    /// llama-server output goes here so startup failures can be diagnosed.
    pub log_path: &'a str,
}

/// A chat endpoint: either a llama-server we launched, or an OpenAI-compatible API.
pub struct LlmClient {
    child: Option<Child>,
    base_url: String,
    api_key: Option<String>,
    /// `None` for the local server.
    remote_model: Option<String>,
    client: Client,
}

fn http_client() -> Result<Client> {
    Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(180))
        .build()
        .context("failed to build HTTP client")
}

impl LlmClient {
    pub fn remote(base_url: &str, model: &str, api_key: Option<String>) -> Result<Self> {
        Ok(Self {
            child: None,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            remote_model: Some(model.to_string()),
            client: http_client()?,
        })
    }

    pub fn start_local(params: ServerParams<'_>) -> Result<Self> {
        for (what, path) in [
            ("llama-server", params.executable),
            ("model", params.model_path),
            ("vision projector", params.mmproj_path),
        ] {
            if !Path::new(path).exists() {
                bail!("{what} not found at {path} (run scripts/download.ps1)");
            }
        }
        if std::net::TcpStream::connect((params.host, params.port)).is_ok() {
            bail!(
                "port {} is already in use (an old llama-server may still be running; end it in Task Manager)",
                params.port
            );
        }
        let log = std::fs::File::create(params.log_path)
            .with_context(|| format!("cannot write {}", params.log_path))?;

        let mut cmd = Command::new(params.executable);
        cmd.args(["-m", params.model_path, "--mmproj", params.mmproj_path])
            .args(["--host", params.host, "--port", &params.port.to_string()])
            .args(["-ngl", &params.gpu_layers.to_string()])
            .args(["-c", &params.context_size.to_string(), "-np", "1"])
            .stdout(Stdio::null())
            .stderr(log);
        if !params.enable_thinking {
            cmd.args(["--reasoning", "off"]);
        }
        let child = cmd
            .spawn()
            .with_context(|| format!("failed to start {}", params.executable))?;

        let mut server = Self {
            child: Some(child),
            base_url: format!("http://{}:{}/v1", params.host, params.port),
            api_key: None,
            remote_model: None,
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(180))
                .build()
                .context("failed to build HTTP client")?,
        };
        server.wait_ready(Duration::from_secs(120), params.log_path)?;
        Ok(server)
    }

    pub fn is_remote(&self) -> bool {
        self.remote_model.is_some()
    }

    fn wait_ready(&mut self, timeout: Duration, log_path: &str) -> Result<()> {
        let health_url = format!("{}/health", self.base_url.trim_end_matches("/v1"));
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(child) = &mut self.child {
                if let Some(status) = child.try_wait().context("failed polling llama-server")? {
                    bail!("llama-server exited with {status}; see {log_path}");
                }
            }
            if let Ok(resp) = self
                .client
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .send()
            {
                if resp.status().is_success()
                    && resp
                        .json::<HealthResponse>()
                        .is_ok_and(|b| b.status == "ok")
                {
                    tracing::info!(url = %self.base_url, "llama-server ready");
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        bail!("timed out waiting for llama-server; see {log_path}");
    }

    fn request_body(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        schema: Option<&Value>,
    ) -> Value {
        let mut body = json!({ "messages": messages, "stream": true });
        match &self.remote_model {
            // Hosted APIs differ in which sampling options they accept, so send the minimum.
            Some(model) => {
                body["model"] = json!(model);
                body["max_completion_tokens"] = json!(max_tokens.max(2000));
                if schema.is_some() {
                    body["response_format"] = json!({ "type": "json_object" });
                }
            }
            None => {
                body["max_tokens"] = json!(max_tokens);
                body["temperature"] = json!(if schema.is_some() { 0.1 } else { 0.7 });
                if let Some(schema) = schema {
                    body["response_format"] =
                        json!({ "type": "json_schema", "json_schema": { "schema": schema } });
                }
            }
        }
        body
    }

    /// Streams a completion, stopping early if `cancel` is set.
    pub fn chat(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        schema: Option<&Value>,
        cancel: &AtomicBool,
    ) -> Result<StreamStats> {
        let url = format!("{}/chat/completions", self.base_url);
        let mut req = self
            .client
            .post(&url)
            .json(&self.request_body(messages, max_tokens, schema));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().with_context(|| format!("cannot reach {url}"))?;
        let status = resp.status();
        if !status.is_success() {
            let detail: String = resp.text().unwrap_or_default().chars().take(300).collect();
            bail!("model server returned {status}: {detail}");
        }

        let mut reader = BufReader::new(resp);
        let mut line = String::new();
        let mut full_text = String::new();
        let mut cancelled = false;
        loop {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            line.clear();
            if reader
                .read_line(&mut line)
                .context("lost connection to the model")?
                == 0
            {
                break;
            }
            match parse_sse_line(&line) {
                SseEvent::Ignore => {}
                SseEvent::Done => break,
                SseEvent::Delta(text) => full_text.push_str(&text),
            }
        }
        Ok(StreamStats {
            full_text,
            cancelled,
        })
    }
}

impl Drop for LlmClient {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Deserialize)]
struct HealthResponse {
    status: String,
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
    if let Some(content) = chunk
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.delta.content)
    {
        SseEvent::Delta(content)
    } else {
        SseEvent::Ignore
    }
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
    fn local_and_remote_requests_differ() {
        let schema = json!({"type": "object"});
        let msgs = [ChatMessage::text("user", "hi")];
        let remote = LlmClient::remote("https://x/v1/", "m", None).unwrap();
        let body = remote.request_body(&msgs, 100, Some(&schema));
        assert_eq!(body["model"], "m");
        assert!(body.get("temperature").is_none());
        assert_eq!(body["response_format"]["type"], "json_object");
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
