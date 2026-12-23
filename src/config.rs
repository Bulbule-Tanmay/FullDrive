use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    pub models: ModelsConfig,
    pub logging: LoggingConfig,
    pub agent: AgentConfig,
    #[serde(default)]
    pub remote: RemoteConfig,
    pub voice: VoiceConfig,
    pub safety: SafetyConfig,
    pub control: ControlConfig,
    pub memory: MemoryConfig,
}

#[derive(Debug, Deserialize)]
pub struct AgentConfig {
    pub max_steps: usize,
    pub screenshot_width: u32,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RemoteConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub api_key_env: String,
}

#[derive(Debug, Deserialize)]
pub struct MemoryConfig {
    pub db_path: String,
}

#[derive(Debug, Deserialize)]
pub struct ControlConfig {
    pub dry_run: bool,
}

#[derive(Debug, Deserialize)]
pub struct SafetyConfig {
    pub stop_hotkey: String,
    pub action_log: String,
}

#[derive(Debug, Deserialize)]
pub struct VoiceConfig {
    pub hotkey: String,
    pub stt_backend: String,
    pub hex_executable: String,
    #[cfg_attr(not(feature = "whisper"), allow(dead_code))]
    pub whisper_model: String,
    pub piper_executable: String,
    pub piper_model: String,
    #[serde(default)]
    pub barge_in: bool,
}

#[derive(Debug, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub executable: String,
    pub gpu_layers: u32,
    pub context_size: u32,
    pub active_model: String,
    pub enable_thinking: bool,
}

#[derive(Debug, Deserialize)]
pub struct ModelsConfig {
    pub fast: ModelEntry,
    pub planner: ModelEntry,
}

#[derive(Debug, Deserialize)]
pub struct ModelEntry {
    #[allow(dead_code)]
    pub name: String,
    pub path: String,
    pub mmproj: String,
}

#[derive(Debug, Deserialize)]
pub struct LoggingConfig {
    pub level: String,
    pub dir: String,
}

/// Replaces `%NAME%` with the environment variable, as Windows paths usually do.
pub fn expand_env(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input;
    while let Some((before, after)) = rest.split_once('%') {
        out.push_str(before);
        match after.split_once('%') {
            Some((name, tail)) => {
                match std::env::var(name) {
                    Ok(v) => out.push_str(&v),
                    Err(_) => out.push_str(&format!("%{name}%")),
                }
                rest = tail;
            }
            None => {
                out.push('%');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        Self::parse(&raw)
    }

    pub fn parse(raw: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(raw).context("failed to parse config TOML")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn model(&self) -> &ModelEntry {
        if self.server.active_model.eq_ignore_ascii_case("fast") {
            &self.models.fast
        } else {
            &self.models.planner
        }
    }

    fn validate(&self) -> Result<()> {
        if !matches!(self.server.host.as_str(), "127.0.0.1" | "::1" | "localhost") {
            bail!("server.host must be localhost, got {:?}", self.server.host);
        }
        if self.server.port == 0 || self.server.context_size == 0 || self.agent.max_steps == 0 {
            bail!("server.port, server.context_size and agent.max_steps must be above 0");
        }
        if self.remote.enabled {
            // Screenshots and the API key must never travel unencrypted.
            if !self.remote.base_url.starts_with("https://") {
                bail!("remote.base_url must start with https://");
            }
            if self.remote.model.trim().is_empty() {
                bail!("remote.model is empty; set it to a vision-capable model name");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT_CONFIG: &str = include_str!("../config.toml");

    #[test]
    fn default_config_is_local_only() {
        let cfg = Config::parse(DEFAULT_CONFIG).expect("default config.toml must be valid");
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert!(!cfg.remote.enabled);
    }

    #[test]
    fn rejects_unsafe_endpoints() {
        let bad = DEFAULT_CONFIG.replace(r#"host = "127.0.0.1""#, r#"host = "0.0.0.0""#);
        assert!(Config::parse(&bad).is_err());
        let bad = DEFAULT_CONFIG
            .replace("enabled = false", "enabled = true")
            .replace(r#"model = """#, r#"model = "m""#)
            .replace("https://api", "http://api");
        assert!(Config::parse(&bad).is_err());
    }

    #[test]
    fn expands_env_vars() {
        std::env::set_var("FD_TEST_VAR", "abc");
        assert_eq!(expand_env(r"%FD_TEST_VAR%\x 100%"), r"abc\x 100%");
    }
}
