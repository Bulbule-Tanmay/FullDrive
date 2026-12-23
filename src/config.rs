use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    pub models: ModelsConfig,
    pub logging: LoggingConfig,
    pub voice: VoiceConfig,
    pub safety: SafetyConfig,
    pub control: ControlConfig,
    pub memory: MemoryConfig,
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
    #[serde(default = "default_stt_backend")]
    pub stt_backend: String,
    #[serde(default = "default_hex_executable")]
    pub hex_executable: String,
    pub whisper_model: String,
    pub piper_executable: String,
    pub piper_model: String,
    pub max_tokens: u32,
    pub system_prompt: String,
}

fn default_stt_backend() -> String {
    "hex".to_string()
}

fn default_hex_executable() -> String {
    r"C:\Users\satya\AppData\Roaming\hex\bin\hex.com".to_string()
}

#[derive(Debug, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub executable: String,
    pub gpu_layers: u32,
    pub context_size: u32,
    #[serde(default = "default_active_model")]
    pub active_model: String,
    pub enable_thinking: bool,
}

fn default_active_model() -> String {
    "planner".to_string()
}

impl ServerConfig {
    pub fn is_planner(&self) -> bool {
        !self.active_model.eq_ignore_ascii_case("fast")
    }
}

#[derive(Debug, Deserialize)]
pub struct ModelsConfig {
    pub fast: ModelEntry,
    // Loaded in Phase 3 (vision) and Phase 5 (autonomous planning).
    #[allow(dead_code)]
    pub planner: ModelEntry,
}

#[derive(Debug, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub path: String,
    pub mmproj: String,
}

#[derive(Debug, Deserialize)]
pub struct LoggingConfig {
    pub level: String,
    pub dir: String,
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

    fn validate(&self) -> Result<()> {
        // Keep inference strictly local unless the user intentionally changes this code.
        if !matches!(self.server.host.as_str(), "127.0.0.1" | "::1" | "localhost") {
            bail!(
                "server.host must be localhost (127.0.0.1, ::1, or localhost), got {:?}",
                self.server.host
            );
        }
        if self.server.port == 0 {
            bail!("server.port must be greater than 0");
        }
        if self.server.context_size == 0 {
            bail!("server.context_size must be greater than 0");
        }
        if self.voice.max_tokens == 0 {
            bail!("voice.max_tokens must be greater than 0");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT_CONFIG: &str = include_str!("../config.toml");

    #[test]
    fn parses_default_config() {
        let cfg = Config::parse(DEFAULT_CONFIG).expect("default config.toml must be valid");
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert!(!cfg.server.enable_thinking);
        assert_eq!(cfg.models.fast.name, "Qwen3.5-0.8B-Q4_K_M");
        assert_eq!(cfg.models.planner.name, "Qwen3.5-4B-Q4_K_M");
    }

    #[test]
    fn rejects_non_localhost_host() {
        let bad = DEFAULT_CONFIG.replace(r#"host = "127.0.0.1""#, r#"host = "0.0.0.0""#);
        let err = Config::parse(&bad).expect_err("non-localhost host must be rejected");
        assert!(err.to_string().contains("localhost"));
    }
}
