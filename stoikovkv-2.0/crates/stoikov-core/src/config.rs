//! YAML configuration loading & schemas preserving `config/{model,cache,server}.yaml`.

use crate::security::safe_open_regular_read;
use crate::types::{StoikovError, StoikovResult};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    pub name: String,
    pub dtype: String,
    pub device: String,
    pub attn_implementation: String,
    pub max_seq_len: usize,
    pub trust_remote_code: bool,
    pub use_real_model: bool,
    pub fallback_to_mock: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            name: "/mnt/storage/AI/Inkling-2-Mini".to_string(),
            dtype: "float16".to_string(),
            device: "cuda".to_string(),
            attn_implementation: "sdpa".to_string(),
            max_seq_len: 32768,
            trust_remote_code: false,
            use_real_model: true,
            fallback_to_mock: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    pub n_b: usize,
    pub keep_ratio: f64,
    pub s_budget: usize,
    pub policy_mode: String,
    pub enable_hmm_decay: bool,
    pub shift_z_threshold: f64,
    pub beta_stationary: f64,
    pub beta_shift: f64,
    pub ema_alpha: f64,
    pub max_rollback_window: usize,
    pub sink_tokens: usize,
    pub sink_bonus: f64,
    pub lambda1: f64,
    pub max_seq_len: usize,
    pub dict_atoms: usize,
    pub dict_steps: usize,
    pub training_samples: usize,
    pub hikvp_mode: String,
    pub hikvp_auto_seq_threshold: usize,
    pub hikvp_auto_vram_watermark: f64,
    pub hikvp_cold_dir: Option<String>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            n_b: 64,
            keep_ratio: 0.15,
            s_budget: 16,
            policy_mode: "hybrid".to_string(),
            enable_hmm_decay: true,
            shift_z_threshold: 1.4,
            beta_stationary: 0.99,
            beta_shift: 0.65,
            ema_alpha: 0.15,
            max_rollback_window: 64,
            sink_tokens: 4,
            sink_bonus: 100.0,
            lambda1: 0.04,
            max_seq_len: 32768,
            dict_atoms: 1024,
            dict_steps: 60,
            training_samples: 4096,
            hikvp_mode: "auto".to_string(),
            hikvp_auto_seq_threshold: 16384,
            hikvp_auto_vram_watermark: 0.80,
            hikvp_cold_dir: std::env::var("STOIKOV_HIKVP_COLD_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub workers: usize,
    pub cors_origins: Vec<String>,
    pub request_timeout: u64,
    pub max_sessions: usize,
    pub max_request_bytes: usize,
    pub max_prompt_chars: usize,
    pub max_output_tokens: usize,
    pub api_key: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: std::env::var("STOIKOV_HOST")
                .or_else(|_| std::env::var("HOST"))
                .unwrap_or_else(|_| "127.0.0.1".to_string()),
            port: 8000,
            workers: 1,
            cors_origins: vec![
                "http://localhost:3000".to_string(),
                "http://127.0.0.1:3000".to_string(),
            ],
            request_timeout: 300,
            max_sessions: 32,
            max_request_bytes: 4_194_304, // 4 MiB (~1M tokens raw text)
            max_prompt_chars: std::env::var("STOIKOV_MAX_PROMPT_CHARS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(524_288), // ~128K tokens per message
            max_output_tokens: std::env::var("STOIKOV_MAX_OUTPUT_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16_384), // 16K output tokens (modern reasoning standard)
            api_key: std::env::var("STOIKOV_API_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoikovPlatformConfig {
    pub model: ModelConfig,
    pub cache: CacheConfig,
    pub server: ServerConfig,
}

/// Loads a YAML configuration file safely via `O_NOFOLLOW`, extracting `section_key` if nested.
pub fn load_yaml_section<T: DeserializeOwned + Default>(
    path: impl AsRef<Path>,
    section_key: &str,
) -> StoikovResult<T> {
    let mut f = safe_open_regular_read(path, 1_048_576)?;
    let mut raw = String::new();
    f.read_to_string(&mut raw)?;
    let val: serde_yaml::Value =
        serde_yaml::from_str(&raw).map_err(|e| StoikovError::Serialization(e.to_string()))?;
    let target = val.get(section_key).cloned().unwrap_or(val);
    serde_yaml::from_value(target).map_err(|e| StoikovError::Serialization(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_original_repo_yaml_configs() {
        let root = Path::new("/mnt/storage/Projects/HashCode/config");
        if root.exists() {
            let cache: CacheConfig = load_yaml_section(root.join("cache.yaml"), "cache").unwrap();
            assert_eq!(cache.n_b, 64);
            assert!((cache.keep_ratio - 0.15).abs() < 1e-12);
            assert_eq!(cache.s_budget, 16);

            let model: ModelConfig = load_yaml_section(root.join("model.yaml"), "model").unwrap();
            assert_eq!(model.max_seq_len, 32768);
            assert!(!model.trust_remote_code);

            let server: ServerConfig =
                load_yaml_section(root.join("server.yaml"), "server").unwrap();
            assert_eq!(server.port, 8000);
            assert_eq!(server.max_sessions, 32);
        }
    }
}
