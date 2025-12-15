//! Configuration management for open-memory

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Main configuration struct loaded from environment variables
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    pub puffer: PufferConfig,
    pub gateway: GatewayConfig,
    pub memory: MemoryConfig,
}

/// Server configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Bind address (default: 0.0.0.0:8081)
    #[serde(default = "default_bind")]
    pub bind: String,

    /// SQLite database path (default: ./data/open_memory.sqlite)
    #[serde(default = "default_database")]
    pub database: PathBuf,
}

/// Puffer vector database configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PufferConfig {
    /// Puffer base URL (default: http://localhost:8080)
    #[serde(default = "default_puffer_url")]
    pub base_url: String,

    /// Collection name for transcript chunks
    #[serde(default = "default_collection")]
    pub collection: String,

    /// Vector dimension (default: 512)
    #[serde(default = "default_dimension")]
    pub dimension: usize,

    /// Distance metric (default: cosine)
    #[serde(default = "default_metric")]
    pub metric: String,
}

/// Gateway configuration for upstream LLM providers
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewayConfig {
    /// Default provider (openai, anthropic, groq, custom)
    #[serde(default = "default_provider")]
    pub provider: String,

    /// Upstream LLM base URL
    #[serde(default = "default_upstream_url")]
    pub upstream_base_url: String,

    /// Upstream API key (loaded from env)
    #[serde(default)]
    pub upstream_api_key: String,

    /// Default model
    #[serde(default = "default_model")]
    pub model_default: String,

    /// Request timeout in seconds
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,

    /// Maximum retries for failed requests
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

/// Memory router configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Maximum context tokens for the model
    #[serde(default = "default_max_context")]
    pub max_context_tokens: usize,

    /// Reserved tokens for model output
    #[serde(default = "default_reserve_output")]
    pub reserve_output_tokens: usize,

    /// Number of recent turns to always include
    #[serde(default = "default_recent_turns")]
    pub recent_turns: usize,

    /// Target tokens per chunk
    #[serde(default = "default_chunk_target")]
    pub chunk_target_tokens: usize,

    /// Overlap tokens between chunks
    #[serde(default = "default_chunk_overlap")]
    pub chunk_overlap_tokens: usize,

    /// Top-K candidates to retrieve from puffer
    #[serde(default = "default_retrieve_topk")]
    pub retrieve_topk: usize,

    /// Top-K chunks to pack into prompt
    #[serde(default = "default_pack_topk")]
    pub pack_topk: usize,

    /// Alpha weight for similarity vs recency (0-1)
    #[serde(default = "default_alpha")]
    pub alpha: f32,

    /// Tau seconds for recency decay
    #[serde(default = "default_tau")]
    pub tau_seconds: i64,
}

// Default value functions
fn default_bind() -> String {
    "0.0.0.0:8081".to_string()
}

fn default_database() -> PathBuf {
    PathBuf::from("./data/open_memory.sqlite")
}

fn default_puffer_url() -> String {
    "http://localhost:8080".to_string()
}

fn default_collection() -> String {
    "transcript_chunks".to_string()
}

fn default_dimension() -> usize {
    512
}

fn default_metric() -> String {
    "cosine".to_string()
}

fn default_provider() -> String {
    "openai".to_string()
}

fn default_upstream_url() -> String {
    "https://api.openai.com/v1".to_string()
}

fn default_model() -> String {
    "gpt-4.1".to_string()
}

fn default_timeout() -> u64 {
    120
}

fn default_max_retries() -> u32 {
    3
}

fn default_max_context() -> usize {
    128000
}

fn default_reserve_output() -> usize {
    2048
}

fn default_recent_turns() -> usize {
    4
}

fn default_chunk_target() -> usize {
    220
}

fn default_chunk_overlap() -> usize {
    60
}

fn default_retrieve_topk() -> usize {
    200
}

fn default_pack_topk() -> usize {
    30
}

fn default_alpha() -> f32 {
    0.75
}

fn default_tau() -> i64 {
    10800 // 3 hours
}

impl Default for Config {
    fn default() -> Self {
        Config {
            server: ServerConfig::default(),
            puffer: PufferConfig::default(),
            gateway: GatewayConfig::default(),
            memory: MemoryConfig::default(),
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            bind: default_bind(),
            database: default_database(),
        }
    }
}

impl Default for PufferConfig {
    fn default() -> Self {
        PufferConfig {
            base_url: default_puffer_url(),
            collection: default_collection(),
            dimension: default_dimension(),
            metric: default_metric(),
        }
    }
}

impl Default for GatewayConfig {
    fn default() -> Self {
        GatewayConfig {
            provider: default_provider(),
            upstream_base_url: default_upstream_url(),
            upstream_api_key: String::new(),
            model_default: default_model(),
            timeout_seconds: default_timeout(),
            max_retries: default_max_retries(),
        }
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig {
            max_context_tokens: default_max_context(),
            reserve_output_tokens: default_reserve_output(),
            recent_turns: default_recent_turns(),
            chunk_target_tokens: default_chunk_target(),
            chunk_overlap_tokens: default_chunk_overlap(),
            retrieve_topk: default_retrieve_topk(),
            pack_topk: default_pack_topk(),
            alpha: default_alpha(),
            tau_seconds: default_tau(),
        }
    }
}

impl Config {
    /// Load configuration from environment variables
    pub fn from_env() -> crate::Result<Self> {
        dotenvy::dotenv().ok();

        let server = ServerConfig {
            bind: std::env::var("OM_BIND").unwrap_or_else(|_| default_bind()),
            database: std::env::var("OM_DATABASE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| default_database()),
        };

        let puffer = PufferConfig {
            base_url: std::env::var("PUFFER_BASE_URL").unwrap_or_else(|_| default_puffer_url()),
            collection: std::env::var("PUFFER_COLLECTION").unwrap_or_else(|_| default_collection()),
            dimension: std::env::var("PUFFER_DIMENSION")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_dimension),
            metric: std::env::var("PUFFER_METRIC").unwrap_or_else(|_| default_metric()),
        };

        let gateway = GatewayConfig {
            provider: std::env::var("OM_PROVIDER").unwrap_or_else(|_| default_provider()),
            upstream_base_url: std::env::var("OM_UPSTREAM_BASE_URL")
                .unwrap_or_else(|_| default_upstream_url()),
            upstream_api_key: std::env::var("OM_UPSTREAM_API_KEY").unwrap_or_default(),
            model_default: std::env::var("OM_MODEL_DEFAULT").unwrap_or_else(|_| default_model()),
            timeout_seconds: std::env::var("OM_TIMEOUT_SECONDS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_timeout),
            max_retries: std::env::var("OM_MAX_RETRIES")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_max_retries),
        };

        let memory = MemoryConfig {
            max_context_tokens: std::env::var("OM_MAX_CONTEXT_TOKENS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_max_context),
            reserve_output_tokens: std::env::var("OM_RESERVE_OUTPUT_TOKENS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_reserve_output),
            recent_turns: std::env::var("OM_RECENT_TURNS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_recent_turns),
            chunk_target_tokens: std::env::var("OM_CHUNK_TARGET_TOKENS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_chunk_target),
            chunk_overlap_tokens: std::env::var("OM_CHUNK_OVERLAP_TOKENS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_chunk_overlap),
            retrieve_topk: std::env::var("OM_RETRIEVE_TOPK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_retrieve_topk),
            pack_topk: std::env::var("OM_PACK_TOPK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_pack_topk),
            alpha: std::env::var("OM_ALPHA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_alpha),
            tau_seconds: std::env::var("OM_TAU_SECONDS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(default_tau),
        };

        Ok(Config {
            server,
            puffer,
            gateway,
            memory,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.server.bind, "0.0.0.0:8081");
        assert_eq!(config.puffer.dimension, 512);
        assert_eq!(config.memory.max_context_tokens, 128000);
    }
}
