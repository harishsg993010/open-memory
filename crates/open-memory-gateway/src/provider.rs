//! LLM Provider trait and configuration
//!
//! This module provides the core abstractions for LLM providers,
//! inspired by production gateways like Helicone's ai-gateway.

use async_trait::async_trait;
use open_memory_core::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Error, Result,
};
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use tokio_stream::Stream;

/// API endpoint types supported by the gateway
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ApiEndpoint {
    /// Chat completions endpoint
    ChatCompletions,
    /// Embeddings endpoint
    Embeddings,
    /// Completions endpoint (legacy)
    Completions,
}

impl ApiEndpoint {
    /// Get the path suffix for this endpoint
    pub fn path(&self) -> &'static str {
        match self {
            ApiEndpoint::ChatCompletions => "chat/completions",
            ApiEndpoint::Embeddings => "embeddings",
            ApiEndpoint::Completions => "completions",
        }
    }
}

/// Inference provider types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceProvider {
    OpenAI,
    Anthropic,
    Groq,
    Azure,
    Bedrock,
    Ollama,
    Custom,
}

impl InferenceProvider {
    /// Get the default base URL for this provider
    pub fn default_base_url(&self) -> &'static str {
        match self {
            InferenceProvider::OpenAI => "https://api.openai.com/v1",
            InferenceProvider::Anthropic => "https://api.anthropic.com/v1",
            InferenceProvider::Groq => "https://api.groq.com/openai/v1",
            InferenceProvider::Azure => "https://YOUR_RESOURCE.openai.azure.com",
            InferenceProvider::Bedrock => "https://bedrock-runtime.us-east-1.amazonaws.com",
            InferenceProvider::Ollama => "http://localhost:11434/v1",
            InferenceProvider::Custom => "http://localhost:8000/v1",
        }
    }

    /// Check if this provider uses OpenAI-compatible API
    pub fn is_openai_compatible(&self) -> bool {
        matches!(
            self,
            InferenceProvider::OpenAI
                | InferenceProvider::Groq
                | InferenceProvider::Ollama
                | InferenceProvider::Custom
        )
    }
}

/// Configuration for an LLM provider
#[derive(Debug, Clone)]
pub struct ProviderConfig {
    /// Base URL for the provider API
    pub base_url: String,
    /// API key for authentication
    pub api_key: String,
    /// Request timeout in seconds
    pub timeout_seconds: u64,
    /// Maximum number of retries
    pub max_retries: u32,
    /// Default model for this provider
    pub default_model: String,
    /// Retry base delay in milliseconds
    pub retry_base_delay_ms: u64,
    /// Maximum retry delay in milliseconds
    pub retry_max_delay_ms: u64,
}

impl ProviderConfig {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        ProviderConfig {
            base_url: base_url.into(),
            api_key: api_key.into(),
            timeout_seconds: 120,
            max_retries: 3,
            default_model: String::new(),
            retry_base_delay_ms: 100,
            retry_max_delay_ms: 10000,
        }
    }

    pub fn with_timeout(mut self, seconds: u64) -> Self {
        self.timeout_seconds = seconds;
        self
    }

    pub fn with_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    pub fn with_retry_delays(mut self, base_ms: u64, max_ms: u64) -> Self {
        self.retry_base_delay_ms = base_ms;
        self.retry_max_delay_ms = max_ms;
        self
    }
}

/// Retry strategy for failed requests
#[derive(Debug, Clone, Copy)]
pub enum RetryStrategy {
    /// Exponential backoff with jitter
    ExponentialBackoff {
        base_delay_ms: u64,
        max_delay_ms: u64,
    },
    /// Fixed delay between retries
    ConstantDelay { delay_ms: u64 },
    /// No retries
    None,
}

impl RetryStrategy {
    /// Calculate delay for a given attempt (0-indexed)
    pub fn delay_for_attempt(&self, attempt: u32) -> std::time::Duration {
        match self {
            RetryStrategy::ExponentialBackoff {
                base_delay_ms,
                max_delay_ms,
            } => {
                let delay = (*base_delay_ms as u64) * 2u64.pow(attempt);
                let jitter = (delay / 4) as i64;
                let jittered = delay as i64 + rand_jitter(jitter);
                let clamped = jittered.max(0) as u64;
                std::time::Duration::from_millis(clamped.min(*max_delay_ms))
            }
            RetryStrategy::ConstantDelay { delay_ms } => {
                std::time::Duration::from_millis(*delay_ms)
            }
            RetryStrategy::None => std::time::Duration::ZERO,
        }
    }
}

/// Simple jitter function
fn rand_jitter(range: i64) -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as i64;
    (nanos % (range * 2 + 1)) - range
}

/// Stream of chat completion chunks
pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk>> + Send>>;

/// Trait for LLM providers
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Get the provider name
    fn name(&self) -> &'static str;

    /// Get the provider configuration
    fn config(&self) -> &ProviderConfig;

    /// Send a non-streaming chat completion request
    async fn chat_completion(&self, request: ChatCompletionRequest) -> Result<ChatCompletionResponse>;

    /// Send a streaming chat completion request
    async fn chat_completion_stream(&self, request: ChatCompletionRequest) -> Result<ChunkStream>;

    /// Check if the provider is healthy
    async fn health_check(&self) -> Result<bool> {
        Ok(true)
    }

    /// Transform a request for this specific provider (e.g., map models)
    fn transform_request(&self, request: ChatCompletionRequest) -> Result<ChatCompletionRequest> {
        Ok(request)
    }
}

/// Error handling for provider responses
pub fn parse_error_response(status: u16, body: &str) -> Error {
    // Try to parse as OpenAI error format
    if let Ok(error_resp) = serde_json::from_str::<open_memory_core::ErrorResponse>(body) {
        return Error::Upstream {
            status,
            message: error_resp.error.message,
        };
    }

    // Fall back to raw body
    Error::Upstream {
        status,
        message: body.to_string(),
    }
}
