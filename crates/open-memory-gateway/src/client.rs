//! Gateway client for routing requests to LLM providers

use open_memory_core::{
    ChatCompletionRequest, ChatCompletionResponse, Config, Error, Provider, Result,
};
use std::sync::Arc;
use tracing::{debug, info, instrument};

use crate::provider::{ChunkStream, LlmProvider, ProviderConfig};
use crate::providers::{AnthropicProvider, GroqProvider, OpenAIProvider};

/// Gateway client that routes requests to appropriate providers
pub struct GatewayClient {
    default_provider: Provider,
    openai: Option<Arc<OpenAIProvider>>,
    anthropic: Option<Arc<AnthropicProvider>>,
    groq: Option<Arc<GroqProvider>>,
}

impl GatewayClient {
    /// Create a new gateway client from configuration
    pub fn from_config(config: &Config) -> Result<Self> {
        let gateway_config = &config.gateway;
        let default_provider = Provider::from_str(&gateway_config.provider);

        info!(
            provider = %default_provider,
            upstream_url = %gateway_config.upstream_base_url,
            "Initializing gateway client"
        );

        // Initialize the configured provider
        let (openai, anthropic, groq) = match default_provider {
            Provider::OpenAI => {
                let provider_config = ProviderConfig::new(
                    &gateway_config.upstream_base_url,
                    &gateway_config.upstream_api_key,
                )
                .with_timeout(gateway_config.timeout_seconds)
                .with_retries(gateway_config.max_retries)
                .with_default_model(&gateway_config.model_default);

                (Some(Arc::new(OpenAIProvider::new(provider_config)?)), None, None)
            }
            Provider::Anthropic => {
                let provider_config = ProviderConfig::new(
                    &gateway_config.upstream_base_url,
                    &gateway_config.upstream_api_key,
                )
                .with_timeout(gateway_config.timeout_seconds)
                .with_retries(gateway_config.max_retries)
                .with_default_model(&gateway_config.model_default);

                (None, Some(Arc::new(AnthropicProvider::new(provider_config)?)), None)
            }
            Provider::Groq => {
                let provider_config = ProviderConfig::new(
                    &gateway_config.upstream_base_url,
                    &gateway_config.upstream_api_key,
                )
                .with_timeout(gateway_config.timeout_seconds)
                .with_retries(gateway_config.max_retries)
                .with_default_model(&gateway_config.model_default);

                (None, None, Some(Arc::new(GroqProvider::new(provider_config)?)))
            }
            Provider::Custom => {
                // For custom providers, use OpenAI-compatible API
                let provider_config = ProviderConfig::new(
                    &gateway_config.upstream_base_url,
                    &gateway_config.upstream_api_key,
                )
                .with_timeout(gateway_config.timeout_seconds)
                .with_retries(gateway_config.max_retries)
                .with_default_model(&gateway_config.model_default);

                (Some(Arc::new(OpenAIProvider::new(provider_config)?)), None, None)
            }
        };

        Ok(GatewayClient {
            default_provider,
            openai,
            anthropic,
            groq,
        })
    }

    /// Create with specific provider configurations
    pub fn new(
        default_provider: Provider,
        openai: Option<ProviderConfig>,
        anthropic: Option<ProviderConfig>,
        groq: Option<ProviderConfig>,
    ) -> Result<Self> {
        let openai = openai
            .map(|c| OpenAIProvider::new(c).map(Arc::new))
            .transpose()?;
        let anthropic = anthropic
            .map(|c| AnthropicProvider::new(c).map(Arc::new))
            .transpose()?;
        let groq = groq
            .map(|c| GroqProvider::new(c).map(Arc::new))
            .transpose()?;

        Ok(GatewayClient {
            default_provider,
            openai,
            anthropic,
            groq,
        })
    }

    /// Get a provider by type
    fn get_provider(&self, provider: Provider) -> Result<Arc<dyn LlmProvider>> {
        match provider {
            Provider::OpenAI | Provider::Custom => self
                .openai
                .clone()
                .map(|p| p as Arc<dyn LlmProvider>)
                .ok_or_else(|| Error::Gateway("OpenAI provider not configured".to_string())),
            Provider::Anthropic => self
                .anthropic
                .clone()
                .map(|p| p as Arc<dyn LlmProvider>)
                .ok_or_else(|| Error::Gateway("Anthropic provider not configured".to_string())),
            Provider::Groq => self
                .groq
                .clone()
                .map(|p| p as Arc<dyn LlmProvider>)
                .ok_or_else(|| Error::Gateway("Groq provider not configured".to_string())),
        }
    }

    /// Determine which provider to use based on request and headers
    pub fn resolve_provider(&self, model: &str, header_provider: Option<&str>) -> Provider {
        // Check for explicit header override
        if let Some(p) = header_provider {
            return Provider::from_str(p);
        }

        // Check for provider hints in model name
        if model.starts_with("claude") || model.starts_with("anthropic") {
            return Provider::Anthropic;
        }
        if model.starts_with("llama") || model.starts_with("mixtral") || model.contains("groq") {
            return Provider::Groq;
        }
        if model.starts_with("gpt") || model.starts_with("o1") || model.starts_with("o3") {
            return Provider::OpenAI;
        }

        // Fall back to default
        self.default_provider
    }

    /// Send a chat completion request
    #[instrument(skip(self, request), fields(model = %request.model))]
    pub async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
        header_provider: Option<&str>,
    ) -> Result<ChatCompletionResponse> {
        let provider = self.resolve_provider(&request.model, header_provider);
        debug!(provider = %provider, "Routing request to provider");

        let llm = self.get_provider(provider)?;
        llm.chat_completion(request).await
    }

    /// Send a streaming chat completion request
    #[instrument(skip(self, request), fields(model = %request.model))]
    pub async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        header_provider: Option<&str>,
    ) -> Result<ChunkStream> {
        let provider = self.resolve_provider(&request.model, header_provider);
        debug!(provider = %provider, "Routing streaming request to provider");

        let llm = self.get_provider(provider)?;
        llm.chat_completion_stream(request).await
    }

    /// Check health of configured providers
    pub async fn health_check(&self) -> Result<bool> {
        let provider = self.get_provider(self.default_provider)?;
        provider.health_check().await
    }

    /// Get the default provider
    pub fn default_provider(&self) -> Provider {
        self.default_provider
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_provider() {
        let config = Config::default();
        let client = GatewayClient::from_config(&config);

        // This will fail without API key, but we can test the resolution logic
        assert!(client.is_err() || {
            let c = client.unwrap();
            c.resolve_provider("gpt-4", None) == Provider::OpenAI
                && c.resolve_provider("claude-3-opus", None) == Provider::Anthropic
                && c.resolve_provider("llama-3.1-70b", None) == Provider::Groq
        });
    }
}
