//! Groq provider implementation (OpenAI-compatible API)

use async_trait::async_trait;
use futures::StreamExt;
use open_memory_core::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, Error, Result,
};
use reqwest::Client;
use std::time::Duration;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, instrument, warn};

use crate::provider::{parse_error_response, ChunkStream, LlmProvider, ProviderConfig};
use crate::streaming::parse_sse_line;

/// Groq API provider (OpenAI-compatible)
pub struct GroqProvider {
    config: ProviderConfig,
    client: Client,
}

impl GroqProvider {
    pub fn new(config: ProviderConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_seconds))
            .build()
            .map_err(|e| Error::Gateway(format!("Failed to create HTTP client: {}", e)))?;

        Ok(GroqProvider { config, client })
    }

    fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.config.base_url.trim_end_matches('/'))
    }
}

#[async_trait]
impl LlmProvider for GroqProvider {
    fn name(&self) -> &'static str {
        "groq"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    #[instrument(skip(self, request), fields(model = %request.model))]
    async fn chat_completion(&self, mut request: ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        request.stream = Some(false);
        request.session_id = None;
        request.tenant_id = None;
        request.bypass_memory = None;

        let mut last_error = None;

        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let delay = Duration::from_millis(100 * 2u64.pow(attempt - 1));
                debug!(attempt, ?delay, "Retrying request after delay");
                tokio::time::sleep(delay).await;
            }

            let response = self
                .client
                .post(&self.chat_completions_url())
                .header("Authorization", format!("Bearer {}", self.config.api_key))
                .header("Content-Type", "application/json")
                .json(&request)
                .send()
                .await;

            match response {
                Ok(resp) => {
                    let status = resp.status().as_u16();

                    if status == 200 {
                        match resp.json::<ChatCompletionResponse>().await {
                            Ok(completion) => return Ok(completion),
                            Err(e) => {
                                last_error = Some(Error::Serialization(format!(
                                    "Failed to parse response: {}",
                                    e
                                )));
                            }
                        }
                    } else if status == 429 || status >= 500 {
                        let body = resp.text().await.unwrap_or_default();
                        warn!(status, body, "Retryable error from Groq");
                        last_error = Some(parse_error_response(status, &body));
                    } else {
                        let body = resp.text().await.unwrap_or_default();
                        error!(status, body, "Non-retryable error from Groq");
                        return Err(parse_error_response(status, &body));
                    }
                }
                Err(e) => {
                    if e.is_timeout() {
                        last_error = Some(Error::Timeout("Groq request timed out".to_string()));
                    } else {
                        last_error = Some(Error::Network(e.to_string()));
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| Error::Internal("Unknown error".to_string())))
    }

    #[instrument(skip(self, request), fields(model = %request.model))]
    async fn chat_completion_stream(&self, mut request: ChatCompletionRequest) -> Result<ChunkStream> {
        request.stream = Some(true);
        request.session_id = None;
        request.tenant_id = None;
        request.bypass_memory = None;

        let response = self
            .client
            .post(&self.chat_completions_url())
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    Error::Timeout("Groq request timed out".to_string())
                } else {
                    Error::Network(e.to_string())
                }
            })?;

        let status = response.status().as_u16();
        if status != 200 {
            let body = response.text().await.unwrap_or_default();
            return Err(parse_error_response(status, &body));
        }

        let (tx, rx) = tokio::sync::mpsc::channel(100);
        let byte_stream = response.bytes_stream();

        tokio::spawn(async move {
            let mut buffer = String::new();
            let mut stream = byte_stream;

            while let Some(chunk_result) = stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        buffer.push_str(&String::from_utf8_lossy(&bytes));

                        while let Some(newline_pos) = buffer.find('\n') {
                            let line = buffer[..newline_pos].trim().to_string();
                            buffer = buffer[newline_pos + 1..].to_string();

                            if line.is_empty() {
                                continue;
                            }

                            if line == "data: [DONE]" {
                                break;
                            }

                            if let Some(chunk) = parse_sse_line(&line) {
                                if tx.send(chunk).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(Error::Network(e.to_string()))).await;
                        return;
                    }
                }
            }
        });

        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}
