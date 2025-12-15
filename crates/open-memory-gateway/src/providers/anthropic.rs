//! Anthropic provider implementation with OpenAI API translation

use async_trait::async_trait;
use futures::StreamExt;
use open_memory_core::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    ChunkChoice, ChunkDelta, Choice, Error, MessageContent, Result, Role, Usage,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, instrument, warn};

use crate::provider::{ChunkStream, LlmProvider, ProviderConfig};

/// Anthropic API provider
pub struct AnthropicProvider {
    config: ProviderConfig,
    client: Client,
}

// Anthropic-specific types for API translation

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Vec<String>>,
    stream: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    id: String,
    model: String,
    content: Vec<AnthropicContent>,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Deserialize)]
struct AnthropicContent {
    #[serde(rename = "type")]
    content_type: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamEvent {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    index: Option<u32>,
    #[serde(default)]
    delta: Option<AnthropicDelta>,
    #[serde(default)]
    message: Option<AnthropicStreamMessage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicDelta {
    #[serde(rename = "type")]
    delta_type: Option<String>,
    text: Option<String>,
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicStreamMessage {
    id: String,
    model: String,
}

impl AnthropicProvider {
    pub fn new(config: ProviderConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_seconds))
            .build()
            .map_err(|e| Error::Gateway(format!("Failed to create HTTP client: {}", e)))?;

        Ok(AnthropicProvider { config, client })
    }

    fn messages_url(&self) -> String {
        format!("{}/messages", self.config.base_url.trim_end_matches('/'))
    }

    fn translate_request(&self, request: &ChatCompletionRequest) -> Result<AnthropicRequest> {
        let mut system = None;
        let mut messages = Vec::new();

        for msg in &request.messages {
            match msg.role {
                Role::System => {
                    system = Some(msg.content_text());
                }
                Role::User => {
                    messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: msg.content_text(),
                    });
                }
                Role::Assistant => {
                    messages.push(AnthropicMessage {
                        role: "assistant".to_string(),
                        content: msg.content_text(),
                    });
                }
                Role::Tool => {
                    // Anthropic handles tool responses differently
                    messages.push(AnthropicMessage {
                        role: "user".to_string(),
                        content: format!("[Tool Response]: {}", msg.content_text()),
                    });
                }
            }
        }

        let stop_sequences = match &request.stop {
            Some(open_memory_core::StopSequence::Single(s)) => Some(vec![s.clone()]),
            Some(open_memory_core::StopSequence::Multiple(v)) => Some(v.clone()),
            None => None,
        };

        Ok(AnthropicRequest {
            model: request.model.clone(),
            max_tokens: request.max_tokens.unwrap_or(4096),
            system,
            messages,
            temperature: request.temperature,
            top_p: request.top_p,
            stop_sequences,
            stream: request.stream.unwrap_or(false),
        })
    }

    fn translate_response(&self, response: AnthropicResponse) -> ChatCompletionResponse {
        let content = response
            .content
            .iter()
            .filter(|c| c.content_type == "text")
            .map(|c| c.text.clone())
            .collect::<Vec<_>>()
            .join("");

        ChatCompletionResponse {
            id: response.id,
            object: "chat.completion".to_string(),
            created: chrono::Utc::now().timestamp(),
            model: response.model,
            choices: vec![Choice {
                index: 0,
                message: ChatMessage {
                    role: Role::Assistant,
                    content: MessageContent::Text(content),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason: response.stop_reason,
                logprobs: None,
            }],
            usage: Some(Usage {
                prompt_tokens: response.usage.input_tokens,
                completion_tokens: response.usage.output_tokens,
                total_tokens: response.usage.input_tokens + response.usage.output_tokens,
            }),
            system_fingerprint: None,
        }
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn name(&self) -> &'static str {
        "anthropic"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    #[instrument(skip(self, request), fields(model = %request.model))]
    async fn chat_completion(&self, request: ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        let anthropic_request = self.translate_request(&request)?;

        let mut last_error = None;

        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let delay = Duration::from_millis(100 * 2u64.pow(attempt - 1));
                debug!(attempt, ?delay, "Retrying request after delay");
                tokio::time::sleep(delay).await;
            }

            let response = self
                .client
                .post(&self.messages_url())
                .header("x-api-key", &self.config.api_key)
                .header("anthropic-version", "2023-06-01")
                .header("Content-Type", "application/json")
                .json(&anthropic_request)
                .send()
                .await;

            match response {
                Ok(resp) => {
                    let status = resp.status().as_u16();

                    if status == 200 {
                        match resp.json::<AnthropicResponse>().await {
                            Ok(anthropic_resp) => {
                                return Ok(self.translate_response(anthropic_resp));
                            }
                            Err(e) => {
                                last_error = Some(Error::Serialization(format!(
                                    "Failed to parse response: {}",
                                    e
                                )));
                            }
                        }
                    } else if status == 429 || status >= 500 {
                        let body = resp.text().await.unwrap_or_default();
                        warn!(status, body, "Retryable error from Anthropic");
                        last_error = Some(Error::Upstream {
                            status,
                            message: body,
                        });
                    } else {
                        let body = resp.text().await.unwrap_or_default();
                        error!(status, body, "Non-retryable error from Anthropic");
                        return Err(Error::Upstream {
                            status,
                            message: body,
                        });
                    }
                }
                Err(e) => {
                    if e.is_timeout() {
                        last_error = Some(Error::Timeout("Anthropic request timed out".to_string()));
                    } else {
                        last_error = Some(Error::Network(e.to_string()));
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| Error::Internal("Unknown error".to_string())))
    }

    #[instrument(skip(self, request), fields(model = %request.model))]
    async fn chat_completion_stream(&self, request: ChatCompletionRequest) -> Result<ChunkStream> {
        let mut anthropic_request = self.translate_request(&request)?;
        anthropic_request.stream = true;

        let response = self
            .client
            .post(&self.messages_url())
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&anthropic_request)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    Error::Timeout("Anthropic request timed out".to_string())
                } else {
                    Error::Network(e.to_string())
                }
            })?;

        let status = response.status().as_u16();
        if status != 200 {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Upstream {
                status,
                message: body,
            });
        }

        let (tx, rx) = tokio::sync::mpsc::channel(100);
        let byte_stream = response.bytes_stream();
        let model = request.model.clone();

        tokio::spawn(async move {
            let mut buffer = String::new();
            let mut stream = byte_stream;
            let mut message_id = String::new();

            while let Some(chunk_result) = stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        buffer.push_str(&String::from_utf8_lossy(&bytes));

                        while let Some(newline_pos) = buffer.find('\n') {
                            let line = buffer[..newline_pos].trim().to_string();
                            buffer = buffer[newline_pos + 1..].to_string();

                            if line.is_empty() || line.starts_with(':') {
                                continue;
                            }

                            if !line.starts_with("data: ") {
                                continue;
                            }

                            let json_str = &line[6..];
                            if let Ok(event) = serde_json::from_str::<AnthropicStreamEvent>(json_str) {
                                match event.event_type.as_str() {
                                    "message_start" => {
                                        if let Some(msg) = event.message {
                                            message_id = msg.id;
                                        }
                                    }
                                    "content_block_delta" => {
                                        if let Some(delta) = event.delta {
                                            if let Some(text) = delta.text {
                                                let chunk = ChatCompletionChunk {
                                                    id: message_id.clone(),
                                                    object: "chat.completion.chunk".to_string(),
                                                    created: chrono::Utc::now().timestamp(),
                                                    model: model.clone(),
                                                    choices: vec![ChunkChoice {
                                                        index: 0,
                                                        delta: ChunkDelta {
                                                            role: None,
                                                            content: Some(text),
                                                            tool_calls: None,
                                                        },
                                                        finish_reason: None,
                                                        logprobs: None,
                                                    }],
                                                    system_fingerprint: None,
                                                };
                                                if tx.send(Ok(chunk)).await.is_err() {
                                                    return;
                                                }
                                            }
                                        }
                                    }
                                    "message_delta" => {
                                        if let Some(delta) = event.delta {
                                            let chunk = ChatCompletionChunk {
                                                id: message_id.clone(),
                                                object: "chat.completion.chunk".to_string(),
                                                created: chrono::Utc::now().timestamp(),
                                                model: model.clone(),
                                                choices: vec![ChunkChoice {
                                                    index: 0,
                                                    delta: ChunkDelta {
                                                        role: None,
                                                        content: None,
                                                        tool_calls: None,
                                                    },
                                                    finish_reason: delta.stop_reason,
                                                    logprobs: None,
                                                }],
                                                system_fingerprint: None,
                                            };
                                            if tx.send(Ok(chunk)).await.is_err() {
                                                return;
                                            }
                                        }
                                    }
                                    _ => {}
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
