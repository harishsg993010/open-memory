//! HTTP request handlers

use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response, Sse},
    Json,
};
use futures::StreamExt;
use open_memory_core::{
    ChatCompletionRequest, ChatCompletionResponse, ErrorResponse, SessionId,
};
use open_memory_gateway::streaming::{format_sse_chunk, format_sse_done, StreamProcessor};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, error, info, instrument, warn};

use crate::state::AppState;

/// Health check response
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub version: &'static str,
    pub puffer: bool,
}

/// Health check endpoint
#[instrument(skip(state))]
pub async fn health_check(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let puffer_healthy = state.puffer.health_check().await.unwrap_or(false);

    Json(HealthResponse {
        status: if puffer_healthy { "ok" } else { "degraded" },
        version: env!("CARGO_PKG_VERSION"),
        puffer: puffer_healthy,
    })
}

/// Model information
#[derive(Debug, Serialize)]
pub struct ModelInfo {
    id: String,
    object: &'static str,
    created: i64,
    owned_by: String,
}

/// Models list response
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

/// List available models
pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelInfo {
            id: state.config.gateway.model_default.clone(),
            object: "model",
            created: 1700000000,
            owned_by: state.config.gateway.provider.clone(),
        }],
    })
}

/// Chat completions endpoint - the main entry point
#[instrument(skip(state, headers, request), fields(model, session_id, streaming))]
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    let start = Instant::now();
    let streaming = request.stream.unwrap_or(false);
    let bypass_memory = request.bypass_memory.unwrap_or(false);

    tracing::Span::current().record("model", &request.model);
    tracing::Span::current().record("streaming", streaming);
    if let Some(ref sid) = request.session_id {
        tracing::Span::current().record("session_id", sid.as_str());
    }

    // Get provider from header or default
    let header_provider = headers
        .get("X-Provider")
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    // Process through memory router (unless bypassed)
    let (processed_request, memory_stats) = if bypass_memory {
        debug!("Memory bypassed, forwarding directly");
        (request, Default::default())
    } else {
        match state.memory.process_request(request).await {
            Ok((req, stats)) => {
                info!(
                    chunks_retrieved = stats.chunks_retrieved,
                    chunks_packed = stats.chunks_packed,
                    tokens_saved = stats.tokens_saved,
                    "Memory processing complete"
                );
                (req, stats)
            }
            Err(e) => {
                error!(error = %e, "Memory processing failed");
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
            }
        }
    };

    // Route to upstream provider
    if streaming {
        handle_streaming_request(state, processed_request, header_provider.as_deref()).await
    } else {
        handle_non_streaming_request(state, processed_request, header_provider.as_deref(), start)
            .await
    }
}

/// Handle non-streaming chat completion
async fn handle_non_streaming_request(
    state: Arc<AppState>,
    request: ChatCompletionRequest,
    header_provider: Option<&str>,
    start: Instant,
) -> Response {
    let session_id = request.session_id.clone();

    match state.gateway.chat_completion(request, header_provider).await {
        Ok(response) => {
            // Store response in memory if session exists
            if let Some(sid) = session_id {
                if let Some(choice) = response.choices.first() {
                    let content = choice.message.content_text();
                    if !content.is_empty() {
                        let session_id = SessionId::from_string(sid);
                        if let Err(e) = state.memory.store_response(&session_id, &content).await {
                            warn!(error = %e, "Failed to store response");
                        }
                    }
                }
            }

            debug!(
                latency_ms = start.elapsed().as_millis() as u64,
                "Request complete"
            );

            Json(response).into_response()
        }
        Err(e) => {
            error!(error = %e, "Upstream request failed");
            error_response(StatusCode::from_u16(e.status_code()).unwrap_or(StatusCode::BAD_GATEWAY), &e.to_string())
        }
    }
}

/// Handle streaming chat completion
async fn handle_streaming_request(
    state: Arc<AppState>,
    request: ChatCompletionRequest,
    header_provider: Option<&str>,
) -> Response {
    let session_id = request.session_id.clone();

    match state
        .gateway
        .chat_completion_stream(request, header_provider)
        .await
    {
        Ok(stream) => {
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, Infallible>>(100);
            let state_clone = state.clone();

            tokio::spawn(async move {
                let mut processor = StreamProcessor::new();
                let mut stream = stream;

                while let Some(result) = stream.next().await {
                    match result {
                        Ok(chunk) => {
                            processor.process_chunk(&chunk);

                            if let Ok(sse_data) = format_sse_chunk(&chunk) {
                                if tx.send(Ok(sse_data)).await.is_err() {
                                    break;
                                }
                            }

                            // Check for completion
                            if processor.is_complete() {
                                break;
                            }
                        }
                        Err(e) => {
                            error!(error = %e, "Stream error");
                            break;
                        }
                    }
                }

                // Send done marker
                let _ = tx.send(Ok(format_sse_done().to_string())).await;

                // Store response if session exists
                if let Some(sid) = session_id {
                    let content = processor.content();
                    if !content.is_empty() {
                        let session_id = SessionId::from_string(sid);
                        if let Err(e) = state_clone
                            .memory
                            .store_response(&session_id, content)
                            .await
                        {
                            warn!(error = %e, "Failed to store streamed response");
                        }
                    }
                }
            });

            let stream = ReceiverStream::new(rx);

            // SSE response headers matching ai-gateway patterns
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache, no-store, must-revalidate")
                .header(header::CONNECTION, "keep-alive")
                .header(header::TRANSFER_ENCODING, "chunked")
                .header("X-Accel-Buffering", "no") // Disable nginx buffering
                .body(Body::from_stream(stream))
                .unwrap()
        }
        Err(e) => {
            error!(error = %e, "Failed to start stream");
            error_response(StatusCode::from_u16(e.status_code()).unwrap_or(StatusCode::BAD_GATEWAY), &e.to_string())
        }
    }
}

/// Session query parameters
#[derive(Debug, Deserialize)]
pub struct SessionQuery {
    pub limit: Option<usize>,
}

/// Get session information
#[instrument(skip(state))]
pub async fn get_session(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<String>,
) -> Response {
    let session_id = SessionId::from_string(session_id);

    match state.store.get_session(&session_id).await {
        Ok(Some(session)) => Json(session).into_response(),
        Ok(None) => error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// Get session conversation history
#[instrument(skip(state))]
pub async fn get_session_history(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<String>,
    Query(query): Query<SessionQuery>,
) -> Response {
    let session_id = SessionId::from_string(session_id);

    match state.memory.get_history(&session_id, query.limit).await {
        Ok(turns) => Json(turns).into_response(),
        Err(e) => error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// Create an error response
fn error_response(status: StatusCode, message: &str) -> Response {
    let error = ErrorResponse::new(message, "error");
    (status, Json(error)).into_response()
}
