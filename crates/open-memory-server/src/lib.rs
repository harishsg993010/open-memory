//! open-memory-server: HTTP server for the OpenAI-compatible gateway
//!
//! This crate provides the axum-based HTTP server that handles:
//! - `/v1/chat/completions` - OpenAI-compatible chat completions with memory
//! - `/healthz` - Health check endpoint
//! - Streaming SSE support
//! - Request tracing and observability

pub mod handlers;
pub mod routes;
pub mod state;

pub use routes::create_router;
pub use state::AppState;
