//! open-memory-gateway: OpenAI-compatible LLM gateway with provider routing
//!
//! This crate provides a unified interface to multiple LLM providers
//! with streaming support, retries, and timeout handling.
//!
//! Inspired by production gateways like Helicone's ai-gateway.

pub mod client;
pub mod provider;
pub mod providers;
pub mod streaming;

pub use client::GatewayClient;
pub use provider::{
    ApiEndpoint, ChunkStream, InferenceProvider, LlmProvider, ProviderConfig, RetryStrategy,
};
pub use streaming::StreamProcessor;
