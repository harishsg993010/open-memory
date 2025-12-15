//! Error types for open-memory

use thiserror::Error;

/// Result type alias using the crate's Error type
pub type Result<T> = std::result::Result<T, Error>;

/// Main error type for open-memory operations
#[derive(Error, Debug)]
pub enum Error {
    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Database error: {0}")]
    Database(String),

    #[error("Puffer client error: {0}")]
    Puffer(String),

    #[error("Gateway error: {0}")]
    Gateway(String),

    #[error("Provider error: {provider}: {message}")]
    Provider { provider: String, message: String },

    #[error("Upstream LLM error: {status}: {message}")]
    Upstream { status: u16, message: String },

    #[error("Token budget exceeded: required {required}, available {available}")]
    TokenBudgetExceeded { required: usize, available: usize },

    #[error("Session not found: {0}")]
    SessionNotFound(String),

    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Network error: {0}")]
    Network(String),

    #[error("Timeout: {0}")]
    Timeout(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Returns an appropriate HTTP status code for this error
    pub fn status_code(&self) -> u16 {
        match self {
            Error::Config(_) => 500,
            Error::Database(_) => 500,
            Error::Puffer(_) => 502,
            Error::Gateway(_) => 502,
            Error::Provider { .. } => 502,
            Error::Upstream { status, .. } => *status,
            Error::TokenBudgetExceeded { .. } => 400,
            Error::SessionNotFound(_) => 404,
            Error::InvalidRequest(_) => 400,
            Error::Serialization(_) => 400,
            Error::Network(_) => 502,
            Error::Timeout(_) => 504,
            Error::Internal(_) => 500,
        }
    }

    /// Returns an error code string for API responses
    pub fn error_code(&self) -> &'static str {
        match self {
            Error::Config(_) => "configuration_error",
            Error::Database(_) => "database_error",
            Error::Puffer(_) => "puffer_error",
            Error::Gateway(_) => "gateway_error",
            Error::Provider { .. } => "provider_error",
            Error::Upstream { .. } => "upstream_error",
            Error::TokenBudgetExceeded { .. } => "token_budget_exceeded",
            Error::SessionNotFound(_) => "session_not_found",
            Error::InvalidRequest(_) => "invalid_request",
            Error::Serialization(_) => "serialization_error",
            Error::Network(_) => "network_error",
            Error::Timeout(_) => "timeout_error",
            Error::Internal(_) => "internal_error",
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Serialization(e.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Internal(e.to_string())
    }
}
