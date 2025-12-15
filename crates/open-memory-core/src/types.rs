//! Common types used across open-memory

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Session identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

impl SessionId {
    pub fn new() -> Self {
        SessionId(Uuid::new_v4().to_string())
    }

    pub fn from_string(s: impl Into<String>) -> Self {
        SessionId(s.into())
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Chunk identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkId(pub String);

impl ChunkId {
    pub fn new() -> Self {
        ChunkId(Uuid::new_v4().to_string())
    }

    pub fn from_string(s: impl Into<String>) -> Self {
        ChunkId(s.into())
    }
}

impl Default for ChunkId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for ChunkId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl AsRef<str> for ChunkId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// A chat session
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub session_id: SessionId,
    pub tenant_id: Option<String>,
    pub user_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Session {
    pub fn new(session_id: SessionId) -> Self {
        let now = Utc::now();
        Session {
            session_id,
            tenant_id: None,
            user_id: None,
            created_at: now,
            updated_at: now,
        }
    }

    pub fn with_tenant(mut self, tenant_id: impl Into<String>) -> Self {
        self.tenant_id = Some(tenant_id.into());
        self
    }

    pub fn with_user(mut self, user_id: impl Into<String>) -> Self {
        self.user_id = Some(user_id.into());
        self
    }
}

/// A single turn in a conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    pub id: i64,
    pub session_id: SessionId,
    pub role: String,
    pub content: String,
    pub tokens: usize,
    pub created_at: DateTime<Utc>,
}

impl Turn {
    pub fn new(session_id: SessionId, role: impl Into<String>, content: impl Into<String>, tokens: usize) -> Self {
        Turn {
            id: 0, // Will be set by database
            session_id,
            role: role.into(),
            content: content.into(),
            tokens,
            created_at: Utc::now(),
        }
    }
}

/// A chunk of conversation transcript
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub chunk_id: ChunkId,
    pub session_id: SessionId,
    pub turn_start: i64,
    pub turn_end: i64,
    pub seq: i64,
    pub text: String,
    pub tokens: usize,
    pub created_at: DateTime<Utc>,
}

impl Chunk {
    pub fn new(
        session_id: SessionId,
        turn_start: i64,
        turn_end: i64,
        seq: i64,
        text: impl Into<String>,
        tokens: usize,
    ) -> Self {
        Chunk {
            chunk_id: ChunkId::new(),
            session_id,
            turn_start,
            turn_end,
            seq,
            text: text.into(),
            tokens,
            created_at: Utc::now(),
        }
    }
}

/// A session summary
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Summary {
    pub session_id: SessionId,
    pub summary: String,
    pub updated_at: DateTime<Utc>,
}

impl Summary {
    pub fn new(session_id: SessionId, summary: impl Into<String>) -> Self {
        Summary {
            session_id,
            summary: summary.into(),
            updated_at: Utc::now(),
        }
    }
}

/// A scored chunk for retrieval
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredChunk {
    pub chunk: Chunk,
    pub similarity: f32,
    pub recency: f32,
    pub score: f32,
}

impl ScoredChunk {
    pub fn new(chunk: Chunk, similarity: f32, recency: f32, alpha: f32) -> Self {
        let score = alpha * similarity + (1.0 - alpha) * recency;
        ScoredChunk {
            chunk,
            similarity,
            recency,
            score,
        }
    }
}

/// Puffer payload for chunks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkPayload {
    pub session_id: String,
    pub seq: i64,
    pub turn_start: i64,
    pub turn_end: i64,
    pub ts: i64,
    pub tokens: usize,
}

impl From<&Chunk> for ChunkPayload {
    fn from(chunk: &Chunk) -> Self {
        ChunkPayload {
            session_id: chunk.session_id.0.clone(),
            seq: chunk.seq,
            turn_start: chunk.turn_start,
            turn_end: chunk.turn_end,
            ts: chunk.created_at.timestamp(),
            tokens: chunk.tokens,
        }
    }
}

/// LLM provider type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    OpenAI,
    Anthropic,
    Groq,
    Custom,
}

impl Provider {
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "openai" => Provider::OpenAI,
            "anthropic" => Provider::Anthropic,
            "groq" => Provider::Groq,
            _ => Provider::Custom,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Provider::OpenAI => "openai",
            Provider::Anthropic => "anthropic",
            Provider::Groq => "groq",
            Provider::Custom => "custom",
        }
    }
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Memory retrieval statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub chunks_retrieved: usize,
    pub chunks_packed: usize,
    pub tokens_saved: usize,
    pub retrieval_time_ms: u64,
}

/// Request trace for observability
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestTrace {
    pub trace_id: String,
    pub session_id: Option<String>,
    pub provider: String,
    pub model: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub memory_stats: Option<MemoryStats>,
    pub latency_ms: u64,
    pub timestamp: DateTime<Utc>,
}

impl RequestTrace {
    pub fn new(trace_id: impl Into<String>) -> Self {
        RequestTrace {
            trace_id: trace_id.into(),
            session_id: None,
            provider: String::new(),
            model: String::new(),
            input_tokens: 0,
            output_tokens: 0,
            memory_stats: None,
            latency_ms: 0,
            timestamp: Utc::now(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_id() {
        let id = SessionId::new();
        assert!(!id.0.is_empty());

        let id2 = SessionId::from_string("test-session");
        assert_eq!(id2.0, "test-session");
    }

    #[test]
    fn test_scored_chunk() {
        let chunk = Chunk::new(
            SessionId::from_string("test"),
            1,
            2,
            0,
            "test content",
            10,
        );

        let scored = ScoredChunk::new(chunk, 0.8, 0.5, 0.75);

        // score = 0.75 * 0.8 + 0.25 * 0.5 = 0.6 + 0.125 = 0.725
        assert!((scored.score - 0.725).abs() < 0.001);
    }

    #[test]
    fn test_provider() {
        assert_eq!(Provider::from_str("openai"), Provider::OpenAI);
        assert_eq!(Provider::from_str("ANTHROPIC"), Provider::Anthropic);
        assert_eq!(Provider::from_str("unknown"), Provider::Custom);
    }
}
