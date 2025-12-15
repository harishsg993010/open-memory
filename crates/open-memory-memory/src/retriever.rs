//! Retrieval and scoring for memory chunks

use chrono::{TimeZone, Utc};
use open_memory_core::{Chunk, ChunkId, ChunkPayload, MemoryConfig, Result, ScoredChunk, SessionId};
use tracing::{debug, instrument};

use crate::puffer::SearchResult;

/// Configuration for the retriever
#[derive(Debug, Clone)]
pub struct RetrieverConfig {
    /// Top-K candidates to retrieve
    pub retrieve_topk: usize,
    /// Top-K chunks to pack into prompt
    pub pack_topk: usize,
    /// Alpha weight for similarity vs recency (0-1)
    pub alpha: f32,
    /// Tau seconds for recency decay
    pub tau_seconds: i64,
}

impl From<&MemoryConfig> for RetrieverConfig {
    fn from(config: &MemoryConfig) -> Self {
        RetrieverConfig {
            retrieve_topk: config.retrieve_topk,
            pack_topk: config.pack_topk,
            alpha: config.alpha,
            tau_seconds: config.tau_seconds,
        }
    }
}

impl Default for RetrieverConfig {
    fn default() -> Self {
        RetrieverConfig {
            retrieve_topk: 200,
            pack_topk: 30,
            alpha: 0.75,
            tau_seconds: 10800, // 3 hours
        }
    }
}

/// Retriever for scoring and ranking chunks
pub struct Retriever {
    config: RetrieverConfig,
}

impl Retriever {
    pub fn new(config: RetrieverConfig) -> Self {
        Retriever { config }
    }

    pub fn with_defaults() -> Self {
        Self::new(RetrieverConfig::default())
    }

    /// Score and rank search results
    ///
    /// For each chunk:
    ///   similarity = normalized vector similarity (from search)
    ///   age_sec = now - ts
    ///   recency = exp(-age_sec / TAU_SECONDS)
    ///   score = ALPHA * similarity + (1-ALPHA) * recency
    #[instrument(skip(self, results), fields(result_count = results.len()))]
    pub fn score_results(
        &self,
        results: Vec<SearchResult>,
        session_id: &SessionId,
    ) -> Result<Vec<ScoredChunk>> {
        let now = Utc::now().timestamp();

        // Debug: count unique session IDs in results
        let mut session_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for result in &results {
            if let Some(payload) = &result.payload {
                if let Ok(p) = serde_json::from_value::<ChunkPayload>(payload.clone()) {
                    *session_counts.entry(p.session_id).or_insert(0) += 1;
                }
            }
        }
        debug!(
            target_session = %session_id.0,
            unique_sessions = session_counts.len(),
            session_breakdown = ?session_counts,
            "Session IDs in search results"
        );

        let mut scored: Vec<ScoredChunk> = results
            .into_iter()
            .filter_map(|result| {
                // Parse payload
                let payload: ChunkPayload = result
                    .payload
                    .as_ref()
                    .and_then(|p| serde_json::from_value(p.clone()).ok())?;

                // Filter by session
                if payload.session_id != session_id.0 {
                    return None;
                }

                // Calculate similarity (normalize distance to similarity)
                // For cosine distance, similarity = 1 - distance (clamped to 0-1)
                let similarity = if result.score > 0.0 {
                    // If we got a score from hybrid search, use it directly
                    result.score.clamp(0.0, 1.0)
                } else {
                    // Convert distance to similarity
                    (1.0 - result.distance).clamp(0.0, 1.0)
                };

                // Calculate recency
                let age_sec = (now - payload.ts).max(0) as f64;
                let recency = (-age_sec / self.config.tau_seconds as f64).exp() as f32;

                // Build chunk
                let chunk = Chunk {
                    chunk_id: ChunkId::from_string(result.id),
                    session_id: SessionId::from_string(payload.session_id),
                    turn_start: payload.turn_start,
                    turn_end: payload.turn_end,
                    seq: payload.seq,
                    text: String::new(), // Will be filled from search or store
                    tokens: payload.tokens,
                    created_at: chrono::Utc.timestamp_opt(payload.ts, 0).unwrap(),
                };

                Some(ScoredChunk::new(chunk, similarity, recency, self.config.alpha))
            })
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        // Take top-K
        scored.truncate(self.config.pack_topk);

        debug!(
            scored_count = scored.len(),
            "Scored and ranked chunks"
        );

        Ok(scored)
    }

    /// Pack scored chunks into a token budget
    /// Returns (packed_chunks, total_tokens_used)
    #[instrument(skip(self, chunks), fields(chunk_count = chunks.len()))]
    pub fn pack_to_budget(&self, chunks: Vec<ScoredChunk>, budget: usize) -> (Vec<ScoredChunk>, usize) {
        let mut packed = Vec::new();
        let mut total_tokens = 0;

        for chunk in chunks {
            if total_tokens + chunk.chunk.tokens > budget {
                break;
            }
            total_tokens += chunk.chunk.tokens;
            packed.push(chunk);
        }

        debug!(
            packed_count = packed.len(),
            total_tokens,
            budget,
            "Packed chunks to budget"
        );

        (packed, total_tokens)
    }

    /// Sort packed chunks by sequence number for coherent presentation
    pub fn sort_by_sequence(&self, mut chunks: Vec<ScoredChunk>) -> Vec<ScoredChunk> {
        chunks.sort_by_key(|c| c.chunk.seq);
        chunks
    }

    /// Check if retrieval is needed based on token count
    pub fn should_retrieve(&self, current_tokens: usize, max_tokens: usize, reserve: usize) -> bool {
        let available = max_tokens.saturating_sub(reserve);
        current_tokens > available / 2 // Retrieve when using more than half the budget
    }

    /// Get the retrieve top-K setting
    pub fn retrieve_topk(&self) -> usize {
        self.config.retrieve_topk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_search_result(id: &str, distance: f32, ts: i64, session: &str) -> SearchResult {
        let payload = ChunkPayload {
            session_id: session.to_string(),
            seq: 0,
            turn_start: 1,
            turn_end: 1,
            ts,
            tokens: 50,
        };

        SearchResult {
            id: id.to_string(),
            distance,
            score: 0.0,
            text_score: None,
            vector_score: None,
            payload: Some(serde_json::to_value(&payload).unwrap()),
        }
    }

    #[test]
    fn test_score_calculation() {
        let retriever = Retriever::new(RetrieverConfig {
            alpha: 0.75,
            tau_seconds: 3600, // 1 hour
            ..Default::default()
        });

        let session_id = SessionId::from_string("test-session");
        let now = Utc::now().timestamp();

        let results = vec![
            make_search_result("chunk-1", 0.1, now, "test-session"), // Recent, similar
            make_search_result("chunk-2", 0.5, now - 3600, "test-session"), // 1 hour old
            make_search_result("chunk-3", 0.2, now - 7200, "test-session"), // 2 hours old
        ];

        let scored = retriever.score_results(results, &session_id).unwrap();

        // Should be sorted by score
        assert!(!scored.is_empty());
        for i in 1..scored.len() {
            assert!(scored[i - 1].score >= scored[i].score);
        }
    }

    #[test]
    fn test_session_filtering() {
        let retriever = Retriever::with_defaults();
        let session_id = SessionId::from_string("session-a");
        let now = Utc::now().timestamp();

        let results = vec![
            make_search_result("chunk-1", 0.1, now, "session-a"),
            make_search_result("chunk-2", 0.1, now, "session-b"), // Different session
            make_search_result("chunk-3", 0.1, now, "session-a"),
        ];

        let scored = retriever.score_results(results, &session_id).unwrap();

        // Should only have chunks from session-a
        assert_eq!(scored.len(), 2);
        for chunk in &scored {
            assert_eq!(chunk.chunk.session_id.0, "session-a");
        }
    }

    #[test]
    fn test_pack_to_budget() {
        let retriever = Retriever::with_defaults();
        let session_id = SessionId::from_string("test");

        let chunks: Vec<ScoredChunk> = (0..5)
            .map(|i| {
                let mut chunk = Chunk::new(session_id.clone(), 1, 1, i, "text", 100);
                ScoredChunk::new(chunk, 0.8, 0.5, 0.75)
            })
            .collect();

        // Budget of 250 should fit 2 chunks of 100 tokens each
        let (packed, tokens) = retriever.pack_to_budget(chunks, 250);
        assert_eq!(packed.len(), 2);
        assert_eq!(tokens, 200);
    }

    #[test]
    fn test_recency_score_monotonicity() {
        // Recency should decrease as age increases
        let retriever = Retriever::new(RetrieverConfig {
            alpha: 0.0, // Pure recency
            tau_seconds: 3600,
            ..Default::default()
        });

        let session_id = SessionId::from_string("test");
        let now = Utc::now().timestamp();

        let results = vec![
            make_search_result("chunk-1", 0.5, now, "test"),
            make_search_result("chunk-2", 0.5, now - 1800, "test"),
            make_search_result("chunk-3", 0.5, now - 3600, "test"),
            make_search_result("chunk-4", 0.5, now - 7200, "test"),
        ];

        let scored = retriever.score_results(results, &session_id).unwrap();

        // With pure recency (alpha=0), more recent should have higher score
        for i in 1..scored.len() {
            assert!(
                scored[i - 1].recency >= scored[i].recency,
                "Recency should be monotonically decreasing with age"
            );
        }
    }

    #[test]
    fn test_should_retrieve() {
        let retriever = Retriever::with_defaults();

        // Half or less of available budget - no retrieval
        assert!(!retriever.should_retrieve(30000, 128000, 2048));

        // More than half of available budget - retrieve
        assert!(retriever.should_retrieve(70000, 128000, 2048));
    }
}
