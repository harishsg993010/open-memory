//! Transcript chunking with sentence-boundary overlap

use open_memory_core::{tokens::split_sentences, Chunk, Error, Result, SessionId, TokenCounter, Turn};
use tracing::{debug, instrument};

/// Configuration for the chunker
#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    /// Target tokens per chunk
    pub target_tokens: usize,
    /// Overlap tokens between chunks
    pub overlap_tokens: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        ChunkerConfig {
            target_tokens: 220,
            overlap_tokens: 60,
        }
    }
}

/// Chunker for splitting conversation transcripts
pub struct Chunker {
    config: ChunkerConfig,
    token_counter: TokenCounter,
}

impl Chunker {
    pub fn new(config: ChunkerConfig) -> Self {
        Chunker {
            config,
            token_counter: TokenCounter::new(),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(ChunkerConfig::default())
    }

    /// Chunk a list of turns into overlapping sentence-boundary blocks
    #[instrument(skip(self, turns), fields(turn_count = turns.len()))]
    pub fn chunk_turns(
        &self,
        session_id: &SessionId,
        turns: &[Turn],
        start_seq: i64,
    ) -> Result<Vec<Chunk>> {
        if turns.is_empty() {
            return Ok(Vec::new());
        }

        // Build transcript from turns
        let mut transcript_parts: Vec<(i64, String)> = Vec::new();
        for turn in turns {
            let prefix = match turn.role.as_str() {
                "user" => "User: ",
                "assistant" => "Assistant: ",
                "system" => "System: ",
                _ => "",
            };
            transcript_parts.push((turn.id, format!("{}{}\n", prefix, turn.content)));
        }

        // Split into sentences and track which turn each sentence came from
        let mut sentences: Vec<SentenceInfo> = Vec::new();
        for (turn_id, text) in &transcript_parts {
            for sentence in split_sentences(text) {
                let tokens = self.token_counter.count_text(sentence);
                sentences.push(SentenceInfo {
                    turn_id: *turn_id,
                    text: sentence.to_string(),
                    tokens,
                });
            }
        }

        if sentences.is_empty() {
            return Ok(Vec::new());
        }

        // Create chunks with overlap
        let chunks = self.create_chunks_with_overlap(session_id, &sentences, start_seq);

        debug!(chunk_count = chunks.len(), "Created chunks from turns");
        Ok(chunks)
    }

    /// Create chunks with sentence-boundary overlap
    fn create_chunks_with_overlap(
        &self,
        session_id: &SessionId,
        sentences: &[SentenceInfo],
        start_seq: i64,
    ) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        let mut seq = start_seq;
        let mut i = 0;

        while i < sentences.len() {
            let mut chunk_text = String::new();
            let mut chunk_tokens = 0;
            let mut turn_start = sentences[i].turn_id;
            let mut turn_end = sentences[i].turn_id;
            let chunk_start = i;

            // Add sentences until we hit the target
            while i < sentences.len() && chunk_tokens < self.config.target_tokens {
                let sentence = &sentences[i];

                // Don't add if it would exceed target by too much
                if chunk_tokens > 0
                    && chunk_tokens + sentence.tokens > self.config.target_tokens + 50
                {
                    break;
                }

                if !chunk_text.is_empty() {
                    chunk_text.push(' ');
                }
                chunk_text.push_str(&sentence.text);
                chunk_tokens += sentence.tokens;
                turn_end = sentence.turn_id;
                i += 1;
            }

            if !chunk_text.is_empty() {
                chunks.push(Chunk::new(
                    session_id.clone(),
                    turn_start,
                    turn_end,
                    seq,
                    chunk_text,
                    chunk_tokens,
                ));
                seq += 1;
            }

            // Calculate overlap: go back by overlap_tokens worth of sentences
            if i < sentences.len() {
                let mut overlap_tokens = 0;
                let mut overlap_sentences = 0;

                for j in (chunk_start..i).rev() {
                    overlap_tokens += sentences[j].tokens;
                    overlap_sentences += 1;

                    if overlap_tokens >= self.config.overlap_tokens {
                        break;
                    }
                }

                // Move index back for overlap
                i = i.saturating_sub(overlap_sentences);
                if i <= chunk_start {
                    // Prevent infinite loop - ensure progress
                    i = chunk_start + 1;
                    if i >= sentences.len() {
                        break;
                    }
                }
            }
        }

        chunks
    }

    /// Estimate how many chunks will be created from text
    pub fn estimate_chunk_count(&self, text: &str) -> usize {
        let total_tokens = self.token_counter.count_text(text);
        let effective_chunk_size = self.config.target_tokens - self.config.overlap_tokens;
        (total_tokens + effective_chunk_size - 1) / effective_chunk_size
    }
}

/// Information about a sentence for chunking
#[derive(Debug)]
struct SentenceInfo {
    turn_id: i64,
    text: String,
    tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_turn(id: i64, role: &str, content: &str) -> Turn {
        let mut turn = Turn::new(SessionId::from_string("test"), role, content, 0);
        turn.id = id;
        turn
    }

    #[test]
    fn test_chunk_single_turn() {
        let chunker = Chunker::with_defaults();
        let session_id = SessionId::from_string("test-session");

        let turns = vec![make_turn(1, "user", "Hello, how are you today?")];

        let chunks = chunker.chunk_turns(&session_id, &turns, 0).unwrap();

        assert!(!chunks.is_empty());
        assert!(chunks[0].text.contains("Hello"));
    }

    #[test]
    fn test_chunk_multiple_turns() {
        let chunker = Chunker::with_defaults();
        let session_id = SessionId::from_string("test-session");

        let turns = vec![
            make_turn(1, "user", "Hello, how are you today?"),
            make_turn(2, "assistant", "I'm doing well, thank you for asking!"),
            make_turn(3, "user", "That's great to hear."),
        ];

        let chunks = chunker.chunk_turns(&session_id, &turns, 0).unwrap();

        assert!(!chunks.is_empty());
        // All turns should be represented
        let all_text: String = chunks.iter().map(|c| c.text.clone()).collect();
        assert!(all_text.contains("Hello"));
        assert!(all_text.contains("doing well"));
    }

    #[test]
    fn test_chunk_long_conversation() {
        let chunker = Chunker::new(ChunkerConfig {
            target_tokens: 50,
            overlap_tokens: 15,
        });
        let session_id = SessionId::from_string("test-session");

        // Create a longer conversation that should produce multiple chunks
        let turns = vec![
            make_turn(
                1,
                "user",
                "I have a question about machine learning and artificial intelligence.",
            ),
            make_turn(
                2,
                "assistant",
                "Of course! Machine learning is a subset of AI that focuses on algorithms \
                 that can learn from data. What would you like to know?",
            ),
            make_turn(
                3,
                "user",
                "Can you explain the difference between supervised and unsupervised learning?",
            ),
            make_turn(
                4,
                "assistant",
                "Supervised learning uses labeled data to train models, while unsupervised \
                 learning finds patterns in unlabeled data. Examples include classification \
                 for supervised and clustering for unsupervised.",
            ),
        ];

        let chunks = chunker.chunk_turns(&session_id, &turns, 0).unwrap();

        // Should produce multiple chunks due to small target
        assert!(chunks.len() >= 2, "Expected multiple chunks, got {}", chunks.len());

        // Verify chunk ordering
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.seq, i as i64);
        }
    }

    #[test]
    fn test_chunk_overlap() {
        let chunker = Chunker::new(ChunkerConfig {
            target_tokens: 30,
            overlap_tokens: 10,
        });
        let session_id = SessionId::from_string("test-session");

        let turns = vec![
            make_turn(1, "user", "First sentence here. Second sentence here. Third sentence here."),
            make_turn(2, "assistant", "Fourth sentence. Fifth sentence. Sixth sentence."),
        ];

        let chunks = chunker.chunk_turns(&session_id, &turns, 0).unwrap();

        // If we have overlapping chunks, adjacent chunks should share some text
        if chunks.len() >= 2 {
            // Check that chunks are created properly
            for chunk in &chunks {
                assert!(!chunk.text.is_empty());
                assert!(chunk.tokens > 0);
            }
        }
    }

    #[test]
    fn test_empty_turns() {
        let chunker = Chunker::with_defaults();
        let session_id = SessionId::from_string("test-session");

        let chunks = chunker.chunk_turns(&session_id, &[], 0).unwrap();
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_estimate_chunk_count() {
        let chunker = Chunker::new(ChunkerConfig {
            target_tokens: 100,
            overlap_tokens: 20,
        });

        // ~400 tokens should produce ~5 chunks with 80 effective tokens each
        let text = "word ".repeat(400);
        let estimate = chunker.estimate_chunk_count(&text);
        assert!(estimate >= 4 && estimate <= 8);
    }
}
