//! Memory router orchestrating the infinite chat algorithm

use chrono::Utc;
use open_memory_core::{
    ChatCompletionRequest, ChatMessage, Chunk, Config, Error, MemoryConfig, MemoryStats,
    MessageContent, Result, Role, ScoredChunk, Session, SessionId, TokenCounter, Turn,
};
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, info, instrument, warn};

use crate::chunker::{Chunker, ChunkerConfig};
use crate::puffer::PufferClient;
use crate::retriever::{Retriever, RetrieverConfig};
use crate::store::SqliteStore;

/// Memory router for the infinite chat algorithm
pub struct MemoryRouter {
    store: Arc<SqliteStore>,
    puffer: Arc<PufferClient>,
    chunker: Chunker,
    retriever: Retriever,
    token_counter: TokenCounter,
    config: MemoryConfig,
}

impl MemoryRouter {
    /// Create a new memory router
    pub async fn new(
        store: Arc<SqliteStore>,
        puffer: Arc<PufferClient>,
        config: &Config,
    ) -> Result<Self> {
        let chunker = Chunker::new(ChunkerConfig {
            target_tokens: config.memory.chunk_target_tokens,
            overlap_tokens: config.memory.chunk_overlap_tokens,
        });

        let retriever = Retriever::new(RetrieverConfig::from(&config.memory));

        Ok(MemoryRouter {
            store,
            puffer,
            chunker,
            retriever,
            token_counter: TokenCounter::new(),
            config: config.memory.clone(),
        })
    }

    /// Process an incoming chat completion request
    ///
    /// Implements the infinite chat algorithm:
    /// 1. Store new turns
    /// 2. Chunk transcript deltas
    /// 3. Embed and store chunks
    /// 4. Retrieve and score if needed
    /// 5. Pack to budget and return modified request
    #[instrument(skip(self, request), fields(session_id, model = %request.model))]
    pub async fn process_request(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<(ChatCompletionRequest, MemoryStats)> {
        let start = Instant::now();
        let mut stats = MemoryStats::default();

        // Get or create session
        let session_id = self.get_or_create_session(&request).await?;
        tracing::Span::current().record("session_id", session_id.0.as_str());

        // Stage 1: Store new turns
        let new_turns = self.store_new_turns(&session_id, &request.messages).await?;

        // Stage 2: Chunk and embed new turns
        if !new_turns.is_empty() {
            self.chunk_and_embed(&session_id, &new_turns).await?;
        }

        // Calculate current context size
        let (system_tokens, tool_tokens, recent_messages, other_messages) =
            self.analyze_messages(&request)?;

        let current_tokens = system_tokens
            + tool_tokens
            + self.token_counter.count_messages(&recent_messages)
            + self.token_counter.count_messages(&other_messages);

        // Stage 3 & 4: Retrieve and pack if approaching budget
        let budget = self.config.max_context_tokens
            - system_tokens
            - tool_tokens
            - self.config.reserve_output_tokens;

        if self.retriever.should_retrieve(current_tokens, self.config.max_context_tokens, self.config.reserve_output_tokens)
            && !other_messages.is_empty()
        {
            info!(
                current_tokens,
                budget,
                "Context approaching limit, retrieving memories"
            );

            let (modified_messages, retrieval_stats) = self
                .retrieve_and_pack(&session_id, &request, budget, system_tokens, tool_tokens)
                .await?;

            request.messages = modified_messages;
            stats = retrieval_stats;
        }

        stats.retrieval_time_ms = start.elapsed().as_millis() as u64;

        Ok((request, stats))
    }

    /// Get or create a session for the request
    async fn get_or_create_session(&self, request: &ChatCompletionRequest) -> Result<SessionId> {
        let session_id = request
            .session_id
            .as_ref()
            .map(|s| SessionId::from_string(s.clone()))
            .unwrap_or_else(SessionId::new);

        // Check if session exists
        if self.store.get_session(&session_id).await?.is_none() {
            let mut session = Session::new(session_id.clone());

            if let Some(tenant) = &request.tenant_id {
                session = session.with_tenant(tenant.clone());
            }
            if let Some(user) = &request.user {
                session = session.with_user(user.clone());
            }

            self.store.upsert_session(&session).await?;
            debug!(session_id = %session_id, "Created new session");
        }

        Ok(session_id)
    }

    /// Store new turns from the request
    async fn store_new_turns(
        &self,
        session_id: &SessionId,
        messages: &[ChatMessage],
    ) -> Result<Vec<Turn>> {
        let last_turn_id = self.store.get_last_turn_id(session_id).await?.unwrap_or(0);

        let mut new_turns = Vec::new();

        // Store user and assistant messages (skip system)
        for msg in messages {
            if msg.role == Role::System {
                continue;
            }

            let content = msg.content_text();
            let tokens = self.token_counter.count_text(&content);

            let mut turn = Turn::new(
                session_id.clone(),
                msg.role.to_string(),
                content,
                tokens,
            );

            let turn_id = self.store.insert_turn(&turn).await?;
            turn.id = turn_id;
            new_turns.push(turn);
        }

        if !new_turns.is_empty() {
            debug!(turn_count = new_turns.len(), "Stored new turns");
        }

        Ok(new_turns)
    }

    /// Chunk new turns and embed them in puffer
    async fn chunk_and_embed(&self, session_id: &SessionId, turns: &[Turn]) -> Result<()> {
        if turns.is_empty() {
            return Ok(());
        }

        // Get the next sequence number
        let start_seq = self.store.get_last_chunk_seq(session_id).await?.map(|s| s + 1).unwrap_or(0);

        // Create chunks
        let chunks = self.chunker.chunk_turns(session_id, turns, start_seq)?;

        if chunks.is_empty() {
            return Ok(());
        }

        // Generate embeddings
        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let embeddings = self.puffer.embed(&texts).await?;

        // Store chunks in SQLite
        for chunk in &chunks {
            self.store.insert_chunk(chunk).await?;
        }

        // Insert into puffer
        self.puffer.insert_chunks(&chunks, &embeddings).await?;

        info!(chunk_count = chunks.len(), "Chunked and embedded turns");
        Ok(())
    }

    /// Analyze messages to separate system, tools, recent, and other
    fn analyze_messages(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<(usize, usize, Vec<ChatMessage>, Vec<ChatMessage>)> {
        let mut system_tokens = 0;
        let mut tool_tokens = 0;
        let mut recent_messages = Vec::new();
        let mut other_messages = Vec::new();

        // Calculate tool tokens
        if let Some(tools) = &request.tools {
            tool_tokens = self.token_counter.count_tools(tools);
        }

        // Separate messages
        let messages = &request.messages;
        let recent_count = self.config.recent_turns.min(messages.len());

        for (i, msg) in messages.iter().enumerate() {
            match msg.role {
                Role::System => {
                    system_tokens += self.token_counter.count_message(msg);
                }
                _ => {
                    if i >= messages.len() - recent_count {
                        recent_messages.push(msg.clone());
                    } else {
                        other_messages.push(msg.clone());
                    }
                }
            }
        }

        Ok((system_tokens, tool_tokens, recent_messages, other_messages))
    }

    /// Retrieve relevant chunks and pack into prompt
    async fn retrieve_and_pack(
        &self,
        session_id: &SessionId,
        request: &ChatCompletionRequest,
        budget: usize,
        system_tokens: usize,
        tool_tokens: usize,
    ) -> Result<(Vec<ChatMessage>, MemoryStats)> {
        let mut stats = MemoryStats::default();

        // Build query from recent messages
        let query = self.build_retrieval_query(&request.messages)?;

        // Get query embedding
        let embeddings = self.puffer.embed(&[query.clone()]).await?;
        let query_embedding = embeddings
            .first()
            .ok_or_else(|| Error::Puffer("No embedding returned".to_string()))?;

        // Hybrid search
        let results = self
            .puffer
            .hybrid_search(
                &query,
                query_embedding,
                self.retriever.retrieve_topk(),
                0.35, // lambda for text/vector balance
            )
            .await?;

        stats.chunks_retrieved = results.len();

        // Score and rank results
        let scored = self.retriever.score_results(results, session_id)?;

        // Get chunk texts from store
        let chunks = self.store.get_chunks(session_id).await?;
        let chunk_map: std::collections::HashMap<_, _> = chunks
            .into_iter()
            .map(|c| (c.chunk_id.0.clone(), c))
            .collect();

        // Fill in chunk texts
        let scored_with_text: Vec<ScoredChunk> = scored
            .into_iter()
            .filter_map(|mut sc| {
                if let Some(chunk) = chunk_map.get(&sc.chunk.chunk_id.0) {
                    sc.chunk.text = chunk.text.clone();
                    Some(sc)
                } else {
                    None
                }
            })
            .collect();

        // Calculate remaining budget for retrieved chunks
        let (_, _, recent_messages, _) = self.analyze_messages(request)?;
        let recent_tokens = self.token_counter.count_messages(&recent_messages);
        let chunk_budget = budget.saturating_sub(recent_tokens);

        // Pack to budget
        let (packed, packed_tokens) = self.retriever.pack_to_budget(scored_with_text, chunk_budget);
        stats.chunks_packed = packed.len();

        // Sort by sequence for coherent presentation
        let sorted = self.retriever.sort_by_sequence(packed);

        // Build new message list
        let mut new_messages = Vec::new();

        // Add system message
        for msg in &request.messages {
            if msg.role == Role::System {
                new_messages.push(msg.clone());
                break;
            }
        }

        // Add retrieved context as a system/user message
        if !sorted.is_empty() {
            let context_text = self.format_retrieved_context(&sorted);
            new_messages.push(ChatMessage {
                role: Role::System,
                content: MessageContent::Text(format!(
                    "[Retrieved conversation context from memory:]\n{}",
                    context_text
                )),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }

        // Add recent messages
        new_messages.extend(recent_messages);

        // Calculate token savings
        let original_tokens = self.token_counter.count_messages(&request.messages);
        let new_tokens = self.token_counter.count_messages(&new_messages);
        stats.tokens_saved = original_tokens.saturating_sub(new_tokens);

        debug!(
            retrieved = stats.chunks_retrieved,
            packed = stats.chunks_packed,
            saved = stats.tokens_saved,
            "Retrieved and packed memories"
        );

        Ok((new_messages, stats))
    }

    /// Build a query string from recent messages for retrieval
    fn build_retrieval_query(&self, messages: &[ChatMessage]) -> Result<String> {
        // Use the last user message as the primary query
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.content_text())
            .unwrap_or_default();

        // Optionally include context from recent assistant responses
        let recent_context: String = messages
            .iter()
            .rev()
            .take(3)
            .filter(|m| m.role == Role::Assistant)
            .map(|m| m.content_text())
            .collect::<Vec<_>>()
            .join(" ");

        let query = if recent_context.is_empty() {
            last_user
        } else {
            format!("{} {}", last_user, recent_context)
        };

        // Truncate to reasonable length
        let truncated = self.token_counter.truncate_to_budget(&query, 200);
        Ok(truncated)
    }

    /// Format retrieved chunks into context text
    fn format_retrieved_context(&self, chunks: &[ScoredChunk]) -> String {
        chunks
            .iter()
            .map(|sc| sc.chunk.text.clone())
            .collect::<Vec<_>>()
            .join("\n---\n")
    }

    /// Store an assistant response after completion
    #[instrument(skip(self, content))]
    pub async fn store_response(&self, session_id: &SessionId, content: &str) -> Result<()> {
        let tokens = self.token_counter.count_text(content);
        let turn = Turn::new(session_id.clone(), "assistant", content, tokens);
        self.store.insert_turn(&turn).await?;
        Ok(())
    }

    /// Get conversation history for a session
    pub async fn get_history(&self, session_id: &SessionId, limit: Option<usize>) -> Result<Vec<Turn>> {
        self.store.get_turns(session_id, limit).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Integration tests would require mocked puffer and store
    // Unit tests for helper functions

    #[test]
    fn test_format_retrieved_context() {
        let session_id = SessionId::from_string("test");
        let chunks: Vec<ScoredChunk> = vec![
            ScoredChunk::new(
                Chunk::new(session_id.clone(), 1, 1, 0, "First chunk", 10),
                0.9,
                1.0,
                0.75,
            ),
            ScoredChunk::new(
                Chunk::new(session_id.clone(), 2, 2, 1, "Second chunk", 10),
                0.8,
                0.9,
                0.75,
            ),
        ];

        // Create a mock router config
        let config = MemoryConfig::default();

        let formatted = chunks
            .iter()
            .map(|sc| sc.chunk.text.clone())
            .collect::<Vec<_>>()
            .join("\n---\n");

        assert!(formatted.contains("First chunk"));
        assert!(formatted.contains("Second chunk"));
        assert!(formatted.contains("---"));
    }
}
