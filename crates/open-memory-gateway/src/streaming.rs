//! SSE streaming utilities

use open_memory_core::{ChatCompletionChunk, Error, Result};

/// Process SSE stream and aggregate content
pub struct StreamProcessor {
    content_buffer: String,
    chunks: Vec<ChatCompletionChunk>,
}

impl Default for StreamProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamProcessor {
    pub fn new() -> Self {
        StreamProcessor {
            content_buffer: String::new(),
            chunks: Vec::new(),
        }
    }

    /// Process a single chunk from the stream
    pub fn process_chunk(&mut self, chunk: &ChatCompletionChunk) {
        self.chunks.push(chunk.clone());

        for choice in &chunk.choices {
            if let Some(content) = &choice.delta.content {
                self.content_buffer.push_str(content);
            }
        }
    }

    /// Get the aggregated content
    pub fn content(&self) -> &str {
        &self.content_buffer
    }

    /// Get all processed chunks
    pub fn chunks(&self) -> &[ChatCompletionChunk] {
        &self.chunks
    }

    /// Check if the stream has ended
    pub fn is_complete(&self) -> bool {
        self.chunks
            .last()
            .map(|c| c.choices.iter().any(|ch| ch.finish_reason.is_some()))
            .unwrap_or(false)
    }

    /// Get the finish reason if complete
    pub fn finish_reason(&self) -> Option<&str> {
        self.chunks.last().and_then(|c| {
            c.choices
                .iter()
                .find_map(|ch| ch.finish_reason.as_deref())
        })
    }
}

/// Parse a single SSE line into a ChatCompletionChunk
pub fn parse_sse_line(line: &str) -> Option<Result<ChatCompletionChunk>> {
    if !line.starts_with("data: ") {
        return None;
    }

    let json_str = &line[6..]; // Skip "data: " prefix

    if json_str == "[DONE]" {
        return None;
    }

    match serde_json::from_str::<ChatCompletionChunk>(json_str) {
        Ok(chunk) => Some(Ok(chunk)),
        Err(e) => Some(Err(Error::Serialization(format!(
            "Failed to parse SSE chunk: {}",
            e
        )))),
    }
}

/// Format a chunk as an SSE event
pub fn format_sse_chunk(chunk: &ChatCompletionChunk) -> Result<String> {
    let json = serde_json::to_string(chunk)?;
    Ok(format!("data: {}\n\n", json))
}

/// Format the SSE done marker
pub fn format_sse_done() -> &'static str {
    "data: [DONE]\n\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use open_memory_core::{ChunkChoice, ChunkDelta};

    fn make_test_chunk(content: &str, finish_reason: Option<&str>) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: "test-id".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1234567890,
            model: "gpt-4".to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: Some(content.to_string()),
                    tool_calls: None,
                },
                finish_reason: finish_reason.map(String::from),
                logprobs: None,
            }],
            system_fingerprint: None,
        }
    }

    #[test]
    fn test_stream_processor() {
        let mut processor = StreamProcessor::new();

        processor.process_chunk(&make_test_chunk("Hello", None));
        processor.process_chunk(&make_test_chunk(" world", None));
        processor.process_chunk(&make_test_chunk("!", Some("stop")));

        assert_eq!(processor.content(), "Hello world!");
        assert!(processor.is_complete());
        assert_eq!(processor.finish_reason(), Some("stop"));
    }

    #[test]
    fn test_parse_sse_line() {
        let line = r#"data: {"id":"test","object":"chat.completion.chunk","created":0,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}"#;

        let result = parse_sse_line(line);
        assert!(result.is_some());

        let chunk = result.unwrap().unwrap();
        assert_eq!(chunk.id, "test");
    }

    #[test]
    fn test_parse_done() {
        assert!(parse_sse_line("data: [DONE]").is_none());
    }

    #[test]
    fn test_format_sse() {
        let chunk = make_test_chunk("test", None);
        let formatted = format_sse_chunk(&chunk).unwrap();
        assert!(formatted.starts_with("data: "));
        assert!(formatted.ends_with("\n\n"));
    }
}
