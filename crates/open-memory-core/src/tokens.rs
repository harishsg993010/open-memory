//! Token counting utilities using tiktoken

use crate::{ChatMessage, MessageContent, Result};
use tiktoken_rs::{cl100k_base, CoreBPE};

/// Token counter for estimating message token usage
pub struct TokenCounter {
    bpe: CoreBPE,
}

impl Default for TokenCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenCounter {
    /// Create a new token counter using cl100k encoding (GPT-4, GPT-3.5-turbo)
    pub fn new() -> Self {
        TokenCounter {
            bpe: cl100k_base().expect("Failed to load cl100k tokenizer"),
        }
    }

    /// Count tokens in a string
    pub fn count_text(&self, text: &str) -> usize {
        self.bpe.encode_with_special_tokens(text).len()
    }

    /// Count tokens in a chat message
    /// Uses the formula: tokens = content_tokens + role_overhead
    /// Role overhead is typically 4 tokens per message
    pub fn count_message(&self, message: &ChatMessage) -> usize {
        let content_tokens = match &message.content {
            MessageContent::Text(text) => self.count_text(text),
            MessageContent::Parts(parts) => {
                parts.iter().map(|p| {
                    match p {
                        crate::ContentPart::Text { text } => self.count_text(text),
                        crate::ContentPart::ImageUrl { .. } => 85, // Approximate tokens for image reference
                    }
                }).sum()
            }
        };

        // Add overhead for message structure
        // Approximately: <|im_start|>role\n ... <|im_end|>\n = ~4 tokens
        let overhead = 4;

        // Add name tokens if present
        let name_tokens = message.name.as_ref().map(|n| self.count_text(n) + 1).unwrap_or(0);

        // Add tool call tokens if present
        let tool_tokens = message.tool_calls.as_ref().map(|calls| {
            calls.iter().map(|call| {
                self.count_text(&call.function.name)
                    + self.count_text(&call.function.arguments)
                    + 10 // overhead for tool call structure
            }).sum::<usize>()
        }).unwrap_or(0);

        content_tokens + overhead + name_tokens + tool_tokens
    }

    /// Count total tokens in a list of messages
    pub fn count_messages(&self, messages: &[ChatMessage]) -> usize {
        // Base overhead for the messages array: ~3 tokens
        let base_overhead = 3;
        base_overhead + messages.iter().map(|m| self.count_message(m)).sum::<usize>()
    }

    /// Estimate tokens for tools/functions
    pub fn count_tools(&self, tools: &[crate::Tool]) -> usize {
        tools.iter().map(|tool| {
            let name_tokens = self.count_text(&tool.function.name);
            let desc_tokens = tool.function.description
                .as_ref()
                .map(|d| self.count_text(d))
                .unwrap_or(0);
            let params_tokens = tool.function.parameters
                .as_ref()
                .map(|p| self.count_text(&p.to_string()))
                .unwrap_or(0);

            // Overhead for function definition structure
            name_tokens + desc_tokens + params_tokens + 15
        }).sum()
    }

    /// Calculate available budget for retrieved chunks
    pub fn calculate_budget(
        &self,
        max_context: usize,
        system_tokens: usize,
        tool_tokens: usize,
        recent_turns_tokens: usize,
        output_reserve: usize,
    ) -> usize {
        let used = system_tokens + tool_tokens + recent_turns_tokens + output_reserve;
        max_context.saturating_sub(used)
    }

    /// Truncate text to fit within a token budget
    pub fn truncate_to_budget(&self, text: &str, budget: usize) -> String {
        let tokens = self.bpe.encode_with_special_tokens(text);
        if tokens.len() <= budget {
            return text.to_string();
        }

        let truncated_tokens = &tokens[..budget];
        self.bpe.decode(truncated_tokens.to_vec())
            .unwrap_or_else(|_| text.chars().take(budget * 4).collect())
    }

    /// Tokenize text and return token IDs
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.bpe.encode_with_special_tokens(text)
    }

    /// Decode token IDs back to text
    pub fn decode(&self, tokens: Vec<usize>) -> Result<String> {
        self.bpe.decode(tokens)
            .map_err(|e| crate::Error::Internal(format!("Decode error: {}", e)))
    }
}

/// Split text into sentences at natural boundaries
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let mut start = 0;

    for (i, c) in text.char_indices() {
        if c == '.' || c == '!' || c == '?' {
            // Check if this is actually end of sentence (not abbreviation, etc.)
            let next_char = text[i..].chars().nth(1);
            if next_char.map(|c| c.is_whitespace() || c == '\n').unwrap_or(true) {
                let end = i + c.len_utf8();
                let sentence = text[start..end].trim();
                if !sentence.is_empty() {
                    sentences.push(sentence);
                }
                start = end;
            }
        }
    }

    // Add remaining text
    let remaining = text[start..].trim();
    if !remaining.is_empty() {
        sentences.push(remaining);
    }

    sentences
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_count_text() {
        let counter = TokenCounter::new();
        let tokens = counter.count_text("Hello, world!");
        assert!(tokens > 0);
        assert!(tokens < 10);
    }

    #[test]
    fn test_count_message() {
        let counter = TokenCounter::new();
        let msg = ChatMessage::user("Hello, world!");
        let tokens = counter.count_message(&msg);

        // Should be content tokens + overhead
        assert!(tokens >= 4); // At minimum the overhead
    }

    #[test]
    fn test_split_sentences() {
        let text = "Hello there. How are you? I'm fine! Thanks.";
        let sentences = split_sentences(text);
        assert_eq!(sentences.len(), 4);
        assert_eq!(sentences[0], "Hello there.");
        assert_eq!(sentences[1], "How are you?");
    }

    #[test]
    fn test_truncate_to_budget() {
        let counter = TokenCounter::new();
        let text = "This is a longer piece of text that should be truncated to fit within the budget.";
        let truncated = counter.truncate_to_budget(text, 5);

        let tokens = counter.count_text(&truncated);
        assert!(tokens <= 5);
    }

    #[test]
    fn test_calculate_budget() {
        let counter = TokenCounter::new();
        let budget = counter.calculate_budget(
            128000,  // max_context
            1000,    // system_tokens
            500,     // tool_tokens
            2000,    // recent_turns_tokens
            2048,    // output_reserve
        );

        assert_eq!(budget, 128000 - 1000 - 500 - 2000 - 2048);
    }
}
