//! Benchmark runner for comparing baseline vs open-memory

use anyhow::{Context, Result};
use open_memory_core::{ChatCompletionRequest, ChatCompletionResponse, ChatMessage};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

use crate::nolima::{NoLiMaCase, NoLiMaDataset};
use crate::report::BenchmarkReport;

/// Benchmark configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    /// OpenMemory server URL
    pub open_memory_url: String,
    /// Direct OpenAI API URL for baseline
    pub baseline_url: String,
    /// API key for baseline requests
    pub api_key: String,
    /// Model to use
    pub model: String,
    /// Request timeout in seconds
    pub timeout_seconds: u64,
    /// Whether to run baseline tests
    pub run_baseline: bool,
    /// Whether to run open-memory tests
    pub run_open_memory: bool,
    /// Maximum concurrent requests
    pub max_concurrent: usize,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        BenchmarkConfig {
            open_memory_url: "http://localhost:8081".to_string(),
            baseline_url: "https://api.openai.com/v1".to_string(),
            api_key: String::new(),
            model: "gpt-4.1".to_string(),
            timeout_seconds: 120,
            run_baseline: true,
            run_open_memory: true,
            max_concurrent: 5,
        }
    }
}

/// Result of a single benchmark case
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseResult {
    pub case_id: String,
    pub expected_answer: String,
    pub actual_answer: String,
    pub correct: bool,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub latency_ms: u64,
    pub error: Option<String>,
}

/// Benchmark runner
pub struct BenchmarkRunner {
    config: BenchmarkConfig,
    client: Client,
}

impl BenchmarkRunner {
    pub fn new(config: BenchmarkConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_seconds))
            .build()
            .context("Failed to create HTTP client")?;

        Ok(BenchmarkRunner { config, client })
    }

    /// Run the full benchmark suite
    pub async fn run(&self, dataset: &NoLiMaDataset) -> Result<BenchmarkReport> {
        info!(
            cases = dataset.len(),
            dataset = %dataset.name,
            "Starting benchmark"
        );

        let mut baseline_results = Vec::new();
        let mut open_memory_results = Vec::new();

        // Run baseline tests
        if self.config.run_baseline {
            info!("Running baseline tests (full context replay)...");
            for case in &dataset.cases {
                let result = self.run_baseline_case(case).await;
                baseline_results.push(result);
            }
        }

        // Run open-memory tests
        if self.config.run_open_memory {
            info!("Running open-memory tests (incremental + retrieval)...");

            // For open-memory, we simulate a conversation session
            for case in &dataset.cases {
                let result = self.run_open_memory_case(case).await;
                open_memory_results.push(result);
            }
        }

        Ok(BenchmarkReport::new(
            dataset.name.clone(),
            baseline_results,
            open_memory_results,
        ))
    }

    /// Run a single case with baseline (full context replay)
    async fn run_baseline_case(&self, case: &NoLiMaCase) -> CaseResult {
        let start = Instant::now();

        let request = ChatCompletionRequest {
            model: self.config.model.clone(),
            messages: vec![
                ChatMessage::system("You are a helpful assistant. Answer questions based on the provided context. Be concise and precise."),
                ChatMessage::user(format!(
                    "Context:\n{}\n\nQuestion: {}\n\nAnswer:",
                    case.context, case.question
                )),
            ],
            temperature: Some(0.0),
            max_tokens: Some(100),
            stream: Some(false),
            top_p: None,
            n: None,
            stop: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            user: None,
            tools: None,
            tool_choice: None,
            seed: Some(42),
            response_format: None,
            session_id: None,
            tenant_id: None,
            bypass_memory: None,
        };

        match self.send_baseline_request(&request).await {
            Ok(response) => {
                let answer = response
                    .choices
                    .first()
                    .map(|c| c.message.content_text())
                    .unwrap_or_default();

                let usage = response.usage.unwrap_or_default();

                CaseResult {
                    case_id: case.id.clone(),
                    expected_answer: case.answer.clone(),
                    actual_answer: answer.clone(),
                    correct: Self::check_answer(&answer, &case.answer),
                    prompt_tokens: usage.prompt_tokens,
                    completion_tokens: usage.completion_tokens,
                    latency_ms: start.elapsed().as_millis() as u64,
                    error: None,
                }
            }
            Err(e) => CaseResult {
                case_id: case.id.clone(),
                expected_answer: case.answer.clone(),
                actual_answer: String::new(),
                correct: false,
                prompt_tokens: 0,
                completion_tokens: 0,
                latency_ms: start.elapsed().as_millis() as u64,
                error: Some(e.to_string()),
            },
        }
    }

    /// Run a single case with open-memory (incremental + retrieval)
    async fn run_open_memory_case(&self, case: &NoLiMaCase) -> CaseResult {
        let start = Instant::now();
        let session_id = format!("bench-{}", case.id);

        // Step 1: Send context in chunks to build up memory
        let context_chunks = Self::split_context(&case.context, 4000);

        for (i, chunk) in context_chunks.iter().enumerate() {
            let setup_request = ChatCompletionRequest {
                model: self.config.model.clone(),
                messages: vec![
                    ChatMessage::system("You are a helpful assistant. Remember the information provided."),
                    ChatMessage::user(format!(
                        "Please remember this information (part {}/{}):\n{}",
                        i + 1,
                        context_chunks.len(),
                        chunk
                    )),
                ],
                temperature: Some(0.0),
                max_tokens: Some(50),
                stream: Some(false),
                session_id: Some(session_id.clone()),
                top_p: None,
                n: None,
                stop: None,
                presence_penalty: None,
                frequency_penalty: None,
                logit_bias: None,
                user: None,
                tools: None,
                tool_choice: None,
                seed: None,
                response_format: None,
                tenant_id: None,
                bypass_memory: None,
            };

            if let Err(e) = self.send_open_memory_request(&setup_request).await {
                warn!(error = %e, "Failed to send context chunk");
            }
        }

        // Step 2: Ask the question
        let question_request = ChatCompletionRequest {
            model: self.config.model.clone(),
            messages: vec![
                ChatMessage::system("You are a helpful assistant. Answer questions based on the context you've been given. Be concise and precise."),
                ChatMessage::user(format!("Based on the information I've shared with you, please answer: {}", case.question)),
            ],
            temperature: Some(0.0),
            max_tokens: Some(100),
            stream: Some(false),
            session_id: Some(session_id),
            top_p: None,
            n: None,
            stop: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            user: None,
            tools: None,
            tool_choice: None,
            seed: Some(42),
            response_format: None,
            tenant_id: None,
            bypass_memory: None,
        };

        match self.send_open_memory_request(&question_request).await {
            Ok(response) => {
                let answer = response
                    .choices
                    .first()
                    .map(|c| c.message.content_text())
                    .unwrap_or_default();

                let usage = response.usage.unwrap_or_default();

                CaseResult {
                    case_id: case.id.clone(),
                    expected_answer: case.answer.clone(),
                    actual_answer: answer.clone(),
                    correct: Self::check_answer(&answer, &case.answer),
                    prompt_tokens: usage.prompt_tokens,
                    completion_tokens: usage.completion_tokens,
                    latency_ms: start.elapsed().as_millis() as u64,
                    error: None,
                }
            }
            Err(e) => CaseResult {
                case_id: case.id.clone(),
                expected_answer: case.answer.clone(),
                actual_answer: String::new(),
                correct: false,
                prompt_tokens: 0,
                completion_tokens: 0,
                latency_ms: start.elapsed().as_millis() as u64,
                error: Some(e.to_string()),
            },
        }
    }

    /// Send request to baseline OpenAI API
    async fn send_baseline_request(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        let url = format!("{}/chat/completions", self.config.baseline_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.config.api_key))
            .header("Content-Type", "application/json")
            .json(request)
            .send()
            .await
            .context("Failed to send baseline request")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("Baseline request failed: {} - {}", status, body);
        }

        response
            .json()
            .await
            .context("Failed to parse baseline response")
    }

    /// Send request to open-memory server
    async fn send_open_memory_request(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        let url = format!("{}/v1/chat/completions", self.config.open_memory_url);

        let response = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .json(request)
            .send()
            .await
            .context("Failed to send open-memory request")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("Open-memory request failed: {} - {}", status, body);
        }

        response
            .json()
            .await
            .context("Failed to parse open-memory response")
    }

    /// Split context into manageable chunks
    fn split_context(context: &str, max_chars: usize) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut current_chunk = String::new();

        for paragraph in context.split("\n\n") {
            if current_chunk.len() + paragraph.len() > max_chars && !current_chunk.is_empty() {
                chunks.push(current_chunk);
                current_chunk = String::new();
            }
            if !current_chunk.is_empty() {
                current_chunk.push_str("\n\n");
            }
            current_chunk.push_str(paragraph);
        }

        if !current_chunk.is_empty() {
            chunks.push(current_chunk);
        }

        chunks
    }

    /// Check if the answer is correct (fuzzy match)
    fn check_answer(actual: &str, expected: &str) -> bool {
        let actual_lower = actual.to_lowercase();
        let expected_lower = expected.to_lowercase();

        // Check for exact match or containment
        actual_lower.contains(&expected_lower)
            || expected_lower.contains(&actual_lower)
            || Self::similar_enough(&actual_lower, &expected_lower)
    }

    /// Check if two strings are similar enough
    fn similar_enough(a: &str, b: &str) -> bool {
        // Simple word overlap check
        let words_a: std::collections::HashSet<_> = a.split_whitespace().collect();
        let words_b: std::collections::HashSet<_> = b.split_whitespace().collect();

        let intersection = words_a.intersection(&words_b).count();
        let union = words_a.union(&words_b).count();

        if union == 0 {
            return false;
        }

        (intersection as f32 / union as f32) > 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_context() {
        let context = "Para 1\n\nPara 2\n\nPara 3\n\nPara 4";
        let chunks = BenchmarkRunner::split_context(context, 15);
        assert!(chunks.len() >= 2);
    }

    #[test]
    fn test_check_answer() {
        assert!(BenchmarkRunner::check_answer("SECRET_42", "SECRET_42"));
        assert!(BenchmarkRunner::check_answer(
            "The answer is SECRET_42",
            "SECRET_42"
        ));
        assert!(!BenchmarkRunner::check_answer("wrong", "SECRET_42"));
    }
}
