//! Benchmark report generation

use crate::benchmark::CaseResult;
use serde::{Deserialize, Serialize};

/// Complete benchmark report
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub dataset: String,
    pub baseline: BenchmarkSummary,
    pub open_memory: BenchmarkSummary,
    pub comparison: Comparison,
}

/// Summary statistics for a benchmark run
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BenchmarkSummary {
    pub total_cases: usize,
    pub correct: usize,
    pub accuracy: f32,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub avg_prompt_tokens: f32,
    pub avg_latency_ms: f64,
    pub errors: usize,
    pub results: Vec<CaseResult>,
}

/// Comparison between baseline and open-memory
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Comparison {
    pub accuracy_diff: f32,
    pub token_reduction_percent: f32,
    pub latency_overhead_ms: f64,
    pub tokens_saved: i64,
}

impl BenchmarkReport {
    pub fn new(
        dataset: String,
        baseline_results: Vec<CaseResult>,
        open_memory_results: Vec<CaseResult>,
    ) -> Self {
        let baseline = Self::summarize(&baseline_results);
        let open_memory = Self::summarize(&open_memory_results);
        let comparison = Self::compare(&baseline, &open_memory);

        BenchmarkReport {
            dataset,
            baseline,
            open_memory,
            comparison,
        }
    }

    fn summarize(results: &[CaseResult]) -> BenchmarkSummary {
        if results.is_empty() {
            return BenchmarkSummary::default();
        }

        let total_cases = results.len();
        let correct = results.iter().filter(|r| r.correct).count();
        let errors = results.iter().filter(|r| r.error.is_some()).count();

        let total_prompt_tokens: u64 = results.iter().map(|r| r.prompt_tokens as u64).sum();
        let total_completion_tokens: u64 = results.iter().map(|r| r.completion_tokens as u64).sum();
        let total_latency: u64 = results.iter().map(|r| r.latency_ms).sum();

        BenchmarkSummary {
            total_cases,
            correct,
            accuracy: (correct as f32 / total_cases as f32) * 100.0,
            total_prompt_tokens,
            total_completion_tokens,
            avg_prompt_tokens: total_prompt_tokens as f32 / total_cases as f32,
            avg_latency_ms: total_latency as f64 / total_cases as f64,
            errors,
            results: results.to_vec(),
        }
    }

    fn compare(baseline: &BenchmarkSummary, open_memory: &BenchmarkSummary) -> Comparison {
        let accuracy_diff = open_memory.accuracy - baseline.accuracy;

        let token_reduction_percent = if baseline.total_prompt_tokens > 0 {
            ((baseline.total_prompt_tokens as f32 - open_memory.total_prompt_tokens as f32)
                / baseline.total_prompt_tokens as f32)
                * 100.0
        } else {
            0.0
        };

        let tokens_saved =
            baseline.total_prompt_tokens as i64 - open_memory.total_prompt_tokens as i64;

        let latency_overhead_ms = open_memory.avg_latency_ms - baseline.avg_latency_ms;

        Comparison {
            accuracy_diff,
            token_reduction_percent,
            latency_overhead_ms,
            tokens_saved,
        }
    }

    /// Generate a markdown report
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();

        md.push_str(&format!("# NoLiMa Benchmark Report: {}\n\n", self.dataset));

        md.push_str("## Summary\n\n");
        md.push_str("| Metric | Baseline | open-memory | Δ |\n");
        md.push_str("|--------|----------|-------------|---|\n");
        md.push_str(&format!(
            "| Accuracy | {:.1}% | {:.1}% | {:+.1}% |\n",
            self.baseline.accuracy, self.open_memory.accuracy, self.comparison.accuracy_diff
        ));
        md.push_str(&format!(
            "| Total Prompt Tokens | {} | {} | {} ({:.1}% reduction) |\n",
            self.baseline.total_prompt_tokens,
            self.open_memory.total_prompt_tokens,
            self.comparison.tokens_saved,
            self.comparison.token_reduction_percent
        ));
        md.push_str(&format!(
            "| Avg Prompt Tokens | {:.0} | {:.0} | {:.0} |\n",
            self.baseline.avg_prompt_tokens,
            self.open_memory.avg_prompt_tokens,
            self.open_memory.avg_prompt_tokens - self.baseline.avg_prompt_tokens
        ));
        md.push_str(&format!(
            "| Avg Latency | {:.0}ms | {:.0}ms | {:+.0}ms |\n",
            self.baseline.avg_latency_ms,
            self.open_memory.avg_latency_ms,
            self.comparison.latency_overhead_ms
        ));
        md.push_str(&format!(
            "| Errors | {} | {} | {} |\n",
            self.baseline.errors,
            self.open_memory.errors,
            self.open_memory.errors as i32 - self.baseline.errors as i32
        ));

        md.push_str("\n## Key Metrics\n\n");
        md.push_str(&format!(
            "- **Token Reduction**: {:.1}%\n",
            self.comparison.token_reduction_percent
        ));
        md.push_str(&format!(
            "- **Tokens Saved**: {}\n",
            self.comparison.tokens_saved
        ));
        md.push_str(&format!(
            "- **Latency Overhead**: {:+.0}ms\n",
            self.comparison.latency_overhead_ms
        ));

        md.push_str("\n## Detailed Results\n\n");

        if !self.baseline.results.is_empty() {
            md.push_str("### Baseline Results\n\n");
            md.push_str("| Case ID | Correct | Prompt Tokens | Latency |\n");
            md.push_str("|---------|---------|---------------|----------|\n");
            for result in &self.baseline.results {
                md.push_str(&format!(
                    "| {} | {} | {} | {}ms |\n",
                    result.case_id,
                    if result.correct { "✓" } else { "✗" },
                    result.prompt_tokens,
                    result.latency_ms
                ));
            }
        }

        if !self.open_memory.results.is_empty() {
            md.push_str("\n### open-memory Results\n\n");
            md.push_str("| Case ID | Correct | Prompt Tokens | Latency |\n");
            md.push_str("|---------|---------|---------------|----------|\n");
            for result in &self.open_memory.results {
                md.push_str(&format!(
                    "| {} | {} | {} | {}ms |\n",
                    result.case_id,
                    if result.correct { "✓" } else { "✗" },
                    result.prompt_tokens,
                    result.latency_ms
                ));
            }
        }

        md
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_summary_calculation() {
        let results = vec![
            CaseResult {
                case_id: "1".to_string(),
                expected_answer: "a".to_string(),
                actual_answer: "a".to_string(),
                correct: true,
                prompt_tokens: 100,
                completion_tokens: 10,
                latency_ms: 500,
                error: None,
            },
            CaseResult {
                case_id: "2".to_string(),
                expected_answer: "b".to_string(),
                actual_answer: "c".to_string(),
                correct: false,
                prompt_tokens: 200,
                completion_tokens: 20,
                latency_ms: 600,
                error: None,
            },
        ];

        let summary = BenchmarkReport::summarize(&results);

        assert_eq!(summary.total_cases, 2);
        assert_eq!(summary.correct, 1);
        assert_eq!(summary.accuracy, 50.0);
        assert_eq!(summary.total_prompt_tokens, 300);
        assert_eq!(summary.avg_latency_ms, 550.0);
    }

    #[test]
    fn test_comparison() {
        let baseline = BenchmarkSummary {
            total_cases: 10,
            correct: 8,
            accuracy: 80.0,
            total_prompt_tokens: 10000,
            total_completion_tokens: 1000,
            avg_prompt_tokens: 1000.0,
            avg_latency_ms: 500.0,
            errors: 0,
            results: vec![],
        };

        let open_memory = BenchmarkSummary {
            total_cases: 10,
            correct: 7,
            accuracy: 70.0,
            total_prompt_tokens: 3000,
            total_completion_tokens: 1000,
            avg_prompt_tokens: 300.0,
            avg_latency_ms: 550.0,
            errors: 0,
            results: vec![],
        };

        let comparison = BenchmarkReport::compare(&baseline, &open_memory);

        assert_eq!(comparison.accuracy_diff, -10.0);
        assert_eq!(comparison.token_reduction_percent, 70.0);
        assert_eq!(comparison.tokens_saved, 7000);
        assert_eq!(comparison.latency_overhead_ms, 50.0);
    }
}
