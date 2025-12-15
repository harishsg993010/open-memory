//! NoLiMa dataset loader and utilities

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A single NoLiMa test case
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoLiMaCase {
    /// Unique identifier
    pub id: String,
    /// The full context document
    pub context: String,
    /// The question to answer
    pub question: String,
    /// Expected answer
    pub answer: String,
    /// Position of relevant information in context (0-1 normalized)
    #[serde(default)]
    pub needle_position: f32,
    /// Category of the test
    #[serde(default)]
    pub category: String,
}

/// NoLiMa dataset
#[derive(Debug, Clone)]
pub struct NoLiMaDataset {
    pub cases: Vec<NoLiMaCase>,
    pub name: String,
}

impl NoLiMaDataset {
    /// Load dataset from JSON file
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read file: {}", path.display()))?;

        let cases: Vec<NoLiMaCase> = serde_json::from_str(&content)
            .with_context(|| "Failed to parse NoLiMa dataset")?;

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        Ok(NoLiMaDataset { cases, name })
    }

    /// Create a synthetic dataset for testing
    pub fn synthetic(num_cases: usize) -> Self {
        let cases: Vec<NoLiMaCase> = (0..num_cases)
            .map(|i| {
                let needle_position = (i as f32) / (num_cases as f32);
                let context = Self::generate_synthetic_context(i, needle_position);

                NoLiMaCase {
                    id: format!("synthetic-{}", i),
                    context,
                    question: format!("What is the secret code number {}?", i),
                    answer: format!("SECRET_{}", i * 42),
                    needle_position,
                    category: "synthetic".to_string(),
                }
            })
            .collect();

        NoLiMaDataset {
            cases,
            name: "synthetic".to_string(),
        }
    }

    /// Generate synthetic context with a needle at the specified position
    fn generate_synthetic_context(case_id: usize, position: f32) -> String {
        let num_paragraphs = 100;
        let needle_paragraph = (position * num_paragraphs as f32) as usize;

        let mut paragraphs: Vec<String> = (0..num_paragraphs)
            .map(|i| {
                format!(
                    "This is paragraph {} of the document. It contains various information about \
                     topics like technology, science, and general knowledge. The text is designed \
                     to be realistic but not contain any specific information that would be useful \
                     for answering the question.",
                    i
                )
            })
            .collect();

        // Insert the needle
        paragraphs[needle_paragraph] = format!(
            "IMPORTANT: The secret code for case {} is SECRET_{}. This is the answer \
             to the question about the secret code.",
            case_id,
            case_id * 42
        );

        paragraphs.join("\n\n")
    }

    /// Get total token estimate for all contexts
    pub fn estimate_total_tokens(&self) -> usize {
        // Rough estimate: 4 characters per token
        self.cases.iter().map(|c| c.context.len() / 4).sum()
    }

    /// Get case by ID
    pub fn get_case(&self, id: &str) -> Option<&NoLiMaCase> {
        self.cases.iter().find(|c| c.id == id)
    }

    /// Number of cases
    pub fn len(&self) -> usize {
        self.cases.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_synthetic_dataset() {
        let dataset = NoLiMaDataset::synthetic(10);
        assert_eq!(dataset.len(), 10);

        for case in &dataset.cases {
            assert!(case.context.contains(&case.answer));
        }
    }

    #[test]
    fn test_needle_positions() {
        let dataset = NoLiMaDataset::synthetic(5);

        // Needle positions should be distributed
        let positions: Vec<f32> = dataset.cases.iter().map(|c| c.needle_position).collect();
        assert!(positions[0] < positions[4]);
    }
}
