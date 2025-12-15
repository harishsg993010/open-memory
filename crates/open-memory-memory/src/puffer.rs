//! Puffer vector database client

use open_memory_core::{Chunk, ChunkId, ChunkPayload, Error, PufferConfig, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, info, instrument, warn};

/// Sanitize text for BM25 query parser
/// Removes special characters that break tantivy's query parser
fn sanitize_bm25_query(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for c in text.chars() {
        // Only keep alphanumeric and spaces (replace ALL other chars including newlines)
        if c.is_alphanumeric() {
            result.push(c);
        } else {
            // Replace all non-alphanumeric with space
            result.push(' ');
        }
    }
    // Collapse multiple spaces
    let mut prev_space = false;
    let collapsed: String = result
        .chars()
        .filter(|&c| {
            let is_space = c == ' ';
            let keep = !is_space || !prev_space;
            prev_space = is_space;
            keep
        })
        .collect();
    collapsed.trim().to_string()
}

/// Puffer REST API client
pub struct PufferClient {
    client: Client,
    config: PufferConfig,
}

// === Request/Response Types ===

#[derive(Debug, Serialize)]
struct CreateCollectionRequest {
    name: String,
    dimension: usize,
    metric: String,
}

#[derive(Debug, Serialize)]
struct InsertPointsRequest {
    points: Vec<Point>,
}

#[derive(Debug, Serialize)]
struct Point {
    id: String,
    vector: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct VectorSearchRequest {
    vector: Vec<f32>,
    top_k: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    nprobe: Option<usize>,
    include_payload: bool,
}

#[derive(Debug, Serialize)]
struct TextDocumentsRequest {
    documents: Vec<TextDocument>,
}

#[derive(Debug, Serialize)]
struct TextDocument {
    vector_id: String,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct HybridSearchRequest {
    text_query: String,
    vector: Vec<f32>,
    top_k: usize,
    lambda: f32,
    fusion_method: String,
    candidates_per_source: usize,
    include_payload: bool,
}

#[derive(Debug, Serialize)]
struct EmbedRequest {
    texts: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
    dimension: usize,
    count: usize,
}

#[derive(Debug, Deserialize)]
struct SearchResponse {
    results: Vec<SearchResult>,
}

#[derive(Debug, Deserialize)]
pub struct SearchResult {
    pub id: String,
    #[serde(default)]
    pub distance: f32,
    #[serde(default)]
    pub score: f32,
    #[serde(default)]
    pub text_score: Option<f32>,
    #[serde(default)]
    pub vector_score: Option<f32>,
    #[serde(default)]
    pub payload: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HealthResponse {
    status: String,
}

#[derive(Debug, Deserialize)]
struct CollectionInfo {
    name: String,
    dimension: usize,
    metric: String,
}

impl PufferClient {
    /// Create a new Puffer client
    pub fn new(config: PufferConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| Error::Puffer(format!("Failed to create HTTP client: {}", e)))?;

        Ok(PufferClient { client, config })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.config.base_url.trim_end_matches('/'), path)
    }

    /// Check if puffer is healthy
    #[instrument(skip(self))]
    pub async fn health_check(&self) -> Result<bool> {
        let response = self
            .client
            .get(&self.url("/healthz"))
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Health check failed: {}", e)))?;

        if response.status().is_success() {
            let health: HealthResponse = response
                .json()
                .await
                .map_err(|e| Error::Puffer(format!("Failed to parse health response: {}", e)))?;
            Ok(health.status == "ok")
        } else {
            Ok(false)
        }
    }

    /// Create a collection if it doesn't exist
    #[instrument(skip(self))]
    pub async fn ensure_collection(&self) -> Result<()> {
        // First check if collection exists
        let response = self
            .client
            .get(&self.url("/v1/collections"))
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to list collections: {}", e)))?;

        if response.status().is_success() {
            let collections: Vec<CollectionInfo> = response
                .json()
                .await
                .map_err(|e| Error::Puffer(format!("Failed to parse collections: {}", e)))?;

            if collections.iter().any(|c| c.name == self.config.collection) {
                debug!(collection = %self.config.collection, "Collection already exists");
                return Ok(());
            }
        }

        // Create the collection
        info!(
            collection = %self.config.collection,
            dimension = self.config.dimension,
            metric = %self.config.metric,
            "Creating puffer collection"
        );

        let request = CreateCollectionRequest {
            name: self.config.collection.clone(),
            dimension: self.config.dimension,
            metric: self.config.metric.clone(),
        };

        let response = self
            .client
            .post(&self.url("/v1/collections"))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to create collection: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Puffer(format!("Failed to create collection: {}", body)));
        }

        Ok(())
    }

    /// Generate embeddings for texts
    #[instrument(skip(self, texts), fields(text_count = texts.len()))]
    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let request = EmbedRequest {
            texts: texts.to_vec(),
        };

        let response = self
            .client
            .post(&self.url("/v1/embeddings/embed"))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Embedding request failed: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Puffer(format!("Embedding failed: {}", body)));
        }

        let embed_response: EmbedResponse = response
            .json()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to parse embedding response: {}", e)))?;

        debug!(
            count = embed_response.count,
            dimension = embed_response.dimension,
            "Generated embeddings"
        );

        Ok(embed_response.embeddings)
    }

    /// Insert chunks with their embeddings
    #[instrument(skip(self, chunks, embeddings), fields(chunk_count = chunks.len()))]
    pub async fn insert_chunks(&self, chunks: &[Chunk], embeddings: &[Vec<f32>]) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }

        if chunks.len() != embeddings.len() {
            return Err(Error::Puffer(
                "Chunk and embedding count mismatch".to_string(),
            ));
        }

        // Insert vectors
        let points: Vec<Point> = chunks
            .iter()
            .zip(embeddings.iter())
            .map(|(chunk, embedding)| {
                let payload = ChunkPayload::from(chunk);
                Point {
                    id: chunk.chunk_id.0.clone(),
                    vector: embedding.clone(),
                    payload: Some(serde_json::to_value(&payload).unwrap()),
                }
            })
            .collect();

        let request = InsertPointsRequest { points };

        let response = self
            .client
            .post(&self.url(&format!("/v1/collections/{}/points", self.config.collection)))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to insert points: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Puffer(format!("Failed to insert points: {}", body)));
        }

        // Insert text documents for BM25 search
        let documents: Vec<TextDocument> = chunks
            .iter()
            .map(|chunk| TextDocument {
                vector_id: chunk.chunk_id.0.clone(),
                text: chunk.text.clone(),
                title: None,
                tags: Some(vec![chunk.session_id.0.clone()]),
            })
            .collect();

        let request = TextDocumentsRequest { documents };

        let response = self
            .client
            .post(&self.url(&format!(
                "/v1/collections/{}/text-documents",
                self.config.collection
            )))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to insert text documents: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            warn!("Failed to insert text documents (non-fatal): {}", body);
        }

        // Flush vector index to make chunks immediately searchable
        let flush_response = self
            .client
            .post(&self.url(&format!("/v1/collections/{}/flush", self.config.collection)))
            .send()
            .await;
        if let Err(e) = flush_response {
            warn!("Failed to flush collection: {}", e);
        }

        debug!(chunk_count = chunks.len(), "Inserted chunks into puffer");
        Ok(())
    }

    /// Perform hybrid search (vector + BM25)
    #[instrument(skip(self, query_embedding))]
    pub async fn hybrid_search(
        &self,
        text_query: &str,
        query_embedding: &[f32],
        top_k: usize,
        lambda: f32,
    ) -> Result<Vec<SearchResult>> {
        // Sanitize query text to avoid BM25 parser errors
        let sanitized_query = sanitize_bm25_query(text_query);

        let request = HybridSearchRequest {
            text_query: sanitized_query,
            vector: query_embedding.to_vec(),
            top_k,
            lambda,
            fusion_method: "rrf".to_string(),
            candidates_per_source: 100,
            include_payload: true,
        };

        let response = self
            .client
            .post(&self.url(&format!(
                "/v1/collections/{}/hybrid-search",
                self.config.collection
            )))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Hybrid search failed: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Puffer(format!("Hybrid search failed: {}", body)));
        }

        let search_response: SearchResponse = response
            .json()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to parse search response: {}", e)))?;

        debug!(result_count = search_response.results.len(), "Hybrid search completed");
        Ok(search_response.results)
    }

    /// Perform vector-only search
    #[instrument(skip(self, query_embedding))]
    pub async fn vector_search(
        &self,
        query_embedding: &[f32],
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        let request = VectorSearchRequest {
            vector: query_embedding.to_vec(),
            top_k,
            nprobe: Some(16),
            include_payload: true,
        };

        let response = self
            .client
            .post(&self.url(&format!(
                "/v1/collections/{}/search",
                self.config.collection
            )))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::Puffer(format!("Vector search failed: {}", e)))?;

        if !response.status().is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Puffer(format!("Vector search failed: {}", body)));
        }

        let search_response: SearchResponse = response
            .json()
            .await
            .map_err(|e| Error::Puffer(format!("Failed to parse search response: {}", e)))?;

        debug!(result_count = search_response.results.len(), "Vector search completed");
        Ok(search_response.results)
    }

    /// Get collection name
    pub fn collection(&self) -> &str {
        &self.config.collection
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_construction() {
        let config = PufferConfig {
            base_url: "http://localhost:8080".to_string(),
            collection: "test".to_string(),
            dimension: 512,
            metric: "cosine".to_string(),
        };
        let client = PufferClient::new(config).unwrap();

        assert_eq!(client.url("/healthz"), "http://localhost:8080/healthz");
        assert_eq!(
            client.url("/v1/collections"),
            "http://localhost:8080/v1/collections"
        );
    }

    #[test]
    fn test_url_trailing_slash() {
        let config = PufferConfig {
            base_url: "http://localhost:8080/".to_string(),
            collection: "test".to_string(),
            dimension: 512,
            metric: "cosine".to_string(),
        };
        let client = PufferClient::new(config).unwrap();

        assert_eq!(client.url("/healthz"), "http://localhost:8080/healthz");
    }
}
