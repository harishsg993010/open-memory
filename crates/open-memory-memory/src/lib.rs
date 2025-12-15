//! open-memory-memory: Memory router with chunking, retrieval, and scoring
//!
//! This crate implements the infinite chat algorithm:
//! 1. Transcript + Chunking - Store turns and chunk into overlapping blocks
//! 2. Embed + Store - Generate embeddings and store in puffer
//! 3. Retrieve + Score - Hybrid search with recency-weighted scoring
//! 4. Hard Budget Packing - Pack chunks into context budget

pub mod chunker;
pub mod puffer;
pub mod retriever;
pub mod router;
pub mod store;

pub use chunker::Chunker;
pub use puffer::PufferClient;
pub use retriever::Retriever;
pub use router::MemoryRouter;
pub use store::SqliteStore;
