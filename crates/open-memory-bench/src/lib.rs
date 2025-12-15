//! open-memory-bench: NoLiMa benchmark suite for open-memory
//!
//! This crate provides benchmarking tools to evaluate open-memory's
//! performance on the NoLiMa long-context benchmark.
//!
//! NoLiMa (No Limits on Long-Context) tests:
//! - Accuracy on long-context retrieval tasks
//! - Token usage efficiency
//! - Latency overhead

pub mod benchmark;
pub mod nolima;
pub mod report;

pub use benchmark::{BenchmarkConfig, BenchmarkRunner};
pub use nolima::NoLiMaDataset;
pub use report::BenchmarkReport;
