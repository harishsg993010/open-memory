//! open-memory benchmark CLI

use anyhow::Result;
use open_memory_bench::{BenchmarkConfig, BenchmarkRunner, NoLiMaDataset};
use std::env;
use std::path::PathBuf;
use tracing::info;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize tracing
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| "open_memory_bench=info".into()))
        .with(fmt::layer())
        .init();

    // Parse arguments
    let args: Vec<String> = env::args().collect();

    let dataset_path = args.get(1).map(PathBuf::from);
    let output_path = args.get(2).map(PathBuf::from);

    // Load configuration from environment
    let config = BenchmarkConfig {
        open_memory_url: env::var("OM_URL").unwrap_or_else(|_| "http://localhost:8081".to_string()),
        baseline_url: env::var("BASELINE_URL")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
        api_key: env::var("OPENAI_API_KEY").unwrap_or_default(),
        model: env::var("MODEL").unwrap_or_else(|_| "claude-sonnet-4-20250514".to_string()),
        timeout_seconds: env::var("TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(120),
        run_baseline: env::var("RUN_BASELINE")
            .map(|s| s == "true" || s == "1")
            .unwrap_or(false),
        run_open_memory: env::var("RUN_OPEN_MEMORY")
            .map(|s| s != "false" && s != "0")
            .unwrap_or(true),
        max_concurrent: 5,
    };

    // Load or create dataset
    let dataset = if let Some(path) = dataset_path {
        info!(path = %path.display(), "Loading NoLiMa dataset");
        NoLiMaDataset::from_file(path)?
    } else {
        info!("Using synthetic dataset");
        NoLiMaDataset::synthetic(10)
    };

    info!(
        cases = dataset.len(),
        tokens_estimate = dataset.estimate_total_tokens(),
        "Dataset loaded"
    );

    // Check configuration
    if config.run_baseline && config.api_key.is_empty() {
        eprintln!("Warning: OPENAI_API_KEY not set, baseline tests may fail");
    }

    // Run benchmark
    let runner = BenchmarkRunner::new(config)?;
    let report = runner.run(&dataset).await?;

    // Output report
    let markdown = report.to_markdown();
    println!("\n{}", markdown);

    // Save to file if specified
    if let Some(path) = output_path {
        std::fs::write(&path, &markdown)?;
        info!(path = %path.display(), "Report saved");
    }

    // Also output JSON for programmatic use
    let json = serde_json::to_string_pretty(&report)?;
    if let Ok(json_path) = env::var("OUTPUT_JSON") {
        std::fs::write(&json_path, &json)?;
        info!(path = %json_path, "JSON report saved");
    }

    Ok(())
}
