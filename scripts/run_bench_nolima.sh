#!/bin/bash
# NoLiMa benchmark runner script

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Load .env if it exists
if [ -f .env ]; then
    echo "Loading .env file..."
    export $(grep -v '^#' .env | xargs)
fi

# Configuration
export OM_URL="${OM_URL:-http://localhost:8081}"
export BASELINE_URL="${BASELINE_URL:-https://api.openai.com/v1}"
export MODEL="${MODEL:-gpt-4.1}"
export TIMEOUT="${TIMEOUT:-120}"

# Options
DATASET_PATH="${1:-}"
OUTPUT_PATH="${2:-benchmark_results.md}"
export OUTPUT_JSON="${OUTPUT_JSON:-benchmark_results.json}"

# Modes
export RUN_BASELINE="${RUN_BASELINE:-true}"
export RUN_OPEN_MEMORY="${RUN_OPEN_MEMORY:-true}"

echo "============================================"
echo "NoLiMa Benchmark Suite"
echo "============================================"
echo "open-memory URL:  $OM_URL"
echo "Baseline URL:     $BASELINE_URL"
echo "Model:            $MODEL"
echo "Dataset:          ${DATASET_PATH:-synthetic}"
echo "Output:           $OUTPUT_PATH"
echo "Run Baseline:     $RUN_BASELINE"
echo "Run open-memory:  $RUN_OPEN_MEMORY"
echo "============================================"
echo ""

# Check prerequisites
if [ -z "$OPENAI_API_KEY" ] && [ "$RUN_BASELINE" = "true" ]; then
    echo "WARNING: OPENAI_API_KEY not set, baseline tests may fail"
fi

# Check if open-memory is running
if [ "$RUN_OPEN_MEMORY" = "true" ]; then
    if ! curl -s "${OM_URL}/healthz" > /dev/null 2>&1; then
        echo "WARNING: open-memory does not appear to be running at $OM_URL"
        echo "Please start it first: ./scripts/run_dev.sh"
        echo ""
    fi
fi

# Build benchmark tool
echo "Building benchmark tool..."
cargo build --release --package open-memory-bench

echo ""
echo "Running benchmark..."
echo ""

# Run benchmark
if [ -n "$DATASET_PATH" ]; then
    cargo run --release --package open-memory-bench -- "$DATASET_PATH" "$OUTPUT_PATH"
else
    cargo run --release --package open-memory-bench -- "" "$OUTPUT_PATH"
fi

echo ""
echo "============================================"
echo "Benchmark complete!"
echo "Results saved to: $OUTPUT_PATH"
if [ -n "$OUTPUT_JSON" ]; then
    echo "JSON results:     $OUTPUT_JSON"
fi
echo "============================================"
