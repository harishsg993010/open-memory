#!/bin/bash
# Development server startup script

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Load .env if it exists
if [ -f .env ]; then
    echo "Loading .env file..."
    export $(grep -v '^#' .env | xargs)
fi

# Set defaults if not provided
export OM_BIND="${OM_BIND:-0.0.0.0:8081}"
export OM_DATABASE="${OM_DATABASE:-./data/open_memory.sqlite}"
export PUFFER_BASE_URL="${PUFFER_BASE_URL:-http://localhost:8080}"
export RUST_LOG="${RUST_LOG:-open_memory=debug,tower_http=debug}"

# Create data directory
mkdir -p "$(dirname "$OM_DATABASE")"

echo "============================================"
echo "open-memory Development Server"
echo "============================================"
echo "Bind:       $OM_BIND"
echo "Database:   $OM_DATABASE"
echo "Puffer:     $PUFFER_BASE_URL"
echo "Provider:   ${OM_PROVIDER:-openai}"
echo "============================================"
echo ""

# Check if puffer is running
if ! curl -s "${PUFFER_BASE_URL}/healthz" > /dev/null 2>&1; then
    echo "WARNING: Puffer does not appear to be running at $PUFFER_BASE_URL"
    echo "Please start puffer first: cd ../puffer-mvp && cargo run --release"
    echo ""
fi

# Build and run
echo "Building open-memory..."
cargo build --package open-memory-server

echo ""
echo "Starting server..."
cargo run --package open-memory-server
