# open-memory

**OpenAI-compatible LLM Gateway with Infinite Context Memory**

open-memory is a production-grade Rust gateway that sits between your application and LLM providers, transparently extending effective context windows using retrieval-based memory.

## Features

- **OpenAI-compatible API** - Drop-in replacement for `/v1/chat/completions`
- **Infinite context** - Long conversations never overflow model limits
- **Hybrid retrieval** - Vector + BM25 search via puffer
- **Token efficient** - 50-90% reduction in token usage for long conversations
- **Multi-provider** - OpenAI, Anthropic, Groq, and custom providers
- **Streaming support** - Full SSE streaming compatibility
- **Session management** - Persistent conversation state in SQLite

## Architecture

```
┌─────────────────┐
│  Client (SDK)   │
└────────┬────────┘
         │ OpenAI API
         ▼
┌─────────────────────────────────────────────────────┐
│                   open-memory                        │
│  ┌──────────────────────────────────────────────┐   │
│  │              Memory Router                    │   │
│  │  ┌─────────┐  ┌──────────┐  ┌──────────┐    │   │
│  │  │ Chunker │→ │ Embedder │→ │ Retriever│    │   │
│  │  └─────────┘  └──────────┘  └──────────┘    │   │
│  └──────────────────────────────────────────────┘   │
│                        │                             │
│  ┌─────────────┐   ┌───┴───┐   ┌──────────────┐    │
│  │   SQLite    │   │puffer │   │   Gateway    │    │
│  │  (sessions) │   │(vector)│  │  (routing)   │    │
│  └─────────────┘   └───────┘   └──────┬───────┘    │
└─────────────────────────────────────────┼───────────┘
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    │                     │                     │
                    ▼                     ▼                     ▼
             ┌──────────┐          ┌───────────┐         ┌──────────┐
             │  OpenAI  │          │ Anthropic │         │   Groq   │
             └──────────┘          └───────────┘         └──────────┘
```

## Infinite Chat Algorithm

On every `/v1/chat/completions` request:

### Stage 1: Transcript + Chunking
- Store new turns in SQLite
- Chunk transcript into overlapping sentence-boundary blocks
- Target ~220 tokens per chunk, ~60 token overlap
- Only chunk new deltas (incremental, not full re-chunk)

### Stage 2: Embed + Store
- Generate UUID for each chunk
- Store chunk metadata in SQLite
- Generate embeddings via puffer's embedding API
- Insert vectors and text documents into puffer

### Stage 3: Retrieve + Score
When prompt approaches budget:
- Perform hybrid search (vector + BM25) in puffer
- Score each chunk:
  ```
  similarity = normalized_vector_similarity
  age_sec = now - timestamp
  recency = exp(-age_sec / TAU_SECONDS)
  score = ALPHA * similarity + (1-ALPHA) * recency
  ```
- Sort by combined score

### Stage 4: Hard Budget Packing
- Compute available budget:
  ```
  budget = model_window - system_tokens - tool_tokens - output_reserve
  ```
- Always include: system prompt, last N recent turns, current message
- Pack highest-scored chunks until budget exhausted
- Rebuild prompt and forward to upstream LLM

## Quick Start

### Prerequisites

1. **Rust** (stable, 1.75+)
2. **puffer** vector database running on port 8080

### Installation

```bash
# Clone the repository
cd open-memory

# Copy environment configuration
cp .env.example .env

# Edit .env with your settings
# At minimum, set OM_UPSTREAM_API_KEY

# Start puffer (in another terminal)
cd ../puffer-mvp
cargo run --release

# Start open-memory
./scripts/run_dev.sh
```

### Usage

open-memory is a drop-in replacement for OpenAI's API:

```python
from openai import OpenAI

# Point to open-memory instead of OpenAI
client = OpenAI(
    base_url="http://localhost:8081/v1",
    api_key="not-needed-locally"
)

# Use a session_id to enable memory
response = client.chat.completions.create(
    model="gpt-4.1",
    messages=[
        {"role": "user", "content": "Remember that my favorite color is blue."}
    ],
    extra_body={"session_id": "user-123-session"}
)

# Later in the same session, memory is automatically retrieved
response = client.chat.completions.create(
    model="gpt-4.1",
    messages=[
        {"role": "user", "content": "What is my favorite color?"}
    ],
    extra_body={"session_id": "user-123-session"}
)
# Response will correctly recall "blue" even after many intervening messages
```

### Streaming

```python
stream = client.chat.completions.create(
    model="gpt-4.1",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
    extra_body={"session_id": "story-session"}
)

for chunk in stream:
    print(chunk.choices[0].delta.content, end="")
```

### Bypass Memory

For requests where memory isn't needed:

```python
response = client.chat.completions.create(
    model="gpt-4.1",
    messages=[{"role": "user", "content": "What is 2+2?"}],
    extra_body={"bypass_memory": True}
)
```

## Configuration

All configuration is via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OM_BIND` | `0.0.0.0:8081` | Server bind address |
| `OM_DATABASE` | `./data/open_memory.sqlite` | SQLite database path |
| `PUFFER_BASE_URL` | `http://localhost:8080` | Puffer server URL |
| `PUFFER_COLLECTION` | `transcript_chunks` | Collection name |
| `PUFFER_DIMENSION` | `512` | Vector dimension |
| `OM_PROVIDER` | `openai` | Default provider |
| `OM_UPSTREAM_BASE_URL` | `https://api.openai.com/v1` | Upstream API URL |
| `OM_UPSTREAM_API_KEY` | - | API key for upstream |
| `OM_MAX_CONTEXT_TOKENS` | `128000` | Model context limit |
| `OM_RESERVE_OUTPUT_TOKENS` | `2048` | Reserved for output |
| `OM_RECENT_TURNS` | `4` | Always-included recent turns |
| `OM_CHUNK_TARGET_TOKENS` | `220` | Target chunk size |
| `OM_CHUNK_OVERLAP_TOKENS` | `60` | Chunk overlap |
| `OM_RETRIEVE_TOPK` | `200` | Candidates to retrieve |
| `OM_PACK_TOPK` | `30` | Chunks to pack |
| `OM_ALPHA` | `0.75` | Similarity weight (0-1) |
| `OM_TAU_SECONDS` | `10800` | Recency decay (3 hours) |

## API Reference

### Chat Completions

```
POST /v1/chat/completions
```

OpenAI-compatible chat completions with memory extension.

**Additional fields:**
- `session_id` (string): Session identifier for memory tracking
- `tenant_id` (string): Multi-tenant identifier
- `bypass_memory` (boolean): Skip memory processing

### Health Check

```
GET /healthz
```

Returns server and puffer health status.

### Session Info

```
GET /v1/sessions/{session_id}
```

Get session metadata.

### Session History

```
GET /v1/sessions/{session_id}/history?limit=100
```

Get conversation history for a session.

## Project Structure

```
open-memory/
├── Cargo.toml              # Workspace configuration
├── .env.example            # Environment template
├── README.md               # This file
├── crates/
│   ├── open-memory-core/   # Types, config, errors, tokens
│   ├── open-memory-gateway/# LLM provider routing
│   ├── open-memory-memory/ # Chunking, retrieval, scoring
│   ├── open-memory-server/ # HTTP server (axum)
│   └── open-memory-bench/  # NoLiMa benchmark suite
├── migrations/
│   └── 001_init.sql        # SQLite schema
└── scripts/
    ├── run_dev.sh          # Development server
    └── run_bench_nolima.sh # Benchmark runner
```

## Benchmarking (NoLiMa)

Run the NoLiMa benchmark to compare baseline vs open-memory:

```bash
# Using synthetic dataset
./scripts/run_bench_nolima.sh

# Using custom dataset
./scripts/run_bench_nolima.sh path/to/nolima.json results.md

# Configuration
export RUN_BASELINE=true
export RUN_OPEN_MEMORY=true
export MODEL=gpt-4.1
export OPENAI_API_KEY=sk-...
```

### Expected Results

| Metric | Baseline | open-memory |
|--------|----------|-------------|
| Accuracy | ~95% | ~90-95% |
| Token Usage | 100% | 10-50% |
| Latency Overhead | 0ms | +50-200ms |

## Development

### Building

```bash
cargo build --release
```

### Testing

```bash
cargo test --workspace
```

### Running Individual Crates

```bash
# Server
cargo run --package open-memory-server

# Benchmark
cargo run --package open-memory-bench
```

## Provider Support

### OpenAI
```bash
OM_PROVIDER=openai
OM_UPSTREAM_BASE_URL=https://api.openai.com/v1
OM_UPSTREAM_API_KEY=sk-...
```

### Anthropic
```bash
OM_PROVIDER=anthropic
OM_UPSTREAM_BASE_URL=https://api.anthropic.com/v1
OM_UPSTREAM_API_KEY=sk-ant-...
```

### Groq
```bash
OM_PROVIDER=groq
OM_UPSTREAM_BASE_URL=https://api.groq.com/openai/v1
OM_UPSTREAM_API_KEY=gsk_...
```

### Custom (OpenAI-compatible)
```bash
OM_PROVIDER=custom
OM_UPSTREAM_BASE_URL=http://localhost:11434/v1
OM_UPSTREAM_API_KEY=optional
```

## How It Works

### Memory vs. No Memory

**Without open-memory (naive replay):**
```
Turn 1: 1,000 tokens → Send 1,000 tokens
Turn 2: 1,000 tokens → Send 2,000 tokens
Turn 3: 1,000 tokens → Send 3,000 tokens
...
Turn 100: 1,000 tokens → Send 100,000 tokens (or context overflow!)
```

**With open-memory:**
```
Turn 1: 1,000 tokens → Store + Send 1,000 tokens
Turn 2: 1,000 tokens → Store + Send 2,000 tokens
...
Turn 50: Context approaching limit
         → Retrieve relevant 5,000 tokens
         → Send: system + retrieved + recent = ~10,000 tokens
...
Turn 100: Still working within budget!
```

### Scoring Formula

The retrieval scoring balances semantic relevance with temporal recency:

```
score = α × similarity + (1-α) × recency

where:
- similarity ∈ [0,1] from hybrid search
- recency = exp(-age_seconds / τ)
- α = 0.75 (default, favors similarity)
- τ = 10800 seconds (3-hour half-life)
```

## Troubleshooting

### "Puffer health check failed"
Ensure puffer is running on the configured URL:
```bash
curl http://localhost:8080/healthz
```

### "Token budget exceeded"
Increase `OM_MAX_CONTEXT_TOKENS` or decrease `OM_RESERVE_OUTPUT_TOKENS`.

### High latency
- Reduce `OM_RETRIEVE_TOPK` for faster retrieval
- Ensure puffer has sufficient resources
- Check network latency to puffer

### Poor retrieval quality
- Increase `OM_RETRIEVE_TOPK` for more candidates
- Adjust `OM_ALPHA` (higher = more semantic, lower = more recent)
- Decrease `OM_TAU_SECONDS` if recent context is more important

## License

MIT OR Apache-2.0
