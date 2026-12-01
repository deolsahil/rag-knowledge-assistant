# RAG Knowledge Assistant

Ask questions about your own PDFs and text files and get answers with citations. A small ReAct-style agent decides when to search your documents (hybrid vector + keyword retrieval), list what is indexed, or fall back to a web search, then answers with numbered sources.

It runs as a FastAPI service with a single-file web dashboard, plus command-line tools for indexing and chatting.

## Features

- **Hybrid retrieval**: ChromaDB vector search and BM25 keyword search, merged with Reciprocal Rank Fusion (RRF). Each source shows which method found it.
- **Agent loop**: the LLM replies with a JSON tool call (`search_documents`, `list_documents`, `get_latest_upload`, `web_search`) or a final answer. Up to 5 steps per question. Any instruction-following chat model works; native function calling isn't required.
- **Citations**: every answer comes back with `S1`, `S2`, ... sources (file, page, snippet, retrieval method).
- **Streaming**: `/query/stream` sends server-sent events: tool status updates, answer tokens, then the sources.
- **Incremental indexing**: a SQLite registry stores file hashes, so only new or changed files get re-embedded.
- **Uploads**: upload from the dashboard or the API. Indexing runs in the background and you poll a job ID.
- **Web fallback**: DuckDuckGo search (via `ddgs`) when the documents don't have the answer.
- **Optional extras**: API-key auth, S3/MinIO copies of uploads, OpenTelemetry tracing (off by default; it records no prompt or document text unless you opt in).

## Architecture

```
            ┌──────────────── ingestion ────────────────┐
data/*.pdf, *.txt ─► load ─► chunk (500/100) ─► embed ─► ChromaDB (chroma_db/)
                                     └──────────────────► chunks.jsonl (chunk_store/) ─► BM25

            ┌──────────────── question ─────────────────┐
dashboard / CLI ─► FastAPI ─► agent loop ─► LLM (JSON tool call)
                                  │
                                  ├─ search_documents ─► vector top-5 + BM25 top-5 ─► RRF ─► top 10 chunks
                                  ├─ list_documents / get_latest_upload (SQLite registry)
                                  └─ web_search (DuckDuckGo)
                               ◄── answer + sources [S1..Sn]
```

| Module | Role |
|---|---|
| `src/rag_app/api.py` | FastAPI app: dashboard, `/query`, `/query/stream`, `/upload`, `/documents` |
| `src/rag_app/agent.py` | ReAct agent loop and tools |
| `src/rag_app/rag_pipeline.py` | Embeddings, vector + BM25 search, RRF fusion, citations |
| `src/rag_app/indexing.py` | Full and incremental indexing (`rag-index`) |
| `src/rag_app/registry.py` | SQLite registry of indexed files |
| `src/rag_app/cli.py` | Terminal chat (`rag-chat`) |
| `agent-dashboard.html` | The web UI, served at `/` |

`GUIDE.md` is a long beginner's guide to the concepts behind this project.

## Setup

Requires Python 3.11+ and an API key for an OpenAI-compatible LLM and embeddings endpoint. The defaults use NVIDIA's hosted models; you can get a free key at [build.nvidia.com](https://build.nvidia.com).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # add ,tracing for OpenTelemetry export
cp .env.example .env             # then set LLM_API_KEY (and EMBED_API_KEY)
```

Run every command from the project root: `data/`, `chroma_db/` and `chunk_store/` are relative paths.

### Environment variables

| Variable | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | required | Key for the chat model endpoint |
| `LLM_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Any chat model that can follow a JSON format |
| `LLM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | Any OpenAI-compatible base URL |
| `EMBED_MODEL` | `nvidia/nemotron-3.5-embed-1b` | Changing it means running a full `rag-index` again |
| `EMBED_BASE_URL` / `EMBED_API_KEY` | LLM values | Set these if embeddings use a different provider |
| `API_KEY` | unset | When set, every endpoint except `/` and `/health` needs an `X-API-Key` header |
| `S3_BUCKET`, `S3_ENDPOINT_URL`, `AWS_*` | unset | Also copy uploads to S3 or MinIO |
| `ORBIT_TRACING_ENABLED` | `0` | `1` exports OpenTelemetry traces to `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` |

Chunking and retrieval settings (chunk size, top-k, RRF constant) are constants in `src/rag_app/config.py`.

## Usage

### 1. Index documents

Put `.pdf` or `.txt` files in `data/`. The repo ships one sample file, `data/sample-notes.txt` (a made-up community garden handbook). Everything else you add to `data/` is gitignored.

```bash
rag-index                 # full rebuild
rag-index --incremental   # only new or changed files
rag-add path/to/file.pdf  # copy a file into data/ and index it
```

### 2. Run the API and dashboard

```bash
rag-serve --port 8000     # or: uvicorn rag_app.api:app --port 8000
```

Open http://localhost:8000. If `API_KEY` is set, the dashboard asks for it once and keeps it in your browser's localStorage. The key is never written into the HTML.

```bash
curl -s localhost:8000/health
curl -s -H "X-API-Key: $API_KEY" localhost:8000/documents
curl -s -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  localhost:8000/query -d '{"question": "How often is the compost turned?"}'
```

Example response (shortened):

```json
{
  "answer": "Bin two of the three-bin compost system is turned every second Sunday. Meat, dairy, and oily food are not allowed in any bin because they attract rats.",
  "sources": [{"citation_id": "S1", "source_file": "sample-notes.txt", "methods": ["keyword", "vector"], "snippet": "..."}],
  "tool_calls": [{"name": "search_documents", "args": {"query": "compost turned how often bins not allowed"}}]
}
```

| Endpoint | Description |
|---|---|
| `GET /` | Dashboard |
| `GET /health` | `{"status": "ok", "indexed": true}` |
| `POST /query` | `{"question": "...", "history": [...]}`, returns answer, sources, and tool calls |
| `POST /query/stream` | Same input, returns server-sent events |
| `POST /upload` | Multipart `file`, returns a `job_id` |
| `GET /jobs/{job_id}` | Upload and indexing status |
| `GET /documents` | Indexed files and chunk counts |
| `DELETE /documents/{file_name}` | Remove a file from the index and from `data/` |

### 3. Chat in the terminal

```bash
rag-chat
```

`/debug` shows tool calls, `/add <path>` indexes a file, and `exit` quits.

### Docker Compose (with MinIO)

```bash
docker compose up --build
```

This starts the API on port 8000, MinIO on port 9000 (console on 9001, login `minioadmin`/`minioadmin`, for local use only), and a one-shot job that creates the `rag-documents` bucket. `data/`, `chroma_db/` and `chunk_store/` are mounted from the host. Set `S3_BUCKET=rag-documents` and the MinIO keys in `.env` to turn on S3 copies.

## Tests

```bash
pytest
```

An offline smoke test chunks the sample doc, runs a BM25 search, checks the RRF ordering and citation output, and checks the agent's JSON parsing. It makes no API calls.

## Notes

- NVIDIA's embedder sometimes rejects a chunk at content screening (HTTP 422). Bibliographies full of names are a common trigger. When that happens, the indexer gives that one chunk a placeholder vector and logs a warning. The chunk can still be found through BM25.
- Hosted model IDs get retired. If `/query` starts failing with HTTP 410, pick a current model from `GET {LLM_BASE_URL}/models` and update `.env`.
