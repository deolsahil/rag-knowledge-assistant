import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from rag_app.agent import run_agent, run_agent_stream
from rag_app.config import API_KEY
from rag_app.file_ingest import ingest_local_file
from rag_app.indexing import _rebuild_chunk_store
from rag_app.rag_pipeline import create_keyword_index, create_llm, create_vector_store
from rag_app.registry import list_documents, remove_document
from rag_app.storage import save_upload
from rag_app.orbit_tracing import initialize as orbit_initialize, shutdown as orbit_shutdown, traced_stream

logger = logging.getLogger("rag_api")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_UI_FILE = Path(__file__).resolve().parent.parent.parent / "agent-dashboard.html"

state: dict = {}
jobs: dict = {}  # ponytail: in-memory job store, use Redis if you need persistence across restarts


def _auth(key: str = Depends(_api_key_header)):
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=logging.INFO,
        format='{"time": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "msg": %(message)s}',
    )
    orbit_initialize(app_id="rag-knowledge-assistant")
    state["llm"] = create_llm()
    try:
        state["vector_store"] = create_vector_store()
        state["keyword_index"] = create_keyword_index()
    except FileNotFoundError:
        state["vector_store"] = None
        state["keyword_index"] = None
    try:
        yield
    finally:
        orbit_shutdown()


app = FastAPI(title="RAG API", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    ms = round((time.monotonic() - start) * 1000)
    logger.info('{"method": "%s", "path": "%s", "status": %d, "ms": %d}',
                request.method, request.url.path, response.status_code, ms)
    return response


# ── UI ───────────────────────────────────────────────────────────────────────

@app.get("/")
def ui():
    return FileResponse(_UI_FILE, headers={"Cache-Control": "no-store"})


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "indexed": state.get("vector_store") is not None}


# ── Documents ─────────────────────────────────────────────────────────────────

@app.get("/documents", dependencies=[Depends(_auth)])
def documents():
    return list_documents()


@app.delete("/documents/{file_name}", dependencies=[Depends(_auth)])
def delete_document(file_name: str):
    docs = list_documents()
    doc = next((d for d in docs if d["file_name"] == file_name), None)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found in registry")

    # Remove from ChromaDB
    if state.get("vector_store"):
        state["vector_store"].delete(where={"source_file": {"$eq": file_name}})

    # Remove from registry and disk
    remove_document(Path(doc["file_path"]))
    Path(doc["file_path"]).unlink(missing_ok=True)

    # Rebuild chunk store and reload keyword index
    remaining = [Path(d["file_path"]) for d in list_documents()]
    _rebuild_chunk_store([f for f in remaining if f.exists()])
    try:
        state["keyword_index"] = create_keyword_index()
    except FileNotFoundError:
        state["keyword_index"] = None

    logger.info('"deleted": "%s"', file_name)
    return {"deleted": file_name}


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/query", dependencies=[Depends(_auth)])
def query(req: QueryRequest):
    if state.get("vector_store") is None:
        raise HTTPException(status_code=503, detail="No documents indexed yet. Upload a file first.")
    result = run_agent(state["llm"], state["vector_store"], state["keyword_index"], req.question, req.history)
    logger.info('"query": "%s", "tools": %s', req.question[:80], [t["name"] for t in result["tool_calls"]])
    return result


@app.post("/query/stream", dependencies=[Depends(_auth)])
def query_stream(req: QueryRequest):
    if state.get("vector_store") is None:
        raise HTTPException(status_code=503, detail="No documents indexed yet. Upload a file first.")
    return StreamingResponse(
        traced_stream(
            run_agent_stream(state["llm"], state["vector_store"], state["keyword_index"], req.question, req.history),
            req.question,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Upload ────────────────────────────────────────────────────────────────────

def _do_index(job_id: str, tmp_path: str, filename: str):
    jobs[job_id]["status"] = "indexing"
    try:
        saved_path = save_upload(Path(tmp_path), filename)
        result = ingest_local_file(saved_path)
        state["vector_store"] = create_vector_store()
        state["keyword_index"] = create_keyword_index()
        jobs[job_id] = {"status": "done", **result}
        logger.info('"upload_done": "%s", "chunks": %s', filename, result.get("chunks_indexed"))
    except Exception as e:
        jobs[job_id] = {"status": "failed", "error": str(e)}
        logger.error('"upload_failed": "%s", "error": "%s"', filename, e)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/upload", dependencies=[Depends(_auth)])
def upload(file: UploadFile, background_tasks: BackgroundTasks):
    suffix = Path(file.filename).suffix if file.filename else ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    job_id = str(uuid4())
    jobs[job_id] = {"status": "queued", "file": file.filename}
    background_tasks.add_task(_do_index, job_id, tmp_path, file.filename or "upload")
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}", dependencies=[Depends(_auth)])
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def serve():
    """Entry point for `rag-serve`. Run from the project root (data/ and chroma_db/ are relative)."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Start the RAG API and dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("rag_app.api:app", host=args.host, port=args.port)
