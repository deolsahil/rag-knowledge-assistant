import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from rag_app.config import DATA_DIR, SUPPORTED_EXTENSIONS, CHUNK_STORE_DIR, LATEST_UPLOAD_PATH
from rag_app.indexing import update_vector_store
from rag_app.registry import get_document

logger = logging.getLogger(__name__)


def sanitize_filename(filename: str) -> str:
    original_name = Path(filename).name
    cleaned_name = re.sub(r"[^A-Za-z0-9._ -]", "_", original_name).strip()

    if not cleaned_name:
        raise ValueError("File name is empty after sanitization.")

    return cleaned_name


def validate_supported_file(file_path: Path) -> None:
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type: {extension}. Supported: {supported}")


def get_unique_destination(filename: str) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    return DATA_DIR / safe_name  # overwrite if same name; update_vector_store handles re-indexing


def record_latest_upload(destination: Path) -> None:
    CHUNK_STORE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_file": destination.name,
        "path": str(destination),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    LATEST_UPLOAD_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rebuild_index_after_ingest(destination: Path) -> dict:
    """Incrementally update the index — only embeds the new file, skips unchanged files."""
    try:
        logger.info("Incrementally indexing after ingest of %s", destination.name)
        _, processed, skipped, errors = update_vector_store()
        logger.info("Index update: processed=%d skipped=%d errors=%d", processed, skipped, errors)

        if errors:
            raise RuntimeError(f"Indexing failed for {destination.name}")

        record_latest_upload(destination)

        doc_info = get_document(destination)
        chunk_count = doc_info["chunk_count"] if doc_info else None

        return {
            "status": "success",
            "saved_to": str(destination),
            "documents_indexed": 1,
            "chunks_indexed": chunk_count,
        }

    except Exception:
        if destination.exists():
            destination.unlink()
        raise


def ingest_local_file(source_file_path: str) -> dict:
    source_path = Path(source_file_path).expanduser().resolve()

    if not source_path.exists():
        raise FileNotFoundError(f"File does not exist: {source_path}")

    if not source_path.is_file():
        raise ValueError(f"Path is not a file: {source_path}")

    validate_supported_file(source_path)

    destination = get_unique_destination(source_path.name)
    if source_path.resolve() != destination.resolve():
        shutil.copy2(src=source_path, dst=destination)

    return rebuild_index_after_ingest(destination)
