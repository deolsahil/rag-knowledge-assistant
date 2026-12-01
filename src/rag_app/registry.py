import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from rag_app.config import REGISTRY_PATH


def _open_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(REGISTRY_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            file_path   TEXT PRIMARY KEY,
            file_name   TEXT NOT NULL,
            file_hash   TEXT NOT NULL,
            chunk_count INTEGER,
            embed_model TEXT,
            indexed_at  TEXT
        )
    """)
    conn.commit()
    return conn


def compute_hash(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def get_document(file_path: Path) -> dict | None:
    with _open_db() as conn:
        row = conn.execute(
            "SELECT file_path, file_name, file_hash, chunk_count, embed_model, indexed_at "
            "FROM documents WHERE file_path = ?",
            (str(file_path),),
        ).fetchone()
    if not row:
        return None
    keys = ("file_path", "file_name", "file_hash", "chunk_count", "embed_model", "indexed_at")
    return dict(zip(keys, row))


def is_up_to_date(file_path: Path, current_hash: str) -> bool:
    doc = get_document(file_path)
    return doc is not None and doc["file_hash"] == current_hash


def mark_indexed(file_path: Path, file_hash: str, chunk_count: int, embed_model: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _open_db() as conn:
        conn.execute(
            """
            INSERT INTO documents (file_path, file_name, file_hash, chunk_count, embed_model, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                file_name   = excluded.file_name,
                file_hash   = excluded.file_hash,
                chunk_count = excluded.chunk_count,
                embed_model = excluded.embed_model,
                indexed_at  = excluded.indexed_at
            """,
            (str(file_path), file_path.name, file_hash, chunk_count, embed_model, now),
        )


def remove_document(file_path: Path) -> None:
    with _open_db() as conn:
        conn.execute("DELETE FROM documents WHERE file_path = ?", (str(file_path),))


def list_documents() -> list[dict]:
    with _open_db() as conn:
        rows = conn.execute(
            "SELECT file_path, file_name, file_hash, chunk_count, embed_model, indexed_at "
            "FROM documents ORDER BY indexed_at DESC"
        ).fetchall()
    keys = ("file_path", "file_name", "file_hash", "chunk_count", "embed_model", "indexed_at")
    return [dict(zip(keys, row)) for row in rows]
