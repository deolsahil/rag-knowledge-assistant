import argparse
import json
import logging
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import (
    DATA_DIR,
    CHROMA_PATH,
    CHUNK_STORE_DIR,
    CHUNK_STORE_PATH,
    COLLECTION_NAME,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SUPPORTED_EXTENSIONS,
)
from rag_app.rag_pipeline import create_embedding_model
from rag_app.registry import (
    compute_hash,
    get_document,
    is_up_to_date,
    list_documents,
    mark_indexed,
    remove_document,
)

logger = logging.getLogger(__name__)


def find_supported_files() -> list[Path]:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Could not find data directory: {DATA_DIR}")

    supported_files = sorted(
        f for f in DATA_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not supported_files:
        raise FileNotFoundError(
            f"No supported files found in {DATA_DIR}. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    return supported_files


def _text_encoding(file_path: Path) -> str:
    try:
        file_path.read_text(encoding="utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def create_loader(file_path: Path):
    ext = file_path.suffix.lower()
    if ext == ".txt":
        # UTF-8 first, Latin-1 fallback (decodes any bytes) instead of TextLoader's chardet autodetect.
        return TextLoader(str(file_path), encoding=_text_encoding(file_path))
    if ext == ".pdf":
        return PyPDFLoader(str(file_path))
    raise ValueError(f"Unsupported file type: {file_path}")


def clean_metadata(metadata: dict) -> dict:
    return {
        k: ("unknown" if v is None else v if isinstance(v, (str, int, float, bool)) else str(v))
        for k, v in metadata.items()
    }


def split_documents(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata = clean_metadata(chunk.metadata)
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["chunk_id"] = f"chunk_{index:06d}"
        chunk.metadata["source_file"] = Path(source).name if source != "unknown" else "unknown"
    return chunks


def save_chunks_to_jsonl(chunks: list) -> None:
    CHUNK_STORE_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNK_STORE_PATH.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(
                json.dumps(
                    {"page_content": chunk.page_content, "metadata": chunk.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )


def _open_store(embedding_model: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=embedding_model,
    )


def _rebuild_chunk_store(files: list[Path]) -> list:
    """Rebuild chunk JSONL from disk — CPU only, no API calls."""
    all_chunks = []
    for file_path in files:
        try:
            loader = create_loader(file_path)
            documents = loader.load()
            chunks = split_documents(documents)
            all_chunks.extend(chunks)
        except Exception as exc:
            logger.warning("Skipping %s during chunk store rebuild: %s", file_path.name, exc)
    save_chunks_to_jsonl(all_chunks)
    return all_chunks


def _index_file(file_path: Path, vector_store: Chroma) -> int:
    """Embed and store one file. Returns the number of chunks created."""
    logger.info("Indexing %s", file_path.name)
    loader = create_loader(file_path)
    documents = loader.load()
    chunks = split_documents(documents)
    if chunks:
        vector_store.add_documents(chunks)
    logger.info("  %d chunks stored", len(chunks))
    return len(chunks)


# ─── Public API ────────────────────────────────────────────────────────────────

def build_vector_store(reset: bool = True):
    """Full rebuild — wipes Chroma and re-indexes every file. Use for rag-index."""
    if reset:
        if CHROMA_PATH.exists():
            shutil.rmtree(CHROMA_PATH)
        if CHUNK_STORE_DIR.exists():
            shutil.rmtree(CHUNK_STORE_DIR)

    files = find_supported_files()
    embedding_model = create_embedding_model()

    all_documents, all_chunks = [], []
    for file_path in files:
        loader = create_loader(file_path)
        docs = loader.load()
        chunks = split_documents(docs)
        all_documents.extend(docs)
        all_chunks.extend(chunks)
        logger.info("Loaded %s → %d chunks", file_path.name, len(chunks))

    save_chunks_to_jsonl(all_chunks)

    vector_store = Chroma.from_documents(
        documents=all_chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
    )

    # Record every file in the registry
    for file_path in files:
        file_hash = compute_hash(file_path)
        file_chunks = [c for c in all_chunks if c.metadata.get("source_file") == file_path.name]
        mark_indexed(file_path, file_hash, len(file_chunks), EMBED_MODEL)

    return vector_store, all_documents, all_chunks


def update_vector_store():
    """Incremental update — only embeds new or changed files. Use for rag-add."""
    CHUNK_STORE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        files = find_supported_files()
    except FileNotFoundError:
        files = []

    file_set = {str(f) for f in files}
    embedding_model = create_embedding_model()
    vector_store = _open_store(embedding_model)

    processed = skipped = errors = 0

    for file_path in files:
        current_hash = compute_hash(file_path)

        if is_up_to_date(file_path, current_hash):
            logger.info("Unchanged, skipping: %s", file_path.name)
            skipped += 1
            continue

        if get_document(file_path) is not None:
            logger.info("Changed, removing old chunks: %s", file_path.name)
            vector_store.delete(where={"source_file": {"$eq": file_path.name}})

        try:
            chunk_count = _index_file(file_path, vector_store)
            mark_indexed(file_path, current_hash, chunk_count, EMBED_MODEL)
            processed += 1
        except Exception as exc:
            logger.error("Failed to index %s: %s", file_path.name, exc)
            errors += 1

    # Remove entries for files that no longer exist on disk
    for doc in list_documents():
        if doc["file_path"] not in file_set:
            logger.info("Removing deleted file from index: %s", doc["file_name"])
            vector_store.delete(where={"source_file": {"$eq": doc["file_name"]}})
            remove_document(Path(doc["file_path"]))

    _rebuild_chunk_store(files)

    return vector_store, processed, skipped, errors


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Index documents into the RAG vector store.")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Only process new or changed files. Much faster when most files are unchanged.",
    )
    args = parser.parse_args()

    if args.incremental:
        _, processed, skipped, errors = update_vector_store()
        print(f"Processed: {processed}  Skipped: {skipped}  Errors: {errors}")
    else:
        _, documents, chunks = build_vector_store(reset=True)
        print(f"Loaded {len(documents)} document(s) → {len(chunks)} chunks")

    print(f"Chroma: {CHROMA_PATH}  |  Chunks: {CHUNK_STORE_PATH}  |  Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
