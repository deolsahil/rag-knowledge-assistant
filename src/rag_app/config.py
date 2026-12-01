import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path("data")
CHROMA_PATH = Path("chroma_db")
CHUNK_STORE_DIR = Path("chunk_store")
CHUNK_STORE_PATH = CHUNK_STORE_DIR / "chunks.jsonl"
LATEST_UPLOAD_PATH = CHUNK_STORE_DIR / "latest_upload.json"
REGISTRY_PATH = CHUNK_STORE_DIR / "registry.db"

COLLECTION_NAME = "local_docs"

API_KEY = os.getenv("API_KEY")  # set to require auth on all endpoints

# Any OpenAI-compatible chat endpoint works; defaults target NVIDIA's hosted API (build.nvidia.com).
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_API_KEY = os.environ["LLM_API_KEY"]

# Embeddings can use a different provider/key; they default to the LLM's.
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", LLM_BASE_URL)
EMBED_API_KEY = os.getenv("EMBED_API_KEY", LLM_API_KEY)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

SEARCH_QUERY_COUNT = 0  # 0 = skip query rewriting (faster); increase for large corpora
VECTOR_TOP_K_PER_QUERY = 5
KEYWORD_TOP_K_PER_QUERY = 5
FINAL_CONTEXT_CHUNKS = 10

MAX_DISTANCE = 1.50
RRF_K = 60

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
