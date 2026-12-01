import json
import logging
import re

import openai

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from rank_bm25 import BM25Okapi

from rag_app.orbit_tracing import operation, safe_query_attribute

from rag_app.config import (
    CHROMA_PATH,
    CHUNK_STORE_PATH,
    LATEST_UPLOAD_PATH,
    COLLECTION_NAME,
    LLM_MODEL,
    LLM_BASE_URL,
    LLM_API_KEY,
    EMBED_MODEL,
    EMBED_BASE_URL,
    EMBED_API_KEY,
    VECTOR_TOP_K_PER_QUERY,
    KEYWORD_TOP_K_PER_QUERY,
    MAX_DISTANCE,
    RRF_K,
)

logger = logging.getLogger(__name__)


class _Embeddings(OpenAIEmbeddings):
    """OpenAIEmbeddings plus two fixes for NVIDIA's hosted embedders.

    - Retrieval models are asymmetric: documents need input_type="passage", searches "query".
    - Content screening can reject a chunk (e.g. a bibliography full of names) with HTTP 422,
      which fails the whole batch. Bisect to the rejected chunk and give it a placeholder vector;
      it stays findable through BM25 keyword search.
    """

    def embed_documents(self, texts, chunk_size=None, **kwargs):
        return self._embed(list(texts), "passage", kwargs)

    def embed_query(self, text, **kwargs):
        return self._embed([text], "query", kwargs)[0]

    def _embed(self, texts, input_type, kwargs):
        if "nvidia.com" in EMBED_BASE_URL:
            kwargs = {"extra_body": {"input_type": input_type}, **kwargs}
        try:
            return super().embed_documents(texts, **kwargs)
        except openai.UnprocessableEntityError:
            if len(texts) > 1:
                mid = len(texts) // 2
                return self._embed(texts[:mid], input_type, kwargs) + self._embed(texts[mid:], input_type, kwargs)
            logger.warning("Embedding rejected by provider; using placeholder vector for: %r", texts[0][:60])
            return super().embed_documents(["(text withheld by embedding provider)"], **kwargs)


def create_embedding_model() -> OpenAIEmbeddings:
    return _Embeddings(
        model=EMBED_MODEL,
        openai_api_key=EMBED_API_KEY,
        openai_api_base=EMBED_BASE_URL,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
        chunk_size=200,
    )


def create_vector_store():
    if not CHROMA_PATH.exists():
        raise FileNotFoundError("Could not find Chroma database. Run: rag-index")
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=create_embedding_model(),
    )


def create_llm():
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=0,
    )


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunk_documents():
    if not CHUNK_STORE_PATH.exists():
        raise FileNotFoundError("Could not find chunk store. Run: rag-index")
    documents = []
    with CHUNK_STORE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            documents.append(Document(
                page_content=record["page_content"],
                metadata=record["metadata"],
            ))
    if not documents:
        raise ValueError("Chunk store exists but contains no chunks.")
    return documents


def create_keyword_index():
    documents = load_chunk_documents()
    tokenized = []
    for doc in documents:
        source_file = doc.metadata.get("source_file", "")
        source = doc.metadata.get("source", "")
        tokenized.append(tokenize(f"{source_file} {source} {doc.page_content}"))
    return {"documents": documents, "bm25": BM25Okapi(tokenized)}


def format_page_number(metadata):
    page = metadata.get("page", "unknown")
    if isinstance(page, int):
        return page + 1
    if isinstance(page, str) and page.isdigit():
        return int(page) + 1
    return page


def get_candidate_key(document):
    chunk_id = document.metadata.get("chunk_id")
    if chunk_id:
        return chunk_id
    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", "unknown")
    return f"{source}|{page}|{document.page_content[:300]}"


def add_candidate(candidate_map, document, rank, method, query, vector_distance=None, keyword_score=None):
    key = get_candidate_key(document)
    if key not in candidate_map:
        candidate_map[key] = {
            "document": document,
            "rrf_score": 0.0,
            "methods": set(),
            "queries": set(),
            "vector_distance": None,
            "keyword_score": None,
        }
    c = candidate_map[key]
    c["rrf_score"] += 1 / (RRF_K + rank)
    c["methods"].add(method)
    c["queries"].add(query)
    if vector_distance is not None:
        vd = float(vector_distance)
        c["vector_distance"] = vd if c["vector_distance"] is None else min(c["vector_distance"], vd)
    if keyword_score is not None:
        ks = float(keyword_score)
        c["keyword_score"] = ks if c["keyword_score"] is None else max(c["keyword_score"], ks)


def run_vector_search(vector_store, query, candidate_map, source_filter=None):
    kwargs = {"query": query, "k": VECTOR_TOP_K_PER_QUERY}
    if source_filter:
        kwargs["filter"] = {"source_file": source_filter}
    with operation("rag.vector_search", **{
        "rag.backend": "chroma", "rag.store": "Chroma", "rag.top_k": VECTOR_TOP_K_PER_QUERY,
        "rag.source_filter_applied": bool(source_filter),
    }) as span:
        safe_query_attribute(span, query)
        results = vector_store.similarity_search_with_score(**kwargs)
        span.set_attribute("rag.results_returned", len(results))
        span.set_attribute("rag.retrieved_count", len(results))
        for rank, (doc, dist) in enumerate(results, start=1):
            add_candidate(candidate_map, doc, rank, "vector", query, vector_distance=dist)


def run_keyword_search(keyword_index, query, candidate_map, source_filter=None):
    tokens = tokenize(query)
    if not tokens:
        return
    with operation("rag.keyword_search", **{
        "rag.backend": "bm25", "orbit.search.corpus": "Indexed local document chunks", "rag.top_k": KEYWORD_TOP_K_PER_QUERY,
        "rag.source_filter_applied": bool(source_filter),
    }) as span:
        safe_query_attribute(span, query)
        scores = keyword_index["bm25"].get_scores(tokens)
        documents = keyword_index["documents"]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        added = 0
        for i in ranked:
            score = float(scores[i])
            if score <= 0:
                continue
            doc = documents[i]
            if source_filter and doc.metadata.get("source_file") != source_filter:
                continue
            added += 1
            add_candidate(candidate_map, doc, added, "keyword", query, keyword_score=score)
            if added >= KEYWORD_TOP_K_PER_QUERY:
                break
        span.set_attribute("rag.results_returned", added)
        span.set_attribute("orbit.search.results", added)


def finalize_candidates(candidate_map):
    candidates = list(candidate_map.values())
    for c in candidates:
        c["methods"] = sorted(c["methods"])
        c["queries"] = sorted(c["queries"])
    return sorted(candidates, key=lambda c: c["rrf_score"], reverse=True)


def build_context_text(candidates):
    parts = []
    for i, c in enumerate(candidates, start=1):
        doc = c["document"]
        source = doc.metadata.get("source", "unknown")
        page = format_page_number(doc.metadata)
        methods = ", ".join(c["methods"])
        parts.append(
            f"Citation ID: [S{i}]\nSource: {source}\nPage: {page}\n"
            f"Retrieval methods: {methods}\nContent: {doc.page_content}"
        )
    return "\n\n".join(parts)


def build_sources(candidates):
    sources = []
    for i, c in enumerate(candidates, start=1):
        doc = c["document"]
        snippet = " ".join(doc.page_content.replace("\n", " ").split())
        if len(snippet) > 300:
            snippet = snippet[:300] + "..."
        sources.append({
            "citation_id": f"S{i}",
            "source": doc.metadata.get("source", "unknown"),
            "source_file": doc.metadata.get("source_file", doc.metadata.get("source", "unknown")),
            "page": format_page_number(doc.metadata),
            "methods": c["methods"],
            "rrf_score": c["rrf_score"],
            "snippet": snippet,
        })
    return sources


def load_latest_upload_payload():
    if not LATEST_UPLOAD_PATH.exists():
        return None
    try:
        return json.loads(LATEST_UPLOAD_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
