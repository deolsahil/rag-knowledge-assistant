"""Offline smoke test: chunk the sample doc, BM25 search it, fuse with RRF. No API calls."""
import os
from pathlib import Path

os.environ.setdefault("LLM_API_KEY", "test")  # config requires it; nothing here calls the API

from rag_app import indexing, rag_pipeline  # noqa: E402
from rag_app.agent import _parse_response  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample-notes.txt"


def _keyword_hits(index, query):
    cmap = {}
    rag_pipeline.run_keyword_search(index, query, cmap)
    return cmap


def test_bm25_and_rrf_on_sample(tmp_path, monkeypatch):
    store = tmp_path / "chunks.jsonl"
    monkeypatch.setattr(indexing, "CHUNK_STORE_DIR", tmp_path)
    monkeypatch.setattr(indexing, "CHUNK_STORE_PATH", store)
    monkeypatch.setattr(rag_pipeline, "CHUNK_STORE_PATH", store)

    chunks = indexing._rebuild_chunk_store([SAMPLE])
    assert len(chunks) > 1
    index = rag_pipeline.create_keyword_index()

    query = "compost bin turned rats"
    ranked = rag_pipeline.finalize_candidates(_keyword_hits(index, query))
    assert "turned every second Sunday" in ranked[0]["document"].page_content

    # A chunk found by both retrievers must outrank one found by vector search alone at rank 1.
    both = ranked[0]["document"]
    vector_only = next(c for c in chunks if rag_pipeline.get_candidate_key(c) != rag_pipeline.get_candidate_key(both))
    cmap = _keyword_hits(index, query)
    rag_pipeline.add_candidate(cmap, vector_only, 1, "vector", "q", vector_distance=0.1)
    rag_pipeline.add_candidate(cmap, both, 2, "vector", "q", vector_distance=0.2)
    fused = rag_pipeline.finalize_candidates(cmap)
    assert fused[0]["document"] is both
    assert fused[0]["methods"] == ["keyword", "vector"]

    sources = rag_pipeline.build_sources(fused)
    assert sources[0]["citation_id"] == "S1" and sources[0]["source_file"] == "sample-notes.txt"


def test_parse_response_takes_first_json_object():
    multi = '{"tool": "search_documents", "args": {"query": "a"}} {"tool": "list_documents", "args": {}}'
    assert _parse_response(multi) == {"tool": "search_documents", "args": {"query": "a"}}
    assert _parse_response('```json\n{"answer": "hi {there}"}\n```') == {"answer": "hi {there}"}
    assert _parse_response("plain text answer") is None
