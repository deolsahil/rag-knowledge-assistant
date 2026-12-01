import json
import re
import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from rag_app.orbit_tracing import operation, record_error, record_response, safe_query_attribute


def _retryable(exc):
    return any(code in str(exc) for code in ("429", "502", "503"))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10), retry=retry_if_exception(_retryable))
def _invoke(llm, messages):
    # Each retry is an individual observed LLM attempt.
    model = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    with operation("model.chat", **{
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": str(model) if model else None,
        "gen_ai.provider.name": os.getenv("ORBIT_MODEL_PROVIDER"),
        "model.message_count": len(messages),
    }) as span:
        try:
            response = llm.invoke(messages)
            usage = getattr(response, "usage_metadata", None) or {}
            for source, target in (("input_tokens", "gen_ai.usage.input_tokens"),
                                   ("output_tokens", "gen_ai.usage.output_tokens")):
                value = usage.get(source) if isinstance(usage, dict) else None
                if isinstance(value, int):
                    span.set_attribute(target, value)
            span.set_attribute("model.output_characters", len(str(response.content)))
            return response
        except Exception as exc:
            record_error(span, exc)
            raise

from rag_app.config import FINAL_CONTEXT_CHUNKS
from rag_app.rag_pipeline import (
    build_context_text,
    build_sources,
    finalize_candidates,
    get_candidate_key,
    load_latest_upload_payload,
    run_keyword_search,
    run_vector_search,
)
from rag_app.registry import list_documents

MAX_ITERATIONS = 5

# ReAct-style agent: LLM outputs JSON tool calls we parse and execute.
# Works with any instruction-following model — no native tool-calling API needed.
SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools. Reason step by step.

On each turn respond with EXACTLY ONE JSON object — no extra text before or after:

To call a tool:
{"tool": "<name>", "args": {<args>}}

To give your final answer:
{"answer": "<your answer here>"}

Available tools:
- search_documents: {"tool": "search_documents", "args": {"query": "...", "source_file": ""}}
  Hybrid semantic+keyword search over indexed documents. source_file is optional — set it to restrict to one file.
  Call multiple times with different queries if the first result is weak.

- list_documents: {"tool": "list_documents", "args": {}}
  Lists all indexed files and chunk counts.

- get_latest_upload: {"tool": "get_latest_upload", "args": {}}
  Returns metadata about the most recently uploaded document.

- web_search: {"tool": "web_search", "args": {"query": "..."}}
  Searches the web. Use only when documents lack the answer or for current events.

Rules:
1. Always call a tool to gather evidence before answering factual questions.
2. If search results are weak, retry with a different query angle.
3. For web results include the URL in your answer.
4. If no answer can be found, say so clearly.
5. Output ONLY valid JSON — no markdown, no extra text."""


def _search_documents(vector_store, keyword_index, collected, query, source_file=""):
    candidate_map = {}
    sf = source_file or None
    run_vector_search(vector_store, query, candidate_map, sf)
    run_keyword_search(keyword_index, query, candidate_map, sf)
    with operation("rag.fuse", **{"rag.fusion.method": "rrf", "rag.candidate_count": len(candidate_map)}) as span:
        candidates = finalize_candidates(candidate_map)[:FINAL_CONTEXT_CHUNKS]
        span.set_attribute("rag.selected_count", len(candidates))
        if os.getenv("ORBIT_CAPTURE_SOURCES", "0") == "1":
            sources = sorted({str(c["document"].metadata.get("source_file", "unknown")) for c in candidates})
            span.set_attribute("rag.source_files", sources)
    if not candidates:
        return "No relevant chunks found for this query."
    seen = {get_candidate_key(c["document"]) for c in collected}
    for c in candidates:
        key = get_candidate_key(c["document"])
        if key not in seen:
            collected.append(c)
            seen.add(key)
    return build_context_text(candidates)


def _list_documents():
    docs = list_documents()
    if not docs:
        return "No documents indexed yet."
    return "\n".join(f"- {d['file_name']} ({d['chunk_count']} chunks)" for d in docs)


def _get_latest_upload():
    payload = load_latest_upload_payload()
    if not payload:
        return "No uploads recorded yet."
    return f"File: {payload['source_file']}\nPath: {payload['path']}\nUploaded: {payload['uploaded_at']}"


def _web_search(query):
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=4)
    except Exception as e:
        return f"Web search failed: {e}"
    if not results:
        return "No web results found."
    return "\n\n".join(f"[{r['title']}]\n{r['body']}\nURL: {r['href']}" for r in results)


def _parse_response(text):
    """Return the first JSON object in the LLM response (models sometimes emit several tool calls at once)."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _execute_tool(vector_store, keyword_index, collected, name, args):
    with operation("tool." + name, **{"tool.name": name}) as span:
        query = args.get("query", "")
        if isinstance(query, str) and query:
            safe_query_attribute(span, query)
        try:
            if name == "search_documents":
                result = _search_documents(vector_store, keyword_index, collected, query, args.get("source_file", ""))
                span.set_attribute("tool.context_chunks_collected", len(collected))
            elif name == "list_documents":
                result = _list_documents()
            elif name == "get_latest_upload":
                result = _get_latest_upload()
            elif name == "web_search":
                span.set_attribute("orbit.search.provider", "ddgs")
                result = _web_search(query)
                failed = result.startswith("Web search failed:")
                has_results = not failed and result != "No web results found."
                span.set_attribute("tool.result_available", has_results)
                span.set_attribute("orbit.search.results", result.count("\nURL: ") if has_results else 0)
                if failed:
                    span.set_attribute("tool.outcome", "failed")
                    from opentelemetry.trace import Status, StatusCode
                    span.set_status(Status(StatusCode.ERROR, "WebSearchError"))
            else:
                result = f"Unknown tool: {name}"
                span.set_attribute("tool.unknown", True)
            return result
        except Exception as exc:
            record_error(span, exc)
            raise


def _tool_status(name, args):
    if name == "search_documents":
        q = args.get("query", "")
        return f"Searching documents for \"{q[:45]}\"…" if q else "Searching documents…"
    if name == "web_search":
        q = args.get("query", "")
        return f"Searching the web for \"{q[:45]}\"…" if q else "Searching the web…"
    if name == "list_documents":
        return "Listing indexed documents…"
    if name == "get_latest_upload":
        return "Checking latest upload…"
    return f"Running {name}…"


def run_agent_stream(llm, vector_store, keyword_index, question: str, history: list = None):
    """Yields SSE-formatted strings. Tool calls run synchronously; final answer streams token by token."""
    import json as _json

    def sse(obj):
        return f"data: {_json.dumps(obj)}\n\n"

    collected = []
    tool_calls_log = []

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for turn in (history or []):
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    messages.append(HumanMessage(content=question))

    # Phase 1 — agent tool-call loop (synchronous, fast JSON exchanges)
    agent_answer = None
    for _ in range(MAX_ITERATIONS):
        response = _invoke(llm, messages)
        messages.append(AIMessage(content=response.content))
        parsed = _parse_response(response.content)

        if parsed is None:
            agent_answer = response.content
            break

        if "answer" in parsed:
            agent_answer = parsed["answer"]
            break

        if "tool" in parsed:
            name = parsed["tool"]
            args = parsed.get("args", {})
            tool_calls_log.append({"name": name, "args": args})
            yield sse({"type": "status", "text": _tool_status(name, args)})
            result = _execute_tool(vector_store, keyword_index, collected, name, args)
            messages.append(HumanMessage(content=f"Tool result for {name}:\n{result}"))

    yield sse({"type": "status", "text": "Composing answer…"})

    if agent_answer is not None:
        # Happy path: stream the Phase 1 answer word-by-word (no second LLM call)
        for word in agent_answer.split(" "):
            yield sse({"type": "token", "text": word + " "})
    else:
        # Fallback (iterations exhausted): re-invoke with evidence only
        evidence = build_context_text(collected[:FINAL_CONTEXT_CHUNKS]) if collected else "No relevant documents found."
        final_messages = [
            SystemMessage(content="You are a helpful assistant. Answer using the evidence below. Be concise. Plain text only."),
            HumanMessage(content=f"Evidence:\n{evidence}\n\nQuestion: {question}"),
        ]
        resp = _invoke(llm, final_messages)
        for word in resp.content.split(" "):
            yield sse({"type": "token", "text": word + " "})

    with operation("agent.response") as span:
        record_response(span, agent_answer if agent_answer is not None else resp.content)
    yield sse({"type": "sources", "sources": build_sources(collected[:FINAL_CONTEXT_CHUNKS]), "tool_calls": tool_calls_log})


def run_agent(llm, vector_store, keyword_index, question: str, history: list = None) -> dict:
    with operation("agent.request", **{
        "orbit.query_length": len(question), "app.request.mode": "sync",
        "orbit.user.query": question[:500] if os.getenv("ORBIT_CAPTURE_QUERIES", "0") == "1" else None,
    }):
        collected = []
        tool_calls_log = []

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in (history or []):
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            messages.append(cls(content=turn["content"]))
        messages.append(HumanMessage(content=question))

        answer = None

        for _ in range(MAX_ITERATIONS):
            response = _invoke(llm, messages)
            messages.append(AIMessage(content=response.content))

            parsed = _parse_response(response.content)

            if parsed is None:
                # LLM didn't follow JSON format — treat raw text as final answer
                answer = response.content
                break

            if "answer" in parsed:
                answer = parsed["answer"]
                break

            if "tool" in parsed:
                name = parsed["tool"]
                args = parsed.get("args", {})
                tool_calls_log.append({"name": name, "args": args})
                result = _execute_tool(vector_store, keyword_index, collected, name, args)
                messages.append(HumanMessage(content=f"Tool result for {name}:\n{result}"))

        if answer is None:
            # Iterations exhausted — break out of tool-calling context entirely
            tool_results = [
                msg.content for msg in messages
                if isinstance(msg, HumanMessage) and msg.content.startswith("Tool result for ")
            ]
            evidence = "\n\n".join(tool_results) if tool_results else "No evidence gathered."
            final_messages = [
                SystemMessage(content="You are a helpful assistant. Answer the question using only the evidence provided. Be concise and direct. Plain text only."),
                HumanMessage(content=f"Evidence:\n{evidence}\n\nQuestion: {question}"),
            ]
            response = _invoke(llm, final_messages)
            answer = response.content

        with operation("agent.response") as span:
            record_response(span, answer)
        return {
            "answer": answer,
            "sources": build_sources(collected[:FINAL_CONTEXT_CHUNKS]),
            "tool_calls": tool_calls_log,
        }
