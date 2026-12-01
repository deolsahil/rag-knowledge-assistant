"""Local ORBIT OpenTelemetry integration for the existing RAG application.

No prompts, document text, completions or tool results are exported by default.
Set ORBIT_TRACING_ENABLED=1 to enable telemetry and point the exporter at
ORBIT's local /v1/traces endpoint. This is integration code, not a published SDK.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Iterable

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

_configured = False
_provider = None


def initialize(app_id: str = "rag-knowledge-assistant") -> None:
    """Configure once at CLI/API startup; reuse a preconfigured global provider."""
    global _configured, _provider
    if _configured or os.getenv("ORBIT_TRACING_ENABLED", "0") != "1":
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    # Don't override a provider installed by another instrumentation package.
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        _configured = True
        return
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://127.0.0.1:8000/v1/traces")
    provider = TracerProvider(resource=Resource.create({
        "service.name": app_id,
        "orbit.agent.id": app_id,
        "deployment.environment.name": os.getenv("ORBIT_ENV", "local"),
    }))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    _provider = provider
    _configured = True


def flush() -> None:
    """Flush before a short-lived CLI exits; keep the API provider running."""
    if _provider is not None:
        _provider.force_flush(timeout_millis=7000)


def shutdown() -> None:
    if _provider is not None:
        _provider.shutdown()


@contextmanager
def operation(name: str, **attributes) -> Iterator[Span]:
    with trace.get_tracer("orbit.rag").start_as_current_span(name) as span:
        for key, value in attributes.items():
            if value is not None and isinstance(value, (str, bool, int, float)):
                span.set_attribute(key, value)
        yield span


def safe_query_attribute(span: Span, query: str) -> None:
    """Queries may contain confidential text, so explicit opt-in only."""
    span.set_attribute("orbit.query_length", len(query))
    if os.getenv("ORBIT_CAPTURE_QUERIES", "0") == "1":
        span.set_attribute("orbit.query", query[:500])
        span.set_attribute("orbit.search.query", query[:500])


def record_response(span: Span, text: str) -> None:
    span.set_attribute("orbit.output.characters", len(text))
    if os.getenv("ORBIT_CAPTURE_OUTPUT", "0") == "1":
        span.set_attribute("orbit.output.preview", text[:500])


def record_error(span: Span, exc: BaseException) -> None:
    """Avoid recording raw exception text (can contain data or credentials)."""
    span.set_attribute("error.type", type(exc).__name__)
    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))


def traced_stream(iterator: Iterable[str], question: str):
    """Span remains open until SSE iteration completes, without context leakage.

    StreamingResponse can call next() from different worker threads. Activate the
    root span ONLY while advancing the iterator, not while yielding a chunk.
    """
    tracer = trace.get_tracer("orbit.rag")
    attrs = {"orbit.query_length": len(question), "app.request.mode": "stream"}
    if os.getenv("ORBIT_CAPTURE_QUERIES", "0") == "1":
        attrs["orbit.user.query"] = question[:500]
    root = tracer.start_span("agent.request", attributes=attrs)
    source = iter(iterator)
    try:
        while True:
            try:
                with trace.use_span(root, end_on_exit=False):
                    item = next(source)
            except StopIteration:
                break
            yield item
    except BaseException as exc:
        if not isinstance(exc, GeneratorExit):
            record_error(root, exc)
        raise
    finally:
        try:
            close = getattr(source, "close", None)
            if close:
                close()
        finally:
            root.end()
