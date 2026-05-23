"""
OpenTelemetry tracing — thin instrumentation for Myelin's critical paths.

Instruments:
  - fabric.write / fabric.query
  - adapter create (OpenAI, Anthropic)
  - cognitive modules (reflection, dreaming, evolution)

Configure via environment variables (OTEL_EXPORTER_OTLP_ENDPOINT, etc.)
or call configure_tracing() with an explicit exporter.

Zero-cost when disabled: all span creation short-circuits to a no-op tracer
when no SDK provider is configured.
"""

from __future__ import annotations

import functools
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Callable, Iterator, TypeVar

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode

logger = structlog.get_logger(__name__)

_TRACER_NAME = "myelin"
_tracer: trace.Tracer | None = None


def configure_tracing(
    service_name: str = "myelin",
    service_version: str = "0.1.0",
    exporter: SpanExporter | None = None,
) -> None:
    """
    Bootstrap the OpenTelemetry SDK with an optional exporter.
    Call once at application startup before creating any clients.

    If `exporter` is None, auto-configures from OTEL_EXPORTER_OTLP_ENDPOINT
    env var (standard OTEL SDK auto-configuration).
    """
    global _tracer

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": service_version,
            "telemetry.sdk.language": "python",
        }
    )
    provider = TracerProvider(resource=resource)

    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    else:
        # Attempt auto-configuration via OTEL SDK env vars
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            otlp = OTLPSpanExporter()
            provider.add_span_processor(BatchSpanProcessor(otlp))
            logger.info("tracing.configured", exporter="otlp_grpc")
        except ImportError:
            logger.info(
                "tracing.configured",
                exporter="none",
                note="install opentelemetry-exporter-otlp for export",
            )

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(_TRACER_NAME)
    logger.info("tracing.ready", service=service_name)


def get_tracer() -> trace.Tracer:
    """Return the global tracer (auto-creates a no-op tracer if not configured)."""
    global _tracer
    if _tracer is None:
        _tracer = trace.get_tracer(_TRACER_NAME)
    return _tracer


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[trace.Span]:
    """Synchronous span context manager."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as s:
        for k, v in attributes.items():
            s.set_attribute(k, str(v))
        try:
            yield s
        except Exception as exc:
            s.set_status(Status(StatusCode.ERROR, str(exc)))
            s.record_exception(exc)
            raise


@asynccontextmanager
async def async_span(name: str, **attributes: Any) -> AsyncIterator[trace.Span]:
    """Asynchronous span context manager."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as s:
        for k, v in attributes.items():
            s.set_attribute(k, str(v))
        try:
            yield s
        except Exception as exc:
            s.set_status(Status(StatusCode.ERROR, str(exc)))
            s.record_exception(exc)
            raise


F = TypeVar("F", bound=Callable[..., Any])


def traced(span_name: str, **static_attrs: Any) -> Callable[[F], F]:
    """
    Decorator that wraps an async function in a tracing span.

    Usage:
        @traced("fabric.write", component="fabric")
        async def write(self, memory): ...
    """
    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            async with async_span(span_name, **static_attrs):
                return await fn(*args, **kwargs)
        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# Pre-built span helpers for Myelin's hot paths
# ---------------------------------------------------------------------------

def fabric_write_span(memory_type: str, agent_id: str) -> Any:
    return async_span(
        "myelin.fabric.write",
        **{
            "myelin.memory_type": memory_type,
            "myelin.agent_id": agent_id,
        },
    )


def fabric_query_span(query_text: str, agent_id: str, limit: int) -> Any:
    return async_span(
        "myelin.fabric.query",
        **{
            "myelin.query_text": query_text[:128],
            "myelin.agent_id": agent_id,
            "myelin.limit": limit,
        },
    )


def adapter_create_span(provider: str, model: str, agent_id: str) -> Any:
    return async_span(
        f"myelin.adapter.{provider}.create",
        **{
            SpanAttributes.LLM_REQUEST_MODEL: model,
            "myelin.agent_id": agent_id,
            "myelin.provider": provider,
        },
    )


def module_span(module_name: str, agent_id: str) -> Any:
    return async_span(
        f"myelin.module.{module_name}",
        **{"myelin.agent_id": agent_id, "myelin.module": module_name},
    )
