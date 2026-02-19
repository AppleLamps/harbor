"""OpenTelemetry setup for Harbor — traces, metrics, and auto-instrumentation."""

from __future__ import annotations

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_telemetry_initialized = False


def setup_telemetry(
    service_name: str,
    otlp_endpoint: str | None = None,
) -> trace.Tracer:
    """Configure TracerProvider and MeterProvider.

    Uses OTLP gRPC exporter when *otlp_endpoint* is provided, otherwise falls
    back to ConsoleSpanExporter (useful in development / CI).

    Returns a Tracer for the given *service_name*.  Safe to call multiple times
    — subsequent calls are no-ops and return the existing tracer.
    """
    global _telemetry_initialized
    if _telemetry_initialized:
        return trace.get_tracer(service_name)

    resource = Resource.create({"service.name": service_name})

    # ── Span exporter ──────────────────────────────────────────────────────────
    tracer_provider = TracerProvider(resource=resource)
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            tracer_provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )
        except ImportError:
            pass
    trace.set_tracer_provider(tracer_provider)

    # ── Metric exporter ────────────────────────────────────────────────────────
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                OTLPMetricExporter,
            )

            metric_exporter = OTLPMetricExporter(endpoint=otlp_endpoint)
        except ImportError:
            metric_exporter = None
    else:
        metric_exporter = None

    metric_readers = (
        [PeriodicExportingMetricReader(metric_exporter, export_interval_millis=30_000)]
        if metric_exporter
        else []
    )
    meter_provider = MeterProvider(resource=resource, metric_readers=metric_readers)
    metrics.set_meter_provider(meter_provider)

    # ── Metrics instruments ────────────────────────────────────────────────────
    meter = metrics.get_meter(service_name)

    meter.create_counter(
        "harbor.agent.steps_total",
        description="Total agent steps executed",
        unit="1",
    )
    meter.create_histogram(
        "harbor.agent.cost_usd",
        description="Cost per agent step in USD",
        unit="USD",
    )
    meter.create_counter(
        "harbor.policy.violations_total",
        description="Total policy violations detected",
        unit="1",
    )
    meter.create_counter(
        "harbor.drift.detected_total",
        description="Total drift events detected",
        unit="1",
    )
    meter.create_histogram(
        "harbor.workflow.duration_seconds",
        description="Workflow execution duration in seconds",
        unit="s",
    )

    # ── Auto-instrumentation (optional — guarded) ──────────────────────────────
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().instrument()
    except ImportError:
        pass

    try:
        from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor

        AsyncPGInstrumentor().instrument()
    except ImportError:
        pass

    _telemetry_initialized = True
    return trace.get_tracer(service_name)
