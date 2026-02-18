"""Tests for harbor/telemetry.py — no external services needed."""

from __future__ import annotations

from opentelemetry import trace


def _reset_telemetry():
    """Force harbor.telemetry to re-initialize for each test."""
    import harbor.telemetry as tel

    tel._telemetry_initialized = False
    # Reset global providers so OTel doesn't reuse the previous one
    from opentelemetry.sdk.trace import TracerProvider

    trace.set_tracer_provider(TracerProvider())


def test_setup_telemetry_no_endpoint():
    """Calling setup_telemetry with no endpoint should not raise and return a Tracer."""
    _reset_telemetry()
    from harbor.telemetry import setup_telemetry

    tracer = setup_telemetry("test-service", None)
    assert tracer is not None
    # A Tracer exposes start_as_current_span
    assert hasattr(tracer, "start_as_current_span")


def test_setup_telemetry_idempotent():
    """Calling setup_telemetry twice returns a Tracer both times without error."""
    _reset_telemetry()
    from harbor.telemetry import setup_telemetry

    t1 = setup_telemetry("idempotent-test", None)
    t2 = setup_telemetry("idempotent-test", None)
    assert t1 is not None
    assert t2 is not None


def test_metrics_counters_exist():
    """After setup_telemetry the meter provider is set and instruments are registered."""
    _reset_telemetry()
    from opentelemetry import metrics

    from harbor.telemetry import setup_telemetry

    setup_telemetry("metrics-test", None)

    # The global meter provider should now be an SDK MeterProvider (not a no-op)
    from opentelemetry.sdk.metrics import MeterProvider

    mp = metrics.get_meter_provider()
    assert isinstance(mp, MeterProvider), "MeterProvider should be an SDK MeterProvider"

    # Verify we can create instruments on the meter without error
    meter = metrics.get_meter("verify-instruments")
    counter = meter.create_counter("test.counter")
    histogram = meter.create_histogram("test.histogram")
    assert counter is not None
    assert histogram is not None
