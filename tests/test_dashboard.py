"""Tests for the Harbor dashboard — no real services needed."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest


def _make_client(app):
    """Return an async httpx client wired to *app* via ASGITransport."""
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.asyncio
async def test_health_endpoint():
    """GET /health returns 200 with status/temporal/redis/postgres keys."""
    with patch("harbor.telemetry.setup_telemetry", return_value=MagicMock()):
        from harbor.dashboard import app as dashboard_module

        with (
            patch.object(dashboard_module, "_temporal_client", new=AsyncMock(return_value=None)),
            patch.object(dashboard_module, "_redis", new=AsyncMock(return_value=None)),
            patch.object(dashboard_module, "_pg_conn", new=AsyncMock(return_value=None)),
        ):
            async with _make_client(dashboard_module.app) as client:
                response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "temporal" in data
    assert "redis" in data
    assert "postgres" in data
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_index_renders():
    """GET / returns 200 and HTML contains 'Harbor'."""
    with patch("harbor.telemetry.setup_telemetry", return_value=MagicMock()):
        from harbor.dashboard import app as dashboard_module

        with (
            patch.object(dashboard_module, "_temporal_client", new=AsyncMock(return_value=None)),
            patch.object(dashboard_module, "_redis", new=AsyncMock(return_value=None)),
            patch.object(dashboard_module, "_pg_conn", new=AsyncMock(return_value=None)),
        ):
            async with _make_client(dashboard_module.app) as client:
                response = await client.get("/")

    assert response.status_code == 200
    assert "Harbor" in response.text


@pytest.mark.asyncio
async def test_workflow_detail_404():
    """GET /workflows/nonexistent-xyz returns 4xx when Temporal is unavailable."""
    with patch("harbor.telemetry.setup_telemetry", return_value=MagicMock()):
        from harbor.dashboard import app as dashboard_module

        with patch.object(dashboard_module, "_temporal_client", new=AsyncMock(return_value=None)):
            async with _make_client(dashboard_module.app) as client:
                response = await client.get("/workflows/nonexistent-xyz-000")

    # 503 when Temporal is None, 404 when workflow not found — both are valid
    assert response.status_code in (404, 503)


@pytest.mark.asyncio
async def test_agents_page_renders():
    """GET /agents returns 200."""
    with patch("harbor.telemetry.setup_telemetry", return_value=MagicMock()):
        from harbor.dashboard import app as dashboard_module

        with patch.object(dashboard_module, "_pg_conn", new=AsyncMock(return_value=None)):
            async with _make_client(dashboard_module.app) as client:
                response = await client.get("/agents")

    assert response.status_code == 200
    assert "Agents" in response.text
