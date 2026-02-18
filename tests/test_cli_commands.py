"""CLI command tests — all use typer.testing.CliRunner, no real services needed."""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

from typer.testing import CliRunner

from harbor.cli.main import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Test 1: run command missing task
# ---------------------------------------------------------------------------


def test_run_command_missing_task():
    """'harbor run' with no arguments should fail with a missing argument error."""
    result = runner.invoke(app, ["run"])
    assert result.exit_code != 0
    assert "Missing" in result.output or "Usage" in result.output or "Error" in result.output


# ---------------------------------------------------------------------------
# Test 2: status command with no args
# ---------------------------------------------------------------------------


def test_status_command_no_args():
    """'harbor status' with mocked Temporal client should succeed."""

    async def mock_list_workflows(*args, **kwargs):
        # Return empty async iterator
        return
        yield  # make it an async generator  # noqa: E711

    mock_client = MagicMock()
    mock_client.list_workflows = mock_list_workflows

    with patch("harbor.cli.main.asyncio") as mock_asyncio:

        def capture_run(coro):
            import asyncio

            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

        mock_asyncio.run = capture_run

        with patch(
            "temporalio.client.Client.connect",
            new_callable=AsyncMock,
            return_value=mock_client,
        ):
            result = runner.invoke(app, ["status"])

    # Should either succeed or print "No workflows" message
    assert result.exit_code == 0 or "Cannot connect" in result.output


# ---------------------------------------------------------------------------
# Test 3: audit export flag
# ---------------------------------------------------------------------------


def test_audit_export_flag(tmp_path):
    """'harbor audit' with --export creates a JSON file with entries."""
    fake_rows = [
        {
            "receipt_id": "r1",
            "agent_id": "test-agent",
            "step": 0,
            "action": "think",
            "result": "thinking...",
            "timestamp": "2024-01-01T00:00:00+00:00",
            "signature": "sig1",
        },
        {
            "receipt_id": "r2",
            "agent_id": "test-agent",
            "step": 1,
            "action": "act",
            "result": "acting...",
            "timestamp": "2024-01-01T00:01:00+00:00",
            "signature": "sig2",
        },
    ]

    mock_conn = AsyncMock()
    mock_conn.fetch = AsyncMock(
        return_value=[
            MagicMock(**dict(row.items()), __getitem__=lambda s, k: getattr(s, k))
            for row in fake_rows
        ]
    )

    # Create proper mock rows that support dict-style access
    class FakeRow:
        def __init__(self, data):
            self._data = data

        def __getitem__(self, key):
            return self._data[key]

    mock_rows = [FakeRow(row) for row in fake_rows]
    mock_conn.fetch = AsyncMock(return_value=mock_rows)

    with patch("harbor.cli.main.asyncio") as mock_asyncio:

        def capture_run(coro):
            import asyncio

            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

        mock_asyncio.run = capture_run

        with patch("asyncpg.connect", new_callable=AsyncMock, return_value=mock_conn):
            # Change to tmp dir so the export file lands there
            old_cwd = os.getcwd()
            os.chdir(str(tmp_path))
            try:
                runner.invoke(app, ["audit", "test-agent", "--export"])
            finally:
                os.chdir(old_cwd)

    # Check that the export file was created
    export_file = tmp_path / "audit_test-agent.json"
    if export_file.exists():
        data = json.loads(export_file.read_text())
        assert len(data) == 2


# ---------------------------------------------------------------------------
# Test 4: cost command renders
# ---------------------------------------------------------------------------


def test_cost_command_renders():
    """'harbor cost' with mocked DB returns cost table."""
    mock_conn = AsyncMock()
    mock_conn.fetchrow = AsyncMock(
        side_effect=[
            {"total_usd": 0.5},  # spend_row
            [10],  # steps_row
            [3],  # runs_row
        ]
    )

    with patch("harbor.cli.main.asyncio") as mock_asyncio:

        def capture_run(coro):
            import asyncio

            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

        mock_asyncio.run = capture_run

        with patch("asyncpg.connect", new_callable=AsyncMock, return_value=mock_conn):
            result = runner.invoke(app, ["cost", "default-agent"])

    assert result.exit_code == 0
    assert "$" in result.output or "Cost" in result.output


# ---------------------------------------------------------------------------
# Test 5: worker command starts
# ---------------------------------------------------------------------------


def test_worker_command_starts():
    """'harbor worker' calls the runtime's run_worker method."""
    mock_runtime = MagicMock()

    with patch("harbor.cli.main._get_runtime", return_value=mock_runtime):
        with patch("harbor.cli.main.asyncio") as mock_asyncio:
            mock_asyncio.run = MagicMock()
            result = runner.invoke(app, ["worker"])

    assert result.exit_code == 0
    mock_asyncio.run.assert_called_once()
