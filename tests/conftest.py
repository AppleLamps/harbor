"""Shared test infrastructure — fixtures, markers, and mock helpers."""

from __future__ import annotations

import tempfile
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Markers and CLI options
# ---------------------------------------------------------------------------


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires Docker)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires Docker (Redis + Postgres containers)")
    config.addinivalue_line("markers", "slow: tests that take longer than 30 seconds")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-integration"):
        skip_integration = pytest.mark.skip(reason="need --run-integration to run")
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_integration)


# ---------------------------------------------------------------------------
# Reusable mock asyncpg pool
# ---------------------------------------------------------------------------


class MockAcquireContext:
    """Mimics asyncpg PoolAcquireContext — acquire() returns this directly."""

    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *args):
        return False


def make_mock_pool():
    """Create a mock asyncpg pool that supports async context manager."""
    pool = MagicMock()
    conn = AsyncMock()
    pool.acquire.return_value = MockAcquireContext(conn)
    return pool, conn


# ---------------------------------------------------------------------------
# Key / signer fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_key_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def action_signer(tmp_key_dir):
    from harbor.governance.signing import ActionSigner

    return ActionSigner(f"{tmp_key_dir}/test.key")


# ---------------------------------------------------------------------------
# Telemetry reset
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_telemetry():
    """Reset telemetry state between tests to avoid cross-contamination."""
    yield
    try:
        import harbor.telemetry as tel

        tel._telemetry_initialized = False
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Docker-backed fixtures (lazy — only used with --run-integration)
# ---------------------------------------------------------------------------

try:
    from testcontainers.postgres import PostgresContainer
    from testcontainers.redis import RedisContainer

    HAS_TESTCONTAINERS = True
except ImportError:
    HAS_TESTCONTAINERS = False


@pytest.fixture(scope="session")
def docker_redis():
    if not HAS_TESTCONTAINERS:
        pytest.skip("testcontainers not installed")
    with RedisContainer("redis:7") as container:
        yield container


@pytest.fixture(scope="session")
def docker_postgres():
    if not HAS_TESTCONTAINERS:
        pytest.skip("testcontainers not installed")
    with PostgresContainer(
        "pgvector/pgvector:pg16",
        username="harbor",
        password="harbor",
        dbname="harbor",
    ) as container:
        yield container


@pytest.fixture(scope="session")
def redis_url(docker_redis):
    host = docker_redis.get_container_host_ip()
    port = docker_redis.get_exposed_port(6379)
    return f"redis://{host}:{port}"


@pytest.fixture(scope="session")
def postgres_dsn(docker_postgres):
    return (
        docker_postgres.get_connection_url()
        .replace("psycopg2", "asyncpg", 1)
        .replace("+asyncpg", "")
    )
