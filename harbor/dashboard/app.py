"""Harbor Dashboard — FastAPI + Jinja2 + HTMX on port 3000."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

HARBOR_TEMPORAL_URL = os.environ.get("HARBOR_TEMPORAL_URL", "localhost:7233")
HARBOR_REDIS_URL = os.environ.get("HARBOR_REDIS_URL", "redis://localhost:6379")
HARBOR_POSTGRES_URL = os.environ.get(
    "HARBOR_POSTGRES_URL", "postgresql://harbor:harbor@localhost:5432/harbor"
)
HARBOR_OTLP_ENDPOINT = os.environ.get("HARBOR_OTLP_ENDPOINT")

_TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


@asynccontextmanager
async def lifespan(app: FastAPI):
    from harbor.telemetry import setup_telemetry

    setup_telemetry("harbor-dashboard", HARBOR_OTLP_ENDPOINT)
    yield


app = FastAPI(title="Harbor Dashboard", lifespan=lifespan)


# ── Infrastructure helpers ─────────────────────────────────────────────────────


async def _temporal_client():
    try:
        from temporalio.client import Client

        return await Client.connect(HARBOR_TEMPORAL_URL)
    except Exception:
        return None


async def _redis():
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url(HARBOR_REDIS_URL, decode_responses=True)
        await r.ping()
        return r
    except Exception:
        return None


async def _pg_conn():
    try:
        import asyncpg

        conn = await asyncpg.connect(HARBOR_POSTGRES_URL)
        return conn
    except Exception:
        return None


def _elapsed(start_time) -> str:
    if start_time is None:
        return "—"
    try:
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=UTC)
        delta = datetime.now(UTC) - start_time
        secs = int(delta.total_seconds())
        if secs < 60:
            return f"{secs}s"
        if secs < 3600:
            return f"{secs // 60}m {secs % 60}s"
        return f"{secs // 3600}h {(secs % 3600) // 60}m"
    except Exception:
        return "—"


# ── Routes ─────────────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    workflows: list[dict[str, Any]] = []
    stats = {"active": 0, "agents": 0, "spend": 0.0}

    client = await _temporal_client()
    if client:
        try:
            count = 0
            async for wf in client.list_workflows("WorkflowType = 'AgentWorkflow'"):
                status = wf.status.name if wf.status else "UNKNOWN"
                if status == "RUNNING":
                    stats["active"] += 1
                # Extract agent_id from workflow_id (format: {agent_name}-{hex})
                parts = wf.id.rsplit("-", 1)
                agent_id = parts[0] if len(parts) == 2 else wf.id
                workflows.append(
                    {
                        "workflow_id": wf.id,
                        "agent_id": agent_id,
                        "status": status,
                        "elapsed": _elapsed(wf.start_time),
                    }
                )
                count += 1
                if count >= 20:
                    break
        except Exception:
            pass

    conn = await _pg_conn()
    if conn:
        try:
            row = await conn.fetchrow("SELECT COUNT(DISTINCT agent_id) FROM action_receipts")
            if row:
                stats["agents"] = row[0]
            spend_row = await conn.fetchrow("SELECT COALESCE(SUM(total_usd), 0) FROM agent_spend")
            if spend_row:
                stats["spend"] = float(spend_row[0])
        except Exception:
            pass
        finally:
            await conn.close()

    return templates.TemplateResponse(
        request,
        "index.html",
        {"workflows": workflows, "stats": stats},
    )


@app.get("/workflows/{workflow_id}", response_class=HTMLResponse)
async def workflow_detail(request: Request, workflow_id: str):
    client = await _temporal_client()
    if client is None:
        raise HTTPException(status_code=503, detail="Temporal not available")

    try:
        handle = client.get_workflow_handle(workflow_id)
        desc = await handle.describe()
    except Exception:
        raise HTTPException(status_code=404, detail="Workflow not found")

    status = desc.status.name if desc.status else "UNKNOWN"
    workflow = {
        "id": workflow_id,
        "type": desc.workflow_type,
        "status": status,
        "start_time": str(desc.start_time),
        "elapsed": _elapsed(desc.start_time),
    }

    # Extract agent_id from workflow_id
    parts = workflow_id.rsplit("-", 1)
    agent_id = parts[0] if len(parts) == 2 else workflow_id

    # Load episodic steps from Redis
    steps: list[dict] = []
    r = await _redis()
    if r:
        try:
            from harbor.memory.episodic import EpisodicMemory

            mem = EpisodicMemory(HARBOR_REDIS_URL)
            entries = await mem.get_recent(agent_id, n=50)
            steps = list(reversed(entries))
        except Exception:
            pass
        finally:
            await r.aclose()

    # Load audit receipts from Postgres
    receipts: list[dict] = []
    conn = await _pg_conn()
    if conn:
        try:
            from harbor.governance.signing import ActionSigner
            from harbor.models import ActionReceipt

            rows = await conn.fetch(
                "SELECT receipt_id, agent_id, step, action, result, timestamp, signature "
                "FROM action_receipts WHERE agent_id = $1 ORDER BY step",
                agent_id,
            )
            signer = ActionSigner()
            for row in rows:
                receipt = ActionReceipt(
                    receipt_id=row["receipt_id"],
                    agent_id=row["agent_id"],
                    step=row["step"],
                    action=row["action"],
                    result=row["result"],
                    timestamp=row["timestamp"],
                    signature=row["signature"],
                )
                try:
                    sig_valid = signer.verify(receipt, row["signature"])
                except Exception:
                    sig_valid = False
                receipts.append(
                    {
                        "step": row["step"],
                        "action": row["action"],
                        "receipt_id": row["receipt_id"],
                        "timestamp": str(row["timestamp"]),
                        "sig_valid": sig_valid,
                    }
                )
        except Exception:
            pass
        finally:
            await conn.close()

    return templates.TemplateResponse(
        request,
        "workflow.html",
        {
            "workflow": workflow,
            "steps": steps,
            "receipts": receipts,
        },
    )


@app.post("/workflows/{workflow_id}/approve")
async def approve_workflow(workflow_id: str):
    client = await _temporal_client()
    if client is None:
        raise HTTPException(status_code=503, detail="Temporal not available")
    try:
        handle = client.get_workflow_handle(workflow_id)
        await handle.signal("hitl_approve")
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return RedirectResponse(url=f"/workflows/{workflow_id}", status_code=303)


@app.post("/workflows/{workflow_id}/reject")
async def reject_workflow(workflow_id: str):
    client = await _temporal_client()
    if client is None:
        raise HTTPException(status_code=503, detail="Temporal not available")
    try:
        handle = client.get_workflow_handle(workflow_id)
        await handle.signal("hitl_reject")
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return RedirectResponse(url=f"/workflows/{workflow_id}", status_code=303)


@app.get("/agents", response_class=HTMLResponse)
async def agents_page(request: Request):
    agents: list[dict] = []
    conn = await _pg_conn()
    if conn:
        try:
            rows = await conn.fetch(
                """
                SELECT ar.agent_id,
                       COUNT(*) FILTER (WHERE ar.step = 0) AS total_runs,
                       COUNT(*) AS total_steps,
                       COALESCE(s.total_usd, 0) AS total_spend,
                       MAX(ar.timestamp) AS last_active
                FROM action_receipts ar
                LEFT JOIN agent_spend s ON ar.agent_id = s.agent_id
                GROUP BY ar.agent_id, s.total_usd
                ORDER BY last_active DESC
                """
            )
            for row in rows:
                agents.append(
                    {
                        "agent_id": row["agent_id"],
                        "total_runs": row["total_runs"],
                        "total_steps": row["total_steps"],
                        "total_spend": float(row["total_spend"]),
                        "last_active": str(row["last_active"]),
                    }
                )
        except Exception:
            pass
        finally:
            await conn.close()

    return templates.TemplateResponse(request, "agents.html", {"agents": agents})


@app.get("/audit/{agent_id}", response_class=HTMLResponse)
async def audit_page(request: Request, agent_id: str):
    receipts: list[dict] = []
    conn = await _pg_conn()
    if conn:
        try:
            from harbor.governance.signing import ActionSigner
            from harbor.models import ActionReceipt

            rows = await conn.fetch(
                "SELECT receipt_id, agent_id, step, action, result, timestamp, signature "
                "FROM action_receipts WHERE agent_id = $1 ORDER BY step",
                agent_id,
            )
            signer = ActionSigner()
            for row in rows:
                receipt = ActionReceipt(
                    receipt_id=row["receipt_id"],
                    agent_id=row["agent_id"],
                    step=row["step"],
                    action=row["action"],
                    result=row["result"],
                    timestamp=row["timestamp"],
                    signature=row["signature"],
                )
                try:
                    sig_valid = signer.verify(receipt, row["signature"])
                except Exception:
                    sig_valid = False
                receipts.append(
                    {
                        "step": row["step"],
                        "action": row["action"],
                        "receipt_id": row["receipt_id"],
                        "timestamp": str(row["timestamp"]),
                        "sig_valid": sig_valid,
                    }
                )
        except Exception:
            pass
        finally:
            await conn.close()

    return templates.TemplateResponse(
        request,
        "audit.html",
        {"agent_id": agent_id, "receipts": receipts},
    )


@app.get("/health")
async def health():
    temporal_ok = False
    redis_ok = False
    postgres_ok = False

    client = await _temporal_client()
    temporal_ok = client is not None

    r = await _redis()
    if r:
        redis_ok = True
        await r.aclose()

    conn = await _pg_conn()
    if conn:
        postgres_ok = True
        await conn.close()

    return JSONResponse(
        {
            "status": "ok",
            "temporal": temporal_ok,
            "redis": redis_ok,
            "postgres": postgres_ok,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=3000)
