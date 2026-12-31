import asyncio
import json
import os
import platform
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agentic_mesh_api.agent_mesh import router as agent_router
from agentic_mesh_api.app_logging import configure_logging, logger
from agentic_mesh_api.fe_auth import login, require_login
from agentic_mesh_api.fe_auth import router as auth_router

async def log_hourly() -> None:
    while True:
        await asyncio.sleep(60 * 60)
        logger.info("Hourly task ran.")


def _initialize_rag_db_if_configured() -> dict[str, int] | None:
    if os.getenv("RAG_ENABLED") != "true":
        return None
    postgres_configured = any(
        (os.getenv(name) or "").strip()
        for name in ("DATABASE_URL", "POSTGRES_URL", "POSTGRES_HOST")
    )
    if not postgres_configured:
        return None

    from agentic_mesh_api.rag.seed import seed_db

    return seed_db()


@asynccontextmanager
async def lifespan(app: FastAPI):
    counts = await asyncio.to_thread(_initialize_rag_db_if_configured)
    if counts is not None:
        logger.info("AR RAG database ready", extra=counts)
    async with asyncio.TaskGroup() as tasks:
        hourly_task = tasks.create_task(log_hourly())
        try:
            logger.info("Started successfully.")
            yield
        finally:
            hourly_task.cancel()


configure_logging()
app = FastAPI(title="Agentic Mesh API", version="0.1.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(agent_router)


@app.get("/event-search", dependencies=[Depends(require_login)])
def search_events(
    query: Annotated[str, Query(min_length=1)], response: Response
) -> list[dict[str, str]]:
    filename = os.getenv("LOG_FILE")
    if not filename:
        raise HTTPException(503, "Event log is unavailable")

    now = datetime.now(UTC)
    cutoff = now - timedelta(hours=24)
    results = []
    try:
        with Path(filename).expanduser().open(encoding="utf-8", errors="replace") as log:
            for line in log:
                try:
                    entry = json.loads(line)
                    timestamp = datetime.fromisoformat(entry["timestamp"])
                except (ValueError, KeyError, TypeError):
                    continue
                if timestamp.tzinfo is None or not cutoff <= timestamp <= now:
                    continue
                if query in json.dumps(entry, ensure_ascii=False):
                    results.append({
                        field: entry[field]
                        for field in ("timestamp", "level", "message")
                        if isinstance(entry.get(field), str)
                    })
    except (OSError, RuntimeError) as exc:
        raise HTTPException(503, "Event log is unavailable") from exc

    response.headers["Cache-Control"] = "no-store"
    return results


@app.get("/.well-known/agent-card.json")
def read_agent_card(request: Request) -> dict[str, object]:
    return {
        "name": app.title,
        "description": "Authenticated gateway for question answering: revenue reports, and other lookups.",
        "version": app.version,
        "documentationUrl": str(request.url_for("swagger_ui_html")),
        "supportedInterfaces": [
            {
                "url": str(request.url_for("send_animal_message")).removesuffix("/message:send"),
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "1.0",
            },
        ],
        "securitySchemes": {"bearer": {"httpAuthSecurityScheme": {"scheme": "bearer"}}},
        "securityRequirements": [{"schemes": {"bearer": {"scopes": []}}}],
        "capabilities": {},
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "animal.name",
                "name": "Random animal name",
                "description": "Return the name of a randomly selected animal. Send an empty input object.",
                "tags": ["animals", "random"],
            },
            {
                "id": "monthly.report",
                "name": "Sample monthly revenue report",
                "description": "Send the text monthly.report to receive a randomly generated total_revenue.",
                "tags": ["revenue", "random"],
                "outputModes": ["application/json"],
            },
        ],
        "invoke": {
            "url": str(request.url_for("invoke_service")),
            "method": "POST",
            "authentication": "bearer",
            "bodyFields": ["service", "input"],
        },
    }


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    if request.scope.get("endpoint") is login:
        return JSONResponse(status_code=422, content={"detail": "Invalid login request"})
    return await request_validation_exception_handler(request, exc)


class DemoItem(BaseModel):
    """Payload model for the demo POST endpoint."""

    name: str
    description: str | None = None


@app.get("/")
def read_root() -> dict[str, str]:
    """Return a health greeting along with the running Python version."""
    return {
        "message": "It works!",
        "python_version": platform.python_version(),
    }


@app.get("/demo")
def read_demo(name: str = "world") -> dict[str, str]:
    """Demo GET endpoint that greets the caller."""
    return {"message": f"Hello, {name}!"}


@app.post("/demo", status_code=201)
def create_demo_item(item: DemoItem) -> dict[str, str | DemoItem]:
    """Demo POST endpoint that echoes the submitted item."""
    return {
        "message": "Item received",
        "item": item,
    }
