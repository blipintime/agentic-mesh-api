import asyncio
import platform
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent_mesh import router as agent_router
from app_logging import configure_logging, logger
from fe_auth import login
from fe_auth import router as auth_router

async def log_hourly() -> None:
    while True:
        await asyncio.sleep(60 * 60)
        logger.debug("Hourly task ran.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with asyncio.TaskGroup() as tasks:
        hourly_task = tasks.create_task(log_hourly())
        try:
            yield
        finally:
            hourly_task.cancel()


configure_logging()
app = FastAPI(title="Agentic Mesh API", version="0.1.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(agent_router)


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
