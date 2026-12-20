import asyncio
import platform
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.routing import Route

from agent_mesh import router as agent_router
from app_logging import configure_logging, logger, search_event_log
from fe_auth import login, require_login
from fe_auth import router as auth_router
from mesh_mcp import build_agent_card, create_mcp_asgi_app

mcp_http_app = create_mcp_asgi_app()

async def log_hourly() -> None:
    while True:
        await asyncio.sleep(60 * 60)
        logger.debug("Hourly task ran.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp_http_app.run():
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
app.router.routes.append(Route("/mcp", mcp_http_app))


@app.get("/event-search", dependencies=[Depends(require_login)])
def search_events(
    query: Annotated[str, Query(min_length=1)], response: Response
) -> list[dict[str, str]]:
    results = search_event_log(query)
    response.headers["Cache-Control"] = "no-store"
    return results


@app.get("/.well-known/agent-card.json")
def read_agent_card(request: Request) -> dict[str, object]:
    card = build_agent_card(base_url=str(request.base_url).rstrip("/"))
    card["documentationUrl"] = str(request.url_for("swagger_ui_html"))
    card["supportedInterfaces"][0]["url"] = str(request.url_for("send_animal_message")).removesuffix(
        "/message:send"
    )
    card["invoke"]["url"] = str(request.url_for("invoke_service"))
    return card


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
