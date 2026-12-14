import platform

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent_mesh import router as agent_router
from app_logging import configure_logging
from fe_auth import login
from fe_auth import router as auth_router

configure_logging()
app = FastAPI(title="MyWebsite API", version="0.1.0")
app.include_router(auth_router)
app.include_router(agent_router)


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
