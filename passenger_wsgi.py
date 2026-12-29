import asyncio
import os
import sys
from pathlib import Path

from a2wsgi import ASGIMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Configure Passenger's file logging before main initializes the logger.
if not os.getenv("LOG_FILE"):
    os.environ["LOG_FILE"] = str(Path.home() / "logs" / "mywebsite-api.jsonl")

from agentic_mesh_api.app_logging import logger
from agentic_mesh_api.main import app, log_hourly

hourly_task: asyncio.Task[None] | None = None


def _ensure_hourly_task() -> None:
    global hourly_task

    # Must run on the worker's event loop thread.
    loop = asyncio.get_running_loop()
    if hourly_task is None or hourly_task.get_loop() is not loop or hourly_task.done():
        hourly_task = loop.create_task(log_hourly())


async def passenger_app(scope, receive, send):
    # Re-ensure on each request in case Passenger forked a new worker process.
    _ensure_hourly_task()
    await app(scope, receive, send)


application = ASGIMiddleware(passenger_app)
# ASGIMiddleware initializes its loop lazily, so start it now instead of
# waiting for the first HTTP request.
application.loop.call_soon_threadsafe(_ensure_hourly_task)

# ASGIMiddleware does not run the FastAPI lifespan.
logger.info("Started successfully.")
