import asyncio

from a2wsgi import ASGIMiddleware

from app_logging import logger
from main import app, log_hourly

hourly_task: asyncio.Task[None] | None = None


async def passenger_app(scope, receive, send):
    global hourly_task

    # Start on the worker's event loop, which the adapter initializes on demand.
    loop = asyncio.get_running_loop()
    if hourly_task is None or hourly_task.get_loop() is not loop or hourly_task.done():
        hourly_task = loop.create_task(log_hourly())
    await app(scope, receive, send)

application = ASGIMiddleware(passenger_app)

# ASGIMiddleware does not run the FastAPI lifespan.
logger.info("Started successfully.")
