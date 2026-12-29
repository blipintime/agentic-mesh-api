import json
import logging
import os
import sys
from datetime import UTC, datetime
from logging.handlers import WatchedFileHandler
from pathlib import Path

logger = logging.getLogger("mywebsite_api")
_standard_fields = logging.makeLogRecord({}).__dict__.keys() | {"message", "asctime"}
_railway_levels = {logging.WARNING: "warn", logging.CRITICAL: "error"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _standard_fields
        }
        entry.update(
            timestamp=datetime.fromtimestamp(record.created, UTC).isoformat(),
            level=_railway_levels.get(record.levelno, record.levelname.lower()),
            message=record.getMessage(),
            logger=record.name,
        )
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(level)
    filename = os.getenv("LOG_FILE")
    if filename:
        path = Path(filename).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = WatchedFileHandler(path, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    for previous in logger.handlers[:]:
        logger.removeHandler(previous)
        previous.close()
    logger.addHandler(handler)
    logger.propagate = False
