import json
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from logging.handlers import WatchedFileHandler
from pathlib import Path

from fastapi import HTTPException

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


def search_event_log(query: str) -> list[dict[str, str]]:
    filename = os.getenv("LOG_FILE")
    if not filename:
        raise HTTPException(503, "Event log is unavailable")

    now = datetime.now(UTC)
    cutoff = now - timedelta(hours=24)
    results: list[dict[str, str]] = []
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

    return results
