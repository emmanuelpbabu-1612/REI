"""Structured JSON logging with secret redaction."""

from __future__ import annotations

import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from ..config.paths import ensure_private_dir
from ..memory.secrets import SecretDetector

_LOGGER_NAME = "rei.assistant"
_REDACTOR = SecretDetector()


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _REDACTOR.redact(record.msg)
        if record.args:
            record.args = _REDACTOR.redact_value(record.args)
        for key in ("trace_id", "component"):
            if hasattr(record, key):
                value = getattr(record, key)
                if isinstance(value, str):
                    setattr(record, key, _REDACTOR.redact(value))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": record.created,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", ""),
            "component": getattr(record, "component", record.name),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    level: str = "INFO",
    json_file: str | Path | None = None,
    *,
    stream: Any = None,
) -> logging.Logger:
    """Configure the assistant logger without touching unrelated loggers."""
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_rei_assistant", False):
            logger.removeHandler(handler)
            handler.close()
    redactor = RedactingFilter()
    stream_handler = logging.StreamHandler(stream or sys.stderr)
    stream_handler.setFormatter(
        logging.Formatter("%(levelname)s %(name)s: %(message)s")
    )
    stream_handler.addFilter(redactor)
    stream_handler._rei_assistant = True  # type: ignore[attr-defined]
    logger.addHandler(stream_handler)
    if json_file is not None:
        path = Path(json_file)
        ensure_private_dir(path.parent)
        if not path.exists():
            fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        os.chmod(path, 0o600)
        file_handler = RotatingFileHandler(
            path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        os.chmod(path, 0o600)
        file_handler.setFormatter(JsonFormatter())
        file_handler.addFilter(redactor)
        file_handler._rei_assistant = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    return logger


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"{_LOGGER_NAME}.{component}")
