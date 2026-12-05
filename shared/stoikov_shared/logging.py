"""Structured JSON logging foundation (spec section 19).

Every log line is a single JSON object with the fields required to reconstruct
a decision after the fact. Never pass secrets through ``extra``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional

_SECRET_KEYS = {"api_key", "password", "secret", "token", "authorization", "credential"}

_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "asctime", "taskName",
}


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("***" if str(k).lower() in _SECRET_KEYS else _scrub(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "timestamp_ns": int(record.created * 1e9),
            "service": getattr(record, "service", self.service),
            "level": record.levelname,
            "logger": record.name,
            "process_id": os.getpid(),
            "message": record.getMessage(),
        }
        for key, val in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = _scrub(val)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = {
            k: _scrub(v)
            for k, v in record.__dict__.items()
            if k not in _RESERVED and not k.startswith("_")
        }
        if extras:
            return f"{base} {json.dumps(extras, default=str)}"
        return base


def configure_logging(
    service: str,
    level: Optional[str] = None,
    json_output: Optional[bool] = None,
    log_dir: Optional[str] = None,
    max_bytes: int = 32 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Configure root logging once. Idempotent for a given service name."""
    lvl = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    as_json = json_output if json_output is not None else os.environ.get("LOG_JSON", "1") == "1"

    root = logging.getLogger()
    root.setLevel(getattr(logging, lvl, logging.INFO))

    marker = f"_stoikov_configured_{service}"
    if getattr(root, marker, False):
        return logging.getLogger(service)
    setattr(root, marker, True)

    for handler in list(root.handlers):
        root.removeHandler(handler)

    fmt: logging.Formatter = JsonFormatter(service) if as_json else PlainFormatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    try:
        target_dir = Path(log_dir or os.environ.get("LOG_DIR", "logs"))
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / f"{service}.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        pass

    return logging.getLogger(service)


class StructuredLogger:
    """Logger proxy that turns arbitrary kwargs into structured fields.

    ``logger.info("msg", instrument_id="X")`` merges ``instrument_id`` into
    ``extra`` so the JSON formatter emits it as a first-class field.

    This is deliberately *not* a ``logging.LoggerAdapter``: the adapter's
    ``log(level, msg, ...)`` signature makes ``level=`` (and other reserved
    names) unusable as structured field names. Here every call goes through
    ``_emit`` which moves non-stdlib kwargs into ``extra``.
    """

    _STDLIB_KWARGS = frozenset({"exc_info", "stack_info", "stacklevel", "extra"})

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _emit(self, level: int, msg: str, args: tuple, kwargs: dict) -> None:
        if not self._logger.isEnabledFor(level):
            return
        structured = {k: v for k, v in kwargs.items() if k not in self._STDLIB_KWARGS}
        passthrough = {k: v for k, v in kwargs.items() if k in self._STDLIB_KWARGS}
        if structured:
            merged = dict(passthrough.get("extra") or {})
            merged.update(structured)
            passthrough["extra"] = merged
        self._logger.log(level, msg, *args, **passthrough)

    def debug(self, msg, *args, **kwargs):
        self._emit(logging.DEBUG, msg, args, kwargs)

    def info(self, msg, *args, **kwargs):
        self._emit(logging.INFO, msg, args, kwargs)

    def warning(self, msg, *args, **kwargs):
        self._emit(logging.WARNING, msg, args, kwargs)

    def error(self, msg, *args, **kwargs):
        self._emit(logging.ERROR, msg, args, kwargs)

    def critical(self, msg, *args, **kwargs):
        self._emit(logging.CRITICAL, msg, args, kwargs)

    def exception(self, msg, *args, **kwargs):
        kwargs["exc_info"] = kwargs.get("exc_info", True)
        self._emit(logging.ERROR, msg, args, kwargs)

    def isEnabledFor(self, level: int) -> bool:
        return self._logger.isEnabledFor(level)

    @property
    def name(self) -> str:
        return self._logger.name

    def setLevel(self, level) -> None:
        self._logger.setLevel(level)


def get_logger(name: str) -> StructuredLogger:
    return StructuredLogger(logging.getLogger(name))
