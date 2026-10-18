"""
logger.py
=========
Centralized logging configuration used across every module in the project.

Provides a single `get_logger()` factory so that all modules (preprocessing,
training, inference, dashboard) emit consistently formatted logs to both the
console and a rotating log file, making the system production-friendly and
easy to debug/audit.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FORMAT = "[%(asctime)s] %(levelname)-8s %(name)s:%(lineno)d - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_CONFIGURED_LOGGERS: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Create (or fetch a cached) logger with a console handler and, optionally,
    a rotating file handler.

    Parameters
    ----------
    name:
        Logger name, conventionally `__name__` of the calling module.
    log_file:
        Optional path to a log file. If provided, logs are also written there
        with automatic rotation (5 MB per file, 5 backups retained).
    level:
        Minimum severity level to emit (default: INFO).

    Returns
    -------
    logging.Logger
        A fully configured logger instance.
    """
    cache_key = f"{name}:{log_file}"
    if cache_key in _CONFIGURED_LOGGERS:
        return _CONFIGURED_LOGGERS[cache_key]

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(level)
        logger.addHandler(console_handler)

        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
            logger.addHandler(file_handler)

    _CONFIGURED_LOGGERS[cache_key] = logger
    return logger
