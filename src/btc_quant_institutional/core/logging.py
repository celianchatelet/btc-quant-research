
from __future__ import annotations

import logging
from logging import Logger
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from .constants import (
    DEFAULT_LOGGER_NAME,
    DEFAULT_LOG_LEVEL,
    DEFAULT_LOG_FORMAT,
    DEFAULT_LOG_DATE_FORMAT,
)
from .exceptions import LoggingError


# ============================================================================
# INTERNAL HELPERS
# ============================================================================


def _normalize_log_level(level: str | int) -> int:
    """
    Normalize a log level provided as string or integer.

    Parameters
    ----------
    level:
        Logging level such as "INFO", "DEBUG", or logging.INFO.

    Returns
    -------
    int
        Normalized logging level.

    Raises
    ------
    LoggingError
        If the level is invalid.
    """
    if isinstance(level, int):
        return level

    if not isinstance(level, str):
        raise LoggingError(
            "Invalid log level type.",
            provided_type=type(level).__name__,
        )

    normalized = level.strip().upper()
    numeric = logging.getLevelName(normalized)

    if isinstance(numeric, int):
        return numeric

    raise LoggingError(
        "Invalid log level value.",
        provided_level=level,
    )


def _build_formatter() -> logging.Formatter:
    """
    Build the default project log formatter.
    """
    return logging.Formatter(
        fmt=DEFAULT_LOG_FORMAT,
        datefmt=DEFAULT_LOG_DATE_FORMAT,
    )


def _has_handler_of_type(logger: Logger, handler_type: type[logging.Handler]) -> bool:
    """
    Check whether a logger already owns a handler of a given type.
    """
    return any(isinstance(handler, handler_type) for handler in logger.handlers)


def _has_file_handler_for_path(logger: Logger, log_file: Path) -> bool:
    """
    Check whether a logger already has a file handler targeting the same path.
    """
    resolved_target = str(log_file.resolve())

    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            try:
                if Path(handler.baseFilename).resolve().as_posix() == Path(resolved_target).as_posix():
                    return True
            except Exception:
                continue

    return False


# ============================================================================
# HANDLER BUILDERS
# ============================================================================


def build_console_handler(level: str | int = DEFAULT_LOG_LEVEL) -> logging.StreamHandler:
    """
    Create a console stream handler.

    Parameters
    ----------
    level:
        Handler log level.

    Returns
    -------
    logging.StreamHandler
    """
    handler = logging.StreamHandler()
    handler.setLevel(_normalize_log_level(level))
    handler.setFormatter(_build_formatter())
    return handler


def build_file_handler(
    log_file: str | Path,
    level: str | int = DEFAULT_LOG_LEVEL,
    max_bytes: int = 5_000_000,
    backup_count: int = 3,
) -> RotatingFileHandler:
    """
    Create a rotating file handler.

    Parameters
    ----------
    log_file:
        Path to the log file.
    level:
        Handler log level.
    max_bytes:
        Maximum size of a single log file before rotation.
    backup_count:
        Number of rotated log files to keep.

    Returns
    -------
    RotatingFileHandler

    Raises
    ------
    LoggingError
        If handler creation fails.
    """
    try:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        handler.setLevel(_normalize_log_level(level))
        handler.setFormatter(_build_formatter())
        return handler
    except Exception as exc:
        raise LoggingError(
            "Failed to create file logging handler.",
            log_file=str(log_file),
        ) from exc


# ============================================================================
# LOGGER SETUP
# ============================================================================


def setup_logger(
    name: str = DEFAULT_LOGGER_NAME,
    level: str | int = DEFAULT_LOG_LEVEL,
    *,
    log_file: str | Path | None = None,
    console: bool = True,
    propagate: bool = False,
    max_bytes: int = 5_000_000,
    backup_count: int = 3,
) -> Logger:
    """
    Configure and return a project logger.

    This function is idempotent in practice:
    - it avoids adding duplicate console handlers
    - it avoids adding duplicate file handlers for the same path

    Parameters
    ----------
    name:
        Logger name.
    level:
        Logger level.
    log_file:
        Optional file path for rotating file logs.
    console:
        Whether to attach a console handler.
    propagate:
        Whether records should propagate to parent loggers.
    max_bytes:
        Rotation threshold for file logs.
    backup_count:
        Number of rotated files to keep.

    Returns
    -------
    Logger

    Raises
    ------
    LoggingError
        If logger initialization fails.
    """
    try:
        logger = logging.getLogger(name)
        normalized_level = _normalize_log_level(level)

        logger.setLevel(normalized_level)
        logger.propagate = propagate

        if console and not _has_handler_of_type(logger, logging.StreamHandler):
            logger.addHandler(build_console_handler(level=normalized_level))

        if log_file is not None:
            log_path = Path(log_file)
            if not _has_file_handler_for_path(logger, log_path):
                logger.addHandler(
                    build_file_handler(
                        log_file=log_path,
                        level=normalized_level,
                        max_bytes=max_bytes,
                        backup_count=backup_count,
                    )
                )

        return logger
    except LoggingError:
        raise
    except Exception as exc:
        raise LoggingError(
            "Failed to initialize logger.",
            logger_name=name,
        ) from exc


def get_logger(name: Optional[str] = None) -> Logger:
    """
    Get a logger by name.

    This does not configure handlers by itself. It simply returns the logger
    object from the logging registry.

    Parameters
    ----------
    name:
        Logger name. If omitted, the project default logger is returned.
    """
    return logging.getLogger(name or DEFAULT_LOGGER_NAME)


def configure_root_logging(level: str | int = DEFAULT_LOG_LEVEL) -> None:
    """
    Configure the Python root logger once with a basic console setup.

    This helper is useful in scripts or notebooks, but application code should
    usually prefer `setup_logger(...)` with an explicit project logger name.
    """
    normalized_level = _normalize_log_level(level)

    root_logger = logging.getLogger()
    root_logger.setLevel(normalized_level)

    if not _has_handler_of_type(root_logger, logging.StreamHandler):
        root_logger.addHandler(build_console_handler(level=normalized_level))


# ============================================================================
# MAINTENANCE / INSPECTION HELPERS
# ============================================================================


def clear_logger_handlers(name: str = DEFAULT_LOGGER_NAME) -> Logger:
    """
    Remove and close all handlers attached to the target logger.

    Useful in tests to avoid handler accumulation across test runs.
    """
    logger = logging.getLogger(name)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    return logger


def logger_is_configured(name: str = DEFAULT_LOGGER_NAME) -> bool:
    """
    Return True if the logger has at least one handler attached.
    """
    logger = logging.getLogger(name)
    return len(logger.handlers) > 0


def list_logger_handlers(name: str = DEFAULT_LOGGER_NAME) -> list[str]:
    """
    Return a human-readable list of attached handler class names.
    """
    logger = logging.getLogger(name)
    return [handler.__class__.__name__ for handler in logger.handlers]