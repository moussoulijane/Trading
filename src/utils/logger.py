"""
Logging Configuration Module
============================

Configures structured logging using loguru.
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger

from .config import get_config


def setup_logger(
    log_dir: Optional[str] = None,
    log_level: Optional[str] = None,
    module_name: str = "trading"
) -> "logger":
    """
    Configure and return a logger instance.

    Args:
        log_dir: Directory for log files. Defaults to logs/
        log_level: Logging level. Defaults to config value or INFO
        module_name: Name for the log file

    Returns:
        Configured logger instance
    """
    # Remove default handler
    logger.remove()

    # Get configuration
    log_level = log_level or get_config("system.log_level", "INFO")
    log_format = get_config(
        "logging.format",
        "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    )
    rotation = get_config("logging.rotation", "10 MB")
    retention = get_config("logging.retention", "30 days")
    compression = get_config("logging.compression", "zip")

    # Console handler
    logger.add(
        sys.stderr,
        format=log_format,
        level=log_level,
        colorize=True
    )

    # File handler
    if log_dir is None:
        log_dir = Path(__file__).parent.parent.parent / "logs"
    else:
        log_dir = Path(log_dir)

    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{module_name}.log"
    logger.add(
        log_file,
        format=log_format,
        level=log_level,
        rotation=rotation,
        retention=retention,
        compression=compression
    )

    # Error log (separate file for errors only)
    error_log = log_dir / f"{module_name}_errors.log"
    logger.add(
        error_log,
        format=log_format,
        level="ERROR",
        rotation=rotation,
        retention=retention,
        compression=compression
    )

    return logger


def get_logger():
    """
    Get the configured logger instance.

    Returns:
        Logger instance
    """
    return logger
