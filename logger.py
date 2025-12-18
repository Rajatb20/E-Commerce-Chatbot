"""
Logging Configuration Module

Provides structured logging with file and console handlers,
correlation IDs for request tracking, and performance metrics.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional
from logging.handlers import RotatingFileHandler
import uuid
from contextvars import ContextVar

# Context variable for request correlation
correlation_id: ContextVar[str] = ContextVar("correlation_id", default="")


class CorrelationFilter(logging.Filter):
    """Add correlation ID to log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id.get() or "-"
        return True


class ColoredFormatter(logging.Formatter):
    """Colored console output formatter."""
    
    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"
    
    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    app_name: str = "chatbot",
    enable_file_logging: bool = True,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up application logging with console and file handlers.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        app_name: Application name for logger
        enable_file_logging: Whether to log to files
        max_file_size: Maximum log file size before rotation
        backup_count: Number of backup files to keep
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(app_name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Add correlation filter
    correlation_filter = CorrelationFilter()
    
    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_format = ColoredFormatter(
        "%(asctime)s | %(levelname)-8s | %(correlation_id)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    console_handler.addFilter(correlation_filter)
    logger.addHandler(console_handler)
    
    # File handler (if enabled)
    if enable_file_logging:
        log_path = Path(log_dir)
        log_path.mkdir(exist_ok=True)
        
        # Main log file
        file_handler = RotatingFileHandler(
            log_path / f"{app_name}.log",
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(correlation_id)s | %(name)s | %(funcName)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        file_handler.addFilter(correlation_filter)
        logger.addHandler(file_handler)
        
        # Error log file (errors only)
        error_handler = RotatingFileHandler(
            log_path / f"{app_name}_error.log",
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding="utf-8"
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_format)
        error_handler.addFilter(correlation_filter)
        logger.addHandler(error_handler)
    
    return logger


def get_logger(name: str = "chatbot") -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)


def set_correlation_id(cid: Optional[str] = None) -> str:
    """
    Set correlation ID for current context.
    
    Args:
        cid: Correlation ID to set, or None to generate new one
        
    Returns:
        The correlation ID that was set
    """
    if cid is None:
        cid = str(uuid.uuid4())[:8]
    correlation_id.set(cid)
    return cid


def get_correlation_id() -> str:
    """Get current correlation ID."""
    return correlation_id.get()


class LogTimer:
    """Context manager for timing operations."""
    
    def __init__(self, logger: logging.Logger, operation: str, level: int = logging.DEBUG):
        self.logger = logger
        self.operation = operation
        self.level = level
        self.start_time: Optional[datetime] = None
    
    def __enter__(self) -> "LogTimer":
        self.start_time = datetime.now()
        self.logger.log(self.level, f"Starting: {self.operation}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        duration = (datetime.now() - self.start_time).total_seconds()
        if exc_type:
            self.logger.error(f"Failed: {self.operation} (took {duration:.3f}s) - {exc_val}")
        else:
            self.logger.log(self.level, f"Completed: {self.operation} (took {duration:.3f}s)")


# Initialize default logger on import
_default_logger: Optional[logging.Logger] = None


def init_logger(level: str = "INFO") -> logging.Logger:
    """Initialize the default logger."""
    global _default_logger
    _default_logger = setup_logging(level=level)
    return _default_logger


def log() -> logging.Logger:
    """Get the default logger, initializing if needed."""
    global _default_logger
    if _default_logger is None:
        _default_logger = setup_logging()
    return _default_logger
