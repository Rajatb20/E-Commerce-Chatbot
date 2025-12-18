"""
Utility Functions Module

Provides retry logic, async helpers, and common utilities.
"""

import asyncio
import functools
import time
from typing import TypeVar, Callable, Optional, Any, Type
from dataclasses import dataclass

from logger import get_logger

T = TypeVar("T")


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


class RetryError(Exception):
    """Raised when all retry attempts are exhausted."""
    
    def __init__(self, message: str, last_exception: Optional[Exception] = None):
        super().__init__(message)
        self.last_exception = last_exception


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable[[Exception, int], None]] = None
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries
        exponential_base: Base for exponential backoff
        exceptions: Tuple of exceptions to catch and retry
        on_retry: Optional callback called on each retry with (exception, attempt)
        
    Returns:
        Decorated function with retry logic
        
    Example:
        @retry_with_backoff(max_retries=3, exceptions=(APIError,))
        def call_api():
            return api.request()
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            logger = get_logger("retry")
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(f"{func.__name__} failed after {max_retries + 1} attempts: {e}")
                        raise RetryError(
                            f"Failed after {max_retries + 1} attempts",
                            last_exception
                        ) from e
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (exponential_base ** attempt), max_delay)
                    
                    # Add jitter (±25%)
                    import random
                    delay *= (0.75 + random.random() * 0.5)
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    
                    if on_retry:
                        on_retry(e, attempt + 1)
                    
                    time.sleep(delay)
            
            # Should never reach here, but for type safety
            raise RetryError("Unexpected retry exit", last_exception)
        
        return wrapper
    return decorator


def async_retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    Async version of retry decorator with exponential backoff.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            logger = get_logger("retry")
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(f"{func.__name__} failed after {max_retries + 1} attempts: {e}")
                        raise RetryError(
                            f"Failed after {max_retries + 1} attempts",
                            last_exception
                        ) from e
                    
                    import random
                    delay = min(base_delay * (exponential_base ** attempt), max_delay)
                    delay *= (0.75 + random.random() * 0.5)
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    
                    await asyncio.sleep(delay)
            
            raise RetryError("Unexpected retry exit", last_exception)
        
        return wrapper
    return decorator


class RateLimiter:
    """Simple rate limiter using token bucket algorithm."""
    
    def __init__(self, calls_per_minute: int = 60):
        self.calls_per_minute = calls_per_minute
        self.tokens = calls_per_minute
        self.last_update = time.time()
        self._lock = asyncio.Lock() if asyncio.get_event_loop().is_running() else None
    
    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_update
        refill = elapsed * (self.calls_per_minute / 60.0)
        self.tokens = min(self.calls_per_minute, self.tokens + refill)
        self.last_update = now
    
    def acquire(self, blocking: bool = True) -> bool:
        """
        Acquire a token for making a request.
        
        Args:
            blocking: If True, wait for token availability
            
        Returns:
            True if token acquired, False otherwise
        """
        self._refill()
        
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        
        if blocking:
            wait_time = (1 - self.tokens) / (self.calls_per_minute / 60.0)
            time.sleep(wait_time)
            self._refill()
            self.tokens -= 1
            return True
        
        return False
    
    async def acquire_async(self) -> bool:
        """Async version of acquire."""
        self._refill()
        
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        
        wait_time = (1 - self.tokens) / (self.calls_per_minute / 60.0)
        await asyncio.sleep(wait_time)
        self._refill()
        self.tokens -= 1
        return True


def truncate_string(s: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate string to max length with suffix."""
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix


def safe_json_loads(data: str, default: Any = None) -> Any:
    """Safely parse JSON with default value on failure."""
    import json
    try:
        return json.loads(data)
    except (json.JSONDecodeError, TypeError):
        return default
