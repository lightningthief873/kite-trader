"""Thread-safe token-bucket rate limiting with one bucket per Kite endpoint class."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from enum import StrEnum

from kite_trader.config import RateLimits


class EndpointType(StrEnum):
    ORDER = "order"  # place / modify / cancel
    QUOTE = "quote"  # ltp / quote / ohlc
    HISTORICAL = "historical"
    OTHER = "other"  # orders, positions, margins, profile...


class RateLimitTimeoutError(Exception):
    """Waiting for a token would exceed the caller's timeout."""


class TokenBucket:
    """Classic token bucket. ``capacity`` defaults to 1 so calls are evenly spaced
    (no bursts): at ``rate=3`` there are never more than 3 calls in any 1s window."""

    def __init__(
        self,
        rate: float,
        capacity: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate = rate
        self.capacity = capacity
        self._clock = clock
        self._sleep = sleep
        self._tokens = capacity
        self._last = clock()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def acquire(self, tokens: float = 1.0, timeout: float | None = None) -> float:
        """Block until ``tokens`` are available. Returns seconds waited.

        Reserves tokens up front (the balance may go negative), so concurrent callers
        queue fairly and nobody spins.
        """
        with self._lock:
            self._refill()
            self._tokens -= tokens
            wait = -self._tokens / self.rate if self._tokens < 0 else 0.0
            if timeout is not None and wait > timeout:
                self._tokens += tokens
                raise RateLimitTimeoutError(f"need {wait:.3f}s, timeout {timeout:.3f}s")
        if wait > 0:
            self._sleep(wait)
        return wait


class RateLimiter:
    def __init__(
        self,
        rates: Mapping[EndpointType, float],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        missing = set(EndpointType) - set(rates)
        if missing:
            raise ValueError(f"missing rates for {sorted(missing)}")
        self._buckets = {ep: TokenBucket(r, clock=clock, sleep=sleep) for ep, r in rates.items()}

    @classmethod
    def from_settings(
        cls,
        limits: RateLimits,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> RateLimiter:
        return cls(
            {
                EndpointType.ORDER: limits.orders_per_sec,
                EndpointType.QUOTE: limits.quote_per_sec,
                EndpointType.HISTORICAL: limits.historical_per_sec,
                EndpointType.OTHER: limits.other_per_sec,
            },
            clock=clock,
            sleep=sleep,
        )

    def acquire(self, endpoint: EndpointType, timeout: float | None = None) -> float:
        return self._buckets[endpoint].acquire(timeout=timeout)

    def bucket(self, endpoint: EndpointType) -> TokenBucket:
        return self._buckets[endpoint]
