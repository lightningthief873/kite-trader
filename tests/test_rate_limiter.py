from __future__ import annotations

import itertools

import pytest

from kite_trader.broker.rate_limiter import (
    EndpointType,
    RateLimiter,
    RateLimitTimeoutError,
    TokenBucket,
)
from kite_trader.config import RateLimits


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def test_orders_spaced_at_three_per_second() -> None:
    clk = FakeClock()
    bucket = TokenBucket(3.0, clock=clk, sleep=clk.sleep)
    times = []
    for _ in range(7):
        bucket.acquire()
        times.append(clk.t)
    # First is immediate, then one every 1/3 s.
    assert times[0] == 0
    for a, b in itertools.pairwise(times):
        assert b - a == pytest.approx(1 / 3)
    # No 1-second window [t, t+1) contains more than 3 calls.
    for t0 in times:
        assert sum(1 for t in times if t0 <= t < t0 + 1 - 1e-9) <= 3


def test_refill_after_idle() -> None:
    clk = FakeClock()
    bucket = TokenBucket(1.0, clock=clk, sleep=clk.sleep)
    assert bucket.try_acquire()
    assert not bucket.try_acquire()
    clk.t += 1.0
    assert bucket.try_acquire()


def test_timeout_refunds() -> None:
    clk = FakeClock()
    bucket = TokenBucket(1.0, clock=clk, sleep=clk.sleep)
    bucket.acquire()
    with pytest.raises(RateLimitTimeoutError):
        bucket.acquire(timeout=0.1)
    clk.t += 1.0
    assert bucket.try_acquire()  # the failed reservation was refunded


def test_buckets_are_independent() -> None:
    clk = FakeClock()
    limiter = RateLimiter.from_settings(RateLimits(), clock=clk, sleep=clk.sleep)
    limiter.acquire(EndpointType.QUOTE)
    limiter.acquire(EndpointType.ORDER)  # does not wait on the quote bucket
    assert clk.sleeps == []
    limiter.acquire(EndpointType.QUOTE)
    assert clk.sleeps == [pytest.approx(1.0)]
