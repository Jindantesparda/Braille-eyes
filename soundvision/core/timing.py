"""Timing utilities: clocks, rate estimation, and low-overhead stage profiling.

Everything is built on ``time.perf_counter`` (monotonic, highest resolution
available) because latency work must never use wall-clock time.  ``time.time``
is available separately for log correlation.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Optional

__all__ = [
    "now",
    "wall_time",
    "RateMeter",
    "RollingStats",
    "StageTimer",
    "Stopwatch",
]


def now() -> float:
    """Monotonic seconds.  The single time base for the whole system."""
    return time.perf_counter()


def wall_time() -> float:
    """UNIX epoch seconds.  Only for logging against external events."""
    return time.time()


class RateMeter:
    """Estimates an event rate over a sliding window.

    Also reports jitter-free "average interval", which is more useful than the
    instantaneous rate when diagnosing a stuttering pipeline.
    """

    __slots__ = ("_stamps", "_window_s", "_count", "_last")

    def __init__(self, window_s: float = 2.0) -> None:
        self._window_s = float(window_s)
        self._stamps: Deque[float] = deque()
        self._count = 0
        self._last: Optional[float] = None

    def tick(self, timestamp: Optional[float] = None) -> None:
        t = now() if timestamp is None else timestamp
        self._stamps.append(t)
        self._count += 1
        self._last = t
        cutoff = t - self._window_s
        stamps = self._stamps
        while stamps and stamps[0] < cutoff:
            stamps.popleft()

    @property
    def rate_hz(self) -> float:
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        if span <= 0.0:
            return 0.0
        return (len(self._stamps) - 1) / span

    @property
    def mean_interval_s(self) -> float:
        r = self.rate_hz
        return 1.0 / r if r > 0.0 else 0.0

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._stamps.clear()


class RollingStats:
    """Min/mean/max/percentile statistics over a sliding window.

    Uses a bounded deque of raw samples.  Sized for diagnostics only - never
    used inside the audio callback's control path.
    """

    __slots__ = ("_samples", "_window", "_total", "_count")

    def __init__(self, window: int = 256) -> None:
        self._window = int(window)
        self._samples: Deque[float] = deque(maxlen=self._window)
        self._total = 0.0
        self._count = 0

    def add(self, value: float) -> None:
        self._samples.append(float(value))
        self._total += float(value)
        self._count += 1

    @property
    def n(self) -> int:
        return len(self._samples)

    @property
    def mean(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    @property
    def lifetime_mean(self) -> float:
        return self._total / self._count if self._count else 0.0

    @property
    def min(self) -> float:
        return min(self._samples) if self._samples else 0.0

    @property
    def max(self) -> float:
        return max(self._samples) if self._samples else 0.0

    def percentile(self, q: float) -> float:
        if not self._samples:
            return 0.0
        ordered = sorted(self._samples)
        if len(ordered) == 1:
            return ordered[0]
        pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        frac = pos - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    def reset(self) -> None:
        self._samples.clear()
        self._total = 0.0
        self._count = 0


class StageTimer:
    """Accumulates time spent in a named pipeline stage.

    Deliberately minimal: ``time.perf_counter()`` around the block, and an
    additive accumulator.  Enabling/disabling is a single boolean check.
    """

    __slots__ = ("stats", "count", "enabled", "_start")

    def __init__(self, window: int = 256, enabled: bool = True) -> None:
        self.stats = RollingStats(window=window)
        self.count = 0
        self.enabled = bool(enabled)
        self._start = 0.0

    def start(self) -> None:
        if self.enabled:
            self._start = time.perf_counter()

    def stop(self) -> float:
        if not self.enabled:
            return 0.0
        dt = time.perf_counter() - self._start
        self.stats.add(dt)
        self.count += 1
        return dt

    @property
    def mean_ms(self) -> float:
        return self.stats.mean * 1e3

    @property
    def max_ms(self) -> float:
        return self.stats.max * 1e3


class Stopwatch:
    """Context manager for one-off timing measurements."""

    __slots__ = ("elapsed", "_t0")

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Stopwatch":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._t0


class RateLimiter:
    """Fire at most ``rate_hz`` times per second.  Used for console output."""

    __slots__ = ("_interval", "_last")

    def __init__(self, rate_hz: float) -> None:
        self._interval = 1.0 / rate_hz if rate_hz > 0 else float("inf")
        self._last = 0.0

    def ready(self, timestamp: Optional[float] = None) -> bool:
        t = now() if timestamp is None else timestamp
        if t - self._last >= self._interval:
            self._last = t
            return True
        return False
