"""Instrumentation for the whole pipeline (spec section 19).

The design constraint is that the *audio thread* must be able to record
telemetry without allocating or blocking.  So this module only ever mutates
pre-existing objects: stage timers accumulate into fixed-size deques, counters
and gauges are plain numbers, and a small set of named values is updated in
place.  Reporting (string formatting, JSON serialisation) happens on a separate
thread and is the only place that allocates.

Exposed quantities (spec section 19)
------------------------------------
``audio.cpu_load``        fraction of the block deadline consumed
``audio.block_ms``        wall time spent in the audio callback
``audio.xruns``           missed-deadline count
``audio.latency_ms``      estimated output latency (driver + buffer)
``vision.frame_hz``       camera capture rate
``vision.detection_hz``   detector rate
``vision.stereo_ms``      disparity + depth time per frame
``vision.total_ms``       whole vision step
``e2e.target_age_ms``     age of the newest target state consumed by audio
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .configuration import DiagnosticsConfig
from .timing import RateMeter, RollingStats, StageTimer

__all__ = ["Diagnostics", "RealtimeGuard"]


class Diagnostics:
    """A registry of timers, rates, counters and gauges.

    All ``record_*`` methods are safe to call from any thread and allocate
    nothing after the first call for a given name.
    """

    def __init__(self, config: DiagnosticsConfig, *, window: int = 256) -> None:
        self.config = config
        self._window = window
        self._timers: Dict[str, StageTimer] = {}
        self._rates: Dict[str, RateMeter] = {}
        self._counters: Dict[str, int] = {}
        self._gauges: Dict[str, float] = {}
        self._notes: Dict[str, str] = {}
        self._strings: Dict[str, str] = {}
        self._lock = threading.Lock()
        self._start = time.perf_counter()

    # -- registration (call once, at init) ---------------------------------- #

    def register_timer(self, name: str) -> StageTimer:
        timer = StageTimer(window=self._window, enabled=self.config.profile)
        self._timers[name] = timer
        return timer

    def register_rate(self, name: str) -> RateMeter:
        meter = RateMeter(window_s=self.config.window_s)
        self._rates[name] = meter
        return meter

    def register_counter(self, name: str) -> None:
        self._counters.setdefault(name, 0)

    # -- recording ---------------------------------------------------------- #

    def add_time(self, name: str, seconds: float) -> None:
        """Record a duration directly (cheapest path; no context manager)."""
        timer = self._timers.get(name)
        if timer is None:
            timer = self.register_timer(name)
        if timer.enabled:
            timer.stats.add(seconds)
            timer.count += 1

    def tick(self, name: str, timestamp: Optional[float] = None) -> None:
        meter = self._rates.get(name)
        if meter is None:
            meter = self.register_rate(name)
        meter.tick(timestamp)

    def count(self, name: str, by: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + by

    def gauge(self, name: str, value: float) -> None:
        """Set an instantaneous value.  NaN is stored as 0 to keep the line clean."""
        self._gauges[name] = value if math.isfinite(value) else 0.0

    def set_counter(self, name: str, value: int) -> None:
        """Force a counter to an absolute value.

        Needed for counters that live authoritatively somewhere else (the
        PortAudio xrun tally, for instance) and are mirrored here for display.
        """
        self._counters[name] = int(value)

    def note(self, name: str, text: str) -> None:
        """Attach a short human-readable status string (e.g. current target)."""
        self._strings[name] = text

    # -- accessors ---------------------------------------------------------- #

    def timer(self, name: str) -> Optional[StageTimer]:
        return self._timers.get(name)

    def rate(self, name: str) -> Optional[RateMeter]:
        return self._rates.get(name)

    def gauge_value(self, name: str, default: float = 0.0) -> float:
        return self._gauges.get(name, default)

    def counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    @property
    def uptime_s(self) -> float:
        return time.perf_counter() - self._start

    # -- reporting ---------------------------------------------------------- #

    def snapshot(self) -> Dict[str, Any]:
        """A JSON-serialisable snapshot of everything currently known."""
        timers = {
            name: {
                "count": t.count,
                "mean_ms": t.mean_ms,
                "max_ms": t.max_ms,
                "p95_ms": t.stats.percentile(0.95) * 1e3,
            }
            for name, t in sorted(self._timers.items())
        }
        rates = {name: m.rate_hz for name, m in sorted(self._rates.items())}
        return {
            "uptime_s": round(self.uptime_s, 3),
            "wall_time": round(time.time(), 3),
            "platform": f"{platform.system()} {platform.machine()} py{sys.version_info.major}.{sys.version_info.minor}",
            "timers_ms": timers,
            "rates_hz": {k: round(v, 3) for k, v in rates.items()},
            "counters": dict(sorted(self._counters.items())),
            "gauges": {k: round(v, 4) for k, v in sorted(self._gauges.items())},
            "status": dict(sorted(self._strings.items())),
        }

    def format_line(self, *, audio: bool = True) -> str:
        """Single-line console status, ordered by what matters when it breaks."""
        parts: List[str] = []

        cpu = self._gauges.get("audio.cpu_load")
        if audio and cpu is not None:
            parts.append(f"cpu {cpu * 100:5.1f}%")
        blk = self._gauges.get("audio.block_ms")
        if audio and blk is not None:
            parts.append(f"blk {blk:5.2f}ms")
        xruns = self._counters.get("audio.xruns", 0)
        if audio:
            parts.append(f"xrun {xruns}")

        fr = self._rates.get("vision.frame_hz")
        if fr is not None and fr.rate_hz > 0:
            parts.append(f"cam {fr.rate_hz:5.1f}Hz")
        det = self._rates.get("vision.detection_hz")
        if det is not None and det.rate_hz > 0:
            parts.append(f"det {det.rate_hz:5.1f}Hz")

        st = self._timers.get("vision.stereo_ms")
        if st is not None and st.count:
            parts.append(f"stereo {st.mean_ms:5.1f}ms")
        vt = self._timers.get("vision.total_ms")
        if vt is not None and vt.count:
            parts.append(f"vision {vt.mean_ms:5.1f}ms")

        age = self._gauges.get("e2e.target_age_ms")
        if age is not None:
            parts.append(f"age {age:6.1f}ms")

        for name in sorted(self._strings):
            parts.append(f"{name}={self._strings[name]}")

        line = " | ".join(parts)
        return line if line else "(no telemetry yet)"

    def log(self, message: str) -> None:
        """Append a line to the configured log file, if any."""
        path = self.config.log_file
        if not path:
            return
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"{time.time():.3f} {message}\n")
        except OSError:
            # Diagnostics must never be able to crash the pipeline.
            pass

    def write_json(self) -> None:
        """Atomically write :meth:`snapshot` to ``diagnostics.json_path``."""
        path = self.config.json_path
        if not path:
            return
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            pass


class RealtimeGuard:
    """Watches the audio callback against its deadline.

    An "xrun" here means the callback took longer than the block period, which
    in a real driver means a dropout.  We count them, track the worst case, and
    expose the fraction of the deadline consumed, which is the number that tells
    you whether a Raspberry Pi will cope.
    """

    __slots__ = ("block_period_s", "stats", "xruns", "worst_s", "late_blocks")

    def __init__(self, block_period_s: float, window: int = 512) -> None:
        self.block_period_s = float(block_period_s)
        self.stats = RollingStats(window=window)
        self.xruns = 0
        self.late_blocks = 0
        self.worst_s = 0.0

    def record(self, elapsed_s: float) -> float:
        """Record a callback duration; returns the deadline fraction used."""
        self.stats.add(elapsed_s)
        if elapsed_s > self.worst_s:
            self.worst_s = elapsed_s
        load = elapsed_s / self.block_period_s if self.block_period_s > 0 else 0.0
        if elapsed_s > self.block_period_s:
            self.xruns += 1
        elif load > 0.8:
            self.late_blocks += 1
        return load

    @property
    def cpu_load(self) -> float:
        """Fraction of the real-time budget consumed, averaged over the window."""
        if self.block_period_s <= 0:
            return 0.0
        return self.stats.mean / self.block_period_s
