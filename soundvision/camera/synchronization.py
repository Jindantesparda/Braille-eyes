"""Stereo synchronisation (spec section 2).

The requirement
---------------
    A large time difference between left/right frames can produce incorrect
    disparity when objects move.

This is worth quantifying, because it justifies the policy.  With a 5 cm
baseline and 640 px width, roughly 6 px of disparity corresponds to a 1 m object.
A 10 ms timestamp error on an object moving at 1 m/s moves it 1 cm - which at
1 m is about 6 px of disparity, i.e. a depth error of roughly 16%.  Worse, the
error is *different* for the left and right images, so it does not cancel.

So the policy is: pair by timestamp, and discard pairs whose separation exceeds a
threshold.  The threshold defaults to 5 ms, which at 30 fps tolerates normal
capture jitter while rejecting a genuinely unsynchronised pair.

Two modes
---------
``hardware``
    The cameras share a trigger, so frames arrive already corresponding.  Pairs
    are formed from successive frames and the timestamp check becomes a health
    monitor rather than a filter.
``timestamp``
    The general case.  Frames are buffered and matched by capture time, and a
    pair is only emitted when its members are within tolerance.

``auto`` tries to detect hardware synchronisation and falls back to timestamps.
Detection is behavioural rather than declarative, because a camera that claims a
shared trigger and does not deliver one is worse than one that never claimed it:
if the observed separation is consistently tiny *and* the frame indices advance
in lockstep, the pair is treated as hardware-synced.

Dropped pairs are counted and reported.  A silent high drop rate would look
exactly like a low frame rate, and the two need very different fixes.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

from ..core.configuration import SyncConfig
from .capture import Frame, StereoPair

__all__ = ["StereoPairer", "SyncStatistics"]


@dataclass
class SyncStatistics:
    """Counters describing how well synchronisation is actually working."""

    pairs_emitted: int = 0
    pairs_dropped: int = 0
    frames_missing: int = 0
    hardware_pairs: int = 0
    #: Rolling mean separation of emitted pairs, seconds.
    mean_dt_s: float = 0.0
    max_dt_s: float = 0.0
    #: Longest run of consecutive dropped pairs.
    worst_drop_run: int = 0
    _drop_run: int = 0

    def record_emit(self, dt_s: float) -> None:
        self.pairs_emitted += 1
        n = self.pairs_emitted
        self.mean_dt_s += (dt_s - self.mean_dt_s) / n
        if dt_s > self.max_dt_s:
            self.max_dt_s = dt_s
        self._drop_run = 0

    def record_drop(self) -> None:
        self.pairs_dropped += 1
        self._drop_run += 1
        if self._drop_run > self.worst_drop_run:
            self.worst_drop_run = self._drop_run

    @property
    def drop_ratio(self) -> float:
        total = self.pairs_emitted + self.pairs_dropped
        return self.pairs_dropped / total if total else 0.0

    def describe(self) -> str:
        return (f"pairs {self.pairs_emitted} dropped {self.pairs_dropped} "
                f"({self.drop_ratio:.1%}) mean dt {self.mean_dt_s * 1e3:.2f} ms "
                f"max {self.max_dt_s * 1e3:.2f} ms")


class StereoPairer:
    """Matches left and right frames into synchronised pairs.

    The pairer is a pure function of the frames pushed into it: it reads no
    clock, so it behaves identically in real time and in an offline replay of
    recorded frames.  ``push`` returns a pair or ``None``.
    """

    def __init__(self, config: SyncConfig) -> None:
        self.config = config
        self.stats = SyncStatistics()
        #: Frames waiting for a partner.  Bounded, because an unbounded buffer
        #: would convert a permanently desynchronised pair of cameras into a
        #: memory leak.
        self._pending_left: Deque[Frame] = deque(maxlen=8)
        self._pending_right: Deque[Frame] = deque(maxlen=8)
        self._hardware_mode: Optional[bool] = None
        self._last_index_left = -1
        self._last_index_right = -1
        self._index_lockstep = 0
        self._index_mismatch = 0

    # -- policy ------------------------------------------------------------- #

    @property
    def mode(self) -> str:
        """Resolved mode: ``"hardware"`` or ``"timestamp"``."""
        if self.config.mode == "auto":
            return "hardware" if self._hardware_mode else "timestamp"
        return self.config.mode

    def _update_hardware_detection(self, left: Frame, right: Frame) -> None:
        """Decide whether the cameras are genuinely hardware-synchronised.

        Behavioural test: the drivers' frame indices must advance together.  Two
        unsynchronised cameras drift, so their indices slip against each other
        even when a single measurement looks tight.  Requiring several
        consecutive lockstep observations avoids being fooled by a coincidence.
        """
        if left.index < 0 or right.index < 0:
            return
        if self._last_index_left >= 0 and self._last_index_right >= 0:
            d_left = left.index - self._last_index_left
            d_right = right.index - self._last_index_right
            if d_left == d_right and d_left > 0:
                self._index_lockstep += 1
                self._index_mismatch = 0
            else:
                self._index_mismatch += 1
                self._index_lockstep = 0
        self._last_index_left = left.index
        self._last_index_right = right.index

        if self.config.mode == "auto":
            if self._index_lockstep >= 8 and self._index_mismatch == 0:
                self._hardware_mode = True
            elif self._index_mismatch >= 4:
                self._hardware_mode = False

    def _within_tolerance(self, left: Frame, right: Frame) -> bool:
        return abs(left.timestamp - right.timestamp) <= self.config.max_dt_ms * 1e-3

    # -- pairing ------------------------------------------------------------ #

    def push(self, left: Optional[Frame], right: Optional[Frame]
             ) -> Optional[StereoPair]:
        """Offer the newest frames; return a pair when one can be formed.

        Either argument may be ``None`` (no new frame from that camera), in which
        case the pairer works with what it has buffered.
        """
        if left is not None:
            self._pending_left.append(left)
        if right is not None:
            self._pending_right.append(right)

        if not self._pending_left or not self._pending_right:
            if left is None or right is None:
                self.stats.frames_missing += 1
            return None

        # Always work with the newest available frame from each side.  Working
        # from the newest rather than from the oldest is what keeps latency low:
        # a backlog would only ever be consumed by dropping frames anyway.
        newest_left = self._pending_left[-1]
        newest_right = self._pending_right[-1]

        # Track the hardware-sync hypothesis from every pair we see, in any mode;
        # the index-lockstep statistics double as a health monitor.
        self._update_hardware_detection(newest_left, newest_right)

        if self.mode == "hardware":
            if not self._within_tolerance(newest_left, newest_right):
                # A claimed hardware sync that has drifted is a hardware fault;
                # count it and refuse the pair rather than feeding a bad
                # disparity into the depth stage.
                self.stats.record_drop()
                self._pending_left.clear()
                self._pending_right.clear()
                return None
            self._pending_left.clear()
            self._pending_right.clear()
            dt = newest_left.timestamp - newest_right.timestamp
            self.stats.record_emit(abs(dt))
            self.stats.hardware_pairs += 1
            return StereoPair(left=newest_left, right=newest_right, dt_s=abs(dt),
                              hardware_synced=True)

        # -- timestamp mode: find the best-matching partner ------------------ #
        pair = self._best_match()
        if pair is None:
            self.stats.record_drop()
            # Keep only the newest frame on each side; an old frame that has
            # failed to find a partner several times will never find one.
            if len(self._pending_left) > 2:
                newest = self._pending_left[-1]
                self._pending_left.clear()
                self._pending_left.append(newest)
            if len(self._pending_right) > 2:
                newest = self._pending_right[-1]
                self._pending_right.clear()
                self._pending_right.append(newest)
            return None

        left_frame, right_frame, dt = pair
        self.stats.record_emit(abs(dt))
        return StereoPair(left=left_frame, right=right_frame, dt_s=abs(dt),
                          hardware_synced=False)

    def _best_match(self) -> Optional[Tuple[Frame, Frame, float]]:
        """Find the closest-in-time pair within tolerance.

        Searched over a small window rather than just the newest frames, because
        the two cameras' read threads are independent and can easily deliver
        their frames a few milliseconds apart in the opposite order.
        """
        tolerance = self.config.max_dt_ms * 1e-3
        best: Optional[Tuple[Frame, Frame, float]] = None
        best_dt = math.inf

        for lf in self._pending_left:
            for rf in self._pending_right:
                dt = lf.timestamp - rf.timestamp
                if abs(dt) <= tolerance and abs(dt) < best_dt:
                    best = (lf, rf, dt)
                    best_dt = abs(dt)

        if best is None:
            return None

        left_frame, right_frame, dt = best
        # Remove the consumed frames so they cannot be paired twice.
        for queue, frame in ((self._pending_left, left_frame),
                             (self._pending_right, right_frame)):
            try:
                queue.remove(frame)
            except ValueError:
                pass
        return left_frame, right_frame, dt

    # -- diagnostics -------------------------------------------------------- #

    @property
    def healthy(self) -> bool:
        """False when too many consecutive pairs have been discarded.

        A sustained run of drops means the cameras are not synchronised and the
        depth estimates cannot be trusted, which the caller should surface
        rather than silently shipping bad depths (spec section 23).
        """
        return self.stats._drop_run < self.config.max_consecutive_drops

    def describe(self) -> str:
        return f"mode={self.mode} {self.stats.describe()}"
