"""Nearest-object selection with hysteresis (spec section 9).

The audio system represents exactly one object, so something has to decide which
one, and the decision has to be *stable*.  A naive "nearest wins" rule is unusable
in practice: two objects at similar distances produce a stream of switches as
noise moves the estimates back and forth, and each switch yanks the sound field
to a new place.

Three mechanisms prevent that, and all three are needed:

**Scoring.**  Candidates are ranked by a cost (lower is better)::

    cost = distance / (confidence ** confidence_weight * relevance)

so a nearer object wins, but a low-confidence estimate is penalised and a
class-specific relevance weight can promote or demote categories.  Note that the
specification writes this as ``distance x confidence x relevance``; a *cost* to
minimise is the reading that makes perceptual sense, since an object should win by
being closer, not further away.

**Hysteresis.**  The incumbent is not replaced by something merely better.  A
challenger must be better by a margin (``hysteresis_ratio``), so a marginal change
in the estimates changes nothing.

**Stability.**  Even a challenger that is clearly better must *remain* better for
``switch_stability_s`` before the switch is committed.  This is what defeats the
case hysteresis alone cannot: a spurious depth measurement that briefly puts one
object far in front of another.

A minimum dwell time is layered on top, so no matter what the estimates do, the
system cannot switch faster than ``min_dwell_s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from ..core.configuration import SelectionConfig
from ..core.target_state import TargetState

__all__ = ["TargetSelector", "ScoredCandidate"]


@dataclass
class ScoredCandidate:
    """A candidate with its computed ranking cost, retained for diagnostics."""

    state: TargetState
    distance_m: float
    relevance: float
    cost: float
    rejected_reason: str = ""

    @property
    def accepted(self) -> bool:
        return not self.rejected_reason


class TargetSelector:
    """Chooses the single object the audio pointer should follow.

    The selector is deliberately *stateless with respect to time* except for its
    own switch bookkeeping: it takes a timestamp on every call rather than
    reading a clock, so behaviour is identical in real time and in a
    fixed-step simulation, and the tests are deterministic.
    """

    def __init__(self, config: SelectionConfig) -> None:
        self.config = config
        #: Track id currently selected, or -1.
        self.incumbent_id: int = -1
        self.incumbent_cost: float = math.inf
        self.last_switch_time: float = -1e9
        #: Challenger currently being watched for stability.
        self._challenger_id: int = -1
        self._challenger_since: float = 0.0
        #: Statistics for diagnostics / tests.
        self.switch_count: int = 0
        self.rejected_switch_count: int = 0
        self.last_candidates: List[ScoredCandidate] = []

    # -- scoring ------------------------------------------------------------ #

    def _relevance(self, state: TargetState) -> float:
        name = (state.class_name or "").lower()
        if name and name in self.config.relevance_weights:
            return float(self.config.relevance_weights[name])
        return float(self.config.default_relevance)

    def score(self, state: TargetState) -> ScoredCandidate:
        """Compute a candidate's cost and the reason it is (un)acceptable."""
        position = np.asarray(state.position, dtype=np.float64).reshape(3)
        distance = float(np.linalg.norm(position))
        relevance = max(1e-6, self._relevance(state))

        if not state.valid:
            return ScoredCandidate(state, distance, relevance, math.inf, "invalid")
        if not math.isfinite(distance):
            return ScoredCandidate(state, distance, relevance, math.inf, "non-finite position")
        if state.confidence < self.config.min_confidence:
            return ScoredCandidate(
                state, distance, relevance, math.inf,
                f"confidence {state.confidence:.2f} < {self.config.min_confidence:.2f}",
            )
        if distance > self.config.max_range_m:
            return ScoredCandidate(
                state, distance, relevance, math.inf,
                f"range {distance:.2f}m > {self.config.max_range_m:.2f}m",
            )

        confidence = max(1e-3, min(1.0, state.confidence))
        cost = distance / (confidence ** self.config.confidence_weight * relevance)
        return ScoredCandidate(state, distance, relevance, cost)

    def rank(self, candidates: Iterable[TargetState]) -> List[ScoredCandidate]:
        """Score and sort candidates, best (lowest cost) first."""
        scored = [self.score(s) for s in candidates]
        scored.sort(key=lambda c: c.cost)
        return scored

    # -- selection ---------------------------------------------------------- #

    def update(self, candidates: Sequence[TargetState], timestamp: float
               ) -> Optional[TargetState]:
        """Choose a target.  Returns the selected state, or ``None``.

        ``timestamp`` is monotonic seconds and must be supplied by the caller, so
        the selector has no clock of its own.
        """
        ranked = self.rank(candidates)
        self.last_candidates = ranked

        acceptable = [c for c in ranked if c.accepted]
        best = acceptable[0] if acceptable else None

        # -- no incumbent: adopt the best immediately ------------------------ #
        if self.incumbent_id < 0:
            if best is None:
                return None
            self._commit_switch(best, timestamp)
            return best.state

        # -- find the incumbent among this frame's candidates ---------------- #
        incumbent = next((c for c in ranked if c.state.track_id == self.incumbent_id), None)

        if incumbent is None or not incumbent.accepted:
            # The incumbent is gone or has become unacceptable.  Fall back to the
            # best alternative, but through the same stability gate so a
            # one-frame dropout does not cause a switch.
            if best is None:
                return None
            if self._accept_challenger(best, timestamp, incumbent_cost=math.inf):
                self._commit_switch(best, timestamp)
                return best.state
            # Waiting: report no target rather than the vanished incumbent's
            # stale state, so the audio side's grace period takes over.
            self.incumbent_id = -1
            self.incumbent_cost = math.inf
            return None

        self.incumbent_cost = incumbent.cost

        if best is None or best.state.track_id == self.incumbent_id:
            self._challenger_id = -1
            return incumbent.state

        # -- hysteresis: is the challenger better by enough? ----------------- #
        threshold = incumbent.cost * self.config.hysteresis_ratio
        if not math.isfinite(best.cost) or best.cost >= threshold:
            self._challenger_id = -1
            self.rejected_switch_count += 1
            return incumbent.state

        if self._accept_challenger(best, timestamp, incumbent_cost=incumbent.cost):
            self._commit_switch(best, timestamp)
            return best.state

        return incumbent.state

    def _accept_challenger(self, challenger: ScoredCandidate, timestamp: float,
                           *, incumbent_cost: float) -> bool:
        """Track a challenger's stability and decide whether to switch now.

        Returns ``True`` only when the challenger has been better for the whole
        stability window *and* the minimum dwell time since the last switch has
        elapsed.
        """
        if timestamp - self.last_switch_time < self.config.min_dwell_s:
            return False

        if challenger.state.track_id != self._challenger_id:
            self._challenger_id = challenger.state.track_id
            self._challenger_since = timestamp
            return self.config.switch_stability_s <= 0.0

        if timestamp - self._challenger_since >= self.config.switch_stability_s:
            return True
        return False

    def _commit_switch(self, chosen: ScoredCandidate, timestamp: float) -> None:
        if chosen.state.track_id != self.incumbent_id:
            self.switch_count += 1
        self.incumbent_id = chosen.state.track_id
        self.incumbent_cost = chosen.cost
        self.last_switch_time = timestamp
        self._challenger_id = -1

    # -- control ------------------------------------------------------------ #

    def reset(self) -> None:
        self.incumbent_id = -1
        self.incumbent_cost = math.inf
        self.last_switch_time = -1e9
        self._challenger_id = -1
        self._challenger_since = 0.0
        self.switch_count = 0
        self.rejected_switch_count = 0
        self.last_candidates = []

    def describe(self) -> str:
        parts = []
        for c in self.last_candidates[:3]:
            tag = "OK " if c.accepted else "rej"
            star = "*" if c.state.track_id == self.incumbent_id else " "
            parts.append(f"{star}{tag}#{c.state.track_id}:{c.cost:.2f}m")
        return " ".join(parts) if parts else "(none)"
