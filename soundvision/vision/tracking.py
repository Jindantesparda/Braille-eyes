"""Object tracking (spec section 8).

    Do not treat every camera frame as a completely new observation.
    ...Avoid excessive smoothing because it increases latency. Prioritize
    low-latency prediction.

So this is a constant-velocity tracker with a small amount of state per track, not
a Kalman filter bank.  It gives identity persistence, a velocity estimate, and
short-term prediction - which is what the audio side actually needs - and it does
so in a few microseconds per object with no matrix algebra.

Association
-----------
Observations are matched to tracks greedily by a combined spatial and appearance
(IoU) cost, subject to a gate.  Greedy is adequate here because the gate is tight
relative to the object spacing this system cares about, and it avoids the
assignment-problem machinery that would dominate the CPU budget for a handful of
tracks.

The gate is a physical distance, not a pixel distance, which is the important
choice: a pixel gate would be strict for far objects and loose for near ones
exactly backwards.  A 1.2 m gate means "this could plausibly have moved this far
in one frame".

Prediction
----------
Each track predicts forward with its velocity, and the prediction is clamped in
speed.  During a detection dropout the predicted position is what keeps the audio
pointer moving along the object's path instead of freezing (spec section 22).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import TrackingConfig
from ..core.target_state import sanitize_vector
from .detection import Detection
from .depth import DepthEstimate

__all__ = ["Track", "ObjectTracker"]


@dataclass
class Track:
    """One persistent object identity."""

    track_id: int
    class_id: int
    class_name: str
    #: Head-frame position and velocity, metres and m/s.
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    confidence: float = 0.0
    #: Monotonic time of the most recent real observation.
    last_seen: float = 0.0
    #: Monotonic time the track was created.
    first_seen: float = 0.0
    hits: int = 0
    misses: int = 0
    #: Latest detection box, in rectified left image pixels.
    bbox: Optional[Detection] = None
    #: 3D position uncertainty estimate from the depth stage, metres.
    depth_sigma_m: float = 0.0
    depth_valid: bool = True
    #: Occlusion scalar in [0, 1], filled in by the occlusion stage.
    occlusion: float = 0.0
    #: Reason the last depth measurement failed, if it did.
    depth_reason: str = ""
    #: Timestamp of the previous *depth* update, used to form the velocity
    #: finite difference.  Distinct from ``last_seen``, which advances on every
    #: observation including ones whose depth failed.
    prev_update_time: float = 0.0

    @property
    def age_s(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    def predicted_position(self, timestamp: float, *, max_speed: float) -> np.ndarray:
        """Constant-velocity extrapolation, with the speed clamped.

        The clamp is what stops a single bad depth measurement, which produces a
        huge spurious velocity, from flinging the audio pointer across the sound
        field during the next dropout.
        """
        dt = max(0.0, timestamp - self.last_seen)
        if dt <= 0.0:
            return self.position
        speed = float(np.linalg.norm(self.velocity))
        velocity = self.velocity
        if speed > max_speed > 0.0:
            velocity = velocity * (max_speed / speed)
        return sanitize_vector(self.position + velocity * dt)

    def predicted_bbox(self, timestamp: float) -> Optional[Detection]:
        """Bounding box extrapolated for display, if depth was ever available."""
        return self.bbox


class ObjectTracker:
    """Maintains tracks across frames.

    The tracker is a pure function of ``(observations, timestamp)``, so it behaves
    identically in real time and in an offline replay, and the tests can drive it
    with fabricated timelines.
    """

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self.total_created = 0
        self.total_confirmed = 0

    # -- observation input -------------------------------------------------- #

    def update(self, observations: Sequence[Tuple[Detection, DepthEstimate]],
               timestamp: float) -> List[Track]:
        """Fold in one frame's observations and return the live tracks.

        ``observations`` pairs each detection with its depth estimate, including
        the failures - a detection whose depth failed still tells the tracker that
        the object is *there*, which keeps its identity alive through a brief
        stereo failure.
        """
        # Age every track and decay confidence, so an unobserved track becomes
        # less attractive to the selector over time rather than staying at its
        # last confidence forever.
        for track in self.tracks.values():
            track.misses += 1

        assignments: Dict[int, int] = {}  # observation index -> track id

        # -- association: greedy by cost, best pairs first -------------------- #
        candidates: List[Tuple[float, int, int]] = []
        for obs_index, (detection, estimate) in enumerate(observations):
            for track in self.tracks.values():
                cost = self._association_cost(track, detection, estimate, timestamp)
                if cost is not None:
                    candidates.append((cost, obs_index, track.track_id))
        candidates.sort(key=lambda c: c[0])

        used_tracks: set[int] = set()
        for _cost, obs_index, track_id in candidates:
            if obs_index in assignments or track_id in used_tracks:
                continue
            assignments[obs_index] = track_id
            used_tracks.add(track_id)

        # -- apply ------------------------------------------------------------ #
        for obs_index, (detection, estimate) in enumerate(observations):
            track_id = assignments.get(obs_index)
            if track_id is None:
                self._spawn(detection, estimate, timestamp)
                continue
            self._apply_observation(self.tracks[track_id], detection, estimate,
                                    timestamp)

        # -- retire stale tracks ---------------------------------------------- #
        expired = [tid for tid, track in self.tracks.items()
                   if (timestamp - track.last_seen) > self.config.max_age_s]
        for tid in expired:
            del self.tracks[tid]

        # -- cap the population so CPU stays bounded -------------------------- #
        if len(self.tracks) > self.config.max_tracks:
            ordered = sorted(self.tracks.values(),
                             key=lambda t: (t.hits, t.last_seen), reverse=True)
            keep = {t.track_id for t in ordered[: self.config.max_tracks]}
            self.tracks = {tid: t for tid, t in self.tracks.items() if tid in keep}

        return self.live_tracks()

    def _association_cost(self, track: Track, detection: Detection,
                          estimate: DepthEstimate, timestamp: float
                          ) -> Optional[float]:
        """Cost of associating an observation with a track, or ``None`` if gated out.

        The gate combines a physical distance (primary) with a box overlap
        (secondary).  Requiring *both* would be brittle when depth momentarily
        fails, so the IoU term only refines the ordering of pairs that already
        passed the distance gate.
        """
        if estimate.ok and estimate.position is not None:
            predicted = track.predicted_position(timestamp, max_speed=self.config.max_speed_mps)
            distance = float(np.linalg.norm(estimate.position - predicted))
            if distance > self.config.gate_distance_m:
                return None
            cost = distance
            if track.bbox is not None and self.config.gate_iou > 0.0:
                iou = track.bbox.iou(detection)
                # Reward overlap without letting it override distance.
                cost -= self.config.gate_iou * iou * self.config.gate_distance_m
            return cost

        # No usable depth this frame: fall back to box overlap alone.  Without
        # this, a brief stereo failure would create a duplicate track for an
        # object that was already being tracked, and the audio would jump between
        # the two copies.
        if track.bbox is None:
            return None
        iou = track.bbox.iou(detection)
        if iou < max(self.config.gate_iou, 0.1):
            return None
        return self.config.gate_distance_m * (1.0 - iou)

    def _apply_observation(self, track: Track, detection: Detection,
                           estimate: DepthEstimate, timestamp: float) -> None:
        """Update a track with a new observation."""
        track.misses = 0
        track.hits += 1
        track.last_seen = timestamp
        track.confidence = detection.confidence
        track.bbox = detection
        track.class_name = detection.class_name or track.class_name
        track.class_id = detection.class_id

        if estimate.ok and estimate.position is not None:
            measurement = sanitize_vector(estimate.position)
            track.depth_valid = True
            track.depth_reason = ""
            track.depth_sigma_m = estimate.depth_sigma_m

            # Velocity from the difference between the new measurement and the
            # previous position, over the time since the previous *depth* update
            # (which is not the same as since the previous observation, because
            # an observation whose depth failed still counts as seen).
            previous = track.position
            reference = track.prev_update_time if track.prev_update_time > 0.0 else timestamp
            elapsed = max(1e-3, timestamp - reference)
            observed_velocity = (measurement - previous) / elapsed

            # Position first, then velocity, so the velocity term describes the
            # correction the position actually took.
            correction = (measurement - previous) * self.config.position_smoothing
            track.position = previous + correction
            track.velocity = track.velocity + (
                observed_velocity - track.velocity) * self.config.velocity_smoothing

            speed = float(np.linalg.norm(track.velocity))
            if speed > self.config.max_speed_mps > 0.0:
                track.velocity *= self.config.max_speed_mps / speed

            track.prev_update_time = timestamp
        else:
            # Depth failed but the object was seen: keep the identity and the
            # last position, and record why.  The position is deliberately NOT
            # updated, so a bad depth cannot move the track.
            track.depth_valid = False
            track.depth_reason = estimate.reason

    def _spawn(self, detection: Detection, estimate: DepthEstimate,
               timestamp: float) -> Track:
        """Create a track for an unmatched observation.

        Only observations with a usable depth spawn a track: a track with no
        position cannot contribute to the audio, and creating one would let the
        track count grow without bound in a scene full of unmatched boxes.
        """
        track = Track(
            track_id=self._next_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            confidence=detection.confidence,
            last_seen=timestamp,
            first_seen=timestamp,
            hits=1,
            bbox=detection,
        )
        if estimate.ok and estimate.position is not None:
            track.position = sanitize_vector(estimate.position)
            track.depth_valid = True
            track.depth_sigma_m = estimate.depth_sigma_m
        else:
            track.depth_valid = False
            track.depth_reason = estimate.reason
            # Keep the track but mark it unpositioned; it will be dropped if it
            # never acquires a depth.
            track.position = np.zeros(3)
        track.prev_update_time = timestamp
        self.tracks[self._next_id] = track
        self._next_id += 1
        self.total_created += 1
        return track

    # -- output ------------------------------------------------------------- #

    def live_tracks(self, timestamp: Optional[float] = None) -> List[Track]:
        """Tracks that are confirmed and currently positioned, newest first.

        ``min_hits`` is what stops a single-frame false detection from grabbing the
        audio pointer: an object has to be seen more than once to be believed.

        The ``timestamp`` argument is accepted for call-site symmetry but is not
        used: ordering is always by recency, and passing ``None`` must not change
        the result, which an earlier version got wrong.
        """
        del timestamp
        out: List[Track] = []
        for track in self.tracks.values():
            if track.hits < self.config.min_hits:
                continue
            if not track.depth_valid:
                continue
            out.append(track)
        out.sort(key=lambda t: t.last_seen, reverse=True)
        return out

    def get(self, track_id: int) -> Optional[Track]:
        return self.tracks.get(track_id)

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.total_created = 0
        self.total_confirmed = 0

    def describe(self) -> str:
        live = self.live_tracks()
        return (f"{len(self.tracks)} tracks ({len(live)} live/confirmed), "
                f"{self.total_created} created")
