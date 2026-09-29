"""Validating and filtering 3D positions (spec sections 5, 6, 8, 23).

Two jobs, kept separate on purpose:

:class:`PositionValidator`
    Decides whether a measurement is usable at all.  Everything it rejects is
    something the audio stage must never see: NaN, infinity, a position behind the
    camera, a distance outside the configured range, an implausible jump.

:class:`PositionFilter`
    Smooths the measurements that survive validation.  A constant-velocity
    estimate with a tunable blend, chosen over a full Kalman filter because the
    requirement is explicitly low latency:

        Avoid excessive smoothing because it increases latency.  Prioritize
        low-latency prediction.

The filter is deliberately biased toward responsiveness: it allows a large,
consistent correction to be followed quickly (otherwise a real object moving fast
would be tracked late) while damping single-frame jitter (which is what stereo
depth error mostly is).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..core.target_state import sanitize_vector, spherical_from_cartesian

__all__ = ["PositionValidator", "PositionFilter", "ValidationResult"]


@dataclass
class ValidationResult:
    """Outcome of validating one measurement."""

    ok: bool
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    distance_m: float = 0.0
    reason: str = ""


class PositionValidator:
    """Rejects unusable 3D measurements before they reach the tracker.

    Every rejection carries a reason, and the reasons are counted, because "the
    target disappeared" and "the target is at an impossible distance" need
    different responses - the first is a grace-period case, the second is a
    calibration or stereo-matching bug that should be visible in the diagnostics
    rather than silently swallowed.
    """

    def __init__(self, *, min_depth_m: float = 0.3, max_depth_m: float = 15.0,
                 max_lateral_m: float = 50.0, max_jump_m: float = 3.0) -> None:
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.max_lateral_m = float(max_lateral_m)
        self.max_jump_m = float(max_jump_m)
        #: Rejection tally, for diagnostics.
        self.rejections: dict[str, int] = {}
        self.accepted = 0
        self._last_accepted: Optional[np.ndarray] = None

    def _reject(self, reason: str) -> ValidationResult:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return ValidationResult(ok=False, reason=reason)

    def validate(self, position: np.ndarray, *, check_jump: bool = True
                 ) -> ValidationResult:
        """Check a camera-frame position (metres, X right, Y down, Z forward)."""
        arr = np.asarray(position, dtype=np.float64).reshape(3)

        if not np.isfinite(arr).all():
            return self._reject("non-finite")

        z = float(arr[2])
        if z <= 0.0:
            # Behind or on the camera plane.  A disparity-derived point can land
            # here from a mismatched correspondence, and a point behind the
            # camera is meaningless to the listener.
            return self._reject("behind camera")
        if z < self.min_depth_m:
            return self._reject("too close")
        if z > self.max_depth_m:
            return self._reject("too far")

        x, y = float(arr[0]), float(arr[1])
        if abs(x) > self.max_lateral_m or abs(y) > self.max_lateral_m:
            return self._reject("lateral out of range")

        # A position far off the optical axis at a large depth is geometrically
        # legal but almost always a bad correspondence, so bound the ratio.
        if math.hypot(x, y) > 2.0 * z:
            return self._reject("implausible angle")

        if check_jump and self._last_accepted is not None:
            jump = float(np.linalg.norm(arr - self._last_accepted))
            if jump > self.max_jump_m:
                # Do NOT record this as the last accepted position: a single
                # outlier should not move the reference frame for the next one.
                return self._reject("implausible jump")

        self._last_accepted = arr.copy()
        self.accepted += 1
        return ValidationResult(ok=True, position=arr, distance_m=z)

    def reset(self) -> None:
        self._last_accepted = None
        self.rejections.clear()
        self.accepted = 0

    def describe(self) -> str:
        if not self.rejections:
            return f"accepted {self.accepted}"
        detail = ",".join(f"{k}:{v}" for k, v in sorted(self.rejections.items()))
        return f"accepted {self.accepted} rejected[{detail}]"


class PositionFilter:
    """Constant-velocity smoother for a tracked object's 3D position.

    Position and velocity are blended separately (``position_smoothing`` and
    ``velocity_smoothing``) so the responsiveness of the position and the
    stability of the motion cue can be tuned independently - the depth-estimate
    jitter that needs damping is not the same noise that corrupts the velocity.

    Speed is clamped, which is what stops a single bad depth measurement from
    producing a huge velocity that the audio stage would then render as a
    whoosh.
    """

    def __init__(self, *, position_smoothing: float = 0.6,
                 velocity_smoothing: float = 0.4,
                 max_speed_mps: float = 6.0,
                 measurement_std_m: float = 0.08) -> None:
        self.position_alpha = float(np.clip(position_smoothing, 0.0, 1.0))
        self.velocity_alpha = float(np.clip(velocity_smoothing, 0.0, 1.0))
        self.max_speed_mps = float(max_speed_mps)
        self.measurement_std_m = float(measurement_std_m)

        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.initialised = False
        self.last_timestamp: Optional[float] = None
        #: Running estimate of measurement spread, for diagnostics.
        self.residual_rms = 0.0

    def reset(self, position: Optional[np.ndarray] = None) -> None:
        if position is None:
            self.position[:] = 0.0
            self.initialised = False
        else:
            self.position[:] = sanitize_vector(position)
            self.initialised = True
        self.velocity[:] = 0.0
        self.last_timestamp = None
        self.residual_rms = 0.0

    def update(self, measurement: np.ndarray, timestamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """Fold in a measurement.  Returns ``(position, velocity)``."""
        z = sanitize_vector(measurement)

        if not self.initialised:
            # First observation: adopt it outright, so the pointer does not have
            # to slide in from the origin.
            self.position[:] = z
            self.velocity[:] = 0.0
            self.initialised = True
            self.last_timestamp = timestamp
            return self.position, self.velocity

        dt = timestamp - self.last_timestamp if self.last_timestamp is not None else 0.0
        if dt <= 1e-6:
            # Same instant: treat as a position-only correction, no velocity.
            self.position += (z - self.position) * self.position_alpha
            return self.position, self.velocity

        predicted = self.position + self.velocity * dt
        residual = z - predicted
        self.residual_rms = 0.9 * self.residual_rms + 0.1 * float(np.linalg.norm(residual))

        # Position: blend toward the measurement.  Weighted more heavily when the
        # residual is large, because a big consistent residual means the object
        # really moved rather than that the estimate is noisy.
        alpha = self.position_alpha
        magnitude = float(np.linalg.norm(residual))
        if magnitude > 3.0 * self.measurement_std_m:
            alpha = min(1.0, alpha * 1.8)

        correction = residual * alpha
        self.position = predicted + correction

        # Velocity: the rate of change of the *filtered position*, which is
        # ``velocity_old + correction/dt``.
        #
        # Using ``correction/dt`` alone - the rate at which the filter is being
        # pulled onto the measurement - is wrong, and wrong in a way that is easy
        # to miss.  At steady state the correction exactly cancels the prediction
        # error, so ``correction/dt`` measures the velocity *error*, not the
        # velocity; feeding that into a first-order blend drives the estimate to
        # half the true speed, which would halve both the strength of the motion
        # cue and the accuracy of the prediction that carries the pointer through
        # a detection dropout.
        observed_velocity = self.velocity + correction / dt
        self.velocity += (observed_velocity - self.velocity) * self.velocity_alpha

        speed = float(np.linalg.norm(self.velocity))
        if speed > self.max_speed_mps > 0.0:
            self.velocity *= self.max_speed_mps / speed

        self.last_timestamp = timestamp
        return self.position, self.velocity

    def predict(self, timestamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """Extrapolate to ``timestamp`` without a measurement."""
        if not self.initialised or self.last_timestamp is None:
            return self.position, self.velocity
        dt = timestamp - self.last_timestamp
        if dt <= 0.0:
            return self.position, self.velocity
        return self.position + self.velocity * dt, self.velocity

    def spherical(self) -> Tuple[float, float, float]:
        """Current position as ``(distance, azimuth_deg, elevation_deg)``.

        Note: this is in whatever frame the measurements were given in.  The
        tracker holds *head-frame* positions, so this is a head-frame result.
        """
        return spherical_from_cartesian(*self.position)

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity))
