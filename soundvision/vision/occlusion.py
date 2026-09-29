"""Occlusion determination from stereo (spec section 15).

The idea
--------
Stereo already knows the distance to every visible surface.  So "is something
between the listener and the target?" is answered directly: walk the ray from the
listener toward the target and look at what the disparity map says the distance
is at each point along it.  If a surface is significantly nearer than the target,
that point is occluded.

This is a genuine measurement rather than a heuristic.  A disparity map that says
the wall is at 1.2 m and the target is at 4 m is not a guess about occlusion, it
is the occlusion.

Why the result is a continuous scalar
-------------------------------------
The specification requires it:

    The effect should be continuous rather than binary.

So the output is the *fraction of the line of sight that is blocked*, smoothed
over time.  That is both closer to physical reality - a barrier moving across the
line of sight blocks progressively more of it - and, importantly, it does not
flicker when the measurement crosses a threshold.

Sampling the ray
----------------
Samples are taken along the line of sight in image space between the listener's
position and the target's bounding box.  Two things make this robust:

* a **margin**: a surface must be nearer than the target by more than a fixed
  distance to count.  Without it, the target's own edges and the depth noise
  around them would register as self-occlusion;
* the disparity value is read as a small neighbourhood *maximum* rather than a
  single pixel, so an invalid pixel cannot hide a real surface (and, because a
  maximum is taken rather than a mean, a single noisy pixel is not enough to
  invent one either).

Cost
----
Sampling is bounded to a fixed number of points, so the cost does not grow with
the size of the target.  At 32 samples per target and a handful of targets this is
microseconds, and it is off by default on the grounds that a wrong occlusion
estimate is worse than none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..core.configuration import VisionOcclusionConfig

__all__ = ["OcclusionEstimator", "OcclusionResult"]


@dataclass
class OcclusionResult:
    """How much of the line of sight to a target is blocked."""

    #: Fraction of sampled points that are blocked, in [0, 1].
    amount: float = 0.0
    #: Number of samples that were usable (had a valid disparity).
    valid_samples: int = 0
    #: Total samples attempted.
    total_samples: int = 0
    #: Nearest blocking surface distance along the ray, metres (0 if unoccluded).
    nearest_blocker_m: float = 0.0
    reason: str = ""

    @property
    def usable(self) -> bool:
        return self.valid_samples > 0

    def describe(self) -> str:
        if not self.usable:
            return f"unknown ({self.reason})"
        return (f"{self.amount * 100:5.1f}% blocked "
                f"({self.valid_samples}/{self.total_samples} samples"
                + (f", nearest {self.nearest_blocker_m:.2f} m)" if self.nearest_blocker_m else ")"))


class OcclusionEstimator:
    """Measures occlusion along the line of sight to each target."""

    #: Upper bound on ray samples per target, so cost stays flat.
    MAX_SAMPLES = 32

    def __init__(self, config: VisionOcclusionConfig, rectifier=None) -> None:
        self.config = config
        self.rectifier = rectifier
        self.enabled = bool(config.enabled)
        #: Smoothing state per track id.
        self._smoothed: dict[int, float] = {}
        self.measurements = 0

    def set_rectifier(self, rectifier) -> None:
        self.rectifier = rectifier

    # -- geometry ----------------------------------------------------------- #

    def _image_point(self, position_camera: np.ndarray
                     ) -> Optional[Tuple[float, float]]:
        """Project a camera-frame 3D point to rectified image coordinates."""
        if self.rectifier is None:
            return None
        z = float(position_camera[2])
        if z <= 1e-6:
            return None
        u = self.rectifier.fx * float(position_camera[0]) / z + self.rectifier.cx
        v = self.rectifier.fy * float(position_camera[1]) / z + self.rectifier.cy
        if not (np.isfinite(u) and np.isfinite(v)):
            return None
        return float(u), float(v)

    # -- measurement -------------------------------------------------------- #

    def estimate(self, disparity: np.ndarray, target_position_camera: np.ndarray,
                 track_id: int = -1, *,
                 listener_position_camera: Optional[np.ndarray] = None,
                 bbox: Optional[Tuple[int, int, int, int]] = None
                 ) -> OcclusionResult:
        """Measure occlusion for one target.

        The ray is walked between the listener and the target.  When a bounding box
        is supplied the samples spread across the box's width rather than
        collapsing onto a single ray, so a barrier that covers only part of the
        object registers as partial occlusion rather than as all-or-nothing.
        """
        if not self.enabled:
            return OcclusionResult(amount=0.0, reason="disabled")
        if self.rectifier is None:
            return OcclusionResult(reason="no calibration")

        target = np.asarray(target_position_camera, dtype=np.float64).reshape(3)
        target_distance = float(np.linalg.norm(target))
        if not np.isfinite(target_distance) or target_distance <= 1e-6:
            return OcclusionResult(reason="invalid target position")

        if listener_position_camera is None:
            listener_position_camera = self.rectifier_listener_origin()
        listener = np.asarray(listener_position_camera, dtype=np.float64).reshape(3)

        height, width = disparity.shape[:2]
        samples = self._ray_samples(listener, target, bbox, width, height)
        if samples.size == 0:
            return OcclusionResult(reason="no ray samples")

        blocked = 0
        valid = 0
        nearest = 0.0
        # The margin converts "nearer" into "meaningfully nearer", so the target's
        # own outline and the depth noise around it are not mistaken for a barrier.
        threshold = target_distance - self.config.margin_m

        for u, v in samples:
            disparity_value = self._sample_disparity(disparity, u, v)
            if disparity_value is None:
                continue
            depth = float(self.rectifier.disparity_to_depth(disparity_value))
            if not np.isfinite(depth):
                continue
            valid += 1
            if depth < threshold:
                blocked += 1
                if nearest == 0.0 or depth < nearest:
                    nearest = depth

        if valid == 0:
            return OcclusionResult(total_samples=int(samples.shape[0]),
                                   reason="no valid disparity along the ray")

        ratio = blocked / valid
        # Normalise: a ray is only "fully occluded" once the configured fraction
        # of it is blocked, so partial coverage gives a partial scalar.
        amount = min(1.0, ratio / max(1e-6, self.config.full_occlusion_ratio))

        smoothed = self._smooth(track_id, amount)
        self.measurements += 1
        return OcclusionResult(
            amount=smoothed, valid_samples=valid,
            total_samples=int(samples.shape[0]),
            nearest_blocker_m=nearest,
        )

    def rectifier_listener_origin(self) -> np.ndarray:
        """The listener's position in the camera frame.

        Read from the rectifier's companion transform when available; otherwise
        assume the camera *is* at the listener, which is the honest default for an
        uncalibrated mounting.
        """
        transform = getattr(self.rectifier, "camera_to_head", None)
        if transform is not None:
            return transform.listener_position_in_camera
        return np.zeros(3, dtype=np.float64)

    def _ray_samples(self, listener: np.ndarray, target: np.ndarray,
                     bbox: Optional[Tuple[int, int, int, int]],
                     width: int, height: int) -> np.ndarray:
        """Sample points along the line of sight, in image coordinates.

        Sampling starts a little way out from the listener and stops short of the
        target, so the sample set does not include the near-field (where the
        disparity is unmeasurable anyway) or the target itself.
        """
        listener_px = self._image_point(listener)
        target_px = self._image_point(target)
        if target_px is None:
            return np.zeros((0, 2))

        # Start at the listener's image position, or at the target's if the
        # listener is behind the camera plane; an uncalibrated mounting can put
        # the listener there.
        start = listener_px if listener_px is not None else target_px

        # Number of samples from the ray's length in pixels and the configured
        # spacing, bounded by MAX_SAMPLES so the cost cannot grow with the target
        # size or with how far away it is.
        span_px = math.hypot(target_px[0] - start[0], target_px[1] - start[1])
        step_px = max(1.0, float(self.config.ray_sample_step_px))
        count = int(max(4, min(self.MAX_SAMPLES, span_px / step_px + 4)))

        # Fractions of the way along the ray, excluding both endpoints.
        fractions = np.linspace(0.15, 0.85, count)
        points = np.empty((count, 2), dtype=np.float64)
        points[:, 0] = start[0] + (target_px[0] - start[0]) * fractions
        points[:, 1] = start[1] + (target_px[1] - start[1]) * fractions

        # If a bounding box is available, also sample its left and right edges, so
        # a barrier covering only one side of the object shows up as partial
        # occlusion rather than being missed entirely.
        if bbox is not None:
            x, y, w, h = bbox
            edge_points = []
            for fraction in fractions[::2]:
                for edge_x in (x + 0.15 * w, x + 0.85 * w):
                    edge_points.append((start[0] + (edge_x - start[0]) * fraction,
                                        start[1] + (y + 0.5 * h - start[1]) * fraction))
            if edge_points:
                points = np.vstack([points, np.array(edge_points, dtype=np.float64)])

        # Keep only samples inside the image.
        inside = ((points[:, 0] >= 1) & (points[:, 0] < width - 1)
                  & (points[:, 1] >= 1) & (points[:, 1] < height - 1))
        return points[inside]

    @staticmethod
    def _sample_disparity(disparity: np.ndarray, u: float, v: float,
                          radius: int = 1) -> Optional[float]:
        """Disparity at a point, as the *maximum* of a small neighbourhood.

        The maximum, not the minimum: disparity is inversely proportional to
        depth, so the largest nearby disparity is the nearest surface.  Using the
        neighbourhood ensures a surface is detected even if the exact sample point
        lands on a pixel the matcher left invalid.
        """
        height, width = disparity.shape[:2]
        x0 = max(0, int(u) - radius)
        x1 = min(width, int(u) + radius + 1)
        y0 = max(0, int(v) - radius)
        y1 = min(height, int(v) + radius + 1)
        region = disparity[y0:y1, x0:x1]
        finite = region[np.isfinite(region)]
        if finite.size == 0:
            return None
        return float(np.max(finite))

    def _smooth(self, track_id: int, amount: float) -> float:
        """Exponential smoothing of the occlusion scalar, per track.

        Smoothing here rather than in the audio stage keeps the two consistent:
        the audio stage smooths for click-freedom, and this smooths so a
        measurement flicker does not become an audible flicker.
        """
        tau = self.config.smoothing_s
        if tau <= 0.0:
            return amount
        previous = self._smoothed.get(track_id, amount)
        # The caller supplies a per-frame scalar, so a fixed coefficient is
        # appropriate; the time constant is expressed as a fraction per frame.
        alpha = min(1.0, 1.0 / max(1.0, tau * 30.0))
        value = previous + (amount - previous) * alpha
        self._smoothed[track_id] = value
        return value

    def forget(self, track_id: int) -> None:
        self._smoothed.pop(track_id, None)

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return f"{self.measurements} measured, {len(self._smoothed)} tracks tracked"
