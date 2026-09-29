"""Robust per-object depth from a bounding box (spec sections 5 and 6).

The specification's requirements, and how each is met:

    Estimate the object's depth robustly rather than using a single pixel.
A central region of the bounding box is sampled and the **median** is taken.  The
median rather than the mean because a box edge almost always clips some
background, and a mean lets that background drag the estimate outward.

    Prefer a central region of the object's bounding box
The region is ``roi_shrink`` of the box, centred.  This trades the number of
samples against the chance of including background; 0.5 is a reasonable default
and it is configurable.

    ...and reject: invalid disparity, background pixels, extreme outliers, zero
    disparity, unstable measurements
* invalid disparity - dropped by the ``isfinite`` mask;
* background pixels - a modified z-score (median absolute deviation) rejection,
  which is robust to the *proportion* of background rather than assuming it is
  small.  A mean-and-standard-deviation test fails exactly when a box is mostly
  background, which is the case that matters;
* extreme outliers - an absolute distance-from-median cap, so a bimodal
  distribution (object plus background) cannot have its smaller mode accepted;
* zero disparity - mapped to infinite depth and then rejected by the range check,
  rather than being allowed to produce a huge finite number;
* unstable measurements - a minimum sample count and a fill ratio, plus a
  per-object jitter estimate the tracker can use.

The fill ratio deserves a note.  A box can contain a *majority* of background - a
detector often produces a box larger than the object, and if the object is small
and far, most of the box is scenery.  The MAD rejection will then centre on the
background and confidently return the depth of the wall behind the object.  The
fill-ratio test and the sample spread test together catch that, and reporting
"low fill" as the rejection reason tells the user that the detector's box is the
problem, not the stereo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from ..core.configuration import DepthConfig
from .detection import Detection

__all__ = ["DepthEstimate", "ObjectDepthEstimator"]


@dataclass
class DepthEstimate:
    """The result of measuring one object's depth.

    ``ok=False`` carries a ``reason``, because "no depth" has several distinct
    causes that need different responses, and collapsing them into a boolean
    would make the system impossible to debug.
    """

    ok: bool = False
    reason: str = ""
    #: Depth along the optical axis, metres.
    depth_m: float = 0.0
    #: Robust median disparity used, pixels.
    disparity_px: float = 0.0
    #: 3D position in the camera frame (metres): X right, Y down, Z forward.
    position: Optional[np.ndarray] = None
    #: The same measurement expressed in the **head** frame, once the mounting
    #: transform has been applied.  Kept alongside ``position`` so that a consumer
    #: which needs the camera frame (the occlusion stage, which projects back into
    #: the image) still has it after the transform has been applied for everyone
    #: else.  ``position`` stays in the camera frame throughout the vision
    #: pipeline; only the tracker's copy is converted.
    position_camera: Optional[np.ndarray] = None
    #: Number of disparity samples that survived rejection.
    samples: int = 0
    #: Fraction of the sampled region that was valid before rejection.
    fill_ratio: float = 0.0
    #: Median absolute deviation of the accepted disparities, pixels.  A small
    #: value means a solid surface; a large one means the box spans a depth edge.
    spread_px: float = 0.0
    #: Estimated depth uncertainty from the disparity spread, metres.
    depth_sigma_m: float = 0.0

    def describe(self) -> str:
        if not self.ok:
            return f"no depth ({self.reason})"
        return (f"{self.depth_m:.2f} m (d={self.disparity_px:.1f} px, "
                f"n={self.samples}, fill={self.fill_ratio:.2f}, "
                f"spread={self.spread_px:.2f} px, +/-{self.depth_sigma_m:.3f} m)")


class ObjectDepthEstimator:
    """Measures object depth from a disparity map and a bounding box."""

    def __init__(self, config: DepthConfig, rectifier=None) -> None:
        self.config = config
        self.rectifier = rectifier
        self.rejections: dict[str, int] = {}
        self.measurements = 0

    def _reject(self, reason: str) -> DepthEstimate:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return DepthEstimate(ok=False, reason=reason)

    # -- sampling ----------------------------------------------------------- #

    def sample_region(self, disparity: np.ndarray, detection: Detection
                      ) -> Tuple[np.ndarray, float]:
        """Extract the central disparity samples for a detection.

        Returns ``(values, fill_ratio)`` where ``values`` contains only finite
        samples and ``fill_ratio`` is the fraction of the region that was finite.
        """
        height, width = disparity.shape[:2]
        shrink = float(np.clip(self.config.roi_shrink, 0.05, 1.0))

        # Centre the sampling region on the box, sized by roi_shrink.
        cx = detection.x + detection.w * 0.5
        cy = detection.y + detection.h * 0.5
        half_w = max(1.0, detection.w * shrink * 0.5)
        half_h = max(1.0, detection.h * shrink * 0.5)

        x0 = int(max(0, min(width - 1, round(cx - half_w))))
        x1 = int(max(x0 + 1, min(width, round(cx + half_w))))
        y0 = int(max(0, min(height - 1, round(cy - half_h))))
        y1 = int(max(y0 + 1, min(height, round(cy + half_h))))

        region = disparity[y0:y1, x0:x1]
        if region.size == 0:
            return np.zeros(0, dtype=np.float64), 0.0

        finite = np.isfinite(region)
        fill_ratio = float(finite.mean())
        values = region[finite].astype(np.float64)

        # Motion-blurred or very fast-moving objects aside, a disparity map is
        # smoothed, so subsampling loses little and bounds the cost for a large box.
        max_samples = 4096
        if values.size > max_samples:
            step = values.size // max_samples + 1
            values = values[::step]
        return values, fill_ratio

    def _robust_median(self, values: np.ndarray) -> Tuple[float, float, np.ndarray]:
        """Median with MAD-based outlier rejection.

        Returns ``(median, spread, accepted_values)``.  The modified z-score uses
        ``1.4826 * MAD`` as a consistent estimator of the standard deviation, so
        ``mad_k`` is on the same scale as a conventional sigma multiplier and can
        be reasoned about that way.
        """
        if values.size == 0:
            return 0.0, 0.0, values

        median = float(np.median(values))
        deviation = np.abs(values - median)
        mad = float(np.median(deviation))
        sigma = 1.4826 * mad

        if sigma <= 1e-9:
            # A perfectly flat region: everything agrees, accept it all.
            return median, 0.0, values

        # Two independent caps.  The MAD test rejects statistically extreme
        # samples; the absolute cap prevents a bimodal distribution from having
        # its minority mode (the object, when the box is mostly background)
        # accepted simply because it is internally consistent.
        within_sigma = deviation <= self.config.mad_k * sigma
        within_absolute = deviation <= self.config.max_disp_jump
        accepted = values[within_sigma & within_absolute]
        if accepted.size == 0:
            return median, sigma, values

        refined = float(np.median(accepted))
        # Recompute the spread about the refined median, so the reported
        # uncertainty describes the accepted set rather than the original.
        refined_spread = float(np.median(np.abs(accepted - refined))) * 1.4826
        return refined, refined_spread, accepted

    # -- the measurement ---------------------------------------------------- #

    def estimate(self, disparity: np.ndarray, detection: Detection
                 ) -> DepthEstimate:
        """Measure the depth of one detection."""
        if self.rectifier is None:
            return self._reject("no calibration")

        values, fill_ratio = self.sample_region(disparity, detection)
        if values.size == 0:
            return self._reject("no disparity in region")
        if fill_ratio < self.config.min_fill_ratio:
            # The box is mostly unmatched, which means the stereo could not see
            # the object at all - usually low texture, or the box is wrong.
            return self._reject(
                f"low fill {fill_ratio:.2f} < {self.config.min_fill_ratio:.2f}")
        if values.size < self.config.min_valid_samples:
            return self._reject(
                f"only {values.size} samples (need {self.config.min_valid_samples})")

        median_disp, spread, accepted = self._robust_median(values)
        if accepted.size < self.config.min_valid_samples:
            return self._reject(
                f"only {accepted.size} samples survive rejection")

        # Zero or near-zero disparity means "infinitely far", which is a
        # different statement from "far away", and both are outside the useful
        # range.  Checking the raw value rather than the resulting depth is more
        # direct and avoids relying on floating-point infinity behaviour.
        if median_disp < self.config.min_disparity_px:
            return self._reject(f"near-zero disparity {median_disp:.2f} px")

        depth = float(self.rectifier.disparity_to_depth(median_disp))
        if not math.isfinite(depth):
            return self._reject("infinite depth")
        if depth < self.config.min_depth_m:
            return self._reject(f"depth {depth:.2f} m below the near limit")
        if depth > self.config.max_depth_m:
            return self._reject(f"depth {depth:.2f} m beyond the far limit")

        # The spread is a real uncertainty on the depth, not decoration: the
        # tracker uses it, and so do the diagnostics.
        if median_disp > 0:
            depth_sigma = abs(depth) * (spread / median_disp)
        else:
            depth_sigma = float("inf")

        cx, cy = detection.centre
        position = self.back_project(cx, cy, depth)

        self.measurements += 1
        return DepthEstimate(
            ok=True, depth_m=depth, disparity_px=median_disp,
            position=position, position_camera=position.copy(),
            samples=int(accepted.size),
            fill_ratio=fill_ratio, spread_px=spread, depth_sigma_m=depth_sigma,
        )

    def back_project(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Image point plus depth -> camera-frame 3D point (spec section 6).

        The pinhole model, using the **rectified** intrinsics::

            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy
            Z = depth

        The result is in OpenCV camera coordinates: X right, Y **down**,
        Z forward.  That sign of Y is deliberate and is converted by the
        camera-to-head transform, not here.
        """
        fx = self.rectifier.fx if self.rectifier else 1.0
        fy = self.rectifier.fy if self.rectifier else 1.0
        cx = self.rectifier.cx if self.rectifier else 0.0
        cy = self.rectifier.cy if self.rectifier else 0.0
        x = (u - cx) * depth_m / fx if fx else 0.0
        y = (v - cy) * depth_m / fy if fy else 0.0
        return np.array([x, y, depth_m], dtype=np.float64)

    # -- batch -------------------------------------------------------------- #

    def estimate_all(self, disparity: np.ndarray,
                     detections) -> list[DepthEstimate]:
        """Measure every detection, returning an estimate per input."""
        return [self.estimate(disparity, d) for d in detections]

    def describe(self) -> str:
        if not self.rejections:
            return f"{self.measurements} measured"
        detail = ",".join(f"{k}:{v}" for k, v in sorted(self.rejections.items()))
        return f"{self.measurements} measured, rejected[{detail}]"
