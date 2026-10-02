"""Stereo correspondence (spec section 5).

The engine is a thin, deterministic wrapper over OpenCV's block matchers.  There
is no reason to write a stereo matcher from scratch here: SGBM is well understood,
fast on a CPU, and its failure modes are documented.  What this module adds is
what the rest of the system needs and OpenCV does not provide:

* a consistent output convention - a ``float32`` disparity map **in pixels**, with
  invalid measurements marked ``NaN`` rather than encoded as a magic negative
  number (OpenCV's convention) which is easy to forget to check.  Every consumer
  then only has to test ``isfinite``;
* the mapping between the disparity search range and the depth range, so the
  parameters can be chosen from what the user cares about rather than from
  OpenCV's internals;
* honest accounting of how much of the frame produced a valid measurement, which
  is the single best indicator that something is wrong upstream.

Choosing ``num_disparities``
----------------------------
The search range sets the depth window.  With focal length ``f`` and baseline
``B``::

    Z_near  = f B / num_disparities
    Z_one_px = f B                  (the depth a 1 px disparity represents)

so a larger range sees closer objects but coarsens the far end.  ``suggest_parameters``
computes it from a desired near limit, which is the way a user actually thinks
about it.  This matters for a navigation aid: the default 128 disparities gives a
near limit around 3.4 m at 640x480 with a 5 cm baseline, which is too far for
obstacle avoidance, and the failure is silent - everything simply reads as
"distant".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..core.configuration import DisparityConfig

__all__ = ["DisparityEngine", "DisparityStats", "suggest_num_disparities"]


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required for stereo matching.") from exc


@dataclass
class DisparityStats:
    """How well the last frame matched."""

    valid_ratio: float = 0.0
    median_disparity_px: float = 0.0
    compute_ms: float = 0.0
    frames: int = 0


def suggest_num_disparities(focal_length_px: float, baseline_m: float,
                            near_limit_m: float, *, multiple: int = 16) -> int:
    """Disparities needed to see down to ``near_limit_m``.

    ``Z_near = f B / d_max``  =>  ``d_max = f B / Z_near``.  Rounded up to the
    multiple OpenCV requires, and clamped to something a CPU can actually search.
    """
    if focal_length_px <= 0 or baseline_m <= 0 or near_limit_m <= 0:
        raise ValueError("focal length, baseline and near limit must all be positive")
    required = focal_length_px * baseline_m / near_limit_m
    rounded = int(math.ceil(required / multiple) * multiple)
    return max(multiple, min(rounded, 512))


class DisparityEngine:
    """Computes a dense disparity map from a rectified stereo pair."""

    def __init__(self, config: DisparityConfig, rectifier=None) -> None:
        self.cv2 = _import_cv2()
        self.config = config
        self.rectifier = rectifier
        self.stats = DisparityStats()
        self._matcher = self._build()

    # -- construction ------------------------------------------------------- #

    def _build(self):
        cv2 = self.cv2
        cfg = self.config

        if cfg.num_threads > 0:
            cv2.setNumThreads(int(cfg.num_threads))

        if cfg.algorithm == "bm":
            # StereoBM is much cheaper but noticeably noisier, and its
            # parameters are on a different scale than SGBM's.  Offered because
            # on a Pi the difference between viable and not is sometimes exactly
            # this.
            matcher = cv2.StereoBM_create(
                numDisparities=int(cfg.num_disparities),
                blockSize=max(5, int(cfg.block_size) | 1),
            )
            matcher.setMinDisparity(int(cfg.min_disparity))
            matcher.setUniquenessRatio(int(cfg.uniqueness_ratio))
            matcher.setSpeckleWindowSize(int(cfg.speckle_window_size))
            matcher.setSpeckleRange(int(cfg.speckle_range))
            matcher.setPreFilterCap(int(cfg.pre_filter_cap))
            # BM is very sensitive to texture contrast; normalising the input
            # range helps substantially on low-contrast scenes.
            matcher.setPreFilterSize(9)
            return matcher

        # SGBM defaults for p1/p2 scale with the block-size-dependent cost range.
        channels = 1
        p1 = cfg.p1 if cfg.p1 > 0 else 8 * channels * cfg.block_size ** 2
        p2 = cfg.p2 if cfg.p2 > 0 else 32 * channels * cfg.block_size ** 2

        matcher = cv2.StereoSGBM_create(
            minDisparity=int(cfg.min_disparity),
            numDisparities=int(cfg.num_disparities),
            blockSize=int(cfg.block_size),
            P1=int(p1),
            P2=int(p2),
            disp12MaxDiff=int(cfg.disp12_max_diff),
            uniquenessRatio=int(cfg.uniqueness_ratio),
            speckleWindowSize=int(cfg.speckle_window_size),
            speckleRange=int(cfg.speckle_range),
            preFilterCap=int(cfg.pre_filter_cap),
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        return matcher

    # -- geometry ----------------------------------------------------------- #

    @property
    def min_disparity_px(self) -> int:
        return int(self.config.min_disparity)

    @property
    def max_disparity_px(self) -> int:
        return int(self.config.min_disparity + self.config.num_disparities)

    def depth_range_m(self) -> Tuple[float, float]:
        """``(near, far)`` depth this configuration can measure, in metres.

        Requires a rectifier, because the answer depends on the focal length and
        baseline.  Exposing this is how a user finds out that their disparity
        range only covers 3 m to infinity when they needed 0.5 m.
        """
        if self.rectifier is None:
            return (0.0, float("inf"))
        f_b = self.rectifier.focal_length_px * self.rectifier.baseline_m
        near = f_b / max(1, self.max_disparity_px)
        far = f_b / max(1e-6, self.min_disparity_px + 1) if self.min_disparity_px >= 0 else float("inf")
        return (near, far)

    # -- computation -------------------------------------------------------- #

    def compute(self, left_rectified: np.ndarray, right_rectified: np.ndarray,
                *, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Return disparity in pixels as ``float32``, with ``NaN`` for invalid.

        Conversion from OpenCV's fixed-point output is a division by 16 for SGBM;
        doing it here means every consumer works in pixels and never has to know
        which matcher produced the map.
        """
        import time

        cv2 = self.cv2
        t0 = time.perf_counter()

        # Both matchers require single-channel 8-bit input.  Grayscale conversion
        # is done once here rather than in each caller.
        left_gray = (cv2.cvtColor(left_rectified, cv2.COLOR_BGR2GRAY)
                     if left_rectified.ndim == 3 else left_rectified)
        right_gray = (cv2.cvtColor(right_rectified, cv2.COLOR_BGR2GRAY)
                      if right_rectified.ndim == 3 else right_rectified)

        raw = self._matcher.compute(left_gray, right_gray)

        scale = 16.0 if self.config.algorithm == "sgbm" else 16.0
        disparity = raw.astype(np.float32) / scale

        # OpenCV marks unmatched pixels with a value at or below minDisparity.
        # Turning those into NaN once, here, is what lets every downstream stage
        # use a single isfinite test instead of re-deriving the convention.
        invalid = disparity <= float(self.config.min_disparity)
        disparity[invalid] = np.nan

        if self.config.speckle_filter and self.config.algorithm == "sgbm":
            # NaN-tolerant speckle removal: fill, filter, then restore the mask.
            filled = np.where(np.isfinite(disparity), disparity, 0.0).astype(np.float32)
            filtered = cv2.medianBlur(filled, 3)
            # Only accept the median where it agrees closely with the original,
            # so a genuine depth edge is not smoothed across.
            close = np.abs(filtered - filled) <= float(self.config.speckle_range)
            disparity[~close & np.isfinite(disparity)] = np.nan

        if out is not None and out.shape == disparity.shape:
            np.copyto(out, disparity)
            disparity = out

        elapsed = time.perf_counter() - t0
        self.stats.compute_ms = elapsed * 1e3
        self.stats.frames += 1
        finite = np.isfinite(disparity)
        self.stats.valid_ratio = float(finite.mean()) if finite.size else 0.0
        if finite.any():
            self.stats.median_disparity_px = float(np.median(disparity[finite]))
        return disparity

    def describe(self) -> str:
        near, far = self.depth_range_m()
        head = (f"{self.config.algorithm} d=[{self.min_disparity_px},"
                f"{self.max_disparity_px}] block={self.config.block_size} "
                f"depth {near:.2f}-{far:.2f} m")
        # Before the first frame the running statistics are still zero, and printing
        # "valid 0%, 0.0 ms" reads as a broken matcher rather than as "not measured
        # yet".  The startup banner is printed at exactly that point.
        if self.stats.frames == 0:
            return f"{head} (not measured yet)"
        return (f"{head}, valid {self.stats.valid_ratio * 100:.0f}%, "
                f"{self.stats.compute_ms:.1f} ms")
