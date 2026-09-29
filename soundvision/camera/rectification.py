"""Undistortion and stereo rectification (spec sections 1, 3, 5).

Rectification is what makes stereo matching tractable: after it, corresponding
points lie on the same image row, so the disparity search is one-dimensional and
``Z = f B / d`` holds with a single focal length.

The maps are computed **once**, at construction, and stored as two lookup tables
per camera.  Applying them is then a single ``remap`` per camera per frame, which
is the cheapest form the operation can take and, on a Raspberry Pi, is the
difference between viable and not.

Resizing after rectification
----------------------------
``camera.rectify.resize_scale`` downscales the rectified images, which is a real
CPU saving for disparity but must be done correctly: the focal length and
principal point scale with the image, and the baseline does not change.  Getting
that wrong produces a uniform depth error that looks like a plausible scene, so
it is handled here rather than left to the caller.

Verification
------------
``validate_calibration`` is the mode the specification asks for.  It reports
reprojection error, shows the rectified pair, and measures the quantity that
actually matters:

    After rectification, corresponding points should lie on approximately the
    same horizontal scanline.

That is checked by taking real features in the rectified left image, finding
their best match in the rectified right image, and measuring the *vertical*
residual.  A good calibration gives a fraction of a pixel; a bad one gives several
pixels, and no amount of reprojection-error reporting substitutes for measuring
it directly.  The check refuses to pass a calibration whose vertical residual is
too large, because that error goes straight into depth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import CameraConfig
from .calibration import StereoCalibration, check_calibration_matches_stream, load_calibration

__all__ = ["Rectifier", "validate_calibration", "RectificationCheck"]


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required for rectification.") from exc


class Rectifier:
    """Builds and applies the undistort + rectify maps for a stereo pair."""

    def __init__(self, calibration: StereoCalibration, config: CameraConfig) -> None:
        self.cv2 = _import_cv2()
        self.calibration = calibration
        self.config = config
        self.scale = float(config.rectify.resize_scale)

        self.alpha = float(config.rectify.alpha)
        self.interpolation = {
            "linear": self.cv2.INTER_LINEAR,
            "nearest": self.cv2.INTER_NEAREST,
            "cubic": self.cv2.INTER_CUBIC,
        }.get(config.rectify.interpolation, self.cv2.INTER_LINEAR)

        cv2 = self.cv2
        cal = calibration
        image_size = (int(cal.image_width), int(cal.image_height))

        # Recompute the rectification if the stored matrices are missing.  A file
        # written by an older version may lack them, and recomputing is cheap and
        # deterministic, so there is no reason to refuse.
        if cal.rectification_left and cal.rectification_right:
            R1 = np.array(cal.rectification_left, dtype=np.float64)
            R2 = np.array(cal.rectification_right, dtype=np.float64)
            P1 = np.array(cal.projection_left, dtype=np.float64)
            P2 = np.array(cal.projection_right, dtype=np.float64)
            # Re-derive with the configured alpha in case it changed; stereoRectify
            # is deterministic and fast, and this keeps alpha authoritative.
            _, _, P1_cfg, P2_cfg, _, _, _ = cv2.stereoRectify(
                cal.left.matrix, cal.left.distortion_array,
                cal.right.matrix, cal.right.distortion_array,
                image_size, cal.rotation_matrix, cal.translation_vector,
                flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.alpha,
            )
            P1, P2 = P1_cfg, P2_cfg
        else:
            R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
                cal.left.matrix, cal.left.distortion_array,
                cal.right.matrix, cal.right.distortion_array,
                image_size, cal.rotation_matrix, cal.translation_vector,
                flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.alpha,
            )

        # Undistort + rectify in a single map per camera.  Using initUndistortRectifyMap
        # rather than undistort() followed by remap() halves the interpolation work
        # and, more importantly, interpolates only once: two passes blur the image
        # twice and any blur costs stereo matching accuracy.
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            cal.left.matrix, cal.left.distortion_array, R1, P1, image_size, cv2.CV_32FC1)
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            cal.right.matrix, cal.right.distortion_array, R2, P2, image_size, cv2.CV_32FC1)

        # Focal length and principal point of the rectified images, which is what
        # Z = f B / d uses.
        self.fx = float(P1[0, 0])
        self.fy = float(P1[1, 1])
        self.cx = float(P1[0, 2])
        self.cy = float(P1[1, 2])
        self.baseline_m = float(cal.baseline_m)

        # The baseline expressed in the rectified projection, which equals the
        # physical baseline when the rectification is correct.  Comparing the two
        # is a useful integrity check.
        tx = float(P2[0, 3])
        self.rectified_baseline_m = abs(tx / self.fx) if self.fx else cal.baseline_m

        # Resize, if requested: both the maps and the intrinsics must scale
        # together, and the baseline must not.
        if abs(self.scale - 1.0) > 1e-6:
            for name in ("map_left_x", "map_left_y", "map_right_x", "map_right_y"):
                setattr(self, name, getattr(self, name) * self.scale)
            self.fx *= self.scale
            self.fy *= self.scale
            self.cx *= self.scale
            self.cy *= self.scale

        self.output_size: Optional[Tuple[int, int]] = None
        self.last_resolution_warning: List[str] = []

    # -- geometry for the depth stage --------------------------------------- #

    @property
    def focal_length_px(self) -> float:
        """The ``f`` in ``Z = f B / d``.  Mean of fx and fy.

        Using the mean rather than ``fx`` alone is a defensive choice: a
        calibration whose fx and fy disagree by more than a few percent is
        suspicious, and the mean avoids a systematic depth bias when they do.
        """
        return 0.5 * (self.fx + self.fy)

    def disparity_to_depth(self, disparity_px: np.ndarray | float):
        """``Z = f B / d``, with the degenerate cases handled.

        A disparity of zero means "infinitely far", not "at zero distance", so it
        maps to infinity rather than to a huge or negative depth.  Callers are
        expected to reject non-finite depths.
        """
        d = np.asarray(disparity_px, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = (self.focal_length_px * self.baseline_m) / d
        return depth

    def depth_to_disparity(self, depth_m: np.ndarray | float):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.focal_length_px * self.baseline_m) / np.asarray(depth_m, dtype=np.float64)

    @property
    def min_measurable_depth_m(self) -> float:
        """Closest depth measurable at the maximum disparity (1 px)."""
        return self.focal_length_px * self.baseline_m

    def depth_resolution_m(self, depth_m: float) -> float:
        """Depth change produced by one pixel of disparity at ``depth_m``.

        ``dZ/dd = -Z^2 / (f B)``, so the resolution degrades with the square of
        distance.  Exposing it makes the accuracy limits of the whole system
        explicit rather than mysterious.
        """
        f_b = self.focal_length_px * self.baseline_m
        return (depth_m * depth_m) / f_b if f_b else float("inf")

    # -- applying the maps -------------------------------------------------- #

    def rectify(self, left: np.ndarray, right: np.ndarray,
                *, out_left: Optional[np.ndarray] = None,
                out_right: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Apply undistortion and rectification to a pair."""
        cv2 = self.cv2
        rl = cv2.remap(left, self.map_left_x, self.map_left_y, self.interpolation,
                       dst=out_left, borderMode=cv2.BORDER_CONSTANT)
        rr = cv2.remap(right, self.map_right_x, self.map_right_y, self.interpolation,
                       dst=out_right, borderMode=cv2.BORDER_CONSTANT)
        self.output_size = (int(rl.shape[1]), int(rl.shape[0]))
        return rl, rr

    def check_resolution(self, width: int, height: int) -> List[str]:
        """Warnings when the live stream does not match the calibration."""
        return check_calibration_matches_stream(self.calibration, width, height)

    def new_disparity_engine(self, config):
        """Convenience: build a disparity engine matched to this rectification."""
        from ..vision.disparity import DisparityEngine
        return DisparityEngine(config, self)


# --------------------------------------------------------------------------- #
# Calibration verification
# --------------------------------------------------------------------------- #


@dataclass
class RectificationCheck:
    """Measured quality of a rectification, from real image content."""

    #: Median absolute vertical residual between matched features, pixels.
    vertical_residual_median_px: float = 0.0
    vertical_residual_p95_px: float = 0.0
    #: Fraction of matched features whose vertical residual is under 1 px.
    within_one_px: float = 0.0
    features_matched: int = 0
    #: Median horizontal disparity of the matched features.
    median_disparity_px: float = 0.0
    #: Depth implied by that disparity.
    median_depth_m: float = 0.0
    passed: bool = False
    notes: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.notes is None:
            self.notes = []


#: A rectification is accepted when the median vertical residual is below this.
#: Well under a pixel is achievable; a residual of a few pixels means the
#: calibration does not describe this rig, and every depth will be biased.
MAX_ACCEPTABLE_VERTICAL_RESIDUAL_PX = 1.0


def validate_calibration(config, *, show: bool = True,
                         save_prefix: Optional[str] = None,
                         samples: int = 24) -> int:
    """Interactive calibration verification (spec section 1).

    Returns a process exit code: 0 pass, 1 fail, 2 could not run.
    """
    cv2 = _import_cv2()
    from .capture import StereoCameraPair
    from .synchronization import StereoPairer

    path = config.resolve(config.camera.calibration_file)
    print("=" * 74)
    print("Calibration verification")
    print("=" * 74)
    try:
        calibration = load_calibration(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2

    print(f"file        : {path}")
    print(f"created     : {calibration.created_utc or 'unknown'}")
    print(f"resolution  : {calibration.image_width}x{calibration.image_height}")
    print(f"board       : {calibration.board_squares_x}x{calibration.board_squares_y}"
          f" corners at {calibration.board_square_size_m * 1e3:.1f} mm")
    print()
    print("Intrinsics")
    for name, cam in (("left", calibration.left), ("right", calibration.right)):
        print(f"  {name:5s}: fx={cam.fx:9.3f} fy={cam.fy:9.3f} "
              f"cx={cam.cx:8.3f} cy={cam.cy:8.3f}  rms={cam.rms_px:.4f} px")
        print(f"         distortion {cam.distortion_model} "
              f"{[round(v, 5) for v in cam.distortion]}")
    print()
    print("Stereo extrinsics")
    R = calibration.rotation_matrix
    yaw = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))
    T = calibration.translation_vector
    print(f"  baseline  : {calibration.baseline_m * 1e3:.3f} mm  (||T|| = {np.linalg.norm(T) * 1e3:.3f} mm)")
    print(f"  translation: {np.round(T, 5).tolist()} m")
    print(f"  relative rotation: {yaw:.3f} deg")
    print(f"  reprojection RMS: left {calibration.left_rms_px:.4f} px, "
          f"right {calibration.right_rms_px:.4f} px, "
          f"stereo {calibration.stereo_rms_px:.4f} px")

    rectifier = Rectifier(calibration, config.camera)
    print()
    print("Rectification")
    print(f"  rectified focal length : {rectifier.focal_length_px:.3f} px")
    print(f"  rectified principal pt : ({rectifier.cx:.2f}, {rectifier.cy:.2f})")
    print(f"  baseline from P2       : {rectifier.rectified_baseline_m * 1e3:.3f} mm "
          f"(should match the physical baseline)")
    print(f"  depth from 1 px disparity : {rectifier.min_measurable_depth_m:.2f} m")
    for d in (1.0, 2.0, 5.0):
        print(f"  depth {d:4.1f} m -> disparity {rectifier.depth_to_disparity(d):7.2f} px, "
              f"1 px of disparity = {rectifier.depth_resolution_m(d) * 100:6.2f} cm")

    drift = abs(rectifier.rectified_baseline_m - calibration.baseline_m)
    if drift > 0.02 * calibration.baseline_m:
        print(f"  WARNING: rectified baseline differs from the physical baseline "
              f"by {drift * 1e3:.3f} mm; the rectification is inconsistent")

    if calibration.warnings:
        print()
        print("Warnings recorded when this calibration was created:")
        for warning in calibration.warnings:
            print(f"  - {warning}")

    # -- live measurement --------------------------------------------------- #
    print()
    print("Measuring epipolar alignment from live images...")
    pair = StereoCameraPair(config.camera)
    pairer = StereoPairer(config.camera.sync)
    try:
        pair.start()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 2

    for warning in rectifier.check_resolution(pair.left.width, pair.left.height):
        print(f"WARNING: {warning}")

    try:
        collected = []
        saved = 0
        deadline_note = "press q in the window (or Ctrl+C) to finish"
        print(f"  collecting up to {samples} measurements; {deadline_note}")
        while len(collected) < samples:
            left_frame, right_frame = pair.newest()
            stereo = pairer.push(left_frame, right_frame)
            if stereo is None:
                continue

            rect_left, rect_right = rectifier.rectify(stereo.left.image, stereo.right.image)
            check = measure_epipolar_alignment(rect_left, rect_right, rectifier)
            if check.features_matched >= 12:
                collected.append(check)

            if show:
                gap = 10
                view = np.zeros((rect_left.shape[0], rect_left.shape[1] * 2 + gap, 3),
                                dtype=np.uint8)
                view[:, :rect_left.shape[1]] = rect_left
                view[:, rect_left.shape[1] + gap:] = rect_right
                # Draw horizontal guides across both images.  If the
                # rectification is correct, features on a guide in one image lie
                # on the same guide in the other - which is the whole point.
                for y in range(20, view.shape[0], 40):
                    cv2.line(view, (0, y), (view.shape[1], y), (0, 255, 255), 1)
                cv2.putText(view, f"features {check.features_matched} "
                                  f"vres median {check.vertical_residual_median_px:.2f}px "
                                  f"({len(collected)}/{samples})",
                            (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imshow("rectified pair (guides are horizontal scanlines)", view)

                if save_prefix and saved < 3:
                    cv2.imwrite(f"{save_prefix}_left_{saved:02d}.png", rect_left)
                    cv2.imwrite(f"{save_prefix}_right_{saved:02d}.png", rect_right)
                    saved += 1

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                import time as _time
                _time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        pair.stop()

    if not collected:
        print("ERROR: no usable stereo pairs were captured; check the cameras.")
        return 2

    median_vres = float(np.median([c.vertical_residual_median_px for c in collected]))
    p95_vres = float(np.percentile([c.vertical_residual_p95_px for c in collected], 95))
    within_one = float(np.mean([c.within_one_px for c in collected]))
    features = int(np.sum([c.features_matched for c in collected]))
    median_disp = float(np.median([c.median_disparity_px for c in collected]))

    print()
    print("=" * 74)
    print("Epipolar alignment result")
    print("=" * 74)
    print(f"  measurements        : {len(collected)}")
    print(f"  features matched    : {features}")
    print(f"  vertical residual   : median {median_vres:.4f} px, "
          f"95th percentile {p95_vres:.4f} px")
    print(f"  within 1 px         : {within_one * 100:.2f}% of measurements")
    print(f"  median disparity    : {median_disp:.2f} px")
    if median_disp > 0:
        print(f"  implied scene depth : {rectifier.disparity_to_depth(median_disp):.2f} m")
    print()

    failures = []
    if median_vres > MAX_ACCEPTABLE_VERTICAL_RESIDUAL_PX:
        failures.append(
            f"median vertical residual {median_vres:.3f} px exceeds "
            f"{MAX_ACCEPTABLE_VERTICAL_RESIDUAL_PX:.2f} px"
        )
    if calibration.stereo_rms_px > 1.0:
        failures.append(
            f"stereo reprojection error {calibration.stereo_rms_px:.3f} px is above 1.0 px"
        )
    if features < 200:
        failures.append(
            f"only {features} features were matched; the scene may be too "
            f"featureless for a reliable verdict"
        )

    if failures:
        print("RESULT: FAILED")
        for failure in failures:
            print(f"  - {failure}")
        print()
        print("Do not use this calibration for navigation. Recalibrate with a")
        print("flatter board, better lighting, and more varied view angles, and")
        print("make sure both cameras are rigidly fixed before and during capture.")
        return 1

    print("RESULT: PASSED - corresponding points lie on the same scanline.")
    print("Depths from this rig can be trusted to the accuracy printed above.")
    return 0


def measure_epipolar_alignment(rectified_left: np.ndarray, rectified_right: np.ndarray,
                               rectifier: Rectifier, *,
                               max_disparity: Optional[int] = None) -> RectificationCheck:
    """Measure the vertical residual between matched features.

    This is the direct test of the property rectification exists to provide.  The
    residual is measured, not assumed: features are matched in a band around the
    same row, and the *vertical* component of the match offset is the error.
    """
    if max_disparity is None:
        max_disparity = 128

    residuals, disparities = _vertical_residuals(rectified_left, rectified_right,
                                                max_disparity)
    check = RectificationCheck(features_matched=int(residuals.size))
    if residuals.size == 0:
        check.notes.append("no features matched")
        return check

    check.vertical_residual_median_px = float(np.median(np.abs(residuals)))
    check.vertical_residual_p95_px = float(np.percentile(np.abs(residuals), 95))
    check.within_one_px = float(np.mean(np.abs(residuals) <= 1.0))
    check.median_disparity_px = float(np.median(disparities))
    if check.median_disparity_px > 0:
        check.median_depth_m = float(rectifier.disparity_to_depth(check.median_disparity_px))
    check.passed = check.vertical_residual_median_px <= MAX_ACCEPTABLE_VERTICAL_RESIDUAL_PX
    return check


def _vertical_residuals(rectified_left: np.ndarray, rectified_right: np.ndarray,
                        max_disparity: int, *, patch: int = 9,
                        band: int = 6, max_features: int = 300,
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-match ``(vertical_residual, disparity)`` arrays.

    The vertical residual is ``y_match - y_feature``: zero means the
    correspondence lies exactly on the same scanline.
    """
    cv2 = _import_cv2()
    gray_l = (cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
              if rectified_left.ndim == 3 else rectified_left)
    gray_r = (cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
              if rectified_right.ndim == 3 else rectified_right)

    corners = cv2.goodFeaturesToTrack(gray_l, maxCorners=max_features,
                                      qualityLevel=0.02, minDistance=16, blockSize=7)
    if corners is None or len(corners) == 0:
        return np.zeros(0), np.zeros(0)

    half = patch // 2
    height, width = gray_l.shape
    residuals: List[float] = []
    disparities: List[float] = []

    for corner in corners.reshape(-1, 2):
        x, y = float(corner[0]), float(corner[1])
        if (x < half + max_disparity or x > width - half - 1
                or y < half + band or y > height - half - band):
            continue
        template = gray_l[int(y) - half:int(y) + half + 1,
                          int(x) - half:int(x) + half + 1]
        if template.size == 0 or template.shape != (patch, patch):
            continue

        x0 = int(x) - max_disparity - half
        x1 = int(x) + half + 1
        y0 = int(y) - half - band
        y1 = int(y) + half + band + 1
        window = gray_r[y0:y1, x0:x1]
        if window.shape[0] < patch or window.shape[1] < patch:
            continue

        result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score < 0.7:
            continue

        match_x = x0 + location[0] + half
        match_y = y0 + location[1] + half
        disparity = x - match_x
        if disparity <= 0.0:
            continue

        residuals.append(match_y - y)
        disparities.append(disparity)

    return np.array(residuals, dtype=np.float64), np.array(disparities, dtype=np.float64)
