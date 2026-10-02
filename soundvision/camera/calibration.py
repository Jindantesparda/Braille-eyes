"""Stereo calibration (spec section 1).

What this produces, and why it is stored separately from the configuration:

* intrinsics for each camera - ``fx``, ``fy``, ``cx``, ``cy`` and a distortion
  vector;
* stereo extrinsics - the rotation ``R`` and translation ``T`` between the
  cameras, hence the baseline;
* a quality report - per-camera and stereo reprojection error, per-view errors,
  and warnings.

Calibration is *measured* data, not a default, so it lives in its own file
(``config/calibration.json``) and is never hard-coded.  The specification is
explicit about that, and the reason is practical: intrinsics are specific to one
camera, one lens setting and one resolution.  Committing them to a repository
guarantees they are wrong for whoever runs it next.

The workflow
------------
1. Show a calibration target (checkerboard) to both cameras simultaneously.
2. Capture views from a variety of angles and distances - the *variety* is what
   determines whether the calibration is any good, and the interactive UI reports
   how well the current set covers the pose space.
3. Solve each camera's intrinsics, then the stereo extrinsics.
4. Report the error, and refuse to save a calibration that is worse than
   ``max_acceptable_rms_px``.

Step 4 matters.  A bad calibration does not announce itself: it produces depth
estimates that look plausible and are wrong by tens of percent, which for a
navigation aid is the worst possible failure mode.  So a poor calibration is
rejected with an explanation rather than written out with a warning.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import CameraConfig

__all__ = [
    "CameraIntrinsics",
    "StereoCalibration",
    "CalibrationSession",
    "save_calibration",
    "load_calibration",
    "calibration_exists",
    "CALIBRATION_VERSION",
]

#: Bumped when the on-disk schema changes incompatibly.
CALIBRATION_VERSION = 1


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "OpenCV is required for calibration. Install it with "
            "`pip install opencv-python`."
        ) from exc


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass
class CameraIntrinsics:
    """One camera's intrinsic parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    #: Distortion coefficients.  Length depends on the model: 5 for the standard
    #: radial-tangential model, 8 for the rational model, 4 for fisheye.
    distortion: List[float] = field(default_factory=list)
    #: Which OpenCV distortion model ``distortion`` belongs to.
    distortion_model: str = "standard"
    width: int = 0
    height: int = 0
    rms_px: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def distortion_array(self) -> np.ndarray:
        return np.array(self.distortion, dtype=np.float64).reshape(1, -1)

    @property
    def focal_length_px(self) -> float:
        """Mean focal length, the ``f`` in ``Z = f B / d``."""
        return 0.5 * (self.fx + self.fy)

    def scaled(self, factor: float) -> "CameraIntrinsics":
        """Intrinsics for an image resized by ``factor``.

        Resizing after rectification is allowed and useful for CPU reasons, but
        the focal length and principal point must move with the image or the
        depth scale becomes wrong.
        """
        return CameraIntrinsics(
            fx=self.fx * factor,
            fy=self.fy * factor,
            cx=self.cx * factor,
            cy=self.cy * factor,
            distortion=list(self.distortion),
            distortion_model=self.distortion_model,
            width=int(round(self.width * factor)),
            height=int(round(self.height * factor)),
            rms_px=self.rms_px,
        )

    def validate(self) -> List[str]:
        problems = []
        if not (self.fx > 0 and self.fy > 0):
            problems.append(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if not (0 <= self.cx <= max(1, self.width)) or not (0 <= self.cy <= max(1, self.height)):
            problems.append(f"principal point ({self.cx:.1f}, {self.cy:.1f}) lies outside "
                            f"the {self.width}x{self.height} image")
        for name, value in (("fx", self.fx), ("fy", self.fy), ("cx", self.cx), ("cy", self.cy)):
            if not math.isfinite(value):
                problems.append(f"{name} is not finite")
        if len(self.distortion) not in (0, 4, 5, 8, 12, 14):
            problems.append(f"distortion vector has {len(self.distortion)} coefficients, "
                            f"which is not a recognised model length")
        return problems


@dataclass
class StereoCalibration:
    """Everything needed to undistort, rectify and compute depth."""

    left: CameraIntrinsics
    right: CameraIntrinsics
    #: Rotation taking a point in the left camera frame to the right camera frame.
    rotation: List[List[float]]
    #: Translation from left to right camera, in metres.
    translation: List[List[float]]
    baseline_m: float
    #: Rectification transforms and the projection matrices computed at
    #: calibration time, so the runtime never recomputes them.
    rectification_left: List[List[float]] = field(default_factory=list)
    rectification_right: List[List[float]] = field(default_factory=list)
    projection_left: List[List[float]] = field(default_factory=list)
    projection_right: List[List[float]] = field(default_factory=list)
    #: Disparity-to-depth matrix (4x4).
    disparity_to_depth: List[List[float]] = field(default_factory=list)
    #: Rectified focal length and principal point.
    rectified_fx: float = 0.0
    rectified_cx: float = 0.0
    rectified_cy: float = 0.0
    #: Quality metrics.
    left_rms_px: float = 0.0
    right_rms_px: float = 0.0
    stereo_rms_px: float = 0.0
    per_view_errors_px: List[float] = field(default_factory=list)
    views_used: int = 0
    warnings: List[str] = field(default_factory=list)
    #: Provenance, so a stale file can be spotted.
    created_utc: str = ""
    board_squares_x: int = 0
    board_squares_y: int = 0
    board_square_size_m: float = 0.0
    version: int = CALIBRATION_VERSION
    #: Fingerprint of the stream geometry this was measured at.
    image_width: int = 0
    image_height: int = 0

    # -- derived ------------------------------------------------------------ #

    @property
    def rotation_matrix(self) -> np.ndarray:
        return np.array(self.rotation, dtype=np.float64)

    @property
    def translation_vector(self) -> np.ndarray:
        """The stereo translation as a (3, 1) column vector.

        The shape is deliberate, not cosmetic.  cv2.stereoRectify on OpenCV 5
        rejects a flat (3,) array with a confusing error from deep inside gemm
        ("a_size.width == len"), while OpenCV 4 accepted it.  A (3, 1) column
        vector is what both versions accept, and every consumer here - the norm in
        validate(), the printout, stereoRectify - works with it.
        """
        return np.array(self.translation, dtype=np.float64).reshape(3, 1)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "StereoCalibration":
        """Parse a calibration file, with clear errors for a bad one."""
        version = int(data.get("version", 0))
        if version != CALIBRATION_VERSION:
            raise ValueError(
                f"calibration file version {version} is not supported "
                f"(expected {CALIBRATION_VERSION}); recalibrate"
            )
        try:
            left = CameraIntrinsics(**data["left_camera"])
            right = CameraIntrinsics(**data["right_camera"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"calibration file is missing camera intrinsics: {exc}") from exc

        stereo = data.get("stereo")
        if not stereo:
            raise ValueError("calibration file has no 'stereo' section")

        payload = {
            "left": left,
            "right": right,
            "rotation": stereo["rotation"],
            "translation": stereo["translation"],
            "baseline_m": float(stereo["baseline_m"]),
        }
        for key in ("rectification_left", "rectification_right", "projection_left",
                    "projection_right", "disparity_to_depth",
                    "rectified_fx", "rectified_cx", "rectified_cy"):
            if key in stereo:
                payload[key] = stereo[key]

        # The writer groups these into nested sections, but this loader read them
        # from the top level - so every quality metric and the board geometry were
        # silently discarded on load.  The visible symptom was a calibration that
        # reported "stereo RMS 0.000 px over 0 views" no matter how good the solve
        # was, which also disabled the high-reprojection-error warning in
        # validate(), since that compares stereo_rms_px against a threshold.  Both
        # spellings are accepted so existing files keep loading.
        quality = data.get("quality") or {}
        for key in ("left_rms_px", "right_rms_px", "stereo_rms_px",
                    "per_view_errors_px", "views_used", "warnings"):
            if key in quality:
                payload[key] = quality[key]
            elif key in data:
                payload[key] = data[key]

        board = data.get("board") or {}
        for short, field in (("squares_x", "board_squares_x"),
                             ("squares_y", "board_squares_y"),
                             ("square_size_m", "board_square_size_m")):
            if short in board:
                payload[field] = board[short]
            elif field in data:
                payload[field] = data[field]

        for key in ("created_utc", "version", "image_width", "image_height"):
            if key in data:
                payload[key] = data[key]
        return cls(**payload)

    # -- validation --------------------------------------------------------- #

    def validate(self) -> List[str]:
        """Structural checks.  Returns a list of problems (empty = fine)."""
        problems: List[str] = []
        problems += [f"left: {p}" for p in self.left.validate()]
        problems += [f"right: {p}" for p in self.right.validate()]

        try:
            R = self.rotation_matrix
            if R.shape != (3, 3):
                problems.append(f"rotation must be 3x3, got {R.shape}")
            elif abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
                problems.append(f"rotation determinant is {np.linalg.det(R):.4f}, "
                                f"expected +1 (a reflection would mirror the scene)")
        except Exception as exc:
            problems.append(f"rotation is not a valid matrix: {exc}")

        try:
            T = self.translation_vector
            norm = float(np.linalg.norm(T))
            if norm <= 0:
                problems.append("translation is zero, so the baseline is zero")
            elif abs(norm - self.baseline_m) > 1e-3 * max(1.0, norm):
                problems.append(
                    f"stored baseline {self.baseline_m:.4f} m does not match "
                    f"||T|| = {norm:.4f} m"
                )
        except Exception as exc:
            problems.append(f"translation is not a valid vector: {exc}")

        if not (0.005 <= self.baseline_m <= 2.0):
            problems.append(
                f"baseline {self.baseline_m:.4f} m is outside the plausible range "
                f"5 mm - 2 m; a stereo rig outside this range is almost certainly "
                f"miscalibrated"
            )
        if self.stereo_rms_px > 1.5:
            problems.append(
                f"stereo reprojection error {self.stereo_rms_px:.3f} px is high; "
                f"expect under ~1.0 px for a good calibration"
            )
        return problems

    def describe(self) -> str:
        return (f"{self.image_width}x{self.image_height}, baseline "
                f"{self.baseline_m * 100:.2f} cm, f={0.5 * (self.rectified_fx or self.left.focal_length_px):.1f} px, "
                f"RMS L/R/stereo = {self.left_rms_px:.3f}/{self.right_rms_px:.3f}/"
                f"{self.stereo_rms_px:.3f} px, {self.views_used} views")


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def save_calibration(calibration: StereoCalibration, path: str | Path) -> Path:
    """Write a calibration file atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": calibration.version,
        "created_utc": calibration.created_utc or datetime.now(timezone.utc).isoformat(),
        "left_camera": asdict(calibration.left),
        "right_camera": asdict(calibration.right),
        "stereo": {
            "rotation": calibration.rotation,
            "translation": calibration.translation,
            "baseline_m": calibration.baseline_m,
            "rectification_left": calibration.rectification_left,
            "rectification_right": calibration.rectification_right,
            "projection_left": calibration.projection_left,
            "projection_right": calibration.projection_right,
            "disparity_to_depth": calibration.disparity_to_depth,
            "rectified_fx": calibration.rectified_fx,
            "rectified_cx": calibration.rectified_cx,
            "rectified_cy": calibration.rectified_cy,
        },
        "quality": {
            "left_rms_px": calibration.left_rms_px,
            "right_rms_px": calibration.right_rms_px,
            "stereo_rms_px": calibration.stereo_rms_px,
            "per_view_errors_px": calibration.per_view_errors_px,
            "views_used": calibration.views_used,
            "warnings": calibration.warnings,
        },
        "board": {
            "squares_x": calibration.board_squares_x,
            "squares_y": calibration.board_squares_y,
            "square_size_m": calibration.board_square_size_m,
        },
        "image_width": calibration.image_width,
        "image_height": calibration.image_height,
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def load_calibration(path: str | Path, *, validate: bool = True) -> StereoCalibration:
    """Read a calibration file.

    Raises ``FileNotFoundError`` with an actionable message rather than letting
    the caller fail later with an obscure error deep in the stereo maths.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(
            f"no calibration file at {target}.\n"
            f"Run `python run.py calibrate` first: the system refuses to guess "
            f"intrinsics, because a wrong focal length produces depths that look "
            f"plausible and are wrong."
        )
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{target} is not valid JSON: {exc}") from exc

    calibration = StereoCalibration.from_dict(data)
    if validate:
        problems = calibration.validate()
        if problems:
            raise ValueError(
                f"{target} failed validation:\n  - " + "\n  - ".join(problems)
            )
    return calibration


def calibration_exists(path: str | Path) -> bool:
    return Path(path).exists()


def check_calibration_matches_stream(calibration: StereoCalibration,
                                     width: int, height: int) -> List[str]:
    """Warn when the calibration was measured at a different resolution.

    Intrinsics are resolution-specific: a 640x480 calibration applied to a
    1280x720 stream scales every depth by 2.  Catching that here is much cheaper
    than debugging it from the audio.
    """
    if calibration.image_width == 0 or calibration.image_height == 0:
        return ["calibration file does not record the resolution it was measured at"]
    if (calibration.image_width, calibration.image_height) != (width, height):
        return [
            f"calibration was measured at {calibration.image_width}x"
            f"{calibration.image_height} but the cameras are running at "
            f"{width}x{height}; depths will be wrong by the ratio "
            f"{width / calibration.image_width:.3f}. Recalibrate at the resolution "
            f"in use, or set camera.width/height to match the calibration."
        ]
    return []


# --------------------------------------------------------------------------- #
# Interactive capture session
# --------------------------------------------------------------------------- #


class CalibrationSession:
    """Guided interactive calibration.

    The UI's job is not decoration: it reports pose coverage, because the most
    common cause of a poor calibration is capturing many views that are all
    nearly the same.  A low reprojection error from a degenerate set of views
    means nothing.
    """

    #: Minimum views before a solve is attempted.
    MIN_VIEWS = 8
    #: Recommended views; coverage is reported against this.
    GOOD_VIEWS = 20
    #: Solved calibrations worse than this are not offered for saving.
    MAX_ACCEPTABLE_RMS_PX = 1.5

    def __init__(self, config, board: str = "checkerboard", squares_x: int = 9,
                 squares_y: int = 6, square_size_m: float = 0.025) -> None:
        self.cfg = config
        self.board = board
        self.squares_x = int(squares_x)
        self.squares_y = int(squares_y)
        self.square_size_m = float(square_size_m)
        self._criteria = None

    # -- board geometry ----------------------------------------------------- #

    def board_object_points(self) -> np.ndarray:
        """3D coordinates of the board's inner corners, in board coordinates.

        The board lies in the z=0 plane with unit spacing scaled to metres, which
        is what makes the recovered translation metric rather than arbitrary - and
        therefore what makes the baseline meaningful.
        """
        points = np.zeros((self.squares_x * self.squares_y, 3), dtype=np.float32)
        grid = np.mgrid[0:self.squares_x, 0:self.squares_y].T.reshape(-1, 2)
        points[:, :2] = grid
        points *= self.square_size_m
        return points

    def find_corners(self, gray: np.ndarray,
                     thorough: bool = True) -> Optional[np.ndarray]:
        """Locate the board.

        With ``thorough=True``, progressively more tolerant detectors are tried.
        That is what a capture needs, because an undetected board and an absent
        board look identical to the user, who presses SPACE and sees nothing
        happen.  The classic detector is tried first, then once more without
        FAST_CHECK - that flag rejects images using a cheap early test which
        occasionally rejects a board that would otherwise be found.  Finally the
        sector-based detector, which is markedly more tolerant of blur and low
        contrast.  That matters for this hardware specifically: these stereo
        modules are fixed focus, so the board is often soft at the distance needed
        to fill the frame.

        With ``thorough=False`` only the cheapest pass runs.  This exists because
        the full sequence is far too slow to run on every frame: measured at about
        70 ms for the first pass and 36 ms for the last, on each of two views, so a
        preview that runs all three whenever the board is *not* found drops to
        roughly 3 fps.  That reads as a frozen window and makes the board
        impossible to aim.  The preview only needs to know where the board is; the
        capture needs to be certain of it.
        """
        cv2 = _import_cv2()
        pattern = (self.squares_x, self.squares_y)

        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                 | cv2.CALIB_CB_FAST_CHECK)
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags)

        if ok and not thorough:
            if self._criteria is None:
                self._criteria = (cv2.TERM_CRITERIA_EPS
                                  + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       self._criteria)
            return np.asarray(refined, dtype=np.float32).reshape(-1, 1, 2)

        if not ok:
            flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            ok, corners = cv2.findChessboardCorners(gray, pattern, flags)

        if not ok:
            sector = getattr(cv2, "findChessboardCornersSB", None)
            if sector is not None:
                sb_flags = 0
                for name in ("CALIB_CB_EXHAUSTIVE", "CALIB_CB_ACCURACY"):
                    sb_flags |= getattr(cv2, name, 0)
                try:
                    ok, corners = sector(gray, pattern, sb_flags)
                except cv2.error:
                    ok, corners = False, None
                if ok:
                    # The sector detector already refines to subpixel accuracy, so
                    # cornerSubPix is skipped - running it over this output makes it
                    # worse.  But it returns (N, 2) while the classic detector
                    # returns (N, 1, 2), and every caller indexes [:, 0, 0]:
                    # drawChessboardCorners, the coverage estimate, and the
                    # calibration itself.  Normalise here so the shape is part of
                    # this method's contract rather than something each caller has
                    # to know about.
                    return np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)

        if not ok:
            return None
        if self._criteria is None:
            self._criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self._criteria)
        # OpenCV 5 changed findChessboardCorners to return (N, 2) where OpenCV 4
        # returned (N, 1, 2).  Every caller here indexes [:, 0, 0] - the coverage
        # estimate and the session's own bookkeeping - so on OpenCV 5 a *successful*
        # detection raised IndexError.  Normalising to the historical shape makes
        # this method's contract the same on both, which is what the callers were
        # written against.  Both shapes are accepted by drawChessboardCorners and
        # cornerSubPix on OpenCV 5, so nothing downstream depends on (N, 2).
        return np.asarray(refined, dtype=np.float32).reshape(-1, 1, 2)

    # -- session ------------------------------------------------------------ #

    def run(self) -> Optional[StereoCalibration]:
        """Run the interactive session.  Returns ``None`` if it was aborted."""
        cv2 = _import_cv2()
        from .capture import gui_available, open_stereo_camera
        from .synchronization import StereoPairer

        # Calibration is interactive by nature: you aim at the board and watch the
        # corners light up. Without a display there is nothing to aim with, so say
        # that plainly rather than failing on the first imshow deep in the loop.
        if not gui_available(cv2):
            print()
            print("This OpenCV build cannot open windows "
                  "(opencv-python-headless), so the calibration preview has")
            print("nowhere to appear. Calibrate on a machine with a display, or")
            print("install the GUI build of OpenCV.")
            print()
            return None

        # Through the factory, so a single-device stereo module works here too.
        # Calibration is a prerequisite for `live`, so building the wrong capture
        # object here would fail before anything else could be tried.
        pair = open_stereo_camera(self.cfg.camera)
        pairer = StereoPairer(self.cfg.camera.sync)

        print("=" * 74)
        print("Stereo calibration")
        print("=" * 74)
        print(f"Board: {self.squares_x}x{self.squares_y} inner corners, "
              f"{self.square_size_m * 1e3:.1f} mm squares")
        print()
        print("Hold the board so both cameras see it, and vary the view:")
        print("  - different distances (fill ~1/3 to ~2/3 of the frame)")
        print("  - tilt it left/right, up/down, and rotate it about its normal")
        print("  - cover all four corners of the image, not just the centre")
        print()
        print("Keys:  SPACE capture   a solve+report   r reset   q finish")
        print()
        print(f"Need at least {self.MIN_VIEWS} views; {self.GOOD_VIEWS}+ is better.")
        print()

        object_points: List[np.ndarray] = []
        image_points_left: List[np.ndarray] = []
        image_points_right: List[np.ndarray] = []
        coverage: List[Tuple[float, float]] = []

        # Board-search throttle. Searching for a board that is not there costs
        # about 50 ms per view against 2 ms when it is found, and the search runs
        # inline with the display - so aiming, which is precisely when no board is
        # being found, is when the preview would stutter worst. The countdown
        # spreads those costly attempts over several frames; the video itself is
        # never held back, only the overlay updates from the cached result.
        frames_until_detect = 0
        last_found: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)

        try:
            pair.start()
            for warning in pair.check_resolutions():
                print(f"WARNING: {warning}")
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            return None

        try:
            while True:
                left_frame, right_frame = pair.newest()
                stereo = pairer.push(left_frame, right_frame)
                if stereo is None:
                    time.sleep(0.005)
                    continue

                left_gray = cv2.cvtColor(stereo.left.image, cv2.COLOR_BGR2GRAY)
                right_gray = cv2.cvtColor(stereo.right.image, cv2.COLOR_BGR2GRAY)
                # Cheap pass for the overlay only. The full sequence is far too
                # slow for every frame - see find_corners.
                if frames_until_detect <= 0:
                    found_left = self.find_corners(left_gray, thorough=False)
                    found_right = self.find_corners(right_gray, thorough=False)
                    last_found = (found_left, found_right)
                    both = found_left is not None and found_right is not None
                    # Cheap when it succeeds, so keep it live; expensive when it
                    # fails, so back off. Either way the video keeps flowing.
                    frames_until_detect = 1 if both else 4
                else:
                    frames_until_detect -= 1
                    found_left, found_right = last_found

                display_left = stereo.left.image.copy()
                display_right = stereo.right.image.copy()
                board_ok = found_left is not None and found_right is not None
                colour = (0, 220, 0) if board_ok else (0, 0, 220)
                if found_left is not None:
                    cv2.drawChessboardCorners(display_left,
                                              (self.squares_x, self.squares_y),
                                              found_left, True)
                if found_right is not None:
                    cv2.drawChessboardCorners(display_right,
                                              (self.squares_x, self.squares_y),
                                              found_right, True)
                for image in (display_left, display_right):
                    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 28), (0, 0, 0), -1)
                cv2.putText(display_left, f"views {len(object_points)}", (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                cv2.putText(display_right,
                            "BOARD OK" if board_ok else "searching...",
                            (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                cv2.imshow("left", display_left)
                cv2.imshow("right", display_right)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    object_points.clear()
                    image_points_left.clear()
                    image_points_right.clear()
                    coverage.clear()
                    print("reset")
                elif key == ord(" ") and board_ok:
                    # Re-detect thoroughly now that a capture is really being made.
                    # The preview deliberately used only the cheap pass, so this is
                    # where the extra tolerance gets spent - where it matters, and
                    # once per SPACE rather than thirty times a second.
                    sure_left = self.find_corners(left_gray)
                    sure_right = self.find_corners(right_gray)
                    if sure_left is None or sure_right is None:
                        print("  board lost between the preview and the capture - "
                              "hold it still and try again")
                        continue
                    found_left, found_right = sure_left, sure_right
                    object_points.append(self.board_object_points())
                    image_points_left.append(found_left)
                    image_points_right.append(found_right)
                    cx = float(np.mean(found_left[:, 0, 0]))
                    cy = float(np.mean(found_left[:, 0, 1]))
                    coverage.append((cx / left_gray.shape[1], cy / left_gray.shape[0]))
                    print(f"captured view {len(object_points)} "
                          f"(coverage {'good' if len(coverage) >= self.MIN_VIEWS else 'low'})")
                elif key == ord("a"):
                    self._report_progress(coverage)
        finally:
            cv2.destroyAllWindows()
            pair.stop()

        if len(object_points) < self.MIN_VIEWS:
            print(f"\nOnly {len(object_points)} views captured; "
                  f"{self.MIN_VIEWS} are needed. Nothing written.")
            return None

        self._report_progress(coverage)
        print("\nsolving...")
        return self.solve(object_points, image_points_left, image_points_right,
                          *pair.view_size)

    def _report_progress(self, coverage: Sequence[Tuple[float, float]]) -> None:
        """Report how well the captured views cover the image.

        A calibration from views clustered in the centre of the frame is
        under-constrained at the edges, which is exactly where a wide-angle lens
        distorts most.
        """
        if not coverage:
            print("no views captured")
            return
        arr = np.array(coverage)
        quadrants = set()
        for x, y in arr:
            quadrants.add((x > 0.5, y > 0.5))
        spread_x = float(arr[:, 0].std())
        spread_y = float(arr[:, 1].std())
        print(f"  views: {len(coverage)} "
              f"(want >= {self.MIN_VIEWS}, good >= {self.GOOD_VIEWS})")
        print(f"  image quadrants covered: {len(quadrants)}/4")
        print(f"  coverage spread: x {spread_x:.3f}, y {spread_y:.3f} "
              f"(want > 0.12 for a well-conditioned solve)")
        if len(quadrants) < 3:
            print("  WARNING: views are clustered; move the board into the corners")

    # -- the solve ---------------------------------------------------------- #

    def solve(self, object_points: Sequence[np.ndarray],
              image_points_left: Sequence[np.ndarray],
              image_points_right: Sequence[np.ndarray],
              width: int, height: int) -> Optional[StereoCalibration]:
        """Run the calibration solve and quality checks."""
        cv2 = _import_cv2()
        image_size = (int(width), int(height))

        warnings: List[str] = []
        flags = 0
        rms_left, K_left, D_left, _, _ = cv2.calibrateCamera(
            object_points, image_points_left, image_size, None, None, flags=flags)
        rms_right, K_right, D_right, _, _ = cv2.calibrateCamera(
            object_points, image_points_right, image_size, None, None, flags=flags)

        # Stereo solve: refine both cameras jointly and recover R, T.
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        stereo_flags = cv2.CALIB_FIX_INTRINSIC
        rms_stereo, K_left, D_left, K_right, D_right, R, T, E, F = cv2.stereoCalibrate(
            object_points, image_points_left, image_points_right,
            K_left, D_left, K_right, D_right, image_size,
            criteria=criteria, flags=stereo_flags,
        )

        baseline = float(np.linalg.norm(T))
        print(f"  left RMS  {rms_left:.4f} px")
        print(f"  right RMS {rms_right:.4f} px")
        print(f"  stereo RMS {rms_stereo:.4f} px")
        print(f"  baseline  {baseline * 100:.3f} cm")

        # -- rectification --------------------------------------------------- #
        R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(
            K_left, D_left, K_right, D_right, image_size, R, T,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.cfg.camera.rectify.alpha,
        )

        # -- quality gates --------------------------------------------------- #
        if rms_stereo > self.MAX_ACCEPTABLE_RMS_PX:
            print(f"\nFAIL: stereo reprojection error {rms_stereo:.3f} px exceeds "
                  f"the limit of {self.MAX_ACCEPTABLE_RMS_PX} px.")
            print("Common causes: a low-contrast or badly printed board, motion "
                  "blur, the board not being flat, or the two cameras seeing "
                  "different amounts of distortion. Retake with the board still "
                  "and well lit.")
            return None

        if baseline < 0.005:
            print(f"\nFAIL: baseline {baseline * 1e3:.2f} mm is implausibly small; "
                  f"depth resolution would be unusable.")
            return None
        if baseline > 0.5:
            warnings.append(
                f"baseline {baseline * 100:.1f} cm is large; with this separation "
                f"the two cameras may see very different scene content, which "
                f"makes stereo matching unreliable"
            )

        # Per-view error, so a single bad view can be identified rather than
        # only seeing the aggregate.
        per_view = self._per_view_errors(
            object_points, image_points_left, image_points_right,
            K_left, D_left, K_right, D_right, R, T)

        if len(per_view) >= 4:
            worst = max(per_view)
            median = float(np.median(per_view))
            if worst > 3.0 * max(median, 1e-6) and worst > 1.0:
                warnings.append(
                    f"view {int(np.argmax(per_view))} has {worst:.2f} px error "
                    f"against a median of {median:.2f} px; that view is probably "
                    f"blurred or mis-detected. Consider discarding it and "
                    f"recalibrating."
                )

        fx_rectified = float(P1[0, 0])
        distortion_model = self._distortion_model_name(D_left)

        calibration = StereoCalibration(
            left=CameraIntrinsics(
                fx=float(K_left[0, 0]), fy=float(K_left[1, 1]),
                cx=float(K_left[0, 2]), cy=float(K_left[1, 2]),
                distortion=[float(v) for v in np.asarray(D_left).ravel()],
                distortion_model=distortion_model,
                width=int(width), height=int(height), rms_px=float(rms_left),
            ),
            right=CameraIntrinsics(
                fx=float(K_right[0, 0]), fy=float(K_right[1, 1]),
                cx=float(K_right[0, 2]), cy=float(K_right[1, 2]),
                distortion=[float(v) for v in np.asarray(D_right).ravel()],
                distortion_model=distortion_model,
                width=int(width), height=int(height), rms_px=float(rms_right),
            ),
            rotation=R.tolist(),
            translation=T.tolist(),
            baseline_m=baseline,
            rectification_left=R1.tolist(),
            rectification_right=R2.tolist(),
            projection_left=P1.tolist(),
            projection_right=P2.tolist(),
            disparity_to_depth=Q.tolist(),
            rectified_fx=fx_rectified,
            rectified_cx=float(P1[0, 2]),
            rectified_cy=float(P1[1, 2]),
            left_rms_px=float(rms_left),
            right_rms_px=float(rms_right),
            stereo_rms_px=float(rms_stereo),
            per_view_errors_px=per_view,
            views_used=len(object_points),
            warnings=warnings,
            created_utc=datetime.now(timezone.utc).isoformat(),
            board_squares_x=self.squares_x,
            board_squares_y=self.squares_y,
            board_square_size_m=self.square_size_m,
            image_width=int(width),
            image_height=int(height),
        )

        problems = calibration.validate()
        if problems:
            print("\nFAIL: the calibration is structurally invalid:")
            for problem in problems:
                print(f"  - {problem}")
            return None

        # Yaw check: a stereo pair whose cameras point in very different
        # directions indicates the rig was disturbed between captures.
        yaw_deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))
        if yaw_deg > 15.0:
            warnings.append(
                f"the cameras differ in orientation by {yaw_deg:.1f} deg; that is "
                f"a lot for a rigid stereo rig, and rectification will crop heavily"
            )

        print(f"\nOK: calibration accepted "
              f"({len(object_points)} views, stereo RMS {rms_stereo:.3f} px)")
        for warning in warnings:
            print(f"  warning: {warning}")
        return calibration

    @staticmethod
    def _distortion_model_name(distortion: np.ndarray) -> str:
        length = int(np.asarray(distortion).size)
        return {4: "standard", 5: "standard", 8: "rational",
                12: "thin_prism", 14: "thin_prism_tilted"}.get(length, "standard")

    @staticmethod
    def _per_view_errors(object_points, left_points, right_points,
                         K_left, D_left, K_right, D_right, R, T) -> List[float]:
        """Reprojection error per view after the stereo solve.

        Reported per view rather than only in aggregate, because one blurred or
        mis-detected view can hide inside an acceptable overall RMS while
        corrupting the extrinsics.
        """
        cv2 = _import_cv2()
        rotation_vector = cv2.Rodrigues(R)[0]
        errors: List[float] = []
        for obj, left_px, right_px in zip(object_points, left_points, right_points):
            projected_left, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3),
                                                 K_left, D_left)
            projected_right, _ = cv2.projectPoints(obj, rotation_vector, T,
                                                  K_right, D_right)
            mean_left = float(np.linalg.norm(left_px - projected_left, axis=2).mean())
            mean_right = float(np.linalg.norm(right_px - projected_right, axis=2).mean())
            errors.append(0.5 * (mean_left + mean_right))
        return errors
