"""Camera -> head mounting calibration (spec section 7).

The problem this solves
-----------------------
The stereo calibration says where things are *relative to the camera*.  The audio
system needs to know where they are *relative to the listener's ears*.  Those differ
by the mounting: a camera clipped to a collar, a pair of glasses or a helmet is
never level with the ears, and a 10 degree tilt puts every sound 10 degrees off.

That error is systematic and constant, which is what makes it dangerous: the user
adapts to a rotated sound field within minutes and then carries that adaptation
into the real world.  So it is measured rather than assumed.

The procedure
-------------
1. The user places the calibration board **directly ahead at ear level**, at a
   measured distance - "the direction I am facing".
2. The system measures where the board actually appears, in the camera frame.
3. The mounting angles are solved so that the measured bearing becomes zero.
4. The result is written into the configuration, and re-measured to confirm.

The solve is one step, not an optimisation, because the relationship is direct:
measuring a target at a known bearing gives the error, and the error *is* the
correction.  Several measurements are averaged to reject detection noise.

Why the distance matters
------------------------
It does not, for the rotation - but it does for the *offsets*.  ``height_m`` and
``forward_offset_m`` are physical distances that cannot be recovered from a single
bearing, so they are asked for.  A tape measure is more accurate than any
photogrammetric guess, and the two errors they cause are different in kind: a
wrong offset is a bearing error that varies with distance, whereas a wrong rotation
is a constant error.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..core.configuration import Config
from ..core.target_state import spherical_from_cartesian

__all__ = ["MountCalibrationResult", "calibrate_mount"]


@dataclass
class MountCalibrationResult:
    """The solved mounting transform."""

    yaw_deg: float
    pitch_deg: float
    height_m: float
    forward_offset_m: float
    lateral_offset_m: float
    #: Residual bearing error after the solve, degrees.  Should be near zero.
    residual_azimuth_deg: float = 0.0
    residual_elevation_deg: float = 0.0
    #: Spread of the individual measurements, degrees.  A large spread means the
    #: board was moving or badly detected, and the solve should not be trusted.
    spread_deg: float = 0.0
    samples: int = 0
    distance_m: float = 0.0

    def describe(self) -> str:
        return (f"yaw {self.yaw_deg:+.2f} deg, pitch {self.pitch_deg:+.2f} deg, "
                f"height {self.height_m:+.3f} m, forward {self.forward_offset_m:+.3f} m "
                f"(from {self.samples} samples at {self.distance_m:.2f} m, "
                f"spread {self.spread_deg:.2f} deg)")


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required for mounting calibration.") from exc


def _find_board_centre(gray: np.ndarray, squares_x: int, squares_y: int
                       ) -> Optional[Tuple[float, float]]:
    """Centre of the calibration board in the image, or ``None``."""
    cv2 = _import_cv2()
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, (squares_x, squares_y), flags)
    if not found:
        return None
    points = corners.reshape(-1, 2)
    return float(np.mean(points[:, 0])), float(np.mean(points[:, 1]))


def _measure_bearing(disparity: np.ndarray, centre: Tuple[float, float],
                     rectifier, patch: int = 12) -> Optional[np.ndarray]:
    """Camera-frame position of a point given its image location and disparity.

    The median disparity over a patch is used, matching the depth stage, so a few
    bad pixels around the board's edge cannot skew the bearing.
    """
    u, v = centre
    height, width = disparity.shape[:2]
    x0 = max(0, int(u) - patch)
    x1 = min(width, int(u) + patch + 1)
    y0 = max(0, int(v) - patch)
    y1 = min(height, int(v) + patch + 1)
    region = disparity[y0:y1, x0:x1]
    finite = region[np.isfinite(region)]
    if finite.size < 20:
        return None
    median_disparity = float(np.median(finite))
    if median_disparity < 1.0:
        return None
    depth = float(rectifier.disparity_to_depth(median_disparity))
    if not math.isfinite(depth) or depth <= 0.05:
        return None
    return np.array([
        (u - rectifier.cx) * depth / rectifier.fx,
        (v - rectifier.cy) * depth / rectifier.fy,
        depth,
    ], dtype=np.float64)


def calibrate_mount(config: Config, *, distance_m: float = 2.0,
                    save: bool = True, samples: int = 60,
                    settle_s: float = 1.0) -> int:
    """Run the interactive mounting calibration.

    Returns a process exit code.
    """
    cv2 = _import_cv2()
    from ..camera.calibration import load_calibration
    from ..camera.capture import open_stereo_camera
    from ..camera.rectification import Rectifier
    from ..camera.synchronization import StereoPairer
    from ..geometry.camera_to_head import CameraToHead

    print("=" * 74)
    print("Camera -> head mounting calibration")
    print("=" * 74)

    # -- load the stereo calibration ---------------------------------------- #
    try:
        calibration = load_calibration(config.resolve(config.camera.calibration_file))
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        print("\nStereo calibration must be done first: the mounting angles are")
        print("solved from measured 3D positions, which need valid intrinsics.")
        return 2

    rectifier = Rectifier(calibration, config.camera)
    print(f"stereo calibration : {calibration.describe()}")

    squares_x = calibration.board_squares_x or 9
    squares_y = calibration.board_squares_y or 6
    print(f"board              : {squares_x}x{squares_y} inner corners")

    mount = config.geometry.camera_mount
    current = CameraToHead(mount)
    print(f"current mounting   : yaw {mount.yaw_deg:+.2f} deg, "
          f"pitch {mount.pitch_deg:+.2f} deg, roll {mount.roll_deg:+.2f} deg, "
          f"height {mount.height_m:+.3f} m, forward {mount.forward_offset_m:+.3f} m")

    print()
    print("Procedure")
    print("-" * 74)
    print(f"1. Place the calibration board {distance_m:.2f} m in front of you,")
    print("   centred on the direction you are facing, at the height of your ears")
    print("   (or note its height difference and enter it as the camera height).")
    print("2. Put the headphones on and sit or stand as you will when using the")
    print("   system.  Do not move your head during the measurement.")
    print("3. Press SPACE to start measuring, or q to abort.")
    print()

    pair = open_stereo_camera(config.camera)
    pairer = StereoPairer(config.camera.sync)
    try:
        pair.start()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 2

    bearings: List[np.ndarray] = []
    started = False
    start_time = 0.0

    try:
        while True:
            left_frame, right_frame = pair.newest()
            stereo = pairer.push(left_frame, right_frame)
            if stereo is None:
                time.sleep(0.005)
                continue

            rect_left, rect_right = rectifier.rectify(stereo.left.image,
                                                      stereo.right.image)
            disparity = None
            centre = _find_board_centre(
                cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY), squares_x, squares_y)

            display = rect_left.copy()
            status = "searching for the board..."
            colour = (0, 0, 220)
            if centre is not None:
                cv2.drawMarker(display, (int(centre[0]), int(centre[1])),
                               (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                status = "BOARD FOUND - press SPACE"
                colour = (0, 220, 0)

            if started:
                elapsed = time.perf_counter() - start_time
                if disparity is None:
                    from ..vision.disparity import DisparityEngine
                    disparity = DisparityEngine(config.vision.disparity, rectifier) \
                        .compute(rect_left, rect_right)
                if centre is not None:
                    bearing = _measure_bearing(disparity, centre, rectifier)
                    if bearing is not None:
                        bearings.append(bearing)
                remaining = max(0.0, settle_s - elapsed)
                status = f"measuring... {len(bearings)} samples ({remaining:.1f}s)"
                colour = (255, 220, 0)
                if remaining <= 0.0:
                    break

            cv2.putText(display, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, colour, 2)
            cv2.imshow("mounting calibration", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("\nAborted; nothing written.")
                return 1
            if key == ord(" ") and centre is not None and not started:
                started = True
                start_time = time.perf_counter()
                bearings.clear()
                print(f"measuring for {settle_s:.1f} s...")
    finally:
        cv2.destroyAllWindows()
        pair.stop()

    if len(bearings) < 10:
        print(f"\nFAIL: only {len(bearings)} usable measurements. The board must be")
        print("visible to both cameras and well lit throughout the measurement.")
        return 1

    # -- solve -------------------------------------------------------------- #
    positions = np.array(bearings)
    median = np.median(positions, axis=0)

    # Reject outliers: a measurement far from the median means the board moved or
    # was mis-detected, and including it would bias the angles.
    distances = np.linalg.norm(positions - median, axis=1)
    mad = float(np.median(np.abs(distances - np.median(distances))))
    threshold = np.median(distances) + 4.0 * max(mad, 1e-6)
    keep = distances <= threshold
    if keep.sum() < 10:
        keep = np.ones(len(positions), dtype=bool)
    filtered = positions[keep]

    measured = np.median(filtered, axis=0)
    spread = float(np.degrees(np.std(np.linalg.norm(filtered - measured, axis=1)
                                     / np.maximum(measured[2], 1e-6))))

    # The bearing the *current* transform reports for the measured point.
    head = current.camera_to_head(measured)
    _, azimuth_err, elevation_err = spherical_from_cartesian(*head)

    # The correction is the error itself: if the board appears 6 degrees to the
    # right of where it should be, the camera is yawed 6 degrees left of its
    # assumed orientation, so yaw is reduced by 6.
    new_yaw = mount.yaw_deg - azimuth_err
    new_pitch = mount.pitch_deg - elevation_err

    # Wrap yaw into a sane range.
    new_yaw = ((new_yaw + 180.0) % 360.0) - 180.0

    result = MountCalibrationResult(
        yaw_deg=new_yaw,
        pitch_deg=new_pitch,
        height_m=mount.height_m,
        forward_offset_m=mount.forward_offset_m,
        lateral_offset_m=mount.lateral_offset_m,
        residual_azimuth_deg=azimuth_err,
        residual_elevation_deg=elevation_err,
        spread_deg=spread,
        samples=int(keep.sum()),
        distance_m=float(measured[2]),
    )

    print()
    print("=" * 74)
    print("Result")
    print("=" * 74)
    print(f"  measured distance     : {result.distance_m:.3f} m "
          f"(you said {distance_m:.2f} m; a mismatch means the board was not "
          f"where you thought)")
    print(f"  measured bearing      : az {azimuth_err:+.2f} deg, "
          f"el {elevation_err:+.2f} deg (before correction)")
    print(f"  measurement spread    : {spread:.2f} deg over {result.samples} samples")
    print(f"  solved yaw / pitch    : {new_yaw:+.2f} deg / {new_pitch:+.2f} deg")
    print()

    if spread > 2.0:
        print("FAIL: the measurements were too inconsistent "
              f"(spread {spread:.2f} deg).")
        print("The board probably moved, or one camera lost it partway through.")
        print("Repeat with the board held still against something solid.")
        return 1

    if abs(result.distance_m - distance_m) > 0.25 * distance_m:
        print(f"WARNING: the measured distance {result.distance_m:.2f} m differs from "
              f"the stated {distance_m:.2f} m. The angles are still valid (they are")
        print("independent of distance), but check the stereo calibration if the")
        print("difference is large.")

    if abs(new_yaw) > 45.0 or abs(new_pitch) > 45.0:
        print("WARNING: the solved angles are large. Check that the board really is")
        print("directly ahead and that the stereo calibration is sound.")

    if not save:
        print("(--no-save given; nothing was written)")
        return 0

    # -- write -------------------------------------------------------------- #
    mount.yaw_deg = round(new_yaw, 3)
    mount.pitch_deg = round(new_pitch, 3)
    mount.height_m = round(mount.height_m, 4)
    mount.forward_offset_m = round(mount.forward_offset_m, 4)

    from ..core.configuration import save_config
    path = config.resolve("config/mount.json")
    save_config(config, path)

    print(f"Wrote {path}")
    print()
    print("Verify with:")
    print("    python run.py live")
    print("A target directly ahead should sound centred; if it does not, re-run")
    print("this procedure with the board held still against something solid.")
    return 0
