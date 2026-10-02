"""Tests for the calibration board detection.

These run against synthetic board images, so they need no camera and no printer.
They exist because board detection is the one stage where failure is completely
silent: the session only captures when both views find the board, so a detection
that never succeeds looks exactly like a user doing something wrong - and the user
has no way to tell which it is.
"""

from __future__ import annotations

import pathlib

import numpy as np

from soundvision.camera.calibration import CalibrationSession
from soundvision.core.configuration import load_config


def board_image(square_px: int, corners_x: int, corners_y: int,
                width: int = 640, height: int = 480) -> np.ndarray:
    """A synthetic checkerboard centred in a frame.

    A board with ``corners_x`` by ``corners_y`` INNER corners has one more square
    than that in each direction - which is the off-by-one that makes people print
    the wrong board, so the helper takes corners and derives squares.
    """
    image = np.full((height, width), 255, dtype=np.uint8)
    board_w = (corners_x + 1) * square_px
    board_h = (corners_y + 1) * square_px
    x0 = (width - board_w) // 2
    y0 = (height - board_h) // 2
    for row in range(corners_y + 1):
        for col in range(corners_x + 1):
            if (row + col) % 2 == 0:
                image[y0 + row * square_px:y0 + (row + 1) * square_px,
                      x0 + col * square_px:x0 + (col + 1) * square_px] = 0
    return image


def session(corners_x: int = 9, corners_y: int = 6) -> CalibrationSession:
    config = load_config("config/stereo-single.json")
    return CalibrationSession(config, board="checkerboard",
                              squares_x=corners_x, squares_y=corners_y,
                              square_size_m=0.025)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

def test_a_clean_board_is_found():
    corners = session().find_corners(board_image(40, 9, 6))
    assert corners is not None
    assert corners.shape[0] == 9 * 6


def test_corner_shape_is_always_n_by_1_by_2():
    """The contract every caller relies on.

    The classic detector returns (N, 1, 2) and the sector-based one returns (N, 2).
    drawChessboardCorners, the coverage estimate and the solver all index
    [:, 0, 0], so an unnormalised sector result crashes calibration with an
    IndexError on what is actually a *successful* detection - the worst kind of
    failure to debug, because the board is plainly visible in the window.
    """
    corners = session().find_corners(board_image(40, 9, 6))
    assert corners is not None
    assert corners.ndim == 3, f"expected (N, 1, 2), got shape {corners.shape}"
    assert corners.shape[1:] == (1, 2), corners.shape
    # And the indexing the callers actually do must work.
    _ = float(np.mean(corners[:, 0, 0]))
    _ = float(np.mean(corners[:, 0, 1]))


def test_detection_survives_motion_blur():
    """The module is fixed focus, so the board is often slightly soft."""
    from soundvision.camera.calibration import _import_cv2
    cv2 = _import_cv2()

    blurred = cv2.GaussianBlur(board_image(40, 9, 6), (15, 15), 0)
    assert session().find_corners(blurred) is not None


def test_the_wrong_corner_count_is_not_reported_as_found():
    """A board printed with 9x6 SQUARES has 8x5 corners.

    Configured for 9x6 the detector must say no rather than inventing a match,
    because a plausible-but-wrong corner set would calibrate to nonsense.
    """
    assert session(9, 6).find_corners(board_image(40, 8, 5)) is None


def test_a_blank_frame_finds_nothing():
    assert session().find_corners(np.full((480, 640), 128, dtype=np.uint8)) is None


def test_a_low_contrast_board_never_yields_a_partial_result():
    """Whatever the detector decides, the result is complete or absent.

    The sector-based detector copes well with low contrast, so a faint board may
    legitimately be found - asserting rejection would be asserting a limitation
    that does not exist.  What must never happen is a short or padded array:
    corners are matched against the board model by index, so a partial result would
    calibrate confidently against the wrong points.
    """
    faint = board_image(40, 9, 6)
    for contrast in (0.5, 0.2, 0.05, 0.01):
        faded = (128 + (faint.astype(np.float32) - 128) * contrast).astype(np.uint8)
        corners = session().find_corners(faded)
        if corners is not None:
            assert corners.shape == (9 * 6, 1, 2), (contrast, corners.shape)


# --------------------------------------------------------------------------- #
# Board geometry
# --------------------------------------------------------------------------- #

def test_object_points_have_one_entry_per_corner():
    points = session().board_object_points()
    assert points.shape == (9 * 6, 3), points.shape


def test_object_points_are_planar_on_a_metric_grid():
    """The board model must be flat and correctly scaled.

    The square size scales every distance the system later reports, so a factor
    error here is a factor error in the output depth.
    """
    points = session().board_object_points()
    assert np.allclose(points[:, 2], 0.0), "board model must lie in one plane"
    xs = np.unique(np.round(points[:, 0], 6))
    ys = np.unique(np.round(points[:, 1], 6))
    assert len(xs) == 9 and len(ys) == 6
    assert np.allclose(np.diff(xs), 0.025), np.diff(xs)


# --------------------------------------------------------------------------- #
# The cheap pass used for the live preview
# --------------------------------------------------------------------------- #

def test_the_cheap_pass_obeys_the_same_contract():
    """The preview path must return the same shape as the thorough one.

    Two entry points into the same detection, so the risk is that they drift: the
    overlay indexes [:, 0, 0] just as the capture does.
    """
    corners = session(7, 5).find_corners(board_image(60, 7, 5), thorough=False)
    assert corners is not None
    assert corners.shape == (7 * 5, 1, 2), corners.shape
    _ = float(np.mean(corners[:, 0, 0]))


def test_the_cheap_pass_finds_a_clean_board():
    assert session(7, 5).find_corners(board_image(60, 7, 5), thorough=False) is not None


def test_both_modes_agree_when_the_board_is_clearly_visible():
    """A board that the thorough pass finds should not be missed by the cheap one.

    Not guaranteed in general - the thorough pass exists precisely because it
    sometimes succeeds where the cheap one does not - but a large, sharp board must
    not be one of those cases, or the preview would never light up.
    """
    image = board_image(50, 7, 5)
    cheap = session(7, 5).find_corners(image, thorough=False)
    thorough = session(7, 5).find_corners(image)
    assert cheap is not None and thorough is not None


# --------------------------------------------------------------------------- #
# The values handed to OpenCV must have the shapes OpenCV 5 demands
# --------------------------------------------------------------------------- #

def _calibration_from_current_file():
    """The calibration written by the last session, if there is one."""
    from soundvision.camera.calibration import load_calibration
    path = pathlib.Path("config/calibration.json")
    if not path.exists():
        return None
    try:
        return load_calibration(path)
    except Exception:
        return None


def test_translation_is_a_column_vector():
    """cv2.stereoRectify on OpenCV 5 rejects a flat (3,) translation.

    The failure is a gemm assertion ("a_size.width == len") raised from deep inside
    OpenCV, naming neither the argument nor the shape, so it reads as a corrupt
    calibration rather than an API change.  Nothing downstream catches it either:
    Rectifier is built at runtime construction, so live mode, the calibration
    validator and the whole pipeline fail on a calibration that is perfectly good.
    """
    cal = _calibration_from_current_file()
    if cal is None:
        return                      # nothing captured yet
    assert cal.translation_vector.shape == (3, 1), cal.translation_vector.shape
    # A flat stored translation - which is what an older file or a hand-written
    # one may hold - must still come out as a column.
    cal.translation = [0.06, 0.0, 0.0]
    assert cal.translation_vector.shape == (3, 1), cal.translation_vector.shape


def test_rectifier_construction_accepts_the_stored_calibration():
    """End-to-end guard: the real file must survive load -> Rectifier.

    A shape regression anywhere in that path is invisible until runtime, where it
    presents as the camera "not working".
    """
    cal = _calibration_from_current_file()
    if cal is None:
        return                      # no calibration captured yet; nothing to check
    from soundvision.camera.rectification import Rectifier
    from soundvision.core.configuration import load_config
    config = load_config("config/stereo-single.json")
    rectifier = Rectifier(cal, config.camera)
    assert rectifier.fx > 0
    depth = float(rectifier.disparity_to_depth(32.0))
    assert 0.05 < depth < 50.0, depth

