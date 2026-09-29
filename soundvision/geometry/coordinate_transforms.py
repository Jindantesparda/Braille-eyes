"""Coordinate frames and the transforms between them.

The single source of truth for sign conventions in this project.  Every other
module either imports from here or documents that it is working in the head
frame; nothing re-derives a convention locally, because a mirrored sound field
is the classic failure mode of 3D audio systems and it is very hard to notice by
ear.

The three frames
----------------

**Camera frame** (OpenCV's, so the calibration and stereo maths work unmodified)::

    X -> right
    Y -> down
    Z -> forward, along the optical axis

This frame is left-handed.

**Camera-physical frame** (the same camera, described with up instead of down)::

    X -> right
    Y -> up
    Z -> forward

This frame is right-handed.  It exists because the camera-to-head rotation is a
*physical* rotation and only makes sense between two consistently-handed frames.

**Head / listener frame** (used by all audio code)::

    X -> right
    Y -> up
    Z -> forward (the direction the listener faces)

Right-handed.  Azimuth and elevation are defined here:

* azimuth 0 = straight ahead, **+90 = the listener's right**, -90 = left,
  +/-180 = directly behind.  Range ``[-180, 180)``.
* elevation 0 = ear level, **+90 = straight up**, -90 = straight down.
* The origin is the midpoint between the ears.

The chain
---------
::

    p_camera (left-handed, Y down)
        |
        |  flip Y            <- an axis convention change, not a rotation
        v
    p_camera_physical (right-handed, Y up)
        |
        |  R_mount            <- a proper rotation: how the camera is bolted on
        v
    p_head

Keeping the two steps separate is what makes the mounting calibration meaningful:
the flip is a fixed property of OpenCV's convention, and ``R_mount`` is the one
thing that depends on the physical rig and therefore the one thing the user
calibrates.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import numpy as np

__all__ = [
    "CAMERA_TO_PHYSICAL_FLIP",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "euler_rotation",
    "camera_to_camera_physical",
    "azimuth_elevation_deg",
    "unit_vector_from_azimuth_elevation",
    "wrap_degrees",
    "validate_rotation_matrix",
    "is_rotation_matrix",
]


#: Axis flip taking OpenCV's camera frame (Y down) to a right-handed frame
#: with Y up.  This is a *convention* change, so its determinant is -1 and it is
#: deliberately not exposed as a rotation matrix.
CAMERA_TO_PHYSICAL_FLIP: np.ndarray = np.diag(np.array([1.0, -1.0, 1.0]))


# --------------------------------------------------------------------------- #
# Rotations
# --------------------------------------------------------------------------- #


def rotation_x(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about +X."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]], dtype=np.float64)


def rotation_y(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about +Y."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=np.float64)


def rotation_z(angle_rad: float) -> np.ndarray:
    """Right-handed rotation about +Z."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build a rotation from yaw, pitch and roll, all in degrees.

    The convention is defined by what the user *observes*, and each sign is
    asserted in the test suite, because a sign error here tips or twists the entire
    sound field and is close to impossible to notice by ear:

    * **yaw** - positive turns the camera to the **right**, matching the sign of
      azimuth;
    * **pitch** - positive tilts the camera **up**;
    * **roll** - positive rolls **clockwise** as seen from behind the listener.

    Pitch and roll therefore enter the matrix product negated.  That is not
    arbitrary: a right-handed rotation about +X takes +Y toward +Z, which for a
    camera looking along +Z means tipping the optical axis *down*, so the physical
    "tilt up" is ``rotation_x(-pitch)``.  Likewise a clockwise roll seen from
    behind is ``rotation_z(-roll)``.  Working that through once, here, is better
    than having every caller re-derive it and get it wrong.

    Applied in the order yaw, then pitch, then roll::

        R = R_y(yaw) @ R_x(-pitch) @ R_z(-roll)

    The order matters and is fixed here rather than left to the caller.  For the
    small angles a mounting calibration produces the three orders differ only at
    second order, but "small" is not something to rely on when a user has strapped
    a camera to a pair of glasses.
    """
    R = rotation_y(math.radians(yaw_deg))
    R = R @ rotation_x(-math.radians(pitch_deg))
    R = R @ rotation_z(-math.radians(roll_deg))
    return R


def camera_to_camera_physical(points: np.ndarray) -> np.ndarray:
    """Apply the camera -> camera-physical axis flip.

    ``points`` is ``(..., 3)``; the flip is applied along the last axis.
    """
    arr = np.asarray(points, dtype=np.float64)
    return arr * np.array([1.0, -1.0, 1.0])


def validate_rotation_matrix(R: np.ndarray, *, tolerance: float = 1e-4
                             ) -> np.ndarray:
    """Check ``R`` really is a proper rotation and return it as float64.

    Raises ``ValueError`` with an explanation if it is not.  A calibration file
    containing a non-orthonormal matrix is a real hazard - it would silently
    scale the whole 3D reconstruction - so this is worth checking rather than
    assuming.
    """
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"rotation matrix must be 3x3, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("rotation matrix contains non-finite values")
    should_be_identity = arr @ arr.T
    error = float(np.max(np.abs(should_be_identity - np.eye(3))))
    if error > tolerance:
        raise ValueError(
            f"rotation matrix is not orthonormal (max |R R^T - I| = {error:.2e}); "
            "the calibration is corrupt"
        )
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > tolerance:
        raise ValueError(
            f"rotation matrix has determinant {det:.6f}, expected +1; "
            "a determinant of -1 means it contains a reflection, which would "
            "mirror the reconstructed scene"
        )
    return arr


def is_rotation_matrix(R: np.ndarray, *, tolerance: float = 1e-4) -> bool:
    """Non-raising version of :func:`validate_rotation_matrix`."""
    try:
        validate_rotation_matrix(R, tolerance=tolerance)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Spherical coordinates
# --------------------------------------------------------------------------- #


def wrap_degrees(angle: float) -> float:
    """Wrap to ``[-180, 180)``, matching the head-frame azimuth range."""
    a = math.fmod(angle, 360.0)
    if a < -180.0:
        a += 360.0
    elif a >= 180.0:
        a -= 360.0
    return a


def unit_vector_from_azimuth_elevation(azimuth_deg: float,
                                       elevation_deg: float) -> np.ndarray:
    """Head-frame unit vector for an azimuth/elevation pair.

    ``x = cos(el) sin(az)``, ``y = sin(el)``, ``z = cos(el) cos(az)``.  With
    azimuth +90 giving ``(+1, 0, 0)`` (right) and elevation +90 giving
    ``(0, +1, 0)`` (up), which is the convention documented at module level.
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cos_el = math.cos(el)
    return np.array([cos_el * math.sin(az), math.sin(el), cos_el * math.cos(az)],
                    dtype=np.float64)


def azimuth_elevation_deg(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised head-frame Cartesian -> ``(azimuth_deg, elevation_deg)``.

    ``points`` is ``(..., 3)``.  Used by the simulator tests and the vision
    pipeline's diagnostics; the audio path uses the scalar version in
    :mod:`soundvision.core.target_state`, which is allocation-free.
    """
    arr = np.asarray(points, dtype=np.float64)
    x, y, z = arr[..., 0], arr[..., 1], arr[..., 2]
    azimuth = np.degrees(np.arctan2(x, z))
    norm = np.linalg.norm(arr, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sin_el = np.where(norm > 0, y / np.maximum(norm, 1e-12), 0.0)
    elevation = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))
    return azimuth, elevation
