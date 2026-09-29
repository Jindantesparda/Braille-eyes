"""Camera -> head transform (spec section 7).

A camera on a headset or harness is never perfectly aligned with the listener's
head, and the misalignment matters: azimuth and elevation are what the HRTF
consumes, so a five-degree mounting error is a five-degree error in where the
user perceives the object.  This module applies the correction before any
spherical coordinate is computed.

The transform
-------------
::

    p_head = R_mount @ (flip_y(p_camera)) + t_mount

where ``flip_y`` converts OpenCV's Y-down camera frame into a right-handed
Y-up frame, ``R_mount`` is a proper rotation built from yaw/pitch/roll, and
``t_mount`` is the camera's position in the head frame.

The listener offset
-------------------
The head frame's origin is the midpoint between the ears, and the camera is
usually somewhere in front of and above it.  Two things follow, and both are
handled here rather than left to the caller:

* a source measured relative to the *camera* must be re-expressed relative to the
  *ears* before azimuth and elevation are computed - a 30 cm forward camera
  offset is a large angular error for a nearby object;
* during mounting calibration the user looks at a target at a known position, so
  the same offset must be applied to the reference target to solve for the
  rotation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from ..core.configuration import CameraMountConfig
from .coordinate_transforms import (
    camera_to_camera_physical,
    euler_rotation,
    wrap_degrees,
)

__all__ = ["CameraToHead"]


class CameraToHead:
    """Applies the camera -> head transform.

    Parameters
    ----------
    config
        The ``geometry.camera_mount`` section.  ``height_m`` and
        ``forward_offset_m`` describe where the camera sits relative to the
        ear-line; ``yaw_deg``, ``pitch_deg`` and ``roll_deg`` describe how it is
        angled.
    """

    def __init__(self, config: CameraMountConfig) -> None:
        self.config = config
        self.configure(config)

    def configure(self, config: CameraMountConfig) -> None:
        """(Re)build the rotation and translation from a config section."""
        self.config = config
        #: Camera position expressed in the head frame.
        self.translation = np.array([
            config.lateral_offset_m,
            config.height_m,
            config.forward_offset_m,
        ], dtype=np.float64)
        #: Proper rotation from camera-physical to head.
        self.rotation = euler_rotation(config.yaw_deg, config.pitch_deg,
                                       config.roll_deg)
        #: Cached inverse for the reverse direction.
        self._rotation_inverse = self.rotation.T
        self._identity = (np.allclose(self.rotation, np.eye(3), atol=1e-12)
                          and np.allclose(self.translation, 0.0, atol=1e-12))

    # -- forward ------------------------------------------------------------ #

    def camera_to_head(self, points: np.ndarray) -> np.ndarray:
        """Transform camera-frame points into the head frame.

        ``points`` is ``(..., 3)`` in metres, in OpenCV camera coordinates
        (X right, Y down, Z forward).  Returns head-frame points
        (X right, Y up, Z forward).
        """
        arr = np.asarray(points, dtype=np.float64)
        if arr.shape[-1] != 3:
            raise ValueError(f"expected points with last axis of 3, got {arr.shape}")
        if self._identity:
            return camera_to_camera_physical(arr)
        physical = camera_to_camera_physical(arr)
        head = physical @ self.rotation.T
        return head + self.translation

    def camera_to_head_vector(self, vectors: np.ndarray) -> np.ndarray:
        """Rotate camera-frame *directions* into the head frame.

        No translation: a direction has no position.  Used for the optical axis
        and for transforming velocities.
        """
        arr = np.asarray(vectors, dtype=np.float64)
        physical = camera_to_camera_physical(arr)
        return physical @ self.rotation.T

    # -- reverse ------------------------------------------------------------ #

    def head_to_camera(self, points: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`camera_to_head`."""
        arr = np.asarray(points, dtype=np.float64)
        shifted = arr - self.translation
        physical = shifted @ self._rotation_inverse.T
        return camera_to_camera_physical(physical)

    def head_to_camera_vector(self, vectors: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`camera_to_head_vector`."""
        arr = np.asarray(vectors, dtype=np.float64)
        physical = arr @ self._rotation_inverse.T
        return camera_to_camera_physical(physical)

    # -- the listener ------------------------------------------------------- #

    @property
    def listener_position_in_camera(self) -> np.ndarray:
        """The head-frame origin, expressed in camera coordinates.

        This is where the ears are, as seen by the camera.  It is what turns
        "position relative to the camera" into "position relative to the
        listener", and for a helmet-mounted camera with a 30 cm forward offset it
        is a substantial correction at close range.
        """
        return self.head_to_camera(np.zeros(3, dtype=np.float64))

    def source_position_relative_to_listener(self, p_camera: np.ndarray) -> np.ndarray:
        """Camera-frame source position -> position relative to the ears.

        The composition of :meth:`camera_to_head` with subtracting the listener
        offset - which is exactly what ``camera_to_head`` already does, since the
        head frame is ear-centred.  Provided as an explicitly named method
        because this is the step whose omission produces a subtle constant
        bearing error.
        """
        return self.camera_to_head(p_camera)

    # -- diagnostics -------------------------------------------------------- #

    def optical_axis_in_head(self) -> np.ndarray:
        """Unit vector of the camera's optical axis, in the head frame."""
        return self.camera_to_head_vector(np.array([[0.0, 0.0, 1.0]]))[0]

    def optical_axis_az_el(self) -> Tuple[float, float]:
        """Azimuth and elevation of the camera's optical axis.

        With a correct mounting calibration this should be close to ``(0, 0)``:
        the camera looks where the listener looks.  A non-zero value here is the
        most direct way to see that the mounting transform is wrong or missing.
        """
        axis = self.optical_axis_in_head()
        azimuth = wrap_degrees(math.degrees(math.atan2(axis[0], axis[2])))
        elevation = math.degrees(math.asin(float(np.clip(axis[1], -1.0, 1.0))))
        return azimuth, elevation

    def describe(self) -> str:
        az, el = self.optical_axis_az_el()
        c = self.config
        return (f"mount h={c.height_m:+.3f}m fwd={c.forward_offset_m:+.3f}m "
                f"lat={c.lateral_offset_m:+.3f}m "
                f"yaw={c.yaw_deg:+.1f} pitch={c.pitch_deg:+.1f} "
                f"roll={c.roll_deg:+.1f} deg "
                f"-> optical axis az{az:+.1f} el{el:+.1f} deg")
