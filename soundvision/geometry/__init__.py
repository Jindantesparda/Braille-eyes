"""Geometry: coordinate frames, the camera -> head transform, position filtering.

Read :mod:`~soundvision.geometry.coordinate_transforms` first - it is the single
source of truth for every sign convention in the project.

:mod:`~soundvision.geometry.camera_to_head`
    The mounting transform: how the camera is angled and positioned relative to
    the listener's ears.
:mod:`~soundvision.geometry.position_processing`
    Rejecting and smoothing 3D measurements before they become a target.
:mod:`~soundvision.geometry.mount_calibration`
    The interactive procedure that measures the mounting transform.
"""

from __future__ import annotations

from .camera_to_head import CameraToHead
from .coordinate_transforms import (
    CAMERA_TO_PHYSICAL_FLIP,
    azimuth_elevation_deg,
    camera_to_camera_physical,
    euler_rotation,
    is_rotation_matrix,
    rotation_x,
    rotation_y,
    rotation_z,
    unit_vector_from_azimuth_elevation,
    validate_rotation_matrix,
    wrap_degrees,
)
from .position_processing import PositionFilter, PositionValidator

__all__ = [
    "CAMERA_TO_PHYSICAL_FLIP",
    "CameraToHead",
    "PositionFilter",
    "PositionValidator",
    "azimuth_elevation_deg",
    "camera_to_camera_physical",
    "euler_rotation",
    "is_rotation_matrix",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "unit_vector_from_azimuth_elevation",
    "validate_rotation_matrix",
    "wrap_degrees",
]
