"""Camera: capture, synchronisation, calibration and rectification.

The order to read these in:

:mod:`~soundvision.camera.capture`
    Two cameras, timestamped frames, reader threads.  Also
    :func:`~soundvision.camera.capture.describe_cameras` for enumeration.
:mod:`~soundvision.camera.synchronization`
    Pairing left and right frames in time, and discarding pairs that are too far
    apart to give a valid disparity.
:mod:`~soundvision.camera.calibration`
    The calibration workflow and its on-disk format.  Measured data, never
    defaults.
:mod:`~soundvision.camera.rectification`
    One-shot undistort+rectify maps, plus the verification mode that measures
    whether corresponding points really do share a scanline.
"""

from __future__ import annotations

from .calibration import (
    CALIBRATION_VERSION,
    CalibrationSession,
    CameraIntrinsics,
    StereoCalibration,
    calibration_exists,
    check_calibration_matches_stream,
    load_calibration,
    save_calibration,
)
from .capture import (
    CameraDevice,
    Frame,
    StereoCameraPair,
    StereoPair,
    describe_cameras,
    list_cameras,
)
from .rectification import Rectifier, RectificationCheck, validate_calibration
from .synchronization import StereoPairer, SyncStatistics

__all__ = [
    "CALIBRATION_VERSION",
    "CalibrationSession",
    "CameraDevice",
    "CameraIntrinsics",
    "Frame",
    "RectificationCheck",
    "Rectifier",
    "StereoCalibration",
    "StereoCameraPair",
    "StereoPair",
    "StereoPairer",
    "SyncStatistics",
    "calibration_exists",
    "check_calibration_matches_stream",
    "describe_cameras",
    "list_cameras",
    "load_calibration",
    "save_calibration",
    "validate_calibration",
]
