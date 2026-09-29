"""Vision: detection, stereo depth, 3D position, tracking, selection.

Read in pipeline order:

:mod:`~soundvision.vision.detection`
    Finds objects in the left image.  Four interchangeable backends, because the
    right choice depends on the deployment.
:mod:`~soundvision.vision.disparity`
    Dense stereo correspondence from the rectified pair.
:mod:`~soundvision.vision.depth`
    Robust per-object depth and back-projection to a 3D camera-frame position.
:mod:`~soundvision.vision.tracking`
    Persistent identities with constant-velocity state and prediction.
:mod:`~soundvision.vision.occlusion`
    Measures how much of the line of sight to a target is blocked.
:mod:`~soundvision.vision.target_selection`
    Picks the one object the audio pointer follows, with hysteresis.

The dependency direction is one-way: this package depends on
:mod:`soundvision.core` and :mod:`soundvision.geometry` and is consumed by
:mod:`soundvision.runtime`.  Nothing in :mod:`soundvision.audio` imports it, which
is what keeps vision work out of the audio thread (spec section 18).
"""

from __future__ import annotations

from .depth import DepthEstimate, ObjectDepthEstimator
from .detection import (
    Detection,
    Detector,
    HogDetector,
    MotionDetector,
    NullDetector,
    YoloDetector,
    available_backends,
    create_detector,
)
from .disparity import DisparityEngine, DisparityStats, suggest_num_disparities
from .occlusion import OcclusionEstimator, OcclusionResult
from .target_selection import ScoredCandidate, TargetSelector
from .tracking import ObjectTracker, Track

__all__ = [
    "DepthEstimate",
    "Detection",
    "Detector",
    "DisparityEngine",
    "DisparityStats",
    "HogDetector",
    "MotionDetector",
    "NullDetector",
    "ObjectDepthEstimator",
    "ObjectTracker",
    "OcclusionEstimator",
    "OcclusionResult",
    "ScoredCandidate",
    "TargetSelector",
    "Track",
    "YoloDetector",
    "available_backends",
    "create_detector",
    "suggest_num_disparities",
]
