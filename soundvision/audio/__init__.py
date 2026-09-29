"""Audio: one continuous spatialized noise source, and the machinery around it.

Read the modules in this order to understand the signal chain:

:mod:`~soundvision.audio.spatial_source`
    The pointer itself.  Noise -> motion -> distance -> occlusion -> HRTF.
    Start here.
:mod:`~soundvision.audio.noise_generator`
    The single persistent source.
:mod:`~soundvision.audio.hrtf_renderer`
    SOFA dataset loading, interpolation and real-time convolution.
:mod:`~soundvision.audio.distance_processor`,
:mod:`~soundvision.audio.motion_processor`,
:mod:`~soundvision.audio.occlusion_processor`,
:mod:`~soundvision.audio.reverb_processor`
    The perceptual stages, each independently testable.
:mod:`~soundvision.audio.smoothing`
    Parameter smoothing, including the azimuth wrap.
:mod:`~soundvision.audio.mixer`
    The graph object the device layer drives.
:mod:`~soundvision.audio.device`
    PortAudio output, and the offline WAV backend that shares the same graph.
"""

from __future__ import annotations

from .device import (
    LiveOutput,
    OfflineOutput,
    TargetPublisher,
    describe_devices,
    list_devices,
    resolve_device,
)
from .distance_processor import DistanceProcessor
from .hrtf_renderer import HRTFDatabase, HRTFError, HRTFRenderer, SOFAHRIR, load_sofa_hrir
from .mixer import AudioGraph, PeakLimiter
from .motion_processor import MotionProcessor
from .noise_generator import NoiseGenerator
from .occlusion_processor import OcclusionProcessor
from .reverb_processor import ENVIRONMENTS, ReverbProcessor
from .spatial_source import SpatialSource

__all__ = [
    "AudioGraph",
    "DistanceProcessor",
    "ENVIRONMENTS",
    "HRTFDatabase",
    "HRTFError",
    "HRTFRenderer",
    "LiveOutput",
    "MotionProcessor",
    "NoiseGenerator",
    "OcclusionProcessor",
    "OfflineOutput",
    "PeakLimiter",
    "ReverbProcessor",
    "SOFAHRIR",
    "SpatialSource",
    "TargetPublisher",
    "describe_devices",
    "list_devices",
    "load_sofa_hrir",
    "resolve_device",
]
