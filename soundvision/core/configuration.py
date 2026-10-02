"""Configuration model for the Sound Vision spatial-audio navigation system.

Design rules
------------
* Every tunable lives in a dataclass; defaults live here and nowhere else.
* Configuration is loaded from JSON, validated, and type-coerced on load so a
  hand-edited file cannot inject a string where a float belongs.
* Calibration (intrinsics / extrinsics) is deliberately NOT part of this file's
  defaults.  It is produced by the calibration workflow and stored separately,
  because it is *measured* data, never a default.  See ``soundvision.camera``.
* Unknown keys are an error, not silently ignored, so typos surface early.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type, TypeVar

T = TypeVar("T")

__all__ = [
    "Config",
    "load_config",
    "save_config",
    "ConfigError",
    "DEFAULT_CONFIG_PATH",
]

DEFAULT_CONFIG_PATH = Path("config/default.json")

#: Audio sample rates we consider "safe" for this application.  Anything else is
#: allowed but warned about, because HRTF resampling is the expensive part.
PREFERRED_SAMPLE_RATES = (44100, 48000)


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or inconsistent."""


# --------------------------------------------------------------------------- #
# Latency / consistency requirement helpers
# --------------------------------------------------------------------------- #


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


# --------------------------------------------------------------------------- #
# Sub-sections
# --------------------------------------------------------------------------- #


@dataclass
class SyncConfig:
    """Left/right frame pairing policy (spec section 2)."""

    #: "hardware"  -> trust a shared trigger / UVC hardware sync, pair by arrival
    #: "timestamp" -> pair by capture timestamp, discarding mismatched pairs
    #: "auto"     -> try hardware, fall back to timestamps
    mode: str = "auto"
    #: Stereo pairs whose |t_left - t_right| exceeds this are discarded.
    max_dt_ms: float = 5.0
    #: Clock used to stamp frames.  "monotonic" is the only sane choice for
    #: latency work; "wall" exists for logging against external events.
    timestamp_source: str = "monotonic"
    #: Number of frames of slack allowed when matching timestamps.
    match_tolerance_ms: float = 2.0
    #: Drop-pair accounting is reported through diagnostics.
    max_consecutive_drops: int = 30

    def validate(self) -> None:
        _require(self.mode in ("hardware", "timestamp", "auto"),
                 f"camera.sync.mode must be hardware|timestamp|auto, got {self.mode!r}")
        _require(self.timestamp_source in ("monotonic", "wall"),
                 f"camera.sync.timestamp_source must be monotonic|wall, got {self.timestamp_source!r}")
        _require(self.max_dt_ms > 0.0, "camera.sync.max_dt_ms must be > 0")
        _require(self.match_tolerance_ms >= 0.0, "camera.sync.match_tolerance_ms must be >= 0")


@dataclass
class RectifyConfig:
    """Stereo rectification parameters (spec section 1)."""

    #: OpenCV stereoRectify alpha.  0 = crop to valid pixels (recommended, it
    #: keeps the focal length honest), 1 = keep all pixels (introduces black
    #: borders that must never be fed to the detector).
    alpha: float = 0.0
    #: Optional post-rectification downscale.  1.0 disables resizing.  Both
    #: images and the camera matrix are scaled consistently.
    resize_scale: float = 1.0
    #: Interpolation used when remapping.
    interpolation: str = "linear"

    def validate(self) -> None:
        _require(0.0 <= self.alpha <= 1.0, "camera.rectify.alpha must be in [0, 1]")
        _require(self.resize_scale > 0.0, "camera.rectify.resize_scale must be > 0")
        _require(self.interpolation in ("linear", "nearest", "cubic"),
                 f"camera.rectify.interpolation must be linear|nearest|cubic, got {self.interpolation!r}")


@dataclass
class CameraConfig:
    """Capture + calibration wiring (spec sections 1, 3, 20)."""

    left_index: int = 0
    right_index: int = 1
    #: How the two views are obtained.
    #:
    #:   "dual"         two capture devices, ``left_index`` and ``right_index``
    #:   "side-by-side" ONE device (``device_index``) whose frame holds both
    #:                  views, left half and right half
    #:   "top-bottom"   ONE device whose frame holds both views, upper and lower
    #:
    #: The single-device layouts are the common case for a stereo module on one
    #: board.  They also give a genuine hardware-synchronised pair, because both
    #: views come from one readout.
    layout: str = "dual"
    #: Device used by the single-device layouts; ignored when layout is "dual".
    device_index: int = 0
    #: Where the split falls, as a fraction of the frame.  0.5 is exactly the
    #: middle; other values suit a module with dead space between the sensors.
    split_fraction: float = 0.5
    #: Pixels discarded from the inner edge of each view, for a module whose two
    #: sensors are not adjacent and so has a band of dead pixels down the middle
    #: of the frame.  Left in place, that band would be matched against real
    #: texture by the disparity search and reported as a confident, wrong depth
    #: along one edge - a phantom obstacle in an assistive device.
    inner_margin_px: int = 0
    #: Exchange the two views.  Necessary when the module is mounted the other way
    #: up, and worth checking deliberately: getting it wrong mirrors the whole
    #: sound field left-for-right, which is worse than no spatialisation at all
    #: because it is confidently wrong.
    swap_eyes: bool = False
    width: int = 640
    height: int = 480
    fps: float = 30.0
    #: "auto" tries the best available backend per platform (V4L2 on Linux,
    #: MSMF/DSHOW on Windows).  Explicit values are passed through to OpenCV.
    backend: str = "auto"
    fourcc: str = ""
    #: Where the calibration workflow writes measured intrinsics/extrinsics.
    calibration_file: str = "config/calibration.json"
    #: Emitted by the calibration workflow; a warning is raised on mismatch.
    calibration_signature_file: str = "config/calibration.signature.json"
    sync: SyncConfig = field(default_factory=SyncConfig)
    rectify: RectifyConfig = field(default_factory=RectifyConfig)
    #: Frames older than this (arrival -> use) are dropped rather than fed to
    #: the detector, to protect the end-to-end latency budget.
    max_frame_age_s: float = 0.25

    def validate(self) -> None:
        _require(self.layout in ("dual", "side-by-side", "top-bottom"),
                 f"camera.layout must be dual|side-by-side|top-bottom, "
                 f"got {self.layout!r}")
        if self.layout == "dual":
            _require(self.left_index != self.right_index or self.left_index < 0,
                     "camera.left_index and camera.right_index must differ")
        else:
            # The split must leave at least a pixel on each side, or one view comes
            # back empty and the failure surfaces much later, in the depth stage.
            _require(0.05 <= self.split_fraction <= 0.95,
                     f"camera.split_fraction must be within 0.05..0.95 for layout "
                     f"{self.layout!r}, got {self.split_fraction}")
            _require(self.device_index >= 0, "camera.device_index must be >= 0")
            _require(self.inner_margin_px >= 0,
                     "camera.inner_margin_px must be >= 0")
            # Each view must survive the margin: half the frame, less the margin.
            half = (self.width if self.layout == "side-by-side" else self.height)
            _require(self.inner_margin_px < half,
                     f"camera.inner_margin_px ({self.inner_margin_px}) would leave "
                     f"no pixels in a {half}px view")
        _require(self.width > 0 and self.height > 0, "camera resolution must be positive")
        _require(self.fps > 0.0, "camera.fps must be > 0")
        _require(self.max_frame_age_s > 0.0, "camera.max_frame_age_s must be > 0")
        self.sync.validate()
        self.rectify.validate()


@dataclass
class DetectorConfig:
    """Object detection (spec section 4)."""

    #: "auto" | "yolo" (ultralytics, if installed) | "cascade" (OpenCV HOG/face
    #: fallback, no extra deps) | "null" (detect nothing; depth-only mode).
    backend: str = "auto"
    model: str = "yolov8n.pt"
    #: Detector confidence floor.  Detections below this are discarded before
    #: tracking; the *selection* stage applies a second, usually higher, floor.
    confidence: float = 0.35
    nms_iou: float = 0.45
    #: Detector input size; smaller is faster and lower latency.
    input_size: int = 416
    #: "cpu" | "cuda" | "auto".  Never required to be a GPU (spec section 20).
    device: str = "auto"
    max_detections: int = 24
    #: Empty list means "accept every class the model emits".
    classes_of_interest: List[int] = field(default_factory=list)
    #: Run detection on every Nth stereo pair.  Depth/tracking still run every
    #: frame, so audio stays smooth at a lower detection rate.
    every_n_frames: int = 1

    def validate(self) -> None:
        # Validated against the backends that actually exist, so a config cannot
        # name one that does not.  An earlier hand-written list had drifted out of
        # step with the factory: it rejected 'motion' and 'hog', which both work,
        # and accepted 'cascade', which was never built.  Asking the factory is the
        # only way to keep the two together.
        from ..vision.detection import available_backends as _backends
        implemented = set(_backends()) | {"auto", "yolo"}
        _require(self.backend in implemented,
                 f"vision.detector.backend must be one of "
                 f"{'|'.join(sorted(implemented))}, got {self.backend!r}")
        _require(0.0 < self.confidence < 1.0, "vision.detector.confidence must be in (0, 1)")
        _require(0.0 < self.nms_iou < 1.0, "vision.detector.nms_iou must be in (0, 1)")
        _require(self.input_size >= 64, "vision.detector.input_size must be >= 64")
        _require(self.device in ("auto", "cpu", "cuda"),
                 f"vision.detector.device must be auto|cpu|cuda, got {self.device!r}")
        _require(self.every_n_frames >= 1, "vision.detector.every_n_frames must be >= 1")


@dataclass
class DisparityConfig:
    """Stereo correspondence (spec section 5)."""

    #: "sgbm"      -> cv2.StereoSGBM, the accuracy/CPU sweet spot
    #: "bm"        -> cv2.StereoBM, lowest CPU, noisier
    algorithm: str = "sgbm"
    #: Must be divisible by 16.  Sets the maximum measurable depth resolution:
    #: Z_max = f*B/min_disparity, Z_min ~= f*B/num_disparities.
    num_disparities: int = 128
    block_size: int = 5
    min_disparity: int = 0
    #: SGBM parameters.  p1/p2 default to the usual 8*C and 32*C when left at 0.
    p1: int = 0
    p2: int = 0
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    #: CPU threads handed to OpenCV.  0 = let OpenCV decide.
    num_threads: int = 0
    #: Speckle filter pass on the raw disparity; cheap and removes isolated junk.
    speckle_filter: bool = True

    def validate(self) -> None:
        _require(self.algorithm in ("sgbm", "bm"),
                 f"vision.disparity.algorithm must be sgbm|bm, got {self.algorithm!r}")
        _require(self.num_disparities % 16 == 0,
                 "vision.disparity.num_disparities must be divisible by 16")
        _require(self.num_disparities >= 16, "vision.disparity.num_disparities must be >= 16")
        _require(self.block_size >= 5 and self.block_size % 2 == 1,
                 "vision.disparity.block_size must be odd and >= 5")
        _require(self.block_size < self.num_disparities,
                 "vision.disparity.block_size must be < num_disparities")


@dataclass
class DepthConfig:
    """Robust per-object depth estimation (spec section 5)."""

    min_depth_m: float = 0.3
    max_depth_m: float = 15.0
    #: Central fraction of the bounding box used for depth sampling.  The ROI is
    #: (w * roi_shrink) wide and (h * roi_shrink) tall, centred on the box.
    roi_shrink: float = 0.5
    #: Minimum number of valid disparity samples before a depth is trusted.
    min_valid_samples: int = 12
    #: Modified z-score (MAD based) rejection threshold for disparity outliers.
    mad_k: float = 3.5
    #: Reject samples more than this many pixels from the ROI median.
    max_disp_jump: float = 4.0
    #: Disparity values below this are "zero disparity" -> infinitely far.
    min_disparity_px: float = 0.5
    #: Fraction of the ROI that must be covered by the object (vs. background).
    #: Guards against a box that mostly contains scene behind the object.
    min_fill_ratio: float = 0.25
    #: Sub-pixel refinement of the disparity peak, when the algorithm allows.
    subpixel: bool = True

    def validate(self) -> None:
        _require(0.0 < self.min_depth_m < self.max_depth_m,
                 "vision.depth: require 0 < min_depth_m < max_depth_m")
        _require(0.0 < self.roi_shrink <= 1.0, "vision.depth.roi_shrink must be in (0, 1]")
        _require(self.min_valid_samples >= 1, "vision.depth.min_valid_samples must be >= 1")
        _require(self.mad_k > 0.0, "vision.depth.mad_k must be > 0")
        _require(0.0 <= self.min_fill_ratio <= 1.0, "vision.depth.min_fill_ratio must be in [0, 1]")


@dataclass
class TrackingConfig:
    """Lightweight constant-velocity tracker (spec section 8)."""

    #: Track is dropped if unobserved for this long.
    max_age_s: float = 0.5
    #: Hits required before a track is allowed to drive audio.
    min_hits: int = 2
    #: Association gate: max distance between predicted and observed position.
    gate_distance_m: float = 1.2
    #: IoU gate used as a secondary association cue (0 disables the IoU term).
    gate_iou: float = 0.1
    #: Position/prediction blend.  Higher = more responsive, less smooth.
    #: Kept high on purpose: smoothing is latency (spec section 8).
    position_smoothing: float = 0.6
    #: Velocity low-pass coefficient per update.
    velocity_smoothing: float = 0.4
    #: Velocity magnitude clamp; protects against depth-jump outliers.
    max_speed_mps: float = 6.0
    #: Hard cap on live tracks (bounds CPU).
    max_tracks: int = 32
    #: Measurement covariance used by the internal covariance propagation.
    measurement_std_m: float = 0.08

    def validate(self) -> None:
        _require(self.max_age_s > 0.0, "vision.tracking.max_age_s must be > 0")
        _require(self.min_hits >= 1, "vision.tracking.min_hits must be >= 1")
        _require(self.gate_distance_m > 0.0, "vision.tracking.gate_distance_m must be > 0")
        _require(0.0 < self.position_smoothing <= 1.0,
                 "vision.tracking.position_smoothing must be in (0, 1]")
        _require(0.0 <= self.velocity_smoothing <= 1.0,
                 "vision.tracking.velocity_smoothing must be in [0, 1]")
        _require(self.max_speed_mps > 0.0, "vision.tracking.max_speed_mps must be > 0")


@dataclass
class SelectionConfig:
    """Nearest-object selection with hysteresis (spec section 9)."""

    max_range_m: float = 10.0
    min_confidence: float = 0.45
    #: The incumbent target is only replaced when a challenger is closer by at
    #: least this factor (0.85 => challenger must be 15% closer).
    hysteresis_ratio: float = 0.85
    #: ...and remains closer for this long before the switch is committed.
    switch_stability_s: float = 0.35
    #: Score = distance * confidence_factor * relevance.  Larger score wins.
    confidence_weight: float = 1.0
    #: Per-class relevance multipliers; unseen classes use `default_relevance`.
    relevance_weights: Dict[str, float] = field(default_factory=dict)
    default_relevance: float = 1.0
    #: Never switch targets faster than this; protects against thrash.
    min_dwell_s: float = 0.5

    def validate(self) -> None:
        _require(self.max_range_m > 0.0, "vision.selection.max_range_m must be > 0")
        _require(0.0 <= self.min_confidence < 1.0,
                 "vision.selection.min_confidence must be in [0, 1)")
        _require(0.0 < self.hysteresis_ratio <= 1.0,
                 "vision.selection.hysteresis_ratio must be in (0, 1]")
        _require(self.switch_stability_s >= 0.0, "vision.selection.switch_stability_s must be >= 0")
        _require(self.min_dwell_s >= 0.0, "vision.selection.min_dwell_s must be >= 0")


@dataclass
class VisionOcclusionConfig:
    """Vision-side occlusion determination (spec section 15)."""

    enabled: bool = True
    #: How far in front of the target an obstacle must be to count as occluding.
    #: Obstacles *behind* the target never occlude.
    margin_m: float = 0.15
    #: Line-of-sight is sampled at this spacing along the ray, in pixels.
    ray_sample_step_px: int = 6
    #: Fraction of ray samples that must show a nearer surface to call it
    #: "fully occluded".
    full_occlusion_ratio: float = 0.6
    #: Minimum disparity (pixels) for a sample to count as a real surface.
    min_sample_disparity: float = 1.0
    #: Temporal smoothing of the 0..1 occlusion scalar (seconds).
    smoothing_s: float = 0.25

    def validate(self) -> None:
        _require(self.margin_m >= 0.0, "vision.occlusion.margin_m must be >= 0")
        _require(self.ray_sample_step_px >= 1, "vision.occlusion.ray_sample_step_px must be >= 1")
        _require(0.0 < self.full_occlusion_ratio <= 1.0,
                 "vision.occlusion.full_occlusion_ratio must be in (0, 1]")
        _require(self.smoothing_s >= 0.0, "vision.occlusion.smoothing_s must be >= 0")


@dataclass
class VisionConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    disparity: DisparityConfig = field(default_factory=DisparityConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    occlusion: VisionOcclusionConfig = field(default_factory=VisionOcclusionConfig)


@dataclass
class CameraMountConfig:
    """Camera -> head transform (spec section 7).

    A camera bolted to a harness is never perfectly aligned with the listener's
    head.  These five numbers describe the misalignment and are applied *before*
    azimuth/elevation are computed, because azimuth and elevation are the
    quantities the HRTF actually cares about.

    Sign conventions (all measured in the head frame, +X right, +Y up, +Z fwd):

    * ``height_m``  vertical offset of the camera above the ear-line.
    * ``forward_offset_m``  how far in front of the ear-line the camera sits.
    * ``pitch_deg`` positive = camera tilted **up** (nose up).
    * ``yaw_deg``   positive = camera rotated **right**.
    * ``roll_deg``  positive = camera rotated clockwise when seen from behind.
    """

    height_m: float = 0.0
    forward_offset_m: float = 0.0
    lateral_offset_m: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    #: Applied to the *listener* position too, so the origin stays at the ears.
    apply_to_listener: bool = True

    def validate(self) -> None:
        for name in ("height_m", "forward_offset_m", "lateral_offset_m",
                     "pitch_deg", "yaw_deg", "roll_deg"):
            value = getattr(self, name)
            _require(math.isfinite(value),
                     f"geometry.camera_mount.{name} must be finite, got {value!r}")
        _require(abs(self.pitch_deg) <= 90.0, "geometry.camera_mount.pitch_deg must be in [-90, 90]")
        _require(abs(self.roll_deg) <= 180.0, "geometry.camera_mount.roll_deg must be in [-180, 180]")


@dataclass
class GeometryConfig:
    camera_mount: CameraMountConfig = field(default_factory=CameraMountConfig)


@dataclass
class NoiseConfig:
    """The single persistent white-noise source (spec section 10)."""

    seed: int = 20260929
    #: Signal colour.  "white" is the spec's requirement; the others exist so
    #: the same generator can be A/B tested without touching the pipeline.
    color: str = "white"
    gain_db: float = -18.0
    #: Slow random amplitude wander, in dB.  Zero disables it.
    drift_db: float = 0.0
    drift_period_s: float = 20.0

    def validate(self) -> None:
        _require(self.color in ("white", "pink", "brown"),
                 f"audio.noise.color must be white|pink|brown, got {self.color!r}")
        _require(math.isfinite(self.gain_db), "audio.noise.gain_db must be finite")
        _require(self.drift_db >= 0.0, "audio.noise.drift_db must be >= 0")
        _require(self.drift_period_s > 0.0, "audio.noise.drift_period_s must be > 0")


@dataclass
class HRTFConfig:
    """Binaural renderer (spec section 11)."""

    #: SOFA file.  Absolute, or relative to the project root.
    dataset: str = "data/hrtf/mit_kemar_normal_pinna.sofa"
    #: "nearest"  -> snap to the closest measured direction (cheap, robust)
    #: "bilinear" -> interpolate over the az/el grid (smoother, slightly more CPU)
    interpolation: str = "bilinear"
    #: Grid resolution of the precomputed lookup table.  The table is built once
    #: at startup, so lookups in the audio callback are O(1) with no math.
    table_azimuth_step_deg: float = 5.0
    table_elevation_step_deg: float = 5.0
    #: Crossfade applied when the interpolated filter changes.  Filters are
    #: blended in the frequency domain, which is exactly equivalent to blending
    #: the outputs, but costs two irfft instead of four.
    crossfade_ms: float = 20.0
    #: FIR length used for convolution; IRs are truncated/padded to this.
    #: 576 rather than 512 so that MIT KEMAR's 512 taps, after resampling from
    #: 44.1 kHz to 48 kHz (which stretches them to about 558 taps), are kept
    #: whole instead of losing their tail.
    max_taps: int = 576
    #: Discard IR samples below this level (relative to peak) to cut ringing.
    ir_trim_threshold: float = 1e-3
    #: Distance at which the HRTF was measured; used for near-field handling.
    reference_distance_m: float = 1.0
    #: Below this distance the source is treated as near-field (no HRTF table
    #: is reliable there), so gain and direct-to-reverberant balance are used
    #: instead of extrapolating the dataset.
    near_field_m: float = 0.25
    #: Overall HRTF output gain, applied equally to both ears.
    gain_db: float = 0.0

    def validate(self) -> None:
        _require(self.interpolation in ("nearest", "bilinear"),
                 f"audio.hrtf.interpolation must be nearest|bilinear, got {self.interpolation!r}")
        _require(self.max_taps >= 64, "audio.hrtf.max_taps must be >= 64")
        _require(self.crossfade_ms >= 1.0, "audio.hrtf.crossfade_ms must be >= 1")
        _require(self.table_azimuth_step_deg > 0.0, "audio.hrtf.table_azimuth_step_deg must be > 0")
        _require(self.table_elevation_step_deg > 0.0, "audio.hrtf.table_elevation_step_deg must be > 0")
        _require(self.reference_distance_m > 0.0, "audio.hrtf.reference_distance_m must be > 0")
        _require(self.near_field_m > 0.0, "audio.hrtf.near_field_m must be > 0")


@dataclass
class SpatialConfig:
    """Parameter smoothing between vision updates (spec section 17)."""

    azimuth_smoothing_ms: float = 60.0
    elevation_smoothing_ms: float = 80.0
    distance_smoothing_ms: float = 90.0
    gain_smoothing_ms: float = 50.0
    #: When a target switch is committed, parameters are given this much extra
    #: time to travel, and the gain dips slightly through the transition.
    switch_transition_ms: float = 120.0
    switch_gain_dip_db: float = -6.0
    #: Hard limits on the smoothing windows, so a bad config cannot make the
    #: system unusable slow.
    min_smoothing_ms: float = 5.0
    max_smoothing_ms: float = 400.0

    def validate(self) -> None:
        for name in ("azimuth_smoothing_ms", "elevation_smoothing_ms",
                     "distance_smoothing_ms", "gain_smoothing_ms",
                     "switch_transition_ms"):
            value = getattr(self, name)
            _require(math.isfinite(value) and value >= 0.0,
                     f"audio.spatial.{name} must be >= 0, got {value!r}")
        _require(self.min_smoothing_ms > 0.0, "audio.spatial.min_smoothing_ms must be > 0")
        _require(self.max_smoothing_ms > self.min_smoothing_ms,
                 "audio.spatial.max_smoothing_ms must exceed min_smoothing_ms")
        _require(self.switch_gain_dip_db <= 0.0, "audio.spatial.switch_gain_dip_db must be <= 0")


@dataclass
class DistanceConfig:
    """Distance cues: attenuation + air absorption (spec section 13)."""

    #: "inverse" (physical 1/r) | "linear" | "exponential" | "rolled"
    model: str = "inverse"
    reference_m: float = 1.0
    #: Never fully mute: the listener must keep directional information, so the
    #: gain floors out instead of reaching zero (spec section 13).
    min_gain_db: float = -40.0
    max_gain_db: float = 6.0
    #: Atmospheric absorption.  Modelled as a distance-dependent low-pass, which
    #: is perceptually the dominant effect at these ranges.
    air_absorption: bool = True
    #: Cutoff at `reference_m`, and the cutoff approached at max range.
    air_cutoff_near_hz: float = 20000.0
    air_cutoff_far_hz: float = 4500.0
    air_absorption_range_m: float = 20.0
    #: Optional gentle dynamic processing for very close sources.
    dynamic: bool = False
    dynamic_threshold_db: float = -24.0
    dynamic_ratio: float = 2.0

    def validate(self) -> None:
        _require(self.model in ("inverse", "linear", "exponential", "rolled"),
                 f"audio.distance.model must be inverse|linear|exponential|rolled, got {self.model!r}")
        _require(self.reference_m > 0.0, "audio.distance.reference_m must be > 0")
        _require(self.min_gain_db <= self.max_gain_db,
                 "audio.distance.min_gain_db must be <= max_gain_db")
        _require(20.0 < self.air_cutoff_far_hz < self.air_cutoff_near_hz,
                 "audio.distance: require 20 < air_cutoff_far_hz < air_cutoff_near_hz")
        _require(self.air_absorption_range_m > 0.0, "audio.distance.air_absorption_range_m must be > 0")
        _require(self.dynamic_ratio >= 1.0, "audio.distance.dynamic_ratio must be >= 1")


@dataclass
class MotionConfig:
    """Approaching / receding cues (spec section 14).

    White noise has no pitch, so radial velocity is mapped to spectral
    brightness, amplitude and modulation rather than to Doppler pitch.
    """

    #: Radial speed that maps to full-scale effect.
    velocity_full_scale_mps: float = 2.5
    #: Spectral brightness swing (dB) at full-scale approach/recede.
    brightness_range_db: float = 6.0
    #: Corner frequency of the brightness *shelf*, Hz.  Below it the spectrum is
    #: untouched; above it the shelf is lifted by up to ``brightness_range_db``
    #: when approaching and cut by the same when receding.
    #:
    #: A shelf rather than a sweeping low-pass, because a low-pass cannot be
    #: neutral: with the resting cutoff somewhere between "bright" and "dark", a
    #: stationary source is permanently filtered, so there is no unambiguous
    #: reference for "not moving".  A shelf is exactly flat at rest, which is what
    #: the requirement "the simulated target must be able to be stationary"
    #: implies should be audible as *no effect*.
    brightness_corner_hz: float = 3000.0
    #: Amplitude modulation depth (0..1) at full-scale motion.
    am_depth: float = 0.12
    #: Modulation rate at full-scale approach and at rest.
    am_rate_approach_hz: float = 11.0
    am_rate_idle_hz: float = 0.0
    #: Modulation is only applied when moving; below this speed it fades out.
    am_speed_floor_mps: float = 0.15
    #: Temporal smoothing of the velocity estimate feeding these cues.
    smoothing_s: float = 0.12

    def validate(self) -> None:
        _require(self.velocity_full_scale_mps > 0.0, "audio.motion.velocity_full_scale_mps must be > 0")
        _require(self.brightness_range_db >= 0.0, "audio.motion.brightness_range_db must be >= 0")
        _require(self.brightness_corner_hz > 20.0,
                 "audio.motion.brightness_corner_hz must be > 20")
        _require(0.0 <= self.am_depth <= 1.0, "audio.motion.am_depth must be in [0, 1]")
        _require(self.am_rate_approach_hz >= 0.0, "audio.motion.am_rate_approach_hz must be >= 0")
        _require(self.am_rate_idle_hz >= 0.0, "audio.motion.am_rate_idle_hz must be >= 0")
        _require(self.smoothing_s >= 0.0, "audio.motion.smoothing_s must be >= 0")


@dataclass
class AudioOcclusionConfig:
    """Occlusion DSP (spec section 15)."""

    enabled: bool = True
    #: Low-pass cutoff with a clear line of sight, and under full occlusion.
    open_cutoff_hz: float = 18000.0
    closed_cutoff_hz: float = 900.0
    #: Extra attenuation under full occlusion.
    max_attenuation_db: float = -15.0
    #: A small resonant peak that makes partial occlusion sound like a barrier
    #: rather than a volume knob.  Hz, dB, Q.
    resonance_hz: float = 500.0
    resonance_db: float = 2.0
    resonance_q: float = 0.9
    #: Occlusion applies continuously; this bounds how fast it may change.
    smoothing_ms: float = 150.0

    def validate(self) -> None:
        _require(20.0 < self.closed_cutoff_hz < self.open_cutoff_hz,
                 "audio.occlusion: require 20 < closed_cutoff_hz < open_cutoff_hz")
        _require(self.max_attenuation_db <= 0.0, "audio.occlusion.max_attenuation_db must be <= 0")
        _require(self.resonance_q > 0.0, "audio.occlusion.resonance_q must be > 0")
        _require(self.smoothing_ms >= 0.0, "audio.occlusion.smoothing_ms must be >= 0")


@dataclass
class ReverbConfig:
    """Optional lightweight environmental reverb (spec section 16)."""

    enabled: bool = False
    #: open | small_room | large_room | corridor | outdoor
    environment: str = "open"
    mix: float = 0.15
    decay_s: float = 0.6
    damping: float = 0.4
    #: Pre-delay in milliseconds; short enough not to smear localization.
    pre_delay_ms: float = 12.0
    #: Reverb is attenuated with distance faster than the direct path, so far
    #: sources stay localizable.
    distance_attenuation: bool = True

    def validate(self) -> None:
        _require(self.environment in ("open", "small_room", "large_room", "corridor", "outdoor"),
                 f"audio.reverb.environment must be open|small_room|large_room|corridor|outdoor, "
                 f"got {self.environment!r}")
        _require(0.0 <= self.mix <= 1.0, "audio.reverb.mix must be in [0, 1]")
        _require(self.decay_s > 0.0, "audio.reverb.decay_s must be > 0")
        _require(0.0 <= self.damping < 1.0, "audio.reverb.damping must be in [0, 1)")
        _require(self.pre_delay_ms >= 0.0, "audio.reverb.pre_delay_ms must be >= 0")


@dataclass
class LimiterConfig:
    """Output safety net (spec section 23)."""

    enabled: bool = True
    ceiling_db: float = -1.0
    release_ms: float = 80.0

    def validate(self) -> None:
        _require(self.ceiling_db < 0.0, "audio.limiter.ceiling_db must be < 0")
        _require(self.release_ms >= 0.0, "audio.limiter.release_ms must be >= 0")


@dataclass
class GraceConfig:
    """Temporary detection loss behaviour (spec section 22)."""

    #: Keep predicting target motion for this long after observations stop.
    prediction_s: float = 0.5
    #: Then fade out over this long, if the target never returns.
    fade_out_s: float = 0.7
    #: Fade back in over this long when a target reappears.
    fade_in_s: float = 0.25
    #: Gain floor reached after fade_out_s.  Not silence: a residual cue tells
    #: the listener the system is alive but has no target (spec section 23).
    min_gain_db: float = -60.0
    #: Hard ceiling on the speed prediction may carry the pointer at, m/s.
    #: This is the audio side's own bound, so it does not depend on the vision
    #: configuration being present or sane - a runaway velocity estimate must not
    #: be able to fling the pointer across the sound field.
    max_prediction_speed_mps: float = 6.0

    def validate(self) -> None:
        _require(self.prediction_s >= 0.0, "audio.grace.prediction_s must be >= 0")
        _require(self.fade_out_s > 0.0, "audio.grace.fade_out_s must be > 0")
        _require(self.fade_in_s >= 0.0, "audio.grace.fade_in_s must be >= 0")
        _require(self.min_gain_db <= 0.0, "audio.grace.min_gain_db must be <= 0")
        _require(self.max_prediction_speed_mps > 0.0,
                 "audio.grace.max_prediction_speed_mps must be > 0")


@dataclass
class AudioConfig:
    """Audio device + full DSP chain (spec sections 10-19)."""

    #: sounddevice device index or name substring.  None = system default.
    device: Optional[str] = None
    sample_rate: int = 48000
    block_size: int = 256
    channels: int = 2
    #: PortAudio latency hint (seconds).  None = let PortAudio choose.
    latency: Optional[float] = None
    #: "float32" is the only dtype used internally; kept configurable for
    #: devices that only accept int16.
    dtype: str = "float32"
    #: Exclusive mode bypasses the OS mixer on Windows (WASAPI only).
    exclusive: bool = False
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    hrtf: HRTFConfig = field(default_factory=HRTFConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    occlusion: AudioOcclusionConfig = field(default_factory=AudioOcclusionConfig)
    reverb: ReverbConfig = field(default_factory=ReverbConfig)
    limiter: LimiterConfig = field(default_factory=LimiterConfig)
    grace: GraceConfig = field(default_factory=GraceConfig)
    #: Master output gain.
    master_gain_db: float = 0.0
    #: Audio thread priority hint (POSIX niceness / Windows priority class).
    thread_priority: str = "high"
    #: Persist a raw binaural recording for offline inspection.
    record_path: Optional[str] = None

    def validate(self) -> None:
        _require(self.sample_rate >= 8000, "audio.sample_rate must be >= 8000")
        _require(self.block_size >= 16, "audio.block_size must be >= 16")
        _require(1 <= self.channels <= 8, "audio.channels must be in [1, 8]")
        _require(self.dtype in ("float32", "int16"), "audio.dtype must be float32|int16")
        _require(self.thread_priority in ("normal", "high", "realtime"),
                 f"audio.thread_priority must be normal|high|realtime, got {self.thread_priority!r}")
        for sub in ("noise", "hrtf", "spatial", "distance", "motion",
                    "occlusion", "reverb", "limiter", "grace"):
            getattr(self, sub).validate()


@dataclass
class DiagnosticsConfig:
    """Instrumentation (spec section 19)."""

    enabled: bool = True
    #: Console status line rate.
    print_hz: float = 1.0
    #: Rolling window used for the reported rates and timings.
    window_s: float = 2.0
    log_file: Optional[str] = None
    #: Measure per-stage CPU time.  Costs a couple of clock reads per block.
    profile: bool = True
    #: Emit a JSON status snapshot to this path at print_hz (for plotting).
    json_path: Optional[str] = None
    #: Extra validation: verify audio/Pi-safe invariants every N blocks.
    assert_realtime: bool = False

    def validate(self) -> None:
        _require(self.print_hz >= 0.0, "diagnostics.print_hz must be >= 0")
        _require(self.window_s > 0.0, "diagnostics.window_s must be > 0")


@dataclass
class SimulationConfig:
    """Test / simulation mode (spec section 21)."""

    enabled: bool = True
    #: Scene script name, resolved against soundvision/sim/scenes.py
    scene: str = "orbit"
    #: Target state update rate.  Deliberately lower than the audio rate so the
    #: smoothing stage is exercised exactly as it will be with a real camera.
    update_hz: float = 30.0
    #: Deterministic timing: advance the scene by fixed dt instead of wall clock.
    fixed_step: bool = False
    #: Injected fault behaviour for robustness testing.
    dropouts: "DropoutConfig" = field(default_factory=lambda: DropoutConfig())
    noise_std_m: float = 0.0
    depth_invalid_probability: float = 0.0
    seed: int = 7
    #: Run headless and write a WAV instead of using the sound card.
    render_to_wav: Optional[str] = None
    render_duration_s: float = 10.0

    def validate(self) -> None:
        _require(self.update_hz > 0.0, "simulation.update_hz must be > 0")
        _require(0.0 <= self.depth_invalid_probability <= 1.0,
                 "simulation.depth_invalid_probability must be in [0, 1]")
        _require(self.render_duration_s > 0.0, "simulation.render_duration_s must be > 0")
        self.dropouts.validate()


@dataclass
class DropoutConfig:
    """Temporary detection loss injection (spec section 22 testing)."""

    #: Probability per vision step that the target is reported lost.
    probability: float = 0.0
    #: How long a dropout lasts once triggered.
    duration_s: float = 0.6
    #: Minimum spacing between dropouts.
    min_interval_s: float = 2.0
    #: If set, a dropout begins at this time (deterministic testing).
    at_times_s: List[float] = field(default_factory=list)

    def validate(self) -> None:
        _require(0.0 <= self.probability <= 1.0, "simulation.dropouts.probability must be in [0, 1]")
        _require(self.duration_s >= 0.0, "simulation.dropouts.duration_s must be >= 0")
        _require(self.min_interval_s >= 0.0, "simulation.dropouts.min_interval_s must be >= 0")


@dataclass
class Config:
    """Root configuration object."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    #: Where relative paths (calibration, HRTF data, recordings) are resolved.
    project_root: str = "."

    def validate(self) -> None:
        self.camera.validate()
        self.vision.detector.validate()
        self.vision.disparity.validate()
        self.vision.depth.validate()
        self.vision.tracking.validate()
        self.vision.selection.validate()
        self.vision.occlusion.validate()
        self.geometry.camera_mount.validate()
        self.audio.validate()
        self.diagnostics.validate()
        self.simulation.validate()
        # Cross-section consistency checks.
        det = self.vision.detector
        _require(det.every_n_frames >= 1, "sanitised above")
        if self.audio.sample_rate not in PREFERRED_SAMPLE_RATES:
            import warnings
            warnings.warn(
                f"audio.sample_rate={self.audio.sample_rate} is unusual; HRTF data will be "
                f"resampled and latency estimates assume a common device rate "
                f"{PREFERRED_SAMPLE_RATES}.",
                stacklevel=2,
            )

    # -- path helpers ------------------------------------------------------- #

    def resolve(self, path: str) -> Path:
        """Resolve a config-supplied path against the project root."""
        p = Path(path)
        return p if p.is_absolute() else (Path(self.project_root) / p)

    # -- generic access ----------------------------------------------------- #

    def get(self, dotted: str, default: Any = None) -> Any:
        """Read a value by dotted path, e.g. ``cfg.get("audio.block_size")``."""
        node: Any = self
        for part in dotted.split("."):
            if not hasattr(node, part):
                return default
            node = getattr(node, part)
        return node

    def set(self, dotted: str, value: Any) -> None:
        """Write a value by dotted path, coercing to the declared field type."""
        parts = dotted.split(".")
        node: Any = self
        for part in parts[:-1]:
            if not hasattr(node, part):
                raise ConfigError(f"unknown config section {part!r} in {dotted!r}")
            node = getattr(node, part)
        leaf = parts[-1]
        if not hasattr(node, leaf):
            raise ConfigError(f"unknown config key {dotted!r}")
        setattr(node, leaf, _coerce(getattr(node, leaf), value, dotted))

    def to_dict(self) -> Dict[str, Any]:
        return _to_dict(self)


# --------------------------------------------------------------------------- #
# Coercion + (de)serialisation
# --------------------------------------------------------------------------- #

_SPECIAL_FLOAT = {"nan", "inf", "-inf"}


def _coerce(current: Any, value: Any, path: str) -> Any:
    """Coerce ``value`` to match the type of ``current``."""
    if isinstance(current, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raise ConfigError(f"{path}: expected a boolean, got {value!r}")
    if isinstance(current, float):
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and value.strip().lower() in _SPECIAL_FLOAT:
            return float(value)
        raise ConfigError(f"{path}: expected a number, got {value!r}")
    if isinstance(current, int):
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        if isinstance(value, float) and not float(value).is_integer():
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        if isinstance(value, (int, float)):
            return int(value)
        raise ConfigError(f"{path}: expected an integer, got {value!r}")
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    if isinstance(current, list):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        return list(value)
    if isinstance(current, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected an object, got {value!r}")
        return dict(value)
    if current is None:
        return value
    raise ConfigError(f"{path}: unsupported field type {type(current).__name__}")


def _field_by_name(cls: type) -> Dict[str, Any]:
    return {f.name: f for f in fields(cls)}


def _populate(instance: Any, data: Mapping[str, Any], path: str) -> None:
    """Apply ``data`` onto the dataclass ``instance``, rejecting anything unknown.

    Keys beginning with an underscore are treated as **comments** and ignored.  JSON
    has no comment syntax, and several settings here have non-obvious,
    measurement-derived rationale that belongs beside the value rather than in a
    separate document that drifts out of date.

    This does not weaken the strictness that matters.  The failure mode this check
    exists to catch is a *typo in a real key* - ``blocK_size`` silently doing
    nothing - and no real key begins with an underscore, so the carve-out cannot
    hide one.  Everything else is still rejected.
    """
    known = _field_by_name(type(instance))
    supplied = {key for key in data if not str(key).startswith("_")}
    unknown = supplied - set(known)
    if unknown:
        raise ConfigError(
            f"{path}: unknown key(s) {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )
    for key, value in data.items():
        if str(key).startswith("_"):
            continue
        current = getattr(instance, key)
        sub_path = f"{path}.{key}" if path else key
        if is_dataclass(current) and not isinstance(current, type):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{sub_path}: expected an object, got {type(value).__name__}")
            _populate(current, value, sub_path)
        else:
            setattr(instance, key, _coerce(current, value, sub_path))


def _to_dict(node: Any) -> Any:
    if is_dataclass(node) and not isinstance(node, type):
        return {f.name: _to_dict(getattr(node, f.name)) for f in fields(node)}
    if isinstance(node, Path):
        return str(node)
    if isinstance(node, (list, tuple)):
        return [_to_dict(v) for v in node]
    if isinstance(node, dict):
        return {str(k): _to_dict(v) for k, v in node.items()}
    return node


def config_from_dict(data: Mapping[str, Any], *, project_root: Optional[str] = None,
                     validate: bool = True) -> Config:
    """Build a :class:`Config` from a plain dict."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"configuration must be a JSON object, got {type(data).__name__}")
    cfg = Config()
    if project_root is not None:
        # project_root is not a "user" key; accept it before strict parsing.
        data = dict(data)
        data.pop("project_root", None)
        cfg.project_root = project_root
    elif "project_root" in data:
        data = dict(data)
        root = data.pop("project_root")
        if not isinstance(root, str):
            raise ConfigError("project_root must be a string")
        cfg.project_root = root
    _populate(cfg, data, "")
    if validate:
        cfg.validate()
    return cfg


def load_config(path: Optional[os.PathLike | str] = None, *,
                overrides: Optional[Mapping[str, Any]] = None,
                validate: bool = True) -> Config:
    """Load configuration from JSON.

    Parameters
    ----------
    path
        JSON file.  ``None`` looks for ``config/default.json`` relative to the
        current directory, then falls back to built-in defaults so the system is
        always runnable.
    overrides
        Dotted-path -> value overrides applied after the file is loaded, e.g.
        ``{"audio.block_size": 512, "vision.detector.backend": "null"}``.
    """
    raw: Dict[str, Any] = {}
    resolved: Optional[Path] = None
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            raise ConfigError(f"configuration file not found: {resolved}")
    else:
        if DEFAULT_CONFIG_PATH.exists():
            resolved = DEFAULT_CONFIG_PATH

    if resolved is not None:
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{resolved}: invalid JSON: {exc}") from exc
        root = Path(resolved).resolve().parent.parent
    else:
        root = Path.cwd()

    cfg = config_from_dict(raw, project_root=str(root), validate=False)
    if overrides:
        for key, value in overrides.items():
            cfg.set(key, value)
    if validate:
        cfg.validate()
    return cfg


def save_config(cfg: Config, path: os.PathLike | str) -> Path:
    """Write configuration to JSON (atomically, so a crash cannot truncate it)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target
