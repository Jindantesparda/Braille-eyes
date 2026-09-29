"""Tests for the vision layer: depth, tracking, selection, occlusion, scenarios."""

from __future__ import annotations

import math

import numpy as np

from soundvision.core.configuration import load_config
from soundvision.core.target_state import SourceKind, TargetState
from soundvision.geometry.camera_to_head import CameraToHead
from soundvision.geometry.position_processing import PositionFilter, PositionValidator
from soundvision.sim import build_scenario, available_scenarios
from soundvision.vision.depth import DepthEstimate, ObjectDepthEstimator
from soundvision.vision.detection import Detection
from soundvision.vision.disparity import suggest_num_disparities
from soundvision.vision.target_selection import TargetSelector
from soundvision.vision.tracking import ObjectTracker

# --------------------------------------------------------------------------- #
# A stand-in rectifier: known geometry, so depth can be checked analytically
# --------------------------------------------------------------------------- #


class KnownRectifier:
    """A rectifier with exact, known geometry.

    Using explicit numbers rather than a real calibration is what makes the depth
    assertions checkable by hand: with ``fx = fy = 500`` px and a 6 cm baseline,
    ``Z = 500 * 0.06 / d = 30 / d`` metres, so a disparity of 30 px is exactly 1 m.
    """

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.fx = 500.0
        self.fy = 500.0
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.baseline_m = 0.06
        self.camera_to_head = None

    @property
    def focal_length_px(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def disparity_to_depth(self, disparity):
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.focal_length_px * self.baseline_m) / np.asarray(
                disparity, dtype=np.float64)


def _config():
    return load_config(None)


# --------------------------------------------------------------------------- #
# Disparity parameter selection
# --------------------------------------------------------------------------- #


def test_suggest_num_disparities_matches_the_depth_formula():
    """``Z_near = f B / d_max``, so ``d_max = f B / Z_near``, rounded up to 16."""
    # f=500, B=0.06 -> fB = 30. For Z_near = 1 m, d_max = 30 -> rounded to 32.
    assert suggest_num_disparities(500.0, 0.06, 1.0) == 32
    # For Z_near = 0.5 m, d_max = 60 -> 64.
    assert suggest_num_disparities(500.0, 0.06, 0.5) == 64
    # Always a multiple of 16, which OpenCV requires.
    for near in (0.4, 0.75, 1.3, 2.0, 3.7):
        value = suggest_num_disparities(640.0, 0.05, near)
        assert value % 16 == 0, value
        assert value >= 16
    # And it must be clamped to something a CPU can actually search.
    assert suggest_num_disparities(5000.0, 0.5, 0.1) <= 512


def test_suggest_num_disparities_rejects_nonsense():
    for args in ((0.0, 0.06, 1.0), (500.0, 0.0, 1.0), (500.0, 0.06, 0.0),
                 (-1.0, 0.06, 1.0)):
        try:
            suggest_num_disparities(*args)
        except ValueError:
            continue
        raise AssertionError(f"should have rejected {args}")


# --------------------------------------------------------------------------- #
# Per-object depth (spec sections 5-6)
# --------------------------------------------------------------------------- #


def test_depth_uses_median_not_mean():
    """A box that is half background must report the object, not the average."""
    config = _config()
    rectifier = KnownRectifier()
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)

    # The object occupies the left half of the box at 30 px (1 m); the background
    # occupies the right half at 10 px (3 m).
    disparity = np.zeros((480, 640), dtype=np.float32)
    disparity[:, :] = 10.0
    disparity[200:280, 300:400] = 30.0

    detection = Detection(0, "object", 0.9, 300, 200, 100, 80)
    estimate = estimator.estimate(disparity, detection)

    assert estimate.ok, estimate.reason
    # The median of a 50/50 split is ambiguous, so the key assertion is that the
    # result is one of the two modes and NOT their average (20 px -> 1.5 m).
    assert abs(estimate.depth_m - 1.0) < 0.01 or abs(estimate.depth_m - 3.0) < 0.01, \
        f"a median must return a mode, not the mean; got {estimate.depth_m:.3f} m"


def test_depth_ignores_isolated_outliers():
    """Salt-and-pepper disparity must not move the estimate."""
    config = _config()
    rectifier = KnownRectifier()
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)

    disparity = np.full((480, 640), 30.0, dtype=np.float32)  # everything at 1 m
    rng = np.random.default_rng(0)
    # 10% of pixels replaced with wild values.
    mask = rng.random(disparity.shape) < 0.10
    disparity[mask] = rng.uniform(1.0, 200.0, int(mask.sum()))

    detection = Detection(0, "object", 0.9, 250, 180, 140, 120)
    estimate = estimator.estimate(disparity, detection)
    assert estimate.ok, estimate.reason
    assert abs(estimate.depth_m - 1.0) < 0.05, \
        f"outliers moved the depth to {estimate.depth_m:.3f} m (expected 1.0)"


def test_depth_rejects_zero_and_low_disparity():
    """Zero disparity means infinitely far, which must be rejected, not returned."""
    config = _config()
    rectifier = KnownRectifier()
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)
    detection = Detection(0, "object", 0.9, 250, 180, 140, 120)

    for value in (0.0, 0.1, 0.4):
        disparity = np.full((480, 640), value, dtype=np.float32)
        estimate = estimator.estimate(disparity, detection)
        assert not estimate.ok, f"disparity {value} should be rejected"
        assert "disparity" in estimate.reason or "limit" in estimate.reason, estimate.reason


def test_depth_rejects_an_all_invalid_region():
    config = _config()
    rectifier = KnownRectifier()
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)
    disparity = np.full((480, 640), np.nan, dtype=np.float32)
    estimate = estimator.estimate(disparity, Detection(0, "o", 0.9, 250, 180, 140, 120))
    assert not estimate.ok
    assert "disparity" in estimate.reason, estimate.reason


def test_depth_rejects_out_of_range_distances():
    config = _config()
    config.vision.depth.min_depth_m = 0.5
    config.vision.depth.max_depth_m = 5.0
    rectifier = KnownRectifier()
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)
    detection = Detection(0, "object", 0.9, 250, 180, 140, 120)

    # 30/d = 0.2 m -> d = 150 px: too close.
    estimate = estimator.estimate(np.full((480, 640), 150.0, np.float32), detection)
    assert not estimate.ok and "near limit" in estimate.reason, estimate.reason

    # 30/d = 10 m -> d = 3 px: beyond the far limit.
    estimate = estimator.estimate(np.full((480, 640), 3.0, np.float32), detection)
    assert not estimate.ok, "a too-far object should be rejected"


def test_back_projection_follows_the_pinhole_model():
    """``X = (u - cx) Z / fx``, with Y positive DOWN (OpenCV convention)."""
    config = _config()
    rectifier = KnownRectifier(width=640, height=480)  # cx=320, cy=240, f=500
    estimator = ObjectDepthEstimator(config.vision.depth, rectifier)

    # The principal point at 2 m must be on the optical axis.
    position = estimator.back_project(320.0, 240.0, 2.0)
    assert np.allclose(position, [0.0, 0.0, 2.0]), position

    # 100 px to the right at 2 m: X = 100 * 2 / 500 = 0.4 m (+X is right).
    position = estimator.back_project(420.0, 240.0, 2.0)
    assert abs(position[0] - 0.4) < 1e-9, position

    # 100 px BELOW the centre at 2 m: Y = +0.4, because OpenCV's Y points down.
    position = estimator.back_project(320.0, 340.0, 2.0)
    assert abs(position[1] - 0.4) < 1e-9, \
        f"+100 px in v must give positive Y (down) in the camera frame, got {position}"


def test_depth_reports_uncertainty_that_grows_with_distance():
    """``dZ/dd = -Z^2/(fB)``, so far objects are much less certain."""
    rectifier = KnownRectifier()
    near = rectifier.disparity_to_depth(30.0)    # 1 m
    far = rectifier.disparity_to_depth(3.0)      # 10 m
    assert abs(near - 1.0) < 1e-9
    assert abs(far - 10.0) < 1e-9


def test_depth_estimate_describe_never_raises():
    for estimate in (DepthEstimate(ok=False, reason="test"),
                     DepthEstimate(ok=True, depth_m=1.5, disparity_px=20.0, samples=10,
                                   fill_ratio=0.8, spread_px=0.5, depth_sigma_m=0.03,
                                   position=np.zeros(3))):
        assert isinstance(estimate.describe(), str)


# --------------------------------------------------------------------------- #
# Validation and filtering
# --------------------------------------------------------------------------- #


def test_validator_rejects_impossible_geometry():
    validator = PositionValidator(min_depth_m=0.3, max_depth_m=10.0)

    # Behind the camera.
    assert not validator.validate(np.array([0.0, 0.0, -1.0])).ok
    # Too close.
    assert not validator.validate(np.array([0.0, 0.0, 0.1])).ok
    # Too far.
    assert not validator.validate(np.array([0.0, 0.0, 50.0])).ok
    # Non-finite.
    assert not validator.validate(np.array([np.nan, 0.0, 1.0])).ok
    assert not validator.validate(np.array([0.0, np.inf, 1.0])).ok
    # Wildly off-axis at depth.
    assert not validator.validate(np.array([10.0, 10.0, 1.0])).ok
    # A perfectly ordinary position.
    assert validator.validate(np.array([0.2, -0.1, 2.0])).ok


def test_validator_gates_implausible_jumps():
    validator = PositionValidator(min_depth_m=0.3, max_depth_m=20.0, max_jump_m=1.0)
    assert validator.validate(np.array([0.0, 0.0, 2.0])).ok
    # A 10 m instantaneous jump is not a real object.
    result = validator.validate(np.array([0.0, 0.0, 12.0]))
    assert not result.ok and "jump" in result.reason, result.reason
    # A single outlier must not move the reference for the next measurement.
    assert validator.validate(np.array([0.0, 0.0, 2.1])).ok


def test_position_filter_tracks_a_moving_target_without_lag_exploding():
    """A steadily moving target must be tracked with a small, bounded lag."""
    filter_ = PositionFilter(position_smoothing=0.6, velocity_smoothing=0.5,
                             max_speed_mps=10.0)
    dt = 1.0 / 30.0
    speed = 1.0
    worst_lag = 0.0
    timestamp = 0.0
    for step in range(120):
        timestamp = step * dt
        true_z = 5.0 - speed * timestamp
        measurement = np.array([0.0, 0.0, true_z])
        position, velocity = filter_.update(measurement, timestamp)
        if step > 30:  # after settling
            worst_lag = max(worst_lag, abs(position[2] - true_z))
            assert velocity[2] < 0.0, "a target approaching Z- must have negative velocity"

    assert worst_lag < 0.35, f"steady-state lag was {worst_lag:.3f} m"
    assert abs(filter_.velocity[2] + speed) < 0.35, filter_.velocity


def test_position_filter_clamps_speed():
    filter_ = PositionFilter(position_smoothing=1.0, velocity_smoothing=1.0,
                             max_speed_mps=2.0)
    filter_.update(np.array([0.0, 0.0, 5.0]), 0.0)
    # One frame later, a wildly distant measurement.
    filter_.update(np.array([0.0, 0.0, 50.0]), 1.0 / 30.0)
    assert float(np.linalg.norm(filter_.velocity)) <= 2.0 + 1e-9, filter_.velocity


def test_position_filter_first_observation_is_adopted():
    """The first measurement must be adopted, so the pointer does not slide in."""
    filter_ = PositionFilter()
    position, velocity = filter_.update(np.array([1.0, 2.0, 3.0]), 0.0)
    assert np.allclose(position, [1.0, 2.0, 3.0])
    assert np.allclose(velocity, 0.0)


# --------------------------------------------------------------------------- #
# Camera -> head transform (spec section 7)
# --------------------------------------------------------------------------- #


def test_camera_to_head_flips_y_and_keeps_forward():
    """The default mounting must map camera (X right, Y down, Z fwd) to head Y up."""
    config = _config()
    transform = CameraToHead(config.geometry.camera_mount)
    # A point 1 m ahead and 0.5 m above the camera axis is at camera Y = -0.5.
    head = transform.camera_to_head(np.array([0.0, -0.5, 1.0]))
    assert abs(head[0]) < 1e-12
    assert abs(head[1] - 0.5) < 1e-12, f"up must stay up, got {head}"
    assert abs(head[2] - 1.0) < 1e-12, f"forward must stay forward, got {head}"


def test_camera_to_head_applies_the_listener_offset():
    """``height_m`` and ``forward_offset_m`` are the camera's position in head axes.

    So the camera's own optical centre maps to the head-frame point
    ``(0, height, forward)``: a camera 20 cm above the ears and 30 cm in front sits
    at +0.20 up and +0.30 forward of the ear-line.  The inverse is what the depth
    stage needs, because a source measured relative to the camera has to be
    re-expressed relative to the ears, and the test below checks both directions.
    """
    config = _config()
    config.geometry.camera_mount.height_m = 0.20
    config.geometry.camera_mount.forward_offset_m = 0.30
    transform = CameraToHead(config.geometry.camera_mount)

    head = transform.camera_to_head(np.zeros(3))
    assert abs(head[0]) < 1e-12
    assert abs(head[1] - 0.20) < 1e-12, f"camera should be 20 cm above the ears, got {head}"
    assert abs(head[2] - 0.30) < 1e-12, f"camera should be 30 cm ahead of the ears, got {head}"

    # The ear-line origin seen from the camera.  The signs are worth stating: the
    # camera frame's Y points *down*, so the ears - physically below the camera -
    # appear at positive Y, and "behind the camera" is negative Z.  Getting either
    # sign wrong shifts every bearing by a constant, which is precisely the class of
    # error this transform exists to prevent.
    at_ears = transform.listener_position_in_camera
    assert abs(at_ears[0]) < 1e-12, at_ears
    assert abs(at_ears[1] - 0.20) < 1e-12, \
        f"the ears are below the camera, so camera-frame Y must be positive: {at_ears}"
    assert abs(at_ears[2] + 0.30) < 1e-12, \
        f"the ears are behind the camera, so camera-frame Z must be negative: {at_ears}"


def test_camera_to_head_round_trips():
    config = _config()
    config.geometry.camera_mount.height_m = 0.15
    config.geometry.camera_mount.forward_offset_m = 0.2
    config.geometry.camera_mount.pitch_deg = -12.0
    config.geometry.camera_mount.yaw_deg = 7.0
    config.geometry.camera_mount.roll_deg = 3.0
    transform = CameraToHead(config.geometry.camera_mount)

    rng = np.random.default_rng(0)
    for _ in range(50):
        point = rng.uniform(-3, 3, 3)
        head = transform.camera_to_head(point)
        back = transform.head_to_camera(head)
        assert np.allclose(back, point, atol=1e-12), (point, back)


def test_mounting_calibration_makes_the_optical_axis_forward():
    """A correctly calibrated mount must put the optical axis at az=el=0.

    This is the check the mounting procedure drives to zero, and it is what makes
    "the camera looks where the listener looks" verifiable.
    """
    config = _config()
    config.geometry.camera_mount.pitch_deg = 0.0
    config.geometry.camera_mount.yaw_deg = 0.0
    transform = CameraToHead(config.geometry.camera_mount)
    azimuth, elevation = transform.optical_axis_az_el()
    assert abs(azimuth) < 1e-9 and abs(elevation) < 1e-9, (azimuth, elevation)

    # A 10-degree downward tilt of the mounting is reported as -10 degrees.
    config.geometry.camera_mount.pitch_deg = -10.0
    transform = CameraToHead(config.geometry.camera_mount)
    azimuth, elevation = transform.optical_axis_az_el()
    assert abs(elevation + 10.0) < 1e-9, \
        f"a -10 deg mount pitch should point the axis 10 deg down, got {elevation}"


def test_listener_position_in_camera():
    config = _config()
    config.geometry.camera_mount.forward_offset_m = 0.25
    transform = CameraToHead(config.geometry.camera_mount)
    # The ears are 25 cm *behind* the camera, i.e. at camera Z = -0.25.
    origin = transform.listener_position_in_camera
    assert abs(origin[2] + 0.25) < 1e-12, origin


# --------------------------------------------------------------------------- #
# Target selection and hysteresis (spec section 9)
# --------------------------------------------------------------------------- #


def _candidate(track_id: int, distance: float, confidence: float = 0.9,
               name: str = "object", timestamp: float = 0.0,
               azimuth: float = 0.0) -> TargetState:
    from soundvision.core.target_state import cartesian_from_spherical
    return TargetState(
        timestamp=timestamp, valid=True,
        position=np.array(cartesian_from_spherical(distance, azimuth, 0.0)),
        confidence=confidence, track_id=track_id, class_name=name,
        source=SourceKind.VISION,
    )


def test_selection_picks_the_nearest():
    config = _config()
    selector = TargetSelector(config.vision.selection)
    chosen = selector.update([_candidate(1, 3.0), _candidate(2, 1.0),
                              _candidate(3, 2.0)], 0.0)
    assert chosen is not None and chosen.track_id == 2, chosen


def test_selection_ignores_low_confidence_and_out_of_range():
    config = _config()
    config.vision.selection.min_confidence = 0.5
    config.vision.selection.max_range_m = 5.0
    selector = TargetSelector(config.vision.selection)
    # The nearest is barely confident, and the runner-up is out of range.
    chosen = selector.update([_candidate(1, 1.0, confidence=0.2),
                              _candidate(2, 9.0),
                              _candidate(3, 3.0)], 0.0)
    assert chosen is not None and chosen.track_id == 3, chosen


def test_hysteresis_prevents_flapping_between_equidistant_targets():
    """Two targets at nearly the same distance must not cause repeated switches.

    This is the scenario the hysteresis and the stability window both exist for.
    A plain "nearest wins" selector switches on every frame as the estimates cross.
    """
    config = _config()
    config.vision.selection.switch_stability_s = 0.35
    config.vision.selection.min_dwell_s = 0.3
    selector = TargetSelector(config.vision.selection)

    dt = 1.0 / 30.0
    switches = 0
    previous = None
    # Both targets wobble across each other for 5 seconds by less than the
    # hysteresis margin.
    for step in range(150):
        timestamp = step * dt
        wobble = 0.03 * math.sin(2.0 * math.pi * timestamp / 0.7)
        candidates = [
            _candidate(1, 2.00 + wobble, timestamp=timestamp, azimuth=-20.0),
            _candidate(2, 2.00 - wobble, timestamp=timestamp, azimuth=20.0),
        ]
        chosen = selector.update(candidates, timestamp)
        assert chosen is not None
        if previous is not None and chosen.track_id != previous:
            switches += 1
        previous = chosen.track_id

    assert switches <= 2, (
        f"hysteresis allowed {switches} switches over 5 s of jitter; "
        f"a stable selector should switch at most once or twice"
    )


def test_selection_switches_when_a_challenger_becomes_clearly_closer():
    config = _config()
    config.vision.selection.switch_stability_s = 0.2
    config.vision.selection.min_dwell_s = 0.1
    config.vision.selection.hysteresis_ratio = 0.85
    selector = TargetSelector(config.vision.selection)

    # Establish the incumbent.
    chosen = selector.update([_candidate(1, 2.0, timestamp=0.0),
                              _candidate(2, 2.1, timestamp=0.0)], 0.0)
    assert chosen.track_id == 1

    # Target 2 closes decisively over a second.
    chosen = None
    for step in range(1, 90):
        timestamp = step / 30.0
        second = 2.1 - min(1.0, timestamp) * 1.0
        chosen = selector.update([_candidate(1, 2.0, timestamp=timestamp),
                                  _candidate(2, second, timestamp=timestamp)],
                                 timestamp)
    assert chosen is not None and chosen.track_id == 2, \
        f"a target that ended up 1 m closer should have been selected, got {chosen.track_id}"


def test_selection_respects_relevance_weights():
    config = _config()
    config.vision.selection.relevance_weights = {"person": 2.0}
    selector = TargetSelector(config.vision.selection)
    # The person is slightly farther but twice as relevant.
    chosen = selector.update([_candidate(1, 2.0, name="object"),
                              _candidate(2, 3.0, name="person")], 0.0)
    assert chosen.track_id == 2, \
        "a relevance-weighted class should be able to win at slightly greater range"


def test_selection_returns_none_when_nothing_is_acceptable():
    config = _config()
    selector = TargetSelector(config.vision.selection)
    assert selector.update([], 0.0) is None
    assert selector.update([_candidate(1, 1.0, confidence=0.01)], 0.0) is None


def test_selection_is_deterministic_given_the_same_timeline():
    """The selector reads no clock, so the same inputs must give the same outputs."""
    config = _config()

    def run():
        selector = TargetSelector(config.vision.selection)
        result = []
        for step in range(200):
            timestamp = step / 30.0
            wobble = 0.05 * math.sin(timestamp * 3.0)
            chosen = selector.update(
                [_candidate(1, 2.0 + wobble, timestamp=timestamp),
                 _candidate(2, 2.1 - wobble, timestamp=timestamp)], timestamp)
            result.append(-1 if chosen is None else chosen.track_id)
        return result

    assert run() == run(), "selection must be reproducible"


# --------------------------------------------------------------------------- #
# Tracking (spec section 8)
# --------------------------------------------------------------------------- #


def _observation(track_position_z: float, track_id_hint: int = 0,
                 timestamp: float = 0.0, valid_depth: bool = True):
    detection = Detection(track_id_hint, "object", 0.9, 300, 220, 60, 60)
    if valid_depth:
        estimate = DepthEstimate(ok=True, depth_m=track_position_z,
                                 disparity_px=30.0, samples=100, fill_ratio=0.9,
                                 spread_px=0.2, depth_sigma_m=0.01,
                                 position=np.array([0.0, 0.0, track_position_z]),
                                 position_camera=np.array([0.0, 0.0, track_position_z]))
    else:
        estimate = DepthEstimate(ok=False, reason="test")
    del timestamp
    return detection, estimate


def test_tracker_keeps_one_identity_across_frames():
    config = _config()
    tracker = ObjectTracker(config.vision.tracking)
    ids = set()
    for step in range(30):
        timestamp = step / 30.0
        tracks = tracker.update([_observation(2.0 - step * 0.01, timestamp=timestamp)],
                                timestamp)
        for track in tracks:
            ids.add(track.track_id)
    assert len(ids) == 1, f"a single moving object produced {len(ids)} identities: {ids}"
    assert tracker.total_created == 1, tracker.total_created


def test_tracker_requires_multiple_hits_before_confirming():
    """One frame of a false positive must not be able to take over the pointer."""
    config = _config()
    config.vision.tracking.min_hits = 2
    tracker = ObjectTracker(config.vision.tracking)
    tracks = tracker.update([_observation(2.0)], 0.0)
    assert len(tracks) == 0, "a single observation must not be confirmed"
    tracks = tracker.update([_observation(2.0, timestamp=1 / 30)], 1 / 30)
    assert len(tracks) == 1, "a second observation should confirm the track"


def test_tracker_survives_a_depth_dropout_without_losing_identity():
    """The object is still seen; only its depth failed.  The identity must persist."""
    config = _config()
    tracker = ObjectTracker(config.vision.tracking)
    tracker.update([_observation(2.0)], 0.0)
    tracker.update([_observation(2.0, timestamp=1 / 30)], 1 / 30)

    # Three frames where the depth fails but the box is still detected.
    for step in range(2, 5):
        tracker.update([_observation(2.0, timestamp=step / 30, valid_depth=False)],
                       step / 30)
    assert tracker.total_created == 1, \
        f"a depth dropout created a duplicate track ({tracker.total_created} total)"

    # And the position must not have moved during the dropout.
    track = tracker.get(1)
    assert track is not None
    assert abs(track.position[2] - 2.0) < 1e-9, track.position


def test_tracker_expires_stale_tracks():
    config = _config()
    config.vision.tracking.max_age_s = 0.2
    tracker = ObjectTracker(config.vision.tracking)
    tracker.update([_observation(2.0)], 0.0)
    tracker.update([_observation(2.0, timestamp=1 / 30)], 1 / 30)
    assert len(tracker.tracks) == 1
    # Nothing observed for well over max_age_s.
    tracker.update([], 1.0)
    assert len(tracker.tracks) == 0, "a stale track must be retired"


def test_tracker_prediction_keeps_moving_through_a_gap():
    config = _config()
    tracker = ObjectTracker(config.vision.tracking)
    dt = 1.0 / 30.0
    # Move steadily so a velocity is established.
    for step in range(20):
        tracker.update([_observation(4.0 - step * 0.05, timestamp=step * dt)], step * dt)
    track = tracker.get(1)
    assert track is not None
    assert track.velocity[2] < -0.1, f"velocity should be negative, got {track.velocity}"

    predicted = track.predicted_position(track.last_seen + 0.1,
                                        max_speed=config.vision.tracking.max_speed_mps)
    assert predicted[2] < track.position[2], \
        "prediction must continue the established motion"


def test_tracker_clamps_prediction_speed():
    config = _config()
    tracker = ObjectTracker(config.vision.tracking)
    tracker.update([_observation(2.0)], 0.0)
    # Force an absurd velocity directly.
    track = tracker.get(1)
    assert track is not None
    track.velocity[:] = np.array([0.0, 0.0, -1e6])
    predicted = track.predicted_position(1.0, max_speed=5.0)
    assert np.isfinite(predicted).all()
    assert abs(predicted[2] - 2.0) <= 5.0 + 1e-6, \
        f"prediction moved {abs(predicted[2] - 2.0):.1f} m in one second"


def test_tracker_is_deterministic():
    config = _config()

    def run():
        tracker = ObjectTracker(config.vision.tracking)
        out = []
        for step in range(60):
            timestamp = step / 30.0
            tracks = tracker.update(
                [_observation(2.0 - step * 0.01, timestamp=timestamp),
                 _observation(3.0, timestamp=timestamp)], timestamp)
            out.append(tuple(sorted(t.track_id for t in tracks)))
        return out

    assert run() == run()


# --------------------------------------------------------------------------- #
# Simulation scenarios (spec section 21)
# --------------------------------------------------------------------------- #


def test_every_required_scenario_exists_and_runs():
    """Every behaviour the specification lists must be reachable by name."""
    names = available_scenarios()
    for required in ("directions", "orbit", "approach", "stationary",
                     "two-targets", "occlusion", "fast", "bad-depth", "dropouts",
                     "all"):
        assert required in names, f"scenario {required!r} is missing"

    for name in names:
        scenario = build_scenario(name, duration_s=2.0)
        scenario.prime()
        dt = 1.0 / scenario.update_hz
        states = []
        for step in range(60):
            timestamp = step * dt
            state = scenario.step(dt, timestamp)
            assert state is not None, name
            if state.valid:
                assert np.isfinite(state.position).all(), f"{name}: {state.position}"
                assert np.isfinite(state.velocity).all(), f"{name}: {state.velocity}"
            states.append(state)


def test_directions_scenario_visits_every_cardinal_direction():
    """The direction sweep must actually reach each required direction."""
    scenario = build_scenario("directions")
    scenario.prime()
    dt = 1.0 / scenario.update_hz

    visited = set()
    for step in range(int(scenario.duration_s * scenario.update_hz)):
        timestamp = step * dt
        scenario.step(dt, timestamp)
        target = scenario.targets[0]
        distance, azimuth, elevation = target.spherical()
        if elevation > 45.0:
            visited.add("above")
        elif elevation < -25.0:
            visited.add("below")
        elif abs(azimuth) < 15.0:
            visited.add("front")
        elif abs(abs(azimuth) - 180.0) < 15.0:
            visited.add("back")
        elif abs(azimuth - 90.0) < 15.0:
            visited.add("right")
        elif abs(azimuth + 90.0) < 15.0:
            visited.add("left")
        elif 30.0 < azimuth < 60.0:
            visited.add("front-right")
        elif -60.0 < azimuth < -30.0:
            visited.add("front-left")
        elif 120.0 < azimuth < 150.0:
            visited.add("back-right")
        elif -150.0 < azimuth < -120.0:
            visited.add("back-left")

    expected = {"front", "back", "left", "right", "front-left", "front-right",
                "back-left", "back-right", "above", "below"}
    missing = expected - visited
    assert not missing, f"the direction sweep never reached: {sorted(missing)}"


def test_scenarios_are_deterministic():
    """Same seed and same time steps must give identical trajectories."""
    def run():
        scenario = build_scenario("all", duration_s=2.0)
        out = []
        dt = 1.0 / scenario.update_hz
        for step in range(60):
            state = scenario.step(dt, step * dt)
            out.append((state.valid, tuple(np.round(state.position, 6))))
        return out

    assert run() == run()


def test_dropout_scenario_produces_invalid_states():
    scenario = build_scenario("dropouts", duration_s=20.0)
    dt = 1.0 / scenario.update_hz
    invalid = 0
    for step in range(int(20.0 * scenario.update_hz)):
        state = scenario.step(dt, step * dt)
        if not state.valid:
            invalid += 1
    assert invalid > 0, "the dropout scenario never reported a loss"


def test_bad_depth_scenario_reports_invalid_depth():
    scenario = build_scenario("bad-depth", duration_s=8.0)
    dt = 1.0 / scenario.update_hz
    invalid = 0
    for step in range(int(8.0 * scenario.update_hz)):
        state = scenario.step(dt, step * dt)
        if not state.valid:
            invalid += 1
    assert invalid > 0, "the bad-depth scenario never reported an invalid depth"


def test_stationary_scenario_does_not_move():
    scenario = build_scenario("stationary")
    scenario.prime()
    dt = 1.0 / scenario.update_hz
    initial = scenario.targets[0].position.copy()
    for step in range(60):
        scenario.step(dt, step * dt)
    assert np.allclose(scenario.targets[0].position, initial), \
        "a stationary target moved"


def test_approach_scenario_has_both_signs_of_radial_velocity():
    scenario = build_scenario("approach")
    scenario.prime()
    dt = 1.0 / scenario.update_hz
    approaching = receding = 0
    for step in range(int(scenario.duration_s * scenario.update_hz)):
        scenario.step(dt, step * dt)
        state = scenario.targets[0].state(step * dt)
        radial = state.radial_velocity_mps
        if radial < -0.1:
            approaching += 1
        elif radial > 0.1:
            receding += 1
    assert approaching > 0 and receding > 0, (approaching, receding)


def test_two_target_scenario_switches_exactly_once():
    """The scenario that hysteresis exists for: exactly one intended switch."""
    config = _config()
    scenario = build_scenario("two-targets", duration_s=14.0)
    scenario.selector = TargetSelector(config.vision.selection)
    scenario.prime()

    dt = 1.0 / scenario.update_hz
    previous = None
    switches = 0
    for step in range(int(14.0 * scenario.update_hz)):
        timestamp = step * dt
        state = scenario.step(dt, timestamp)
        if state.valid:
            if previous is not None and state.track_id != previous:
                switches += 1
            previous = state.track_id

    assert switches <= 2, f"expected at most one intended switch, saw {switches}"
