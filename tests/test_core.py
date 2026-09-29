"""Tests for the core layer: conventions, configuration, and the real-time slot."""

from __future__ import annotations

import math
import threading

import numpy as np

from soundvision.core.configuration import (
    ConfigError,
    config_from_dict,
    load_config,
    save_config,
)
from soundvision.core.diagnostics import Diagnostics, RealtimeGuard
from soundvision.core.rt import SeqlockArray, TripleBuffer
from soundvision.core.target_state import (
    SourceKind,
    TargetState,
    TargetStateSlot,
    cartesian_from_spherical,
    sanitize_vector,
    spherical_from_cartesian,
)
from soundvision.core.timing import RollingStats
from soundvision.geometry.coordinate_transforms import (
    azimuth_elevation_deg,
    euler_rotation,
    is_rotation_matrix,
    rotation_x,
    rotation_y,
    rotation_z,
)

# --------------------------------------------------------------------------- #
# Coordinate conventions - the thing a bug in makes the whole system mirrored
# --------------------------------------------------------------------------- #


def test_azimuth_sign_convention():
    """+90 deg of azimuth must be to the listener's RIGHT."""
    # A point on +X is to the right.
    _, azimuth, elevation = spherical_from_cartesian(1.0, 0.0, 0.0)
    assert abs(azimuth - 90.0) < 1e-9, f"+X should be az=+90 (right), got {azimuth}"
    assert abs(elevation) < 1e-9

    # A point on -X is to the left.
    _, azimuth, _ = spherical_from_cartesian(-1.0, 0.0, 0.0)
    assert abs(azimuth + 90.0) < 1e-9, f"-X should be az=-90 (left), got {azimuth}"

    # A point on +Z is straight ahead.
    _, azimuth, elevation = spherical_from_cartesian(0.0, 0.0, 1.0)
    assert abs(azimuth) < 1e-9, f"+Z should be az=0 (front), got {azimuth}"
    assert abs(elevation) < 1e-9


def test_elevation_sign_convention():
    """+90 deg of elevation must be UP, and -90 down."""
    _, _, elevation = spherical_from_cartesian(0.0, 1.0, 0.0)
    assert abs(elevation - 90.0) < 1e-9, f"+Y should be el=+90 (up), got {elevation}"
    _, _, elevation = spherical_from_cartesian(0.0, -1.0, 0.0)
    assert abs(elevation + 90.0) < 1e-9, f"-Y should be el=-90 (down), got {elevation}"


def test_spherical_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x, y, z = rng.uniform(-10, 10, 3)
        if math.sqrt(x * x + y * y + z * z) < 1e-6:
            continue
        distance, azimuth, elevation = spherical_from_cartesian(x, y, z)
        rx, ry, rz = cartesian_from_spherical(distance, azimuth, elevation)
        assert abs(rx - x) < 1e-9 and abs(ry - y) < 1e-9 and abs(rz - z) < 1e-9, \
            f"round trip failed for {(x, y, z)} -> {(rx, ry, rz)}"


def test_spherical_is_vectorised_consistently():
    """The vectorised and scalar forms must agree, including at the boundaries."""
    rng = np.random.default_rng(1)
    points = rng.uniform(-5, 5, (100, 3))
    azimuth_v, elevation_v = azimuth_elevation_deg(points)
    for index, point in enumerate(points):
        _, azimuth_s, elevation_s = spherical_from_cartesian(*point)
        assert abs(azimuth_v[index] - azimuth_s) < 1e-9
        assert abs(elevation_v[index] - elevation_s) < 1e-9


def test_degenerate_positions_do_not_raise():
    """A zero or non-finite position must yield NaN distance, not an exception."""
    for bad in [(0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0),
                (float("inf"), 0.0, 1.0)]:
        distance, azimuth, elevation = spherical_from_cartesian(*bad)
        assert not math.isfinite(distance) or distance >= 0.0
        assert math.isfinite(azimuth) and math.isfinite(elevation)


def test_sanitize_vector_removes_non_finite():
    out = sanitize_vector(np.array([float("nan"), float("inf"), 1.0]))
    assert np.isfinite(out).all(), out
    assert out[2] == 1.0

    huge = sanitize_vector(np.array([1e30, 0.0, 0.0]))
    assert abs(huge[0]) <= 1e4, "values must be clamped to a sane magnitude"


# --------------------------------------------------------------------------- #
# Rotations
# --------------------------------------------------------------------------- #


def test_rotations_are_proper():
    for matrix in (rotation_x(0.3), rotation_y(-1.1), rotation_z(2.4),
                   euler_rotation(5.0, -3.0, 1.0)):
        assert is_rotation_matrix(matrix), matrix
        assert abs(np.linalg.det(matrix) - 1.0) < 1e-9


def test_yaw_positive_turns_right():
    """Positive yaw must rotate the optical axis toward +X (the listener's right).

    Tested through :func:`euler_rotation`, which is the function that defines the
    *mounting angle* convention.  ``rotation_y`` is the raw right-handed rotation
    and is checked separately by ``test_rotations_are_proper``.
    """
    forward = np.array([0.0, 0.0, 1.0])
    rotated = euler_rotation(90.0, 0.0, 0.0) @ forward
    assert rotated[0] > 0.9, f"+90 yaw should point toward +X, got {rotated}"


def test_pitch_positive_tilts_up():
    """Positive pitch must tilt the optical axis up (+Y)."""
    forward = np.array([0.0, 0.0, 1.0])
    rotated = euler_rotation(0.0, 90.0, 0.0) @ forward
    assert rotated[1] > 0.9, f"+90 pitch should point up (+Y), got {rotated}"


def test_roll_positive_is_clockwise_from_behind():
    """Positive roll must take the camera's up vector toward its right (+X).

    Seen from behind the listener, looking the same way the camera looks, +X is to
    the right and +Y is up, so "clockwise" takes up toward right.
    """
    up = np.array([0.0, 1.0, 0.0])
    rotated = euler_rotation(0.0, 0.0, 90.0) @ up
    assert rotated[0] > 0.9, \
        f"+90 roll should take up toward +X (clockwise from behind), got {rotated}"


def test_mounting_angles_are_small_angle_linear():
    """For small angles the three axes should act independently.

    A sanity check that the convention composition has not accidentally coupled
    the axes, which is easy to do and hard to spot.
    """
    base = euler_rotation(0.0, 0.0, 0.0)
    assert np.allclose(base, np.eye(3))

    # A small yaw must move the optical axis mostly in X, and barely in Y.
    axis = euler_rotation(5.0, 0.0, 0.0) @ np.array([0.0, 0.0, 1.0])
    assert abs(axis[0]) > 0.05 and abs(axis[1]) < 1e-6, axis

    # A small pitch must move it mostly in Y, and barely in X.
    axis = euler_rotation(0.0, 5.0, 0.0) @ np.array([0.0, 0.0, 1.0])
    assert abs(axis[1]) > 0.05 and abs(axis[0]) < 1e-6, axis


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def test_default_config_loads_and_validates():
    config = load_config(None)
    config.validate()
    assert config.audio.sample_rate in (44100, 48000)
    assert config.audio.block_size > 0


def test_config_rejects_wrong_types():
    try:
        load_config(None, overrides={"audio.block_size": "not a number"})
    except ConfigError:
        return
    raise AssertionError("a string where an int belongs should be rejected")


def test_config_rejects_unknown_keys():
    try:
        config_from_dict({"audio": {"nyquist_hertz": 24000}})
    except ConfigError as exc:
        assert "nyquist_hertz" in str(exc), exc
        return
    raise AssertionError("unknown keys must be rejected, not ignored")


def test_config_rejects_inconsistent_values():
    cases = [
        {"audio": {"hrtf": {"max_taps": 8}}},
        {"vision": {"disparity": {"num_disparities": 100}}},   # not a multiple of 16
        {"audio": {"occlusion": {"closed_cutoff_hz": 30000.0}}},  # above open
        {"vision": {"depth": {"min_depth_m": 5.0, "max_depth_m": 1.0}}},
    ]
    for data in cases:
        try:
            config_from_dict(data)
        except ConfigError:
            continue
        raise AssertionError(f"inconsistent config accepted: {data}")


def test_config_round_trips_through_json():
    """Saving and reloading must preserve every user-settable value.

    ``project_root`` is excluded from the comparison because it is *derived* from
    the file's own location rather than stored.  That is deliberate: it means a
    config file can be moved without its relative paths silently continuing to
    resolve against the old directory.
    """
    import tempfile
    from pathlib import Path

    config = load_config(None)
    with tempfile.TemporaryDirectory() as directory:
        # Mirror the project layout, because project_root is derived as the
        # config file's grandparent (the "<root>/config/<file>.json" convention).
        path = Path(directory) / "config" / "config.json"
        save_config(config, path)
        reloaded = load_config(path)

    original = config.to_dict()
    restored = reloaded.to_dict()
    original.pop("project_root", None)
    restored.pop("project_root", None)
    assert restored == original, "config did not survive a round trip"

    # The derived root must point at the project directory, not the config folder.
    assert Path(reloaded.project_root).resolve() == Path(directory).resolve()


def test_config_validate_catches_cross_section_mismatch():
    """A grace ceiling that is not positive must be rejected."""
    try:
        config_from_dict({"audio": {"grace": {"max_prediction_speed_mps": 0.0}}})
    except ConfigError:
        return
    raise AssertionError("a non-positive prediction speed ceiling should be rejected")


# --------------------------------------------------------------------------- #
# Target state and the real-time slot
# --------------------------------------------------------------------------- #


def test_radial_velocity_definition():
    """Radial velocity is d(distance)/dt, not speed along the path."""
    # Approaching head on.
    state = TargetState(position=np.array([0.0, 0.0, 2.0]),
                        velocity=np.array([0.0, 0.0, -0.5]))
    assert abs(state.radial_velocity_mps + 0.5) < 1e-12, state.radial_velocity_mps

    # Receding.
    state = TargetState(position=np.array([0.0, 0.0, 2.0]),
                        velocity=np.array([0.0, 0.0, 0.5]))
    assert abs(state.radial_velocity_mps - 0.5) < 1e-12

    # Crossing laterally at 2 m/s: neither approaching nor receding.
    state = TargetState(position=np.array([0.0, 0.0, 2.0]),
                        velocity=np.array([2.0, 0.0, 0.0]))
    assert abs(state.radial_velocity_mps) < 1e-12, \
        f"a lateral crossing has zero radial velocity, got {state.radial_velocity_mps}"


def test_slot_round_trip_preserves_state():
    slot = TargetStateSlot()
    original = TargetState(
        timestamp=12.5, valid=True,
        position=np.array([0.5, -0.25, 3.0]),
        velocity=np.array([0.1, 0.0, -0.2]),
        confidence=0.87, track_id=7, class_id=3, class_name="person",
        occlusion=0.4, age_s=0.05, source=SourceKind.VISION,
    )
    slot.publish(original)
    read = slot.read()
    assert read is not None
    assert read.valid == original.valid
    assert abs(read.timestamp - original.timestamp) < 1e-12
    assert np.allclose(read.position, original.position)
    assert np.allclose(read.velocity, original.velocity)
    assert abs(read.confidence - original.confidence) < 1e-12
    assert read.track_id == 7 and read.class_id == 3
    assert abs(read.occlusion - 0.4) < 1e-12
    assert read.source == SourceKind.VISION


def test_slot_rejects_non_finite_payloads():
    """Nothing non-finite may reach the audio thread (spec section 23)."""
    slot = TargetStateSlot()
    slot.publish(TargetState(
        timestamp=1.0, valid=True,
        position=np.array([float("nan"), float("inf"), 2.0]),
        velocity=np.array([float("nan"), 0.0, 0.0]),
        confidence=float("nan"), occlusion=float("inf"),
    ))
    read = slot.read()
    assert read is not None
    assert np.isfinite(read.position).all(), read.position
    assert np.isfinite(read.velocity).all(), read.velocity
    assert 0.0 <= read.confidence <= 1.0
    assert 0.0 <= read.occlusion <= 1.0


def test_seqlock_detects_torn_reads():
    """A concurrent writer must never produce a torn snapshot the reader accepts."""
    size = 8
    seqlock = SeqlockArray(size, dtype=np.float64)
    stop = threading.Event()
    torn = []

    def writer():
        value = 0.0
        while not stop.is_set():
            value += 1.0
            seqlock.publish(np.full(size, value))

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    out = np.empty(size)
    try:
        for _ in range(20000):
            if not seqlock.read(out):
                continue
            # Every element must be identical: a torn read would mix two values.
            if not np.all(out == out[0]):
                torn.append(out.copy())
                break
    finally:
        stop.set()
        thread.join(timeout=1.0)

    assert not torn, f"torn read detected: {torn[0] if torn else None}"


def test_triple_buffer_keeps_newest():
    slots = [np.zeros(4), np.zeros(4)]
    buffer = TripleBuffer(slots)
    buffer.write(np.array([1.0, 1.0, 1.0, 1.0]))
    buffer.write(np.array([2.0, 2.0, 2.0, 2.0]))
    taken = buffer.take()
    assert taken is not None and taken[0] == 2.0, "the newest payload must win"
    assert buffer.take() is None, "a taken payload must not be handed out twice"


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #


def test_diagnostics_snapshot_is_json_serialisable():
    import json

    config = load_config(None)
    diag = Diagnostics(config.diagnostics)
    diag.gauge("audio.cpu_load", 0.42)
    diag.count("audio.xruns", 2)
    diag.tick("vision.frame_hz")
    diag.add_time("vision.total_ms", 0.01)
    diag.note("target", "#3 person")
    json.dumps(diag.snapshot())
    line = diag.format_line()
    assert "cpu" in line and "xrun" in line


def test_diagnostics_handles_non_finite_gauges():
    config = load_config(None)
    diag = Diagnostics(config.diagnostics)
    diag.gauge("bad", float("nan"))
    import json
    json.dumps(diag.snapshot())


def test_realtime_guard_counts_xruns():
    guard = RealtimeGuard(block_period_s=0.001)
    for _ in range(10):
        guard.record(0.0002)
    assert guard.xruns == 0
    assert 0.1 < guard.cpu_load < 0.3
    guard.record(0.002)
    assert guard.xruns == 1


def test_rolling_stats_percentile():
    stats = RollingStats(window=100)
    for value in range(100):
        stats.add(float(value))
    assert 48.0 < stats.percentile(0.5) < 52.0
    assert stats.percentile(0.0) == 0.0
    assert stats.percentile(1.0) == 99.0


def test_config_ignores_underscore_comment_keys():
    """JSON has no comments, so ``_``-prefixed keys are ignored as comments.

    Configs with measurement-derived rationale need it beside the value; a separate
    document drifts out of date.
    """
    config = config_from_dict({
        "_comment": ["explain the profile here", "in a list"],
        "audio": {
            "_why": "because the deadline is 10.7 ms at this block size",
            "block_size": 1024,
        },
    })
    assert config.audio.block_size == 1024, "the real key must still be applied"
    config.validate()


def test_config_still_rejects_typos_despite_comment_support():
    """The carve-out must not weaken the check it exists alongside.

    ``blocK_size`` silently doing nothing is exactly the failure the strictness
    prevents, so it must still raise even though ``_comment`` is allowed.
    """
    for bad in ({"audio": {"blocK_size": 512}},
                {"_comment": "fine", "audio": {"nope": 1}},
                {"vision": {"detector": {"bakcend": "motion"}}}):
        try:
            config_from_dict(bad)
        except ConfigError:
            continue
        raise AssertionError(f"a typo was accepted: {bad}")


def test_detector_backend_list_matches_the_factory():
    """The config validator and the detector factory must agree.

    They did not: the validator had been written by hand and rejected 'motion' and
    'hog', which both work, while accepting 'cascade', which was never built.  A user
    could not select the only dependency-free backend from a config file.
    """
    from soundvision.vision.detection import available_backends, create_detector

    from soundvision.core.configuration import DetectorConfig

    for backend in available_backends():
        config = DetectorConfig()
        config.backend = backend
        config.validate()                       # must not raise
        detector = create_detector(config)      # and it must really build
        assert detector is not None

    # A backend that does not exist is still rejected.
    config = DetectorConfig()
    config.backend = "cascade"                  # never implemented
    try:
        config.validate()
    except ConfigError:
        pass
    else:
        raise AssertionError("a non-existent backend was accepted")
