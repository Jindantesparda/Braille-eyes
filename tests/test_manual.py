"""Tests for the manual (no-camera) spatial audio test.

The feature exists so the audio can be judged without hardware, which means the
tests have to cover two different things: that the *controls* do what they claim
(a drag produces motion, a preset does not, ``circle`` has no radial velocity), and
that the resulting audio is the same pipeline the cameras drive.

The panel's key handling is tested by substituting a stub for OpenCV's ``waitKey``,
because the key map is the main user-facing surface of this feature and a broken
key binding is exactly the kind of thing that goes unnoticed.
"""

from __future__ import annotations

import math

import numpy as np

from soundvision.audio.mixer import AudioGraph
from soundvision.core.configuration import load_config
from soundvision.sim.manual import (
    DEFAULT_POSITION,
    PRESETS,
    ManualScenario,
    ManualTargetController,
    MotionMode,
)

SAMPLE_RATE = 48000
BLOCK = 256
DT = 1.0 / 60.0


def _config():
    config = load_config(None)
    config.audio.sample_rate = SAMPLE_RATE
    config.audio.block_size = BLOCK
    return config


def _run(controller: ManualTargetController, seconds: float, *,
         hz: float = 60.0):
    """Step the controller for ``seconds`` and return every snapshot."""
    snapshots = []
    steps = int(seconds * hz)
    for index in range(1, steps + 1):
        controller.update(index / hz)
        snapshots.append(controller.snapshot())
    return snapshots


# --------------------------------------------------------------------------- #
# Position and velocity
# --------------------------------------------------------------------------- #


def test_default_position_is_twenty_decimetres_ahead():
    """The default is the position every other percept is judged against."""
    controller = ManualTargetController()
    assert np.allclose(controller.position, DEFAULT_POSITION)
    snapshot = controller.snapshot()
    assert abs(snapshot.distance_m - 2.0) < 1e-9
    assert abs(snapshot.azimuth_deg) < 1e-9
    assert abs(snapshot.elevation_deg) < 1e-9
    assert abs(snapshot.radial_velocity_mps) < 1e-9


def test_set_position_uses_the_head_frame_convention():
    """+X right, +Y up, +Z forward - the same frame the vision pipeline outputs."""
    controller = ManualTargetController()
    controller.set_position([1.0, 0.0, 0.0])
    assert abs(controller.snapshot().azimuth_deg - 90.0) < 1e-9, "should be hard right"

    controller.set_position([0.0, 0.0, -2.0])
    assert abs(abs(controller.snapshot().azimuth_deg) - 180.0) < 1e-9, "should be behind"

    controller.set_position([0.0, 2.0, 0.0])
    assert abs(controller.snapshot().elevation_deg - 90.0) < 1e-9, "should be above"

    controller.set_position([0.0, -2.0, 0.0])
    assert abs(controller.snapshot().elevation_deg + 90.0) < 1e-9, "should be below"


def test_a_drag_produces_a_real_motion_cue():
    """Moving the object toward the listener must read as approaching.

    This is the difference between a control that places a sound and a control that
    *moves* one: the motion cue has to respond to how the object was moved.
    """
    controller = ManualTargetController()
    # Six 1/60 s steps of 3 cm each is about 1.8 m/s toward the listener.
    for step in range(1, 7):
        controller.set_position([0.0, 0.0, 2.0 - 0.03 * step])
        controller.update(step * DT)
    snapshot = controller.snapshot()
    assert snapshot.radial_velocity_mps < -0.5, \
        f"a closing drag should read as approaching, got {snapshot.radial_velocity_mps}"

    # And the opposite direction must read as receding.  The low-pass needs a few
    # frames to swing the sign, which is intended: the cue tracks the trend of a
    # hand-driven pointer rather than one frame of it.
    for step in range(6, 12):
        controller.set_position([0.0, 0.0, 2.0 - 0.03 * (11 - step)])
        controller.update(step * DT)
    assert controller.snapshot().radial_velocity_mps > 0.5


def test_a_preset_teleports_without_a_motion_cue():
    """Jumping from hard left to behind is not a movement and must not sound like one."""
    controller = ManualTargetController()
    controller.set_position([-2.0, 0.0, 0.0])
    controller.update(0.0)
    controller.update(DT)
    # The preset path: no velocity measured.
    controller.set_spherical(2.0, 180.0, 0.0, measure_velocity=False)
    controller.update(2 * DT)
    snapshot = controller.snapshot()
    assert abs(snapshot.radial_velocity_mps) < 1e-9, (
        f"a teleport produced {snapshot.radial_velocity_mps:.3f} m/s of apparent "
        f"motion"
    )


def test_drag_velocity_decays_when_the_hand_stops():
    """The cue must stop when the object stops, not persist."""
    controller = ManualTargetController()
    for step in range(1, 7):
        controller.set_position([0.0, 0.0, 2.0 - 0.03 * step])
        controller.update(step * DT)
    assert abs(controller.snapshot().radial_velocity_mps) > 0.5

    # Hold still and let the decay run.
    for step in range(7, 60):
        controller.update(step * DT)
    assert abs(controller.snapshot().radial_velocity_mps) < 1e-3, \
        "the motion cue did not decay after the drag stopped"


def test_velocity_is_clamped():
    """A hand-driven teleport across the room must not report an absurd speed."""
    controller = ManualTargetController()
    controller.set_position([0.0, 0.0, 2.0])
    controller.update(0.0)
    controller.update(DT)
    controller.set_position([8.0, 8.0, 8.0])   # a very large jump in one frame
    controller.update(2 * DT)
    speed = float(np.linalg.norm(controller.velocity))
    assert speed <= controller._max_velocity_mps + 1e-6, speed


def test_position_is_bounded_and_never_degenerate():
    controller = ManualTargetController(near_limit_m=0.3, far_limit_m=6.0)
    for bad in ([0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0],
                [0.0, float("inf"), 1.0], [0.0, 0.0, 1e9]):
        controller.set_position(bad)
        position = controller.position
        assert np.isfinite(position).all(), bad
        assert float(np.linalg.norm(position)) > 0.0, \
            f"the object must never sit exactly on the listener ({bad})"
        snapshot = controller.snapshot()
        assert math.isfinite(snapshot.azimuth_deg)
        assert math.isfinite(snapshot.elevation_deg)

    # Vertical is bounded by the far limit, which keeps the bearing well-defined.
    controller.set_position([0.0, 100.0, 0.0])
    assert abs(controller.position[1]) <= 6.0 + 1e-9


def test_statistical_noise_does_not_shift_the_mean_position():
    controller = ManualTargetController()
    rng = np.random.default_rng(0)
    positions = []
    for step in range(400):
        controller.set_position([0.0, 0.0, 2.0] + rng.normal(0, 0.01, 3))
        positions.append(controller.position.copy())
    mean = np.mean(positions, axis=0)
    assert np.allclose(mean, [0.0, 0.0, 2.0], atol=0.01), mean


# --------------------------------------------------------------------------- #
# Motion modes
# --------------------------------------------------------------------------- #


def test_toward_reaches_the_near_limit_and_stops():
    controller = ManualTargetController(near_limit_m=0.4, far_limit_m=8.0,
                                        speed_mps=2.0)
    controller.set_motion_mode(MotionMode.TOWARD)
    snapshots = _run(controller, 3.0)

    assert abs(snapshots[-1].distance_m - 0.4) < 0.05, snapshots[-1].distance_m
    # Approaching must be reported while moving...
    assert any(s.radial_velocity_mps < -1.0 for s in snapshots[:50])
    # ...and stationary once it has arrived at the limit.
    assert abs(snapshots[-1].radial_velocity_mps) < 1e-6, \
        snapshots[-1].radial_velocity_mps


def test_away_reaches_the_far_limit_and_stops():
    controller = ManualTargetController(near_limit_m=0.4, far_limit_m=4.0,
                                        speed_mps=3.0)
    controller.set_motion_mode(MotionMode.AWAY)
    snapshots = _run(controller, 3.0)
    assert abs(snapshots[-1].distance_m - 4.0) < 0.05
    assert any(s.radial_velocity_mps > 1.0 for s in snapshots[:20])
    assert abs(snapshots[-1].radial_velocity_mps) < 1e-6


def test_to_fro_reverses_and_alternates_direction():
    """Both cues in one mode, which is what makes it the default testing motion."""
    controller = ManualTargetController(near_limit_m=0.4, far_limit_m=3.0,
                                        speed_mps=3.0)
    controller.set_position([0.0, 0.0, 3.0])
    controller.set_motion_mode(MotionMode.TO_FRO)
    snapshots = _run(controller, 2.5)

    signs = [math.copysign(1.0, s.radial_velocity_mps)
             for s in snapshots if abs(s.radial_velocity_mps) > 0.5]
    assert -1.0 in signs and 1.0 in signs, "to-fro never reversed"
    # The distance must stay inside the limits at all times.
    distances = [s.distance_m for s in snapshots]
    assert min(distances) >= 0.4 - 1e-6, min(distances)
    assert max(distances) <= 3.0 + 1e-6, max(distances)


def test_circle_has_zero_radial_velocity():
    """The decisive test for the mode: purely angular motion must not sound radial.

    A naive implementation that derives the motion cue from *speed* rather than from
    the component along the line of sight reports an approach on every pass, which is
    both wrong and confusing.  This asserts the component, not the speed: the object
    is moving at a constant 1.5 m/s throughout.
    """
    controller = ManualTargetController(rate_deg_s=60.0)
    controller.set_position([0.0, 0.0, 2.0])
    controller.set_motion_mode(MotionMode.CIRCLE)
    snapshots = _run(controller, 3.0)

    worst = max(abs(s.radial_velocity_mps) for s in snapshots)
    assert worst < 1e-6, f"circle reported {worst:.4f} m/s of radial motion"

    # Yet it really is moving: the bearing must change a lot.
    azimuths = [s.azimuth_deg for s in snapshots]
    total = 0.0
    for previous, current in zip(azimuths, azimuths[1:]):
        total += abs((current - previous + 180.0) % 360.0 - 180.0)
    assert total > 150.0, f"the object barely moved ({total:.1f} deg)"

    # And the radius must be preserved exactly, which is what makes it a circle.
    radii = [s.distance_m for s in snapshots]
    assert max(radii) - min(radii) < 1e-9, (min(radii), max(radii))


def test_circle_preserves_height():
    controller = ManualTargetController(rate_deg_s=45.0)
    controller.set_position([0.0, 1.0, 2.0])
    controller.set_motion_mode(MotionMode.CIRCLE)
    snapshots = _run(controller, 2.0)
    heights = [s.position[1] for s in snapshots]
    assert max(heights) - min(heights) < 1e-9, (min(heights), max(heights))


def test_elevate_sweeps_vertically_at_constant_radius():
    controller = ManualTargetController(rate_deg_s=45.0, max_elevation_deg=85.0)
    controller.set_position([0.0, 0.0, 2.0])
    controller.set_motion_mode(MotionMode.ELEVATE)
    # 8 s at 45 deg/s covers a full up-sweep and down-sweep (85 + 170 degrees).
    snapshots = _run(controller, 8.0)

    elevations = [s.elevation_deg for s in snapshots]
    assert max(elevations) > 80.0, f"never went up ({max(elevations):.1f})"
    assert min(elevations) < -80.0, f"never went down ({min(elevations):.1f})"
    assert all(abs(e) <= 85.0 + 1e-9 for e in elevations), "escaped the limits"

    radii = [s.distance_m for s in snapshots]
    assert max(radii) - min(radii) < 1e-9, radii
    # Azimuth must not drift.
    assert all(abs(s.azimuth_deg) < 1e-6 for s in snapshots)

    # Elevation motion is angular, so the radial velocity stays zero.
    worst = max(abs(s.radial_velocity_mps) for s in snapshots)
    assert worst < 1e-6, worst


def test_motion_mode_parsing_and_cycling():
    assert MotionMode.parse("hold") is MotionMode.HOLD
    assert MotionMode.parse("TO-FRO") is MotionMode.TO_FRO
    assert MotionMode.parse(MotionMode.CIRCLE) is MotionMode.CIRCLE
    for bad in ("orbit", "", "spin"):
        try:
            MotionMode.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"should have rejected {bad!r}")

    # Cycling must visit every mode and return to the start.
    mode = MotionMode.HOLD
    seen = [mode]
    for _ in range(len(MotionMode) - 1):
        mode = MotionMode.cycle(mode, 1)
        seen.append(mode)
    assert len(set(seen)) == len(MotionMode)
    assert MotionMode.cycle(mode, 1) is MotionMode.HOLD
    assert MotionMode.cycle(MotionMode.HOLD, -1) is list(MotionMode)[-1]


def test_switching_mode_clears_the_previous_motion():
    """A leftover velocity would make the new mode start with a phantom approach."""
    controller = ManualTargetController(near_limit_m=0.4, far_limit_m=8.0,
                                        speed_mps=2.0)
    controller.set_motion_mode(MotionMode.TOWARD)
    _run(controller, 0.3)
    assert abs(controller.snapshot().radial_velocity_mps) > 1.0, \
        "the automatic mode should have established a velocity"

    controller.set_motion_mode(MotionMode.HOLD)
    assert abs(controller.velocity[2]) < 1e-9, \
        "switching mode must clear the resolved velocity immediately"

    controller.update(0.3 + DT)
    assert abs(controller.snapshot().radial_velocity_mps) < 1e-9, \
        "the new mode began with a phantom velocity"


def test_no_motion_mode_moves_without_updates():
    """With a single update there is no dt, so nothing may jump."""
    for mode in MotionMode:
        controller = ManualTargetController()
        controller.set_position([0.0, 0.0, 2.0])
        controller.set_motion_mode(mode)
        controller.update(0.0)
        assert np.allclose(controller.position, [0.0, 0.0, 2.0]), \
            f"{mode.value} moved on the first update"


# --------------------------------------------------------------------------- #
# Occlusion and dropout
# --------------------------------------------------------------------------- #


def test_occlusion_is_clamped_and_finite():
    controller = ManualTargetController()
    assert controller.occlusion == 0.0
    controller.set_occlusion(0.5)
    assert abs(controller.occlusion - 0.5) < 1e-12
    # Out-of-range values clamp; non-finite ones are ignored, leaving the last good
    # value in place.  Accepting a NaN here would poison the filter coefficients
    # downstream, and silently resetting to zero would be a surprise.
    for bad, expected in ((-1.0, 0.0), (5.0, 1.0),
                          (float("nan"), 1.0), (float("inf"), 1.0)):
        controller.set_occlusion(bad)
        assert abs(controller.occlusion - expected) < 1e-9, (bad, controller.occlusion)


def test_dropout_publishes_an_invalid_state():
    """The grace period can only be tested if a loss can be produced on demand."""
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    scenario.prime()

    state = scenario.step(DT, 0.0)
    assert state.valid, "the object should be present by default"

    controller.set_dropout(True)
    state = scenario.step(DT, DT)
    assert not state.valid, "a dropout must be reported as a loss"
    assert "dropout" in state.reason

    controller.set_dropout(False)
    state = scenario.step(DT, 2 * DT)
    assert state.valid, "clearing the dropout must restore the object"


def test_occlusion_reaches_the_published_state():
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    scenario.prime()
    controller.set_occlusion(0.6)
    state = scenario.step(DT, 0.0)
    assert abs(state.occlusion - 0.6) < 1e-9, state.occlusion


# --------------------------------------------------------------------------- #
# The scenario bridge
# --------------------------------------------------------------------------- #


def test_scenario_publishes_the_controller_position():
    """The scenario must be a thin bridge, not a second source of truth."""
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    scenario.prime()

    controller.set_position([1.0, 0.5, 1.5])
    state = scenario.step(DT, DT)
    assert state.valid
    assert np.allclose(state.position, [1.0, 0.5, 1.5]), state.position


def test_scenario_reports_simulation_as_the_source():
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    scenario.prime()
    state = scenario.step(DT, 0.0)
    from soundvision.core.target_state import SourceKind
    assert state.source == SourceKind.SIMULATION


def test_position_noise_option_perturbs_but_stays_finite():
    controller = ManualTargetController()
    scenario = ManualScenario(controller, noise_std_m=0.05, seed=1)
    scenario.prime()
    positions = [scenario.step(DT, i * DT).position for i in range(200)]
    assert all(np.isfinite(p).all() for p in positions)
    spread = np.std([p[0] for p in positions])
    assert 0.02 < spread < 0.1, spread


# --------------------------------------------------------------------------- #
# The whole chain: manual scenario -> audio
# --------------------------------------------------------------------------- #


def test_manual_scenario_renders_finite_audio_at_every_position():
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    controller = ManualTargetController()
    scenario = ManualScenario(controller)

    out = np.zeros((BLOCK, config.audio.channels))
    # Every preset, and a few positions outside them.
    for key, (_label, distance, azimuth, elevation) in PRESETS.items():
        del key
        controller.set_spherical(distance, azimuth, elevation, measure_velocity=False)
        for _ in range(40):
            graph.slot.publish(scenario.step(DT, 0.0))
            out.fill(0.0)
            graph.render(out)
            assert np.isfinite(out).all(), (_label, azimuth, elevation)
            assert np.max(np.abs(out)) <= 1.0 + 1e-6
        rms = float(np.sqrt(np.mean(out ** 2)))
        assert rms > 1e-6, f"preset {_label} produced near-silence"


def test_pointer_follows_the_manually_placed_object():
    """Placing the object hard left must actually put the sound on the left."""
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    controller = ManualTargetController()
    scenario = ManualScenario(controller)

    out = np.zeros((BLOCK, config.audio.channels))

    def settle():
        for _ in range(400):
            graph.slot.publish(scenario.step(DT, 0.0))
            out.fill(0.0)
            graph.render(out)
        return float(np.sum(out[:, 0] ** 2)), float(np.sum(out[:, 1] ** 2))

    controller.set_spherical(2.0, -90.0, 0.0, measure_velocity=False)
    left_energy, right_energy = settle()
    assert left_energy > right_energy, "the object was placed on the left"
    assert abs(graph.source.pointer_azimuth_deg + 90.0) < 3.0, \
        graph.source.pointer_azimuth_deg

    controller.set_spherical(2.0, 90.0, 0.0, measure_velocity=False)
    left_energy, right_energy = settle()
    assert right_energy > left_energy, "the object was placed on the right"
    assert abs(graph.source.pointer_azimuth_deg - 90.0) < 3.0, \
        graph.source.pointer_azimuth_deg


def test_dropout_then_recovery_is_audible_in_the_manual_path():
    """The grace period and the fade-back are testable without a camera."""
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    out = np.zeros((BLOCK, config.audio.channels))

    def run(blocks: int) -> float:
        level = 0.0
        for _ in range(blocks):
            graph.slot.publish(scenario.step(DT, 0.0))
            out.fill(0.0)
            graph.render(out)
            level = float(np.sqrt(np.mean(out ** 2)))
        return level

    present = run(500)
    assert present > 1e-5

    controller.set_dropout(True)
    lost = run(700)
    assert lost < present, "the source should have faded after the dropout"

    controller.set_dropout(False)
    recovered = run(500)
    assert recovered > lost, "the source should have come back"


def test_the_audio_graph_uses_one_burst_of_switches_for_a_preset_tour():
    """Walking the presets must count as target changes, not as a restarted source."""
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    controller = ManualTargetController()
    scenario = ManualScenario(controller)
    out = np.zeros((BLOCK, config.audio.channels))

    blocks = 0
    for _label, distance, azimuth, elevation in PRESETS.values():
        controller.set_spherical(distance, azimuth, elevation, measure_velocity=False)
        for _ in range(30):
            graph.slot.publish(scenario.step(DT, 0.0))
            out.fill(0.0)
            graph.render(out)
            blocks += 1

    assert graph.noise.samples_generated == blocks * BLOCK, (
        "the noise source was restarted during the preset tour"
    )


def test_offline_render_of_the_manual_path_is_deterministic():
    """Two identical runs must produce identical audio, or regressions are invisible."""
    def render():
        config = _config()
        graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
        graph.load(verbose=False)
        controller = ManualTargetController(speed_mps=2.0)
        controller.set_motion_mode(MotionMode.TO_FRO)
        scenario = ManualScenario(controller)
        out = np.zeros((BLOCK, config.audio.channels))
        peaks = []
        for index in range(400):
            graph.slot.publish(scenario.step(DT, index * DT))
            out.fill(0.0)
            graph.render(out)
            peaks.append(round(float(np.max(np.abs(out))), 9))
        return peaks

    assert render() == render()


# --------------------------------------------------------------------------- #
# CLI argument parsing
# --------------------------------------------------------------------------- #


def test_parse_position_accepts_both_notations():
    from run import _parse_position

    assert np.allclose(_parse_position("1,2,3"), [1.0, 2.0, 3.0])
    assert np.allclose(_parse_position(" 1 , 2 , 3 "), [1.0, 2.0, 3.0])
    assert np.allclose(_parse_position("-1,0,2.5"), [-1.0, 0.0, 2.5])

    # sph: gives distance, azimuth, elevation - the system's own convention.
    result = _parse_position("sph:2,90,0")
    assert np.allclose(result, [2.0, 0.0, 0.0], atol=1e-9), result
    result = _parse_position("sph:2,0,90")
    assert np.allclose(result, [0.0, 2.0, 0.0], atol=1e-9), result

    for bad in ("1,2", "a,b,c", "sph:1,2"):
        try:
            _parse_position(bad)
        except SystemExit:
            continue
        raise AssertionError(f"should have rejected {bad!r}")


# --------------------------------------------------------------------------- #
# The control panel
# --------------------------------------------------------------------------- #


def _panel_or_skip():
    """Return the panel module, or ``None`` when OpenCV is unavailable.

    Returning ``None`` rather than skipping keeps the suite runnable without pytest;
    the panel tests are vacuous without OpenCV, which is the same convention the
    HRTF tests use when the dataset is absent.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return None
    from soundvision.sim import panel
    return panel


def test_panel_slider_mapping_round_trips():
    """A slider value must survive the trip to metres and back."""
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    for position in ([0.0, 0.0, 2.0], [-3.0, 1.5, -0.5], [7.9, -7.9, 0.0],
                     [0.1, 0.0, 0.1]):
        values = panel._to_slider(np.array(position))
        assert all(0 <= v <= 2 * panel._slider_span_cm() for v in values), values
        restored = panel._from_slider(values)
        # Sliders are integers in centimetres, so the round trip is quantised.
        assert np.allclose(restored, position, atol=0.005 + 1e-9), \
            (position, restored)


def test_panel_renders_without_a_display():
    """The panel must be drawable headlessly, so the drawing code is testable.

    This is also the check that catches a drawing routine that raises on a degenerate
    state - a zero radius, an empty trail, or a position outside the view.
    """
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController(far_limit_m=8.0)
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    # Empty trail, object at the origin-adjacent default.
    image = panel.render(controller.snapshot(), None)
    assert image.ndim == 3 and image.shape[2] == 3
    background = int(image[0, 0].sum())
    assert int(image.sum()) != background * image.shape[0] * image.shape[1], \
        "the panel rendered blank"

    # Extreme positions, including outside the drawn range and straight up/down.
    for position in ([0.0, 0.0, 0.3], [0.0, 0.0, 50.0], [-40.0, 0.0, 0.0],
                     [0.0, 40.0, 0.0], [0.0, -40.0, 0.0], [0.0, 0.0, -40.0]):
        controller.set_position(position)
        image = panel.render(controller.snapshot(), ["extra status line"])
        assert image.shape == (panel.panel_height + 118, panel.panel_width * 2, 3)
        assert np.isfinite(image).all()

    # With a dropout and full occlusion, to exercise the warning colours.
    controller.set_dropout(True)
    controller.set_occlusion(1.0)
    image = panel.render(controller.snapshot(), None)
    assert image is not None


def test_panel_trail_accumulates_by_distance_not_by_frame():
    """A stationary object must not flush the history of where it has been."""
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController(far_limit_m=8.0)
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    for _ in range(50):
        panel.render(controller.snapshot(), None)
    assert len(panel._trail) == 1, \
        f"a stationary object produced {len(panel._trail)} trail points"

    controller.set_position([1.0, 0.0, 2.0])
    panel.render(controller.snapshot(), None)
    assert len(panel._trail) == 2

    # Tiny movements below the sampling threshold are not recorded.
    controller.set_position([1.001, 0.0, 2.0])
    panel.render(controller.snapshot(), None)
    assert len(panel._trail) == 2


class _StubCV2:
    """Stands in for OpenCV's ``waitKey`` so key handling can be tested.

    Injecting keys directly is the only way to test the key map without a display,
    and the key map is the main way a user drives this feature.
    """

    def __init__(self, keys):
        self._keys = list(keys)
        # Use the real module for the drawing calls; only waitKey is faked.
        import cv2
        self._real = cv2

    def waitKey(self, _delay=1):
        return self._keys.pop(0) if self._keys else 255

    def __getattr__(self, name):
        return getattr(self._real, name)


def _press(panel_module, panel, keys):
    """Send ``keys`` to the panel's key handler, with no window open."""
    original = panel_module._cv2
    panel_module._cv2 = lambda: _StubCV2(keys)
    try:
        for key in keys:
            panel.handle_keys(1)
    finally:
        panel_module._cv2 = original


def test_panel_keys_move_the_object():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)
    start = controller.position.copy()

    # w moves along the line of sight, which from straight ahead means +Z.
    _press(module, panel, [ord("w")])
    assert controller.position[2] > start[2] + 1e-6, controller.position
    assert abs(controller.position[0]) < 1e-9

    # s reverses it.
    before = controller.position.copy()
    _press(module, panel, [ord("s")])
    assert controller.position[2] < before[2]

    # d strafes to the listener's right (+X).
    before = controller.position.copy()
    _press(module, panel, [ord("d")])
    assert controller.position[0] > before[0]

    # a strafes left.
    before = controller.position.copy()
    _press(module, panel, [ord("a")])
    assert controller.position[0] < before[0]

    # r/f are absolute up and down in the head frame.
    before = controller.position.copy()
    _press(module, panel, [ord("r")])
    assert controller.position[1] > before[1]
    before = controller.position.copy()
    _press(module, panel, [ord("f")])
    assert controller.position[1] < before[1]


def test_panel_keys_step_the_nudge_size():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    _press(module, panel, [ord("]")])
    larger = panel.step_index
    _press(module, panel, [ord("]")])
    assert panel.step_index > larger

    # Must not run off either end of the list.
    _press(module, panel, [ord("]")] * 20)
    assert panel.step_index == len(module._STEPS) - 1
    _press(module, panel, [ord("[")] * 40)
    assert panel.step_index == 0

    # A bigger step must move further in one press.
    controller.set_spherical(2.0, 0.0, 0.0, measure_velocity=False)
    before = controller.position.copy()
    _press(module, panel, [ord("w")])
    small = abs(controller.position[2] - before[2])

    _press(module, panel, [ord("]")] * 20)   # largest step
    before = controller.position.copy()
    _press(module, panel, [ord("w")])
    large = abs(controller.position[2] - before[2])
    assert large > small, (small, large)


def test_panel_keys_apply_every_preset():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController(far_limit_m=12.0)
    panel = module.ControlPanel(controller, far_limit_m=12.0)

    for key, (label, distance, azimuth, elevation) in PRESETS.items():
        _press(module, panel, [ord(key)])
        snapshot = controller.snapshot()
        assert abs(snapshot.distance_m - distance) < 1e-6, (label, snapshot.distance_m)
        assert abs(snapshot.azimuth_deg - azimuth) < 1e-6, (label, snapshot.azimuth_deg)
        assert abs(snapshot.elevation_deg - elevation) < 1e-6, (label, snapshot.elevation_deg)


def test_panel_key_space_resets_and_m_promotes_motion():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    controller.set_position([3.0, 1.0, -2.0])
    _press(module, panel, [ord(" ")])
    assert np.allclose(controller.position, [0.0, 0.0, 2.0]), controller.position

    start = controller.motion_mode
    _press(module, panel, [ord("m")])
    assert controller.motion_mode is not start
    _press(module, panel, [ord("M")])
    assert controller.motion_mode is start, "shift-m must step back"


def test_panel_keys_control_occlusion_and_dropout():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    assert controller.occlusion == 0.0
    _press(module, panel, [ord("o")])
    first = controller.occlusion
    assert first > 0.0, "o must raise the occlusion"
    # Cycling all the way round must return to zero.
    for _ in range(len(module._OCCLUSION_STEPS) - 1):
        _press(module, panel, [ord("o")])
    assert abs(controller.occlusion) < 1e-9, controller.occlusion

    _press(module, panel, [ord("g")])
    assert controller.dropout
    _press(module, panel, [ord("g")])
    assert not controller.dropout


def test_panel_key_q_requests_quit():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    original = module._cv2
    module._cv2 = lambda: _StubCV2([ord("q")])
    try:
        assert panel.handle_keys(1) is False
        assert panel.quit_requested
    finally:
        module._cv2 = original


def test_panel_keys_adjust_speed_and_rate_within_limits():
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    _press(module, panel, [ord(".")] * 50)
    assert controller.speed_mps <= 8.0 + 1e-9
    assert controller.rate_deg_s <= 180.0 + 1e-9

    _press(module, panel, [ord(",")] * 80)
    assert controller.speed_mps >= 0.05 - 1e-9
    assert controller.rate_deg_s >= 2.0 - 1e-9


def test_panel_key_p_prints_a_usable_position(capsys=None):
    module = _panel_or_skip()
    if module is None:
        return
    controller = ManualTargetController()
    controller.set_position([1.25, -0.5, 3.0])
    panel = module.ControlPanel(controller, far_limit_m=8.0)

    _press(module, panel, [ord("p")])
    assert panel.status_lines
    assert "--at" in panel.status_lines[0]
    # The printed text must feed straight back into the CLI parser.
    from run import _parse_position
    text = panel.status_lines[0].replace("--at ", "").strip()
    assert np.allclose(_parse_position(text), [1.25, -0.5, 3.0], atol=0.005)
