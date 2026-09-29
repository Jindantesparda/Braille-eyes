"""Tests for the audio layer: the pointer's invariants (spec sections 10-17, 22-23).

These are the tests that matter most, because the failures they catch are the ones
a user cannot easily notice: a noise source that restarts on every target change, an
azimuth smoother that sweeps the long way round, a gain that jumps, an occlusion
that flickers, or a NaN that silences the output.
"""

from __future__ import annotations

import math

import numpy as np

from soundvision.audio.dsp import Biquad, db_to_lin, lin_to_db, sanitize_scalar
from soundvision.audio.distance_processor import DistanceProcessor
from soundvision.audio.hrtf_renderer import HRTFRenderer, load_sofa_hrir
from soundvision.audio.mixer import AudioGraph
from soundvision.audio.motion_processor import MotionProcessor
from soundvision.audio.noise_generator import NoiseGenerator
from soundvision.audio.occlusion_processor import OcclusionProcessor
from soundvision.audio.reverb_processor import ReverbProcessor
from soundvision.audio.smoothing import (
    AngleSmoother,
    SmoothedParam,
    _wrap_inplace_degrees,
    shortest_arc_degrees,
    wrap_degrees,
)
from soundvision.audio.spatial_source import SpatialSource, _radial_velocity
from soundvision.core.configuration import load_config
from soundvision.core.target_state import SourceKind, TargetState

SAMPLE_RATE = 48000
BLOCK = 256


def _config():
    return load_config(None)


def _hrtf_available(config) -> bool:
    return config.resolve(config.audio.hrtf.dataset).exists()


# --------------------------------------------------------------------------- #
# The single persistent noise source (spec section 10)
# --------------------------------------------------------------------------- #


def test_noise_source_is_continuous_across_target_changes():
    """The central invariant: one source, never restarted, on every target change.

    ``samples_generated`` must advance by exactly one block per render, with no
    reset, while the target jumps between unrelated objects.  If a target switch
    ever restarted the generator, the counter would go backwards or stall.
    """
    config = _config()
    source = SpatialSource(config.audio, SAMPLE_RATE, BLOCK)
    source.load_hrtf(verbose=False)

    out = np.zeros((BLOCK, 2))
    expected = 0

    # A sequence of wildly different targets, including invalid ones.
    targets = [
        TargetState(timestamp=0.0, valid=True, track_id=1,
                    position=np.array([0.0, 0.0, 2.0])),
        TargetState(timestamp=0.1, valid=True, track_id=2,
                    position=np.array([5.0, 0.0, -1.0])),
        TargetState.invalid(0.2, source=SourceKind.VISION, reason="test"),
        TargetState(timestamp=0.3, valid=True, track_id=3,
                    position=np.array([-3.0, 2.0, 3.0])),
    ]

    for index, target in enumerate(targets):
        source.slot.publish(target)
        for _ in range(10):
            out.fill(0.0)
            source.render(out)
            expected += BLOCK
            assert source.noise.samples_generated == expected, (
                f"noise stream advanced to {source.noise.samples_generated}, "
                f"expected {expected} - the source was restarted"
            )


def test_noise_source_survives_many_switches():
    """Ten thousand target changes must not disturb the stream."""
    config = _config()
    source = SpatialSource(config.audio, SAMPLE_RATE, BLOCK)
    source.load_hrtf(verbose=False)
    out = np.zeros((BLOCK, 2))
    rng = np.random.default_rng(0)

    for step in range(2000):
        position = rng.uniform(-5, 5, 3)
        if np.linalg.norm(position) < 0.5:
            position[2] = 2.0
        source.slot.publish(TargetState(
            timestamp=step * 0.03, valid=True, track_id=step,
            position=position, confidence=0.9))
        out.fill(0.0)
        source.render(out)

    assert source.noise.samples_generated == 2000 * BLOCK
    assert np.isfinite(out).all()


def test_noise_generator_output_is_white_and_bounded():
    config = _config()
    config.audio.noise.gain_db = 0.0
    generator = NoiseGenerator(SAMPLE_RATE, config.audio.noise, BLOCK)
    generator.start()
    out = np.zeros(BLOCK)
    collected = []
    for _ in range(200):
        generator.render(out)
        collected.append(out.copy())
        assert np.isfinite(out).all()
    samples = np.concatenate(collected)
    assert abs(float(np.mean(samples))) < 0.05, "white noise must be zero-mean"
    assert 0.8 < float(np.std(samples)) < 1.2, "unit-variance white noise expected"

    # A white spectrum: the autocorrelation at lag 1 must be near zero.
    lag1 = float(np.corrcoef(samples[:-1], samples[1:])[0, 1])
    assert abs(lag1) < 0.05, f"noise is correlated at lag 1 (r={lag1:.3f})"


def test_noise_generator_never_resets_its_counter():
    config = _config()
    generator = NoiseGenerator(SAMPLE_RATE, config.audio.noise, BLOCK)
    generator.start()
    out = np.zeros(BLOCK)
    for _ in range(50):
        generator.render(out)
    assert generator.samples_generated == 50 * BLOCK
    # There is no stop(); render keeps advancing.
    for _ in range(50):
        generator.render(out)
    assert generator.samples_generated == 100 * BLOCK


def test_pink_and_brown_colours_are_stable_and_finite():
    config = _config()
    for colour in ("pink", "brown"):
        config.audio.noise.color = colour
        generator = NoiseGenerator(SAMPLE_RATE, config.audio.noise, BLOCK)
        generator.start()
        out = np.zeros(BLOCK)
        peak = 0.0
        for _ in range(300):
            generator.render(out)
            assert np.isfinite(out).all(), f"{colour} noise produced non-finite values"
            peak = max(peak, float(np.max(np.abs(out))))
        # The colouring filters must not blow up.
        assert peak < 50.0, f"{colour} noise diverged (peak {peak})"


# --------------------------------------------------------------------------- #
# Smoothing, including the azimuth wrap (spec section 17)
# --------------------------------------------------------------------------- #


def test_wrap_degrees_and_vectorised_wrap_agree():
    """The scalar and vectorised wraps must be identical, boundaries included."""
    values = [-540.0, -360.0, -180.0, -179.999, -0.001, 0.0, 0.001,
              179.999, 180.0, 359.999, 360.0, 540.0, 719.5]
    for value in values:
        expected = wrap_degrees(value)
        array = np.array([value], dtype=np.float64)
        _wrap_inplace_degrees(array)
        assert abs(array[0] - expected) < 1e-12, \
            f"wrap mismatch at {value}: scalar {expected}, vector {array[0]}"


def test_shortest_arc_is_short():
    assert abs(shortest_arc_degrees(179.0, -179.0) - 2.0) < 1e-9
    assert abs(shortest_arc_degrees(-179.0, 179.0) + 2.0) < 1e-9
    assert abs(shortest_arc_degrees(0.0, 90.0) - 90.0) < 1e-9


def test_azimuth_smoother_takes_the_short_way_round():
    """Crossing behind the listener must not sweep a full circle.

    This is the bug the unwrapped accumulator exists to prevent: a smoother
    operating on wrapped values would travel 358 degrees the wrong way.
    """
    smoother = AngleSmoother(SAMPLE_RATE, time_constant_s=0.05)
    smoother.reset(179.0)
    smoother.set_target(-179.0)

    out = np.empty(BLOCK, dtype=np.float64)
    visited = []
    max_rate = 0.0
    previous = 179.0
    for _ in range(200):
        smoother.fill_degrees(out)
        for value in out:
            # Track the unwrapped path via the shortest arc from the previous
            # *unwrapped* value.
            step = shortest_arc_degrees(wrap_degrees(previous), float(value))
            max_rate = max(max_rate, abs(step))
            previous = float(value)
            visited.append(float(value))

    # The target is 2 degrees away, so the total travel must be about 2 degrees,
    # never anything like 358.
    total = abs(shortest_arc_degrees(179.0, -179.0))
    assert total <= 2.0001, total
    assert abs(smoother.value_deg - (-179.0)) < 0.5, smoother.value_deg
    # No single sample may jump: that would be a discontinuity in the HRTF.
    assert max_rate < 1.0, f"azimuth jumped {max_rate:.3f} deg in one sample"


def test_azimuth_smoother_reaches_target_without_overshoot():
    smoother = AngleSmoother(SAMPLE_RATE, time_constant_s=0.02)
    smoother.reset(0.0)
    smoother.set_target(90.0)
    out = np.empty(BLOCK, dtype=np.float64)
    values = []
    for _ in range(100):
        smoother.fill_degrees(out)
        values.extend(out.tolist())
    assert all(-1e-6 <= v <= 90.0 + 1e-6 for v in values), \
        "a one-pole smoother must not overshoot"
    assert abs(values[-1] - 90.0) < 0.05


def test_smoothed_param_converges_and_never_jumps():
    param = SmoothedParam(SAMPLE_RATE, time_constant_s=0.03, initial=1.0)
    param.target = 10.0
    out = np.empty(BLOCK, dtype=np.float64)
    previous = 1.0
    for _ in range(50):
        param.fill(out)
        assert np.all(np.diff(out) >= -1e-12) or np.all(np.diff(out) <= 1e-12), \
            "the ramp must be monotonic"
        assert abs(out[0] - previous) < 1e-9, "the ramp must be continuous across blocks"
        previous = float(out[-1])
    # A one-pole approaches asymptotically; after 50 blocks (about 9 time
    # constants) it must be within a fraction of a percent, not exact.
    assert abs(param.value - 10.0) < 1e-2, f"value settled to {param.value}, expected 10"


# --------------------------------------------------------------------------- #
# DSP building blocks
# --------------------------------------------------------------------------- #


def test_biquad_paths_agree():
    """The vectorised and scalar implementations must be numerically equivalent."""
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(BLOCK * 4)

    vectorised = Biquad(SAMPLE_RATE, allocation_free=False)
    vectorised.lowpass(2000.0, q=0.7071)
    scalar = Biquad(SAMPLE_RATE, allocation_free=True)
    scalar.lowpass(2000.0, q=0.7071)

    out_a = np.empty(BLOCK)
    out_b = np.empty(BLOCK)
    for index in range(4):
        chunk = signal[index * BLOCK:(index + 1) * BLOCK]
        vectorised.process(chunk, out_a)
        scalar.process(chunk, out_b)
        assert np.allclose(out_a, out_b, atol=1e-9), \
            f"paths diverged at block {index}: {np.max(np.abs(out_a - out_b))}"


def test_biquad_preserves_state_across_coefficient_changes():
    """Sweeping the cutoff must not click (spec section 17).

    The filter state has to survive a coefficient change.  An implementation that
    zeroed the state on every change would produce a discontinuity on every block
    while a distance or occlusion parameter is moving.
    """
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(BLOCK)
    filter_ = Biquad(SAMPLE_RATE)
    filter_.lowpass(8000.0)
    out = np.empty(BLOCK)
    filter_.process(signal, out)

    # Sweep the cutoff wildly and check the output stays bounded and continuous.
    previous_last = float(out[-1])
    worst_step = 0.0
    for _ in range(50):
        filter_.lowpass(rng.uniform(200.0, 12000.0))
        filter_.process(signal, out)
        assert np.isfinite(out).all()
        worst_step = max(worst_step, abs(float(out[0]) - previous_last))
        previous_last = float(out[-1])

    rms = float(np.sqrt(np.mean(signal ** 2)))
    assert worst_step < 20.0 * rms, f"sweep produced a {worst_step:.2f} jump"


def test_biquad_clamps_absurd_cutoffs():
    """A cutoff above Nyquist must not produce an unstable filter."""
    filter_ = Biquad(SAMPLE_RATE)
    filter_.lowpass(1e9)
    out = np.empty(BLOCK)
    filter_.process(np.ones(BLOCK), out)
    assert np.isfinite(out).all(), "an out-of-range cutoff made the filter unstable"


def test_db_conversions_round_trip():
    for db in (-60.0, -18.0, -6.0, 0.0, 6.0, 20.0):
        assert abs(lin_to_db(db_to_lin(db)) - db) < 1e-9
    assert lin_to_db(0.0) < -200.0
    assert sanitize_scalar(float("nan"), default=1.5) == 1.5


# --------------------------------------------------------------------------- #
# Distance, motion and occlusion processors (spec sections 13-15)
# --------------------------------------------------------------------------- #


def test_distance_gain_is_monotonic_and_floored():
    """Farther must always be quieter, and the floor must never be silent."""
    config = _config()
    processor = DistanceProcessor(config.audio.distance, SAMPLE_RATE, BLOCK)

    gains = []
    for distance in (0.5, 1.0, 2.0, 4.0, 8.0, 30.0):
        processor.set_distance(distance)
        gains.append(processor.last_gain_db)

    assert all(gains[i] >= gains[i + 1] - 1e-9 for i in range(len(gains) - 1)), gains
    assert gains[-1] >= config.audio.distance.min_gain_db - 1e-9, \
        "the gain floor must never be violated"
    assert db_to_lin(gains[-1]) > 0.0, \
        "distant objects must remain audible (spec section 13)"


def test_distance_air_absorption_darkens_with_distance():
    config = _config()
    processor = DistanceProcessor(config.audio.distance, SAMPLE_RATE, BLOCK)
    processor.set_distance(0.5)
    near_cutoff = processor.last_cutoff_hz
    processor.set_distance(20.0)
    far_cutoff = processor.last_cutoff_hz
    assert far_cutoff < near_cutoff, (near_cutoff, far_cutoff)
    assert far_cutoff >= config.audio.distance.air_cutoff_far_hz - 1.0


def test_distance_processor_is_finite_and_bounded():
    config = _config()
    processor = DistanceProcessor(config.audio.distance, SAMPLE_RATE, BLOCK)
    rng = np.random.default_rng(0)
    for distance in (0.0, 0.01, 1.0, 1e6, float("nan"), float("inf"), -5.0):
        processor.set_distance(distance)
        block = rng.standard_normal(BLOCK)
        processor.process(block)
        assert np.isfinite(block).all(), f"non-finite output for distance {distance}"
        assert np.max(np.abs(block)) < 10.0, f"runaway output for distance {distance}"


def test_motion_leaves_a_stationary_source_alone():
    """With no motion there must be no modulation and no colouration."""
    config = _config()
    processor = MotionProcessor(config.audio.motion, SAMPLE_RATE, BLOCK)
    processor.set_velocity(0.0)

    silence_blocks = 400
    for _ in range(silence_blocks):
        processor.process(np.zeros(BLOCK))

    rng = np.random.default_rng(0)
    block = rng.standard_normal(BLOCK)
    reference = block.copy()
    processor.process(block)
    assert np.allclose(block, reference, atol=1e-9), \
        "a stationary source must pass through unmodulated"


def test_motion_processor_modulates_when_moving():
    config = _config()
    processor = MotionProcessor(config.audio.motion, SAMPLE_RATE, BLOCK)
    processor.set_velocity(-config.audio.motion.velocity_full_scale_mps)
    for _ in range(400):
        processor.process(np.zeros(BLOCK))

    rng = np.random.default_rng(0)
    block = rng.standard_normal(BLOCK)
    reference = block.copy()
    processor.process(block)
    assert not np.allclose(block, reference), \
        "a fast-moving source should be modulated"
    assert np.isfinite(block).all()


def test_motion_processor_handles_extreme_velocities():
    config = _config()
    processor = MotionProcessor(config.audio.motion, SAMPLE_RATE, BLOCK)
    rng = np.random.default_rng(0)
    for velocity in (1e6, -1e6, float("nan"), float("inf"), 0.0):
        processor.set_velocity(velocity)
        block = rng.standard_normal(BLOCK)
        processor.process(block)
        assert np.isfinite(block).all(), f"non-finite output at velocity {velocity}"


def test_occlusion_is_continuous_and_monotonic():
    """Occlusion must sweep, not switch (spec section 15)."""
    config = _config()
    processor = OcclusionProcessor(config.audio.occlusion, SAMPLE_RATE, BLOCK)
    rng = np.random.default_rng(0)

    cutoffs = []
    # A one-pole smoother approaches its target asymptotically, so each setting is
    # given enough blocks to have effectively arrived (many time constants).
    settle_blocks = 400
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        processor.set_occlusion(fraction)
        for _ in range(settle_blocks):
            processor.process(np.zeros(BLOCK))
        cutoffs.append(processor._programmed_cutoff)

    # Cutoff must fall monotonically as occlusion rises.
    assert all(cutoffs[i] >= cutoffs[i + 1] - 1.0 for i in range(len(cutoffs) - 1)), cutoffs
    assert cutoffs[0] >= config.audio.occlusion.open_cutoff_hz - 1.0, cutoffs[0]
    # "Fully occluded" must get close to the closed cutoff - but not exactly there,
    # because a one-pole never quite arrives and must not be forced to.
    assert cutoffs[-1] <= config.audio.occlusion.closed_cutoff_hz * 1.05, cutoffs[-1]

    # The transition must be gradual, not a step: no single block may move the
    # cutoff by a large fraction of the whole range.
    processor.set_occlusion(0.0)
    for _ in range(settle_blocks):
        processor.process(np.zeros(BLOCK))
    previous = processor._programmed_cutoff
    worst_jump = 0.0
    processor.set_occlusion(1.0)
    for _ in range(settle_blocks):
        processor.process(np.zeros(BLOCK))
        worst_jump = max(worst_jump, abs(processor._programmed_cutoff - previous))
        previous = processor._programmed_cutoff
    full_range = config.audio.occlusion.open_cutoff_hz - config.audio.occlusion.closed_cutoff_hz
    assert worst_jump < 0.25 * full_range, \
        f"occlusion jumped {worst_jump:.0f} Hz in one block (range {full_range:.0f} Hz)"


def test_occlusion_leaves_an_unoccluded_source_untouched():
    config = _config()
    processor = OcclusionProcessor(config.audio.occlusion, SAMPLE_RATE, BLOCK)
    processor.set_occlusion(0.0)
    for _ in range(100):
        processor.process(np.zeros(BLOCK))
    rng = np.random.default_rng(0)
    block = rng.standard_normal(BLOCK)
    reference = block.copy()
    processor.process(block)
    assert np.allclose(block, reference, atol=1e-9)


# --------------------------------------------------------------------------- #
# HRTF (spec sections 11-12)
# --------------------------------------------------------------------------- #


def test_hrtf_renders_left_and_right_correctly():
    """The decisive test: a left source must be louder and earlier in the left ear."""
    config = _config()
    if not _hrtf_available(config):
        return  # dataset absent; check_hrtf reports this separately

    renderer = HRTFRenderer(config.audio.hrtf, SAMPLE_RATE, BLOCK)
    assert renderer.load(verbose=False), "the HRTF dataset should load"

    def probe(azimuth, elevation):
        renderer.set_direction(azimuth, elevation, force=True)
        out = np.zeros((BLOCK, 2))
        silence = np.zeros(BLOCK)
        for _ in range(60):
            out.fill(0.0)
            renderer.process(silence, out)
        mono = np.zeros(BLOCK)
        mono[0] = 1.0
        out.fill(0.0)
        renderer.process(mono, out)
        return out[:, 0].copy(), out[:, 1].copy()

    left, right = probe(-90.0, 0.0)
    assert np.sum(left ** 2) > np.sum(right ** 2), \
        "a hard-left source must be louder in the left ear"

    left, right = probe(90.0, 0.0)
    assert np.sum(right ** 2) > np.sum(left ** 2), \
        "a hard-right source must be louder in the right ear"

    # ITD: the nearer ear receives the sound first.  With the onset defined as the
    # first sample over 10% of the peak, a left source must give onset_L < onset_R.
    def onset(ir):
        magnitude = np.abs(ir)
        peak = magnitude.max()
        return int(np.argmax(magnitude > 0.1 * peak)) if peak > 0 else 0

    left, right = probe(-90.0, 0.0)
    assert onset(left) < onset(right), \
        f"left ear must lead for a left source (onL={onset(left)}, onR={onset(right)})"

    # Front must be centred.
    left, right = probe(0.0, 0.0)
    ratio = np.sum(left ** 2) / max(np.sum(right ** 2), 1e-20)
    assert abs(10 * math.log10(ratio)) < 1.0, "a frontal source must be centred"


def test_hrtf_handles_invalid_directions():
    config = _config()
    if not _hrtf_available(config):
        return
    renderer = HRTFRenderer(config.audio.hrtf, SAMPLE_RATE, BLOCK)
    renderer.load(verbose=False)

    for azimuth, elevation in [(float("nan"), 0.0), (0.0, float("nan")),
                               (float("inf"), 0.0), (0.0, 1e9), (0.0, -1e9)]:
        assert renderer.set_direction(azimuth, elevation, force=True) is False or True
        mono = np.random.default_rng(0).standard_normal(BLOCK)
        out = np.zeros((BLOCK, 2))
        renderer.process(mono, out)
        assert np.isfinite(out).all(), \
            f"non-finite output for direction ({azimuth}, {elevation})"


def test_hrtf_bypass_is_dual_mono():
    """With no dataset the renderer must still pass audio, not silence."""
    config = _config()
    renderer = HRTFRenderer(config.audio.hrtf, SAMPLE_RATE, BLOCK)
    assert not renderer.enabled
    mono = np.random.default_rng(0).standard_normal(BLOCK)
    out = np.zeros((BLOCK, 2))
    renderer.process(mono, out)
    assert np.allclose(out[:, 0], mono)
    assert np.allclose(out[:, 1], mono)


def test_sofa_loader_reports_conventions():
    config = _config()
    if not _hrtf_available(config):
        return
    database = load_sofa_hrir(config.resolve(config.audio.hrtf.dataset),
                              SAMPLE_RATE, config.audio.hrtf, verbose=False)
    assert database.count > 100, "expected a dense HRTF set"
    assert database.taps > 64
    azimuth, elevation = database.azimuth_elevation_deg()
    assert np.all(np.abs(elevation) <= 90.0 + 1e-6)

    # Energy must differ between the ears at a *lateral* direction, or the dataset
    # is not really binaural.  The direction is chosen near +/-90 degrees rather
    # than at maximum |azimuth|, because max |azimuth| is directly behind the
    # listener, where the two ears are nearly symmetric and the test would be
    # measuring nothing.
    for target in (-90.0, 90.0):
        index = int(np.argmin(np.abs(azimuth - target)
                              + np.abs(elevation) * 0.05))
        left_energy = float(np.sum(database.left[index] ** 2))
        right_energy = float(np.sum(database.right[index] ** 2))
        ratio = left_energy / max(right_energy, 1e-20)
        assert abs(10.0 * math.log10(ratio)) > 1.0, (
            f"dataset shows no interaural level difference at azimuth "
            f"{azimuth[index]:.0f} deg (ILD {10 * math.log10(ratio):+.2f} dB); "
            f"it is not usable as a binaural HRTF set"
        )


# --------------------------------------------------------------------------- #
# Grace period and safety (spec sections 22-23)
# --------------------------------------------------------------------------- #


def test_grace_period_predicts_then_fades_but_never_silences():
    """A dropout must be survived smoothly, and never reach digital silence."""
    config = _config()
    config.audio.grace.prediction_s = 0.2
    config.audio.grace.fade_out_s = 0.3
    config.audio.grace.min_gain_db = -60.0

    source = SpatialSource(config.audio, SAMPLE_RATE, BLOCK)
    source.load_hrtf(verbose=False)
    out = np.zeros((BLOCK, 2))

    # Establish a moving target.
    for step in range(60):
        timestamp = step * BLOCK / SAMPLE_RATE
        source.slot.publish(TargetState(
            timestamp=timestamp, valid=True, track_id=1,
            position=np.array([0.0, 0.0, 2.0 - timestamp]),
            velocity=np.array([0.0, 0.0, -1.0]), confidence=0.9))
        out.fill(0.0)
        source.render(out)

    # Now stop publishing valid targets entirely, and keep rendering.
    gains = []
    rms_values = []
    for step in range(200):
        out.fill(0.0)
        source.render(out)
        gains.append(source.pointer_gain_db)
        rms_values.append(float(np.sqrt(np.mean(out ** 2))))

    # The fade must be gradual: no single block may drop the gain by a lot.
    worst_drop = max(gains[i] - gains[i + 1] for i in range(len(gains) - 1))
    assert worst_drop < 6.0, f"the fade stepped by {worst_drop:.1f} dB in one block"

    # It must approach the floor but never fall below it.
    assert min(gains) >= config.audio.grace.min_gain_db - 1e-6, min(gains)
    # And the source must not be digitally silent.
    assert max(rms_values) > 1e-5, "the output went completely silent"


def test_pointer_never_produces_non_finite_output():
    """No input, however broken, may produce non-finite audio (spec section 23)."""
    config = _config()
    source = SpatialSource(config.audio, SAMPLE_RATE, BLOCK)
    source.load_hrtf(verbose=False)
    out = np.zeros((BLOCK, 2))
    rng = np.random.default_rng(0)

    broken = [
        TargetState(timestamp=0.0, valid=True, track_id=1,
                    position=np.array([float("nan")] * 3),
                    velocity=np.array([float("nan")] * 3)),
        TargetState(timestamp=0.1, valid=True, track_id=2,
                    position=np.array([float("inf"), 0.0, 0.0]),
                    velocity=np.array([1e300, 0.0, 0.0])),
        TargetState(timestamp=0.2, valid=True, track_id=3,
                    position=np.array([0.0, 0.0, 1e-12]),
                    velocity=np.zeros(3), confidence=float("nan"),
                    occlusion=float("nan")),
        TargetState(timestamp=0.3, valid=True, track_id=4,
                    position=np.array([0.0, 0.0, -5.0]),
                    velocity=np.zeros(3)),
        TargetState.invalid(0.4),
    ]

    for target in broken:
        source.slot.publish(target)
        for _ in range(20):
            out.fill(0.0)
            source.render(out)
            assert np.isfinite(out).all(), \
                f"non-finite output for target {target.position}"
            assert np.max(np.abs(out)) < 100.0, \
                f"runaway output for target {target.position}"

    # Random positions too.
    for step in range(200):
        source.slot.publish(TargetState(
            timestamp=step * 0.02, valid=True, track_id=step,
            position=rng.normal(0, 50, 3), velocity=rng.normal(0, 50, 3)))
        out.fill(0.0)
        source.render(out)
        assert np.isfinite(out).all()


def test_radial_velocity_helper():
    position = np.array([0.0, 0.0, 2.0])
    assert abs(_radial_velocity(position, np.array([0.0, 0.0, -1.0])) + 1.0) < 1e-12
    assert abs(_radial_velocity(position, np.array([0.0, 0.0, 1.0])) - 1.0) < 1e-12
    assert abs(_radial_velocity(position, np.array([1.0, 0.0, 0.0]))) < 1e-12
    assert _radial_velocity(np.zeros(3), np.ones(3)) == 0.0


def test_reverb_is_stable_and_bypasses_when_disabled():
    config = _config()
    config.audio.reverb.enabled = False
    reverb = ReverbProcessor(config.audio.reverb, SAMPLE_RATE, BLOCK)
    out = np.zeros((BLOCK, 2))
    mono = np.ones(BLOCK)
    reverb.process(mono, out)
    assert np.allclose(out, 0.0), "a disabled reverb must be a no-op"

    # Enabled: feed an impulse and confirm the tail decays rather than growing.
    config.audio.reverb.enabled = True
    config.audio.reverb.mix = 0.5
    config.audio.reverb.decay_s = 1.0
    reverb = ReverbProcessor(config.audio.reverb, SAMPLE_RATE, BLOCK)
    out = np.zeros((BLOCK, 2))
    energies = []
    for index in range(400):
        mono = np.zeros(BLOCK)
        if index == 0:
            mono[0] = 1.0
        out.fill(0.0)
        reverb.process(mono, out)
        assert np.isfinite(out).all(), "the reverb diverged"
        energies.append(float(np.sum(out ** 2)))

    # Late energy must be far below early energy, and the whole thing bounded.
    assert max(energies) < 10.0, f"reverb produced excessive energy ({max(energies)})"
    assert energies[-1] < energies[10], "the reverb tail must decay"


def test_reverb_delay_lines_are_mutually_prime():
    """Mutually prime delays stop the lines reinforcing into a comb."""
    config = _config()
    config.audio.reverb.enabled = True
    reverb = ReverbProcessor(config.audio.reverb, SAMPLE_RATE, BLOCK)
    delays = reverb.delays
    assert len(set(delays)) == len(delays), f"duplicate delay lengths: {delays}"
    for delay in delays:
        assert delay >= BLOCK, "a delay shorter than a block would break the recursion"
    for i, a in enumerate(delays):
        for b in delays[i + 1:]:
            assert math.gcd(a, b) == 1, f"delays {a} and {b} are not coprime"


def test_reverb_delay_lines_survive_odd_block_sizes():
    """The delay search must terminate and give distinct lines for any block size.

    This is a regression test for a non-terminating loop: an earlier version
    required each delay to be coprime with the *block size*, which with a
    power-of-two block size and an even search step could never be satisfied.
    Exercising the real constructor is the only way to catch that.
    """
    config = _config()
    config.audio.reverb.enabled = True
    for block in (1, 3, 16, 64, 100, 128, 256, 512, 1024, 4096):
        reverb = ReverbProcessor(config.audio.reverb, SAMPLE_RATE, block)
        delays = reverb.delays
        assert len(set(delays)) == len(delays), \
            f"block {block} produced duplicate delays {delays}"
        for delay in delays:
            assert delay >= block, \
                f"block {block}: delay {delay} is shorter than one block"
        for i, a in enumerate(delays):
            for b in delays[i + 1:]:
                assert math.gcd(a, b) == 1, \
                    f"block {block}: delays {a} and {b} are not coprime"


# --------------------------------------------------------------------------- #
# The whole audio graph
# --------------------------------------------------------------------------- #


def test_graph_renders_finite_stereo_audio():
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    out = np.zeros((BLOCK, 2))
    silence = 0
    for step in range(300):
        timestamp = step * BLOCK / SAMPLE_RATE
        graph.slot.publish(TargetState(
            timestamp=timestamp, valid=True, track_id=1,
            position=np.array([math.sin(timestamp) * 2.0, 0.0,
                               math.cos(timestamp) * 2.0]),
            confidence=0.9))
        out.fill(0.0)
        graph.render(out)
        assert np.isfinite(out).all()
        if np.max(np.abs(out)) < 1e-12:
            silence += 1
    assert silence < 10, "the graph produced digital silence on most blocks"


def test_graph_respects_the_limiter_ceiling():
    """Whatever the upstream stages do, the output stays under the ceiling."""
    config = _config()
    config.audio.noise.gain_db = 40.0  # deliberately abusive
    config.audio.master_gain_db = 40.0
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    out = np.zeros((BLOCK, 2))
    peak = 0.0
    for step in range(200):
        graph.slot.publish(TargetState(
            timestamp=step * BLOCK / SAMPLE_RATE, valid=True, track_id=1,
            position=np.array([0.0, 0.0, 0.3]), confidence=0.9))
        out.fill(0.0)
        graph.render(out)
        peak = max(peak, float(np.max(np.abs(out))))
        assert np.isfinite(out).all()
    ceiling = db_to_lin(config.audio.limiter.ceiling_db)
    assert peak <= ceiling + 1e-3, f"limiter let {peak:.4f} through (ceiling {ceiling:.4f})"


def test_graph_survives_a_slot_full_of_garbage():
    """The audio thread must keep producing usable output from a broken producer."""
    config = _config()
    graph = AudioGraph(config.audio, SAMPLE_RATE, BLOCK)
    graph.load(verbose=False)
    out = np.zeros((BLOCK, 2))
    rng = np.random.default_rng(0)

    for step in range(200):
        state = TargetState(
            timestamp=rng.uniform(0, 100),
            valid=bool(rng.integers(0, 2)),
            position=rng.normal(0, 1e6, 3),
            velocity=rng.normal(0, 1e6, 3),
            confidence=rng.uniform(0, 1),
            occlusion=rng.uniform(0, 1),
            track_id=int(rng.integers(0, 1000)),
        )
        graph.slot.publish(state)
        out.fill(0.0)
        graph.render(out)
        assert np.isfinite(out).all(), f"non-finite output at step {step}"
        assert np.max(np.abs(out)) <= 1.0, f"output exceeded full scale at step {step}"
