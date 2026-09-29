"""The single continuous auditory pointer (spec sections 10-17, 22, 23).

This module is where the system's central promise is kept:

    The final system should behave like a single continuous auditory pointer
    attached to the nearest physical object.

Everything upstream decides *where* the pointer should point.  This module owns
the pointer itself, and it is deliberately the only place that does, so the
invariants are checkable in one place:

1. **Exactly one noise source.**  :meth:`SpatialSource.render` calls the
   generator unconditionally, before it looks at the target at all.  There is no
   code path that creates, stops, or restarts a source.  The generator's
   monotonically increasing sample counter proves it.

2. **The pointer moves; it does not jump.**  Azimuth, elevation, distance and
   gain are all smoothed by :mod:`soundvision.audio.smoothing`.  Azimuth uses the
   shortest arc, so crossing behind the listener is a small move, not a
   full-circle sweep.

3. **Loss of the target is graceful.**  Position is extrapolated from the last
   known velocity for ``grace.prediction_s``; only then does the source fade to
   ``grace.min_gain_db`` over ``grace.fade_out_s``.  It never cuts abruptly, and
   it never becomes completely silent - a navigation aid that stops pointing is
   worse than one that points imprecisely.

4. **Invalid input cannot produce extreme output.**  Every value crossing in is
   clamped; every derived value is finite-checked.  A NaN anywhere upstream
   degrades the output to silence rather than to noise or a lurch.

Signal chain
------------
::

    NoiseGenerator                     (one source, always running)
        |
    MotionProcessor      brightness + shallow AM      <- radial velocity
        |
    DistanceProcessor    air-absorption LP + gain     <- distance
        |
    OcclusionProcessor   LP + resonance + gain        <- occlusion scalar
        |
    Pointer gain         fade / switch dip / master
        |
    HRTFRenderer         mono -> binaural             <- azimuth, elevation
        |
    stereo out

Why the mono stages run *before* the HRTF
-----------------------------------------
The specification's block diagram shows HRTF first and the motion/distance/
occlusion DSP afterwards.  Here the three spectral stages are applied to the
mono source *before* spatialization, and that is not a shortcut: those stages
apply an **identical** filter and gain to both ears, and convolution is linear
and commutative, so

    HRTF(LP(x))  ==  LP(HRTF(x))

gives the same result either way.  Doing it first means one filter chain per
block instead of two, which halves their cost.  The reverb is the one stage that
must run *after* the HRTF, because it needs the binaural signal to build a
decorrelated stereo tail - and it does.

The chain is otherwise faithful to the specification's order.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..core.configuration import AudioConfig
from ..core.target_state import (
    TargetState,
    TargetStateSlot,
    sanitize_vector,
    spherical_from_cartesian,
)
from .distance_processor import DistanceProcessor
from .hrtf_renderer import HRTFRenderer
from .motion_processor import MotionProcessor
from .noise_generator import NoiseGenerator
from .occlusion_processor import OcclusionProcessor
from .smoothing import AngleSmoother, SmoothedParam, clamp

__all__ = ["SpatialSource"]

#: Largest elevation magnitude the system will produce, in degrees.
MAX_ELEVATION_DEG = 90.0


def _radial_velocity(position: np.ndarray, velocity: np.ndarray) -> float:
    """Rate of change of distance, m/s.  Negative = approaching.

    The projection of velocity onto the unit line-of-sight vector.  This is the
    correct instantaneous definition: the rate at which the *distance* changes,
    not the speed at which the object moves.  A source crossing in front of the
    listener at 2 m/s has a radial velocity near zero, which is exactly right -
    it is neither approaching nor receding, only its azimuth is changing.
    """
    distance = float(np.linalg.norm(position))
    if distance <= 1e-9:
        return 0.0
    los = position / distance
    value = float(np.dot(velocity, los))
    return value if math.isfinite(value) else 0.0


class SpatialSource:
    """One continuous white-noise source, spatialized by HRTF.

    Threading
    ---------
    :meth:`render` is the audio callback and is the only method that runs on the
    audio thread.  :meth:`load_hrtf` and :meth:`set_environment` are setup-time
    operations.  Target state arrives through a
    :class:`~soundvision.core.target_state.TargetStateSlot`, read inside
    :meth:`render`; nothing else is shared.
    """

    def __init__(self, config: AudioConfig, sample_rate: float,
                 block_size: int, slot: Optional[TargetStateSlot] = None) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)
        self.block_period_s = self.block_size / self.sample_rate

        self.slot = slot if slot is not None else TargetStateSlot()

        # -- the one source ------------------------------------------------- #
        self.noise = NoiseGenerator(sample_rate, config.noise, block_size)
        self.noise.start()

        # -- spectral stages ------------------------------------------------- #
        self.motion = MotionProcessor(config.motion, sample_rate, block_size)
        self.distance = DistanceProcessor(config.distance, sample_rate, block_size)
        self.occlusion = OcclusionProcessor(config.occlusion, sample_rate, block_size)

        # -- spatialization -------------------------------------------------- #
        self.hrtf = HRTFRenderer(config.hrtf, sample_rate, block_size)

        # -- pointer smoothing ---------------------------------------------- #
        spatial = config.spatial
        tau = lambda ms: max(spatial.min_smoothing_ms, min(spatial.max_smoothing_ms, ms)) * 1e-3  # noqa: E731
        self._azimuth = AngleSmoother(sample_rate, tau(spatial.azimuth_smoothing_ms))
        self._elevation = AngleSmoother(sample_rate, tau(spatial.elevation_smoothing_ms))
        self._distance_sm = SmoothedParam(sample_rate, tau(spatial.distance_smoothing_ms), 1.0)
        #: Pointer gain in dB: master + grace fade + switch dip all folded in.
        self._pointer_db = SmoothedParam(sample_rate, tau(config.grace.fade_in_s / 3.0),
                                         config.grace.min_gain_db)
        self._master_db = float(config.master_gain_db)

        # -- target bookkeeping (audio thread) ------------------------------ #
        self._generation_seen = -1
        self._audio_time_s = 0.0
        self._last_valid_time = -1e9
        self._ever_had_target = False
        self._last_pos = np.zeros(3, dtype=np.float64)
        self._last_vel = np.zeros(3, dtype=np.float64)
        self._last_track_id = -1
        self._last_confidence = 0.0
        self._last_class_id = -1
        self._target_valid_now = False
        self._target_predicted = False

        # -- switch transition ---------------------------------------------- #
        self._switch_len = max(1, int(round(spatial.switch_transition_ms * 1e-3 * sample_rate)))
        t = np.linspace(0.0, 1.0, self._switch_len, endpoint=True)
        # A raised-cosine bell: exactly 0 dB at both ends, so starting or ending a
        # transition is itself continuous.
        self._switch_env_db = (spatial.switch_gain_dip_db
                               * (0.5 - 0.5 * np.cos(2.0 * np.pi * t))).astype(np.float64)
        self._switch_pos = self._switch_len  # start idle

        # -- buffers --------------------------------------------------------- #
        self._mono = np.zeros(block_size, dtype=np.float64)
        self._fade_ramp = np.empty(block_size, dtype=np.float64)
        #: Per-sample smoothed direction.  The angle smoothers write here and the
        #: last sample drives the HRTF; preallocated so the audio thread never
        #: allocates for this.
        self._buf_az = np.empty(block_size, dtype=np.float64)
        self._buf_el = np.empty(block_size, dtype=np.float64)

        # -- observed state, for diagnostics / tests ------------------------- #
        self.pointer_azimuth_deg = 0.0
        self.pointer_elevation_deg = 0.0
        self.pointer_distance_m = 1.0
        self.pointer_gain_db = config.grace.min_gain_db
        self.switch_count = 0
        self.prediction_frames = 0

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def load_hrtf(self, path: Optional[str] = None, *, verbose: bool = True) -> bool:
        """Load the HRTF dataset.  Returns True if spatialization is active."""
        return self.hrtf.load(path, verbose=verbose)

    def prepare(self, sample_rate: float, block_size: int) -> None:
        """Satisfy the audio-graph protocol; all buffers are built in ``__init__``."""
        if int(block_size) != self.block_size or float(sample_rate) != self.sample_rate:
            raise ValueError(
                "SpatialSource was built for "
                f"{self.sample_rate:.0f} Hz / {self.block_size} samples but the "
                f"device wants {sample_rate:.0f} Hz / {block_size} samples. Build "
                f"the source after the output device has been negotiated."
            )

    # ------------------------------------------------------------------ #
    # Audio thread
    # ------------------------------------------------------------------ #

    def render(self, out: np.ndarray) -> None:
        """Render one block of the pointer into ``out`` (``block, 2``).

        Audio thread.  Order is fixed and matters:

        1. generate noise (unconditionally - the source is always running);
        2. consume target state and update smoothing targets;
        3. resolve whether a target is currently valid (prediction / fade);
        4. run the spectral stages;
        5. spatialize;
        6. apply the pointer gain.
        """
        n = out.shape[0]
        mono = self._mono[:n]

        # -- 1. the noise source, always ------------------------------------- #
        self.noise.render(mono)

        # -- 2. consume new target state ------------------------------------- #
        self._consume_target_state()

        # -- 3. validity, prediction and fade --------------------------------- #
        valid, predicted = self._resolve_target_validity()

        # -- 4. spectral stages ---------------------------------------------- #
        self.motion.process(mono)
        self.distance.process(mono)
        self.occlusion.process(mono)

        # -- 5. spatialize --------------------------------------------------- #
        # The smoothers write a per-sample direction; the value at the end of the
        # block is what drives the HRTF.  Driven at audio rate rather than at the
        # vision rate, which is what makes the pointer glide instead of stepping.
        az_buf = self._buf_az[:n]
        el_buf = self._buf_el[:n]
        self._azimuth.fill_degrees(az_buf)
        self._elevation.fill_degrees(el_buf)
        azimuth_now = float(az_buf[-1]) if n else 0.0
        elevation_now = float(el_buf[-1]) if n else 0.0
        self._distance_sm.step(n)
        # Drive the HRTF with the smoothed direction.  The renderer's own update
        # threshold stops redundant interpolation work, and its crossfade keeps
        # the transition click-free.
        self.hrtf.set_direction(azimuth_now, elevation_now)
        self.hrtf.process(mono, out)

        # -- 6. pointer gain ------------------------------------------------- #
        self._apply_pointer_gain(out, n)

        # -- telemetry ------------------------------------------------------- #
        self.pointer_azimuth_deg = azimuth_now
        self.pointer_elevation_deg = elevation_now
        self.pointer_distance_m = self._distance_sm.value
        self.pointer_gain_db = self._pointer_db.value + self._master_db
        self._audio_time_s += n / self.sample_rate

    # -- target state ----------------------------------------------------- #

    def _consume_target_state(self) -> None:
        """Read the newest target state and update the smoothing targets."""
        generation = self.slot.generation
        if generation == self._generation_seen:
            return
        self._generation_seen = generation
        state = self.slot.read()
        if state is None:
            return

        if state.valid:
            self._accept_observation(state)
        else:
            # An explicit "no target" from the vision side.  Validity is decided
            # by _resolve_target_validity, which also handles the case where no
            # state arrives at all.
            self._target_valid_now = False

    def _accept_observation(self, state: TargetState) -> None:
        """Fold a valid observation into the smoothing targets."""
        position = sanitize_vector(state.position)
        velocity = sanitize_vector(state.velocity)

        # A track change means a different physical object is now the target
        # (spec section 9): the pointer is travelling to a new place, so the
        # transition gets its own envelope rather than a plain smoothed move.
        if self._ever_had_target and state.track_id != self._last_track_id:
            self._switch_pos = 0
            self.switch_count += 1

        self._last_pos[:] = position
        self._last_vel[:] = velocity
        self._last_track_id = state.track_id
        self._last_confidence = state.confidence
        self._last_class_id = state.class_id
        self._last_valid_time = self._audio_time_s
        self._ever_had_target = True
        self._target_valid_now = True
        self._target_predicted = state.predicted

        self._prime_from_position(position, velocity)
        self.occlusion.set_occlusion(state.occlusion)
        self.motion.set_velocity(_radial_velocity(position, velocity))

    def _prime_from_position(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """Point the smoothers at an observed position."""
        distance, azimuth, elevation = spherical_from_cartesian(*position)
        if not math.isfinite(distance) or distance <= 1e-9:
            # Degenerate measurement: keep the previous direction rather than
            # snapping to the origin, which would be a loud phantom at the ear.
            return
        self._distance_sm.target = distance
        self._azimuth.set_target(azimuth)
        self._elevation.set_target(clamp(elevation, -MAX_ELEVATION_DEG, MAX_ELEVATION_DEG))
        self.distance.set_distance(distance)

    def _resolve_target_validity(self) -> tuple[bool, bool]:
        """Decide whether a target is being pointed at this block.

        Returns ``(valid, predicted)`` and is the single place that updates
        ``_target_valid_now``, so the gain stage can rely on it.

        During the grace period the last known velocity is used to keep the
        pointer moving along the object's track (spec section 22), so a brief
        detection dropout does not make the sound freeze in place - which would
        be a strong and misleading cue in itself.
        """
        grace = self.config.grace
        if not self._ever_had_target:
            self._target_valid_now = False
            self._target_predicted = False
            self._pointer_db.set_time_constant(max(1e-3, grace.fade_in_s / 3.0))
            self._pointer_db.target = grace.min_gain_db
            return False, False

        age = self._audio_time_s - self._last_valid_time
        if age <= grace.prediction_s:
            self._target_valid_now = True
            if age > 0.0:
                # Between observations: extrapolate from the last known motion.
                self.prediction_frames += 1
                self._target_predicted = True
                speed = float(np.linalg.norm(self._last_vel))
                limit = grace.max_prediction_speed_mps
                velocity = self._last_vel
                if speed > limit > 0.0:
                    velocity = self._last_vel * (limit / speed)
                predicted_pos = sanitize_vector(
                    self._last_pos + velocity * min(age, grace.prediction_s)
                )
                self._prime_from_position(predicted_pos, velocity)
            self._pointer_db.set_time_constant(max(1e-3, grace.fade_in_s / 3.0))
            self._pointer_db.target = 0.0
            return True, self._target_predicted

        # Grace expired: fade out over fade_out_s, never to complete silence.
        self._target_valid_now = False
        self._target_predicted = False
        self._pointer_db.set_time_constant(max(1e-3, grace.fade_out_s / 3.0))
        self._pointer_db.target = grace.min_gain_db
        return False, False

    # -- gain ------------------------------------------------------------- #

    def _apply_pointer_gain(self, out: np.ndarray, n: int) -> None:
        """Apply master gain, grace fade and the target-switch dip.

        The time constant is owned by :meth:`_resolve_target_validity`; this
        method only realises the ramp, so the fade-in and fade-out durations
        cannot fight over the same smoother.
        """
        ramp = self._fade_ramp[:n]
        self._pointer_db.fill(ramp)
        if self._master_db != 0.0:
            np.add(ramp, self._master_db, out=ramp)

        # Fold in the switch envelope, if one is in progress.
        if self._switch_pos < self._switch_len:
            take = min(n, self._switch_len - self._switch_pos)
            ramp[:take] += self._switch_env_db[self._switch_pos:self._switch_pos + take]
            self._switch_pos += take

        np.power(10.0, ramp / 20.0, out=ramp)
        np.multiply(out, ramp[:, None], out=out)

    # -- introspection ----------------------------------------------------- #

    def describe(self) -> str:
        az, el = self.pointer_azimuth_deg, self.pointer_elevation_deg
        return (f"az{az:+7.1f} el{el:+6.1f} {self.distance.describe()} "
                f"{self.motion.describe()} | occl {self.occlusion.describe()}")

    @property
    def target_present(self) -> bool:
        return self._target_valid_now
