"""Approaching / receding cues for a source with no pitch (spec section 14).

The problem
-----------
Conventional Doppler shifts the pitch of a source.  White noise has no pitch, so
that cue is unavailable: shifting noise spectrally does not read as "moving",
it reads as "filtered".  Three substitute cues are used instead, chosen because
each one is perceptually tied to motion without being annoying:

1. **Spectral brightness.**  A high-shelf is lifted when the object approaches and
   cut when it recedes.  This maps onto the physical fact that a moving source's
   spectrum is compressed or expanded, and it is the primary cue here.  The choice
   of a *shelf* over a sweeping low-pass matters: a low-pass has no neutral
   setting, so a stationary source would be permanently filtered and there would be
   no unambiguous audible reference for "not moving".  A shelf is exactly flat at
   rest, so stationary means *no effect at all* - which is also why this stage can
   skip its filter entirely in that case.
2. **Amplitude.**  Handled by the distance processor, since radial motion *is*
   distance change; this stage does not duplicate it.
3. **Temporal modulation.**  A shallow amplitude modulation whose *rate* rises
   with approach speed.  This is the substitute for the pitch cue, and it is
   deliberately treated as an accent: the depth defaults to 0.12, which is
   clearly audible on a moving source and effectively inaudible on a stationary
   one.

The design rule the specification sets is "avoid exaggerated effects that become
annoying", so every effect here:

* scales with speed and reaches full scale only at ``velocity_full_scale_mps``;
* fades smoothly to nothing as speed drops below ``am_speed_floor_mps``, so a
  stationary target is completely unmodulated and uncoloured;
* is bounded in both directions by configuration.

A deliberate omission: no attempt is made to distinguish "moving towards me from
the front" from "moving away behind me" in the spectral cue, because the HRTF
already carries the direction and the two cues would otherwise conflict.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.configuration import MotionConfig
from .dsp import Biquad, clamp, sanitize_scalar
from .smoothing import SmoothedParam

__all__ = ["MotionProcessor"]


class MotionProcessor:
    """Maps radial velocity onto brightness and a shallow modulation."""

    def __init__(self, config: MotionConfig, sample_rate: float,
                 block_size: int) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)

        #: Smoothed *normalised* velocity in [-1, +1]; -1 = full-speed approach.
        self._norm_velocity = SmoothedParam(sample_rate, config.smoothing_s, initial=0.0)
        #: Smoothed modulation rate in Hz.
        self._am_rate = SmoothedParam(sample_rate, config.smoothing_s,
                                      initial=config.am_rate_idle_hz)

        self._filter = Biquad(sample_rate)
        #: Corner frequency, clamped below Nyquist so the shelf design is valid.
        self._corner_hz = clamp(config.brightness_corner_hz,
                                50.0, sample_rate * 0.45)
        self._filter.highshelf(self._corner_hz, 0.0, slope=0.9)
        self._programmed_gain_db = 0.0

        self._scratch = np.zeros(block_size, dtype=np.float64)
        #: Modulation oscillator phase in [0, 1).
        self._am_phase = 0.0

        self.last_velocity_mps = 0.0
        self.last_norm_velocity = 0.0
        self.last_shelf_db = 0.0

    # -- control thread ----------------------------------------------------- #

    def set_velocity(self, radial_velocity_mps: float) -> None:
        """Update targets from the radial velocity.  Control thread.

        ``radial_velocity_mps`` is d(distance)/dt: **negative means approaching**.
        """
        v = sanitize_scalar(radial_velocity_mps, default=0.0)
        self.last_velocity_mps = v

        full_scale = max(1e-3, self.config.velocity_full_scale_mps)
        norm = clamp(v / full_scale, -1.0, 1.0)
        self.last_norm_velocity = norm
        self._norm_velocity.target = norm

        # Modulation rate rises with speed, regardless of sign: fast motion in
        # either direction is more urgent than slow motion.
        speed_norm = abs(norm)
        rate = self.config.am_rate_idle_hz + (
            self.config.am_rate_approach_hz - self.config.am_rate_idle_hz
        ) * speed_norm
        self._am_rate.target = rate

    def _brightness_gain_db(self, norm_velocity: float) -> float:
        """Shelf gain for a normalised velocity, in dB.

        ``norm_velocity = -1`` (full-speed approach) gives the full boost,
        ``0`` (stationary) gives **exactly 0 dB**, and ``+1`` (full-speed recede)
        gives the full cut.  A stationary source therefore passes through this
        stage bit-for-bit unchanged, which is what makes "not moving" a real,
        audible reference rather than an arbitrary mid-point.
        """
        return -self.config.brightness_range_db * clamp(norm_velocity, -1.0, 1.0)

    # -- audio thread ------------------------------------------------------- #

    def process(self, mono: np.ndarray) -> None:
        """Colour and modulate ``mono`` in place.  Audio thread."""
        n = mono.shape[0]
        if n == 0:
            return

        norm_velocity = self._norm_velocity.step(n)

        gain_db = self._brightness_gain_db(norm_velocity)
        # Skip the filter entirely when there is nothing to do, which is the case
        # for a stationary target and saves a biquad per block.
        if abs(gain_db) > 1e-3:
            if abs(gain_db - self._programmed_gain_db) > 0.01:
                self._filter.highshelf(self._corner_hz, gain_db, slope=0.9)
                self._programmed_gain_db = gain_db
                self.last_shelf_db = gain_db
            scratch = self._scratch[:n]
            self._filter.process(mono, scratch)
            np.copyto(mono, scratch)
        else:
            self._programmed_gain_db = 0.0
            self.last_shelf_db = 0.0

        # -- shallow amplitude modulation ------------------------------------ #
        speed = abs(norm_velocity)
        if self.config.am_depth > 0.0 and speed > 1e-6:
            # Fade the depth in with speed so a stationary source has none.
            depth = self.config.am_depth * speed
            rate = self._am_rate.step(n)
            # Advance the oscillator across the block with a per-sample phase
            # increment held constant within the block, which is inaudible at
            # these very low modulation rates.
            phase_inc = rate / self.sample_rate
            phases = np.arange(n, dtype=np.float64)
            np.multiply(phases, phase_inc, out=phases)
            np.add(phases, self._am_phase, out=phases)
            np.remainder(phases, 1.0, out=phases)
            envelope = 1.0 - depth * (0.5 - 0.5 * np.cos(2.0 * np.pi * phases))
            np.multiply(mono, envelope, out=mono)
            self._am_phase = float((self._am_phase + phase_inc * n) % 1.0)

    # -- introspection ------------------------------------------------------ #

    def describe(self) -> str:
        direction = "approaching" if self.last_norm_velocity < -0.02 else (
            "receding" if self.last_norm_velocity > 0.02 else "stationary")
        return (f"{direction:11s} v={self.last_velocity_mps:+5.2f}m/s "
                f"shelf{self.last_shelf_db:+5.1f}dB am{self._am_rate.value:4.1f}Hz")
