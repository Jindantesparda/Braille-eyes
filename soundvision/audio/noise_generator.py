"""The one persistent white-noise source (spec section 10).

The requirement is blunt: **one** noise source, created once, never stopped or
restarted, whose *position* changes as the selected object changes.  Accidental
non-compliance is the obvious failure mode for this design (it is tempting to
"just regenerate" on a target switch), so this module makes it structurally
impossible:

* the generator owns its PRNG and filter state and there is no code path that
  reinitialises them once running;
* :meth:`NoiseGenerator.render` is called unconditionally on every audio block,
  before any target is consulted, so the noise stream advances at a constant
  rate regardless of what the vision system is doing;
* :attr:`NoiseGenerator.samples_generated` is a monotonic counter, and the test
  suite asserts that it advances by exactly one block per rendered block and is
  never reset across target switches (spec section 21).

The stream is therefore phase-continuous across every target change, and any
amplitude discontinuity would have to come from the gain stage - which is why
gain is smoothed in :mod:`soundvision.audio.spatial_source`, not here.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import signal as sps

from ..core.configuration import NoiseConfig
from .dsp import Biquad, db_to_lin, sanitize_scalar

__all__ = ["NoiseGenerator"]


#: Kellett's pink-noise filter: six one-pole sections plus a direct term.  Each
#: section is ``y[n] = a*y[n-1] + c*x[n]``, i.e. an lfilter with a single-pole
#: denominator, so the whole thing stays vectorised.
_PINK_SECTIONS: tuple[tuple[float, float], ...] = (
    (0.99886, 0.0555179),
    (0.99332, 0.0750759),
    (0.96900, 0.1538520),
    (0.86650, 0.3104856),
    (0.55000, 0.5329522),
    (-0.7616, -0.0168980),
)
_PINK_DIRECT = 0.5362
_PINK_NEXT = 0.115926
#: Empirically brings Kellett's output to roughly unit RMS.
_PINK_SCALE = 0.115

#: Brown noise: a leaky integrator on white noise, plus a high-pass to remove
#: the DC that integration inevitably accumulates.
_BROWN_LEAK = 0.995
_BROWN_SCALE = 4.2
_BROWN_DC_CUTOFF_HZ = 12.0


class NoiseGenerator:
    """Generates a continuous noise signal into a preallocated buffer.

    Parameters
    ----------
    sample_rate
        Sample rate in Hz.
    config
        The ``audio.noise`` configuration section.
    block_size
        Expected block size.  Only used to preallocate scratch; ``render``
        accepts any length up to this.
    """

    def __init__(self, sample_rate: float, config: NoiseConfig,
                 block_size: int = 256) -> None:
        self.sample_rate = float(sample_rate)
        self.config = config
        self.block_size = int(block_size)

        self._rng = np.random.default_rng(int(config.seed))
        self._color = config.color
        self._base_gain = db_to_lin(config.gain_db)

        #: Proof of continuity: increments once per rendered sample, never reset.
        self.samples_generated = 0
        self._running = False

        # -- scratch, all preallocated ------------------------------------- #
        n = self.block_size
        self._white = np.zeros(n, dtype=np.float64)
        self._work = np.zeros(n, dtype=np.float64)
        self._accum = np.zeros(n, dtype=np.float64)
        self._pink_state: list[np.ndarray] = []
        self._pink_last = 0.0
        if self._color == "pink":
            # lfilter state length is max(len(a), len(b)) - 1 = 1 per section.
            self._pink_state = [np.zeros(1, dtype=np.float64) for _ in _PINK_SECTIONS]
            self._pink_buffers = [np.zeros(n, dtype=np.float64) for _ in _PINK_SECTIONS]
        else:
            self._pink_buffers = []
        # The brown path's filter is always constructed, even when unused, so
        # that reset() has no conditional state to get wrong.
        self._brown_state = np.zeros(1, dtype=np.float64)
        self._brown_dc = Biquad(self.sample_rate)
        self._brown_dc.highpass(_BROWN_DC_CUTOFF_HZ, q=0.7071)

        # -- amplitude drift ------------------------------------------------- #
        #: A very slow random walk in dB, for a source that sounds alive without
        #: ever being consciously noticeable.  Off by default (drift_db = 0).
        self._drift_target = 0.0
        self._drift_current = 0.0
        self._drift_phase = 0.0

        self._dc_blocker = Biquad(self.sample_rate)
        self._dc_blocker.highpass(8.0, q=0.7071)
        self._dc_scratch = np.zeros(n, dtype=np.float64)

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        """Mark the generator as running.  Called once at graph construction.

        There is deliberately no matching ``stop``: the noise never stops
        (spec section 10).
        """
        self._running = True

    def reset(self) -> None:
        """Full reinitialisation.

        Exists only for tests and for an explicit user-requested restart.  It is
        never called from the audio path.
        """
        self._rng = np.random.default_rng(int(self.config.seed))
        self.samples_generated = 0
        for state in self._pink_state:
            state[:] = 0.0
        self._pink_last = 0.0
        if self._color == "brown":
            self._brown_state[:] = 0.0
            self._brown_dc.reset()
        self._dc_blocker.reset()
        self._drift_current = 0.0
        self._drift_target = 0.0

    # -- rendering ---------------------------------------------------------- #

    def render(self, out: np.ndarray) -> np.ndarray:
        """Fill ``out`` (mono, ``float64``) with the next block of noise.

        Never allocates for the white case; the pink and brown colours reuse
        preallocated scratch.  The generator's state advances by exactly
        ``len(out)`` samples every call, which is what makes the stream
        continuous across target changes.
        """
        n = out.shape[0]
        if n == 0:
            return out
        if n > self._white.shape[0]:
            # Only reachable if the device hands us a larger block than
            # configured; grow once rather than failing.
            self._resize(n)

        white = self._white[:n]
        self._rng.standard_normal(out=white)

        if self._color == "white":
            np.copyto(out, white)
        elif self._color == "pink":
            self._render_pink(white, out)
        else:
            self._render_brown(white, out)

        # Remove any DC the colouring introduced; a DC offset would bias the
        # HRTF convolution and waste headroom.
        blocker = self._dc_scratch[:n]
        self._dc_blocker.process(out, blocker)
        np.copyto(out, blocker)

        # Apply gain and slow amplitude drift.
        gain = self._base_gain * self._drift_gain(n)
        if gain != 1.0:
            np.multiply(out, gain, out=out)

        # Final belt-and-braces: a NaN anywhere upstream must not escape.
        if not np.isfinite(out).all():
            out[~np.isfinite(out)] = 0.0

        self.samples_generated += n
        return out

    def _render_pink(self, white: np.ndarray, out: np.ndarray) -> None:
        accum = self._accum[: white.shape[0]]
        accum[:] = 0.0
        for i, (pole, drive) in enumerate(_PINK_SECTIONS):
            buf = self._pink_buffers[i][: white.shape[0]]
            # y[n] = pole*y[n-1] + drive*x[n]  ->  lfilter(b=[drive], a=[1, -pole])
            y, self._pink_state[i] = sps.lfilter(
                [drive], [1.0, -pole], white, zi=self._pink_state[i]
            )
            np.copyto(buf, y)
            np.add(accum, buf, out=accum)
        # The final section is a pure gain, with no filtering.
        np.add(accum, white * _PINK_DIRECT, out=accum)
        np.add(accum, self._pink_last, out=accum)
        self._pink_last = float(white[-1]) * _PINK_NEXT
        np.multiply(accum, _PINK_SCALE, out=out)

    def _render_brown(self, white: np.ndarray, out: np.ndarray) -> None:
        y, self._brown_state = sps.lfilter(
            [1.0], [1.0, -_BROWN_LEAK], white, zi=self._brown_state
        )
        np.copyto(out, y)
        # The integrator boosts low frequencies enormously; scale before the
        # high-pass so the high-pass is not fighting a huge input.
        np.multiply(out, _BROWN_SCALE, out=out)

    def _drift_gain(self, n: int) -> float:
        """Slow amplitude wander in dB, converted to a linear multiplier."""
        depth = self.config.drift_db
        if depth <= 0.0:
            return 1.0
        period = max(0.1, self.config.drift_period_s)
        # Move the drift target once per period; smooth toward it in between.
        self._drift_phase += n / (period * self.sample_rate)
        if self._drift_phase >= 1.0:
            self._drift_phase -= 1.0
            self._drift_target = float(self._rng.uniform(-depth, depth))
        tau = max(1e-3, period * 0.5)
        a = 1.0 - math.exp(-n / (tau * self.sample_rate))
        self._drift_current += a * (self._drift_target - self._drift_current)
        return db_to_lin(sanitize_scalar(self._drift_current))

    def _resize(self, n: int) -> None:
        """Grow the scratch buffers.  Called at most a few times, never per block."""
        self._white = np.zeros(n, dtype=np.float64)
        self._work = np.zeros(n, dtype=np.float64)
        self._accum = np.zeros(n, dtype=np.float64)
        self._dc_scratch = np.zeros(n, dtype=np.float64)
        self._pink_buffers = [np.zeros(n, dtype=np.float64) for _ in _PINK_SECTIONS]
        self.block_size = n

    # -- introspection ------------------------------------------------------ #

    @property
    def color(self) -> str:
        return self._color

    @property
    def rms(self) -> float:
        """RMS of the most recently generated white block, for diagnostics."""
        return float(np.sqrt(np.mean(self._white ** 2)))
