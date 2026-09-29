"""Occlusion DSP (spec section 15).

The requirement that matters most here is **continuity**:

    The effect should be continuous rather than binary.

A binary gate ("occluded / not occluded") is both perceptually wrong - real
occlusion is a matter of degree as a barrier moves across the line of sight - and
actively harmful in a navigation aid, because it makes the sound flicker as the
occlusion estimate crosses a threshold.  So the vision side produces a scalar
occlusion value in ``[0, 1]`` and this stage maps it continuously onto:

* a low-pass cutoff sweeping from ``open_cutoff_hz`` to ``closed_cutoff_hz``,
  which is the dominant perceptual effect of a barrier;
* an attenuation of at most ``max_attenuation_db``;
* a small resonant peak, which makes partial occlusion sound like something is
  *in the way* rather than like someone turning a volume knob down.

The resonance is the detail that makes this read as occlusion rather than as
distance: an occluded source is not merely quieter and duller, it acquires a
colouration.  Without it, occlusion and distance are indistinguishable to the
listener.
"""

from __future__ import annotations

import numpy as np

from ..core.configuration import AudioOcclusionConfig
from .dsp import Biquad, clamp, sanitize_scalar
from .smoothing import SmoothedParam

__all__ = ["OcclusionProcessor"]


class OcclusionProcessor:
    """Continuous low-pass, colouration and attenuation from an occlusion scalar."""

    def __init__(self, config: AudioOcclusionConfig, sample_rate: float,
                 block_size: int) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)

        tau = max(1e-3, config.smoothing_ms * 1e-3)
        #: Smoothed occlusion in [0, 1].
        self._amount = SmoothedParam(sample_rate, tau, initial=0.0)
        #: Smoothed attenuation in dB.
        self._gain_db = SmoothedParam(sample_rate, tau, initial=0.0)

        self._filter = Biquad(sample_rate)
        self._filter.lowpass(config.open_cutoff_hz, q=0.7071)
        self._programmed_cutoff = config.open_cutoff_hz

        self._resonance = Biquad(sample_rate)
        self._resonance.peaking(config.resonance_hz, 0.0, config.resonance_q)
        self._programmed_resonance_db = 0.0

        self._scratch = np.zeros(block_size, dtype=np.float64)
        self._gain_ramp = np.empty(block_size, dtype=np.float64)

        self.last_amount = 0.0
        self.last_cutoff_hz = config.open_cutoff_hz
        self.last_gain_db = 0.0
        self.enabled = bool(config.enabled)

    # -- control thread ----------------------------------------------------- #

    def set_occlusion(self, amount: float) -> None:
        """Set the occlusion scalar (0 = clear, 1 = fully blocked).

        Control thread.  Values outside the range, or non-finite values, are
        clamped rather than rejected: an unknown occlusion is treated as "no
        occlusion", because erroneously muffling a clear target is worse for a
        navigation aid than occasionally failing to muffle one.
        """
        if not self.enabled:
            return
        a = clamp(sanitize_scalar(amount, default=0.0), 0.0, 1.0)
        self.last_amount = a
        self._amount.target = a

        self.last_cutoff_hz = self._cutoff_for(a)
        self.last_gain_db = self.config.max_attenuation_db * a
        self._gain_db.target = self.last_gain_db

    def _cutoff_for(self, amount: float) -> float:
        """Geometric (perceptually even) sweep from open to closed."""
        open_hz = self.config.open_cutoff_hz
        closed_hz = self.config.closed_cutoff_hz
        return open_hz * (closed_hz / open_hz) ** amount

    # -- audio thread ------------------------------------------------------- #

    def process(self, mono: np.ndarray) -> None:
        """Apply occlusion to ``mono`` in place.  Audio thread."""
        n = mono.shape[0]
        if n == 0:
            return
        if not self.enabled:
            return

        amount = self._amount.step(n)
        # Skip all filtering when there is no occlusion at all, which is the
        # common case and saves two biquads per block.
        if amount <= 1e-4 and self._gain_db.value > -1e-3:
            self._gain_db.step(n)
            return

        cutoff = self._cutoff_for(amount)
        if abs(cutoff - self._programmed_cutoff) > 1.0:
            self._filter.lowpass(cutoff, q=0.7071)
            self._programmed_cutoff = cutoff

        scratch = self._scratch[:n]
        self._filter.process(mono, scratch)
        np.copyto(mono, scratch)

        # Colouration: the resonance grows in with occlusion amount.
        resonance_db = self.config.resonance_db * amount
        if abs(resonance_db - self._programmed_resonance_db) > 0.01:
            self._resonance.peaking(self.config.resonance_hz, resonance_db,
                                    self.config.resonance_q)
            self._programmed_resonance_db = resonance_db
        if abs(resonance_db) > 0.01:
            self._resonance.process(mono, scratch)
            np.copyto(mono, scratch)

        gain = self._gain_ramp[:n]
        self._gain_db.fill(gain)
        np.power(10.0, gain / 20.0, out=gain)
        np.multiply(mono, gain, out=mono)

    # -- introspection ------------------------------------------------------ #

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return (f"{self.last_amount:4.2f} lp{self._programmed_cutoff:7.0f}Hz "
                f"{self._gain_db.value:+5.1f}dB")
