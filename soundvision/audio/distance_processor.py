"""Distance perception: attenuation plus air absorption (spec section 13).

Two cues, because one is not enough:

1. **Attenuation.**  A gain derived from the distance model.
2. **Air absorption.**  Atmospheric absorption is a low-pass whose effect grows
   with distance.  It is the dominant *spectral* distance cue at conversational
   ranges - which is what makes it worth implementing, whereas at 10 m the
   attenuation alone already tells you most of what you need.

The critical perceptual requirement, and the reason this is not simply ``1/r``:

    Do not make distant objects simply silent.  The listener must retain
    directional information at useful distances.

So the gain is floored at ``min_gain_db`` and never reaches zero.  A distant
object becomes quiet and dull, but never disappears - because a navigation aid
that stops pointing is worse than one that points imprecisely.

Model choice matters for the same reason.  ``"inverse"`` is physical (-6 dB per
doubling) and is the default.  ``"rolled"`` is a deliberately unphysical
-3 dB per doubling, which keeps far objects audible and localizable for longer,
and is often the better choice for an assistive aid.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.configuration import DistanceConfig
from .dsp import Biquad, db_to_lin, lin_to_db, sanitize_scalar
from .smoothing import SmoothedParam

__all__ = ["DistanceProcessor"]


class DistanceProcessor:
    """Applies attenuation and a distance-dependent low-pass to a mono block."""

    def __init__(self, config: DistanceConfig, sample_rate: float,
                 block_size: int) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)

        # Smooth the *audible* consequences, not the raw distance: gain in dB and
        # log-cutoff both interpolate perceptually, and smoothing in dB avoids
        # the loudness lurch a linear-gain smoother would produce.
        self._gain_db = SmoothedParam(sample_rate, 0.05, initial=config.min_gain_db)
        self._cutoff = SmoothedParam(sample_rate, 0.05, initial=config.air_cutoff_near_hz)

        self._filter = Biquad(sample_rate)
        self._filter.lowpass(config.air_cutoff_near_hz, q=0.7071)

        self._scratch = np.zeros(block_size, dtype=np.float64)
        self._gain_ramp = np.empty(block_size, dtype=np.float64)
        #: Cutoff currently programmed into the biquad.  Comparing against this
        #: skips the relatively expensive coefficient recomputation when nothing
        #: has changed, which is the common case for a stationary target.
        self._programmed_cutoff = float(config.air_cutoff_near_hz)

        #: Latest measured values, for diagnostics.
        self.last_distance_m = 0.0
        self.last_gain_db = config.min_gain_db
        self.last_cutoff_hz = config.air_cutoff_near_hz

    # -- control thread ----------------------------------------------------- #

    def set_distance(self, distance_m: float) -> None:
        """Update targets from a new distance measurement.  Control thread."""
        distance = max(0.0, sanitize_scalar(distance_m, default=0.0))
        self.last_distance_m = distance

        gain_db = self._model_gain_db(distance)
        gain_db = max(self.config.min_gain_db, min(self.config.max_gain_db, gain_db))
        self._gain_db.target = gain_db
        self.last_gain_db = gain_db

        if self.config.air_absorption:
            cutoff = self._absorption_cutoff(distance)
            self._cutoff.target = cutoff
            self.last_cutoff_hz = cutoff
        else:
            self._cutoff.target = self.config.air_cutoff_near_hz
            self.last_cutoff_hz = self.config.air_cutoff_near_hz

    def _model_gain_db(self, distance: float) -> float:
        """Gain in dB for a distance, before clamping."""
        cfg = self.config
        reference = cfg.reference_m
        d = max(distance, 1e-3)

        if cfg.model == "inverse":
            # Physical 1/r.  Referenced so that gain is 0 dB at reference_m.
            return lin_to_db(reference / max(d, reference * 1e-3))
        if cfg.model == "rolled":
            # Deliberately gentler than 1/r (-3 dB per doubling) so that distant
            # objects stay audible and localizable.
            return lin_to_db(math.sqrt(reference / max(d, reference * 1e-3)))
        if cfg.model == "exponential":
            # Smooth exponential decay reaching min_gain_db at the absorption range.
            span = max(cfg.air_absorption_range_m, reference)
            x = max(0.0, (d - reference) / span)
            return cfg.min_gain_db * (1.0 - math.exp(-3.0 * x))
        # "linear": constant dB per metre from reference to the absorption range.
        span = max(1e-3, cfg.air_absorption_range_m - reference)
        x = max(0.0, min(1.0, (d - reference) / span))
        return cfg.min_gain_db * x

    def _absorption_cutoff(self, distance: float) -> float:
        """Log-distance interpolation of the low-pass cutoff.

        Interpolating the *logarithm* of the cutoff keeps the brightness change
        perceptually even: going from 20 kHz to 10 kHz sounds like the same
        amount of change as 10 kHz to 5 kHz, which a linear sweep would not.
        """
        cfg = self.config
        near = cfg.air_cutoff_near_hz
        far = cfg.air_cutoff_far_hz
        reference = cfg.reference_m
        span = max(1e-3, cfg.air_absorption_range_m - reference)
        x = max(0.0, min(1.0, (distance - reference) / span))
        return near * (far / near) ** x

    # -- audio thread ------------------------------------------------------- #

    def process(self, mono: np.ndarray) -> None:
        """Filter and attenuate ``mono`` in place.  Audio thread."""
        n = mono.shape[0]
        if n == 0:
            return

        # Sweep the low-pass.  Coefficient changes preserve filter state, so the
        # sweep is continuous and produces no click (spec section 17).
        cutoff = self._cutoff.step(n)
        if abs(cutoff - self._programmed_cutoff) > 1.0:
            self._filter.lowpass(cutoff, q=0.7071)
            self._programmed_cutoff = cutoff

        scratch = self._scratch[:n]
        self._filter.process(mono, scratch)
        np.copyto(mono, scratch)

        gain = self._gain_ramp[:n]
        # Fill the ramp in dB and convert, so the per-sample change is a constant
        # dB step and the loudness change is smooth to the ear.
        self._gain_db.fill(gain)
        np.power(10.0, gain / 20.0, out=gain)
        np.multiply(mono, gain, out=mono)

        if self.config.dynamic:
            self._apply_dynamic(mono)

    def _apply_dynamic(self, mono: np.ndarray) -> None:
        """Optional gentle downward compression for very close sources.

        Block-wise envelope, deliberately simple: the goal is only to stop a
        source at 20 cm from being uncomfortably loud, not to be a mastering
        compressor.  Off by default because it costs a little CPU and adds
        nothing at normal ranges.
        """
        cfg = self.config
        peak = float(np.max(np.abs(mono)))
        if peak <= 0.0:
            return
        peak_db = lin_to_db(peak)
        over = peak_db - cfg.dynamic_threshold_db
        if over <= 0.0:
            return
        reduction_db = -over * (1.0 - 1.0 / cfg.dynamic_ratio)
        np.multiply(mono, db_to_lin(reduction_db), out=mono)

    # -- introspection ------------------------------------------------------ #

    def describe(self) -> str:
        if self.config.air_absorption:
            return (f"{self.last_distance_m:5.2f}m {self.last_gain_db:+6.1f}dB "
                    f"lp{self.last_cutoff_hz:7.0f}Hz")
        return f"{self.last_distance_m:5.2f}m {self.last_gain_db:+6.1f}dB"
