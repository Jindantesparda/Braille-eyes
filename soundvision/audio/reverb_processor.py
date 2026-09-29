"""Optional lightweight environmental reverb (spec section 16).

The specification is explicit that this is secondary:

    Keep this optional and CPU efficient.  The main objective is spatial
    localization, not physical acoustic simulation.

So this is not a physically modelled room.  It is a four-line feedback delay
network (the same topology as a "Schroeder" style diffuse tail) with just enough
control to distinguish the environments, and it is **off by default**.

Why the feedback runs once per block, not once per sample
--------------------------------------------------------
A classic reverb processes sample-by-sample through a feedback loop, which in
pure Python costs a few percent of CPU per delay line and scales badly.  Here the
loop is evaluated once per *block*: each line is a ring buffer whose length
equals its delay, so reading the block at the write position before overwriting
it yields exactly the delayed signal.  As long as every delay is at least one
block long - which is enforced - the feedback is explicit rather than
instantaneous, so the recursion is well-defined, stable, and fully vectorised.

The audible cost of that choice is nil for a diffuse tail: the delay lines carry
full-bandwidth audio and their lengths are mutually prime, so what comes out is
still a dense, decorrelated decay.  What it cannot do is model early reflections
at sub-block resolution, which is precisely the part the specification says not
to bother with.

Two details that keep reverb from damaging localization:

* the wet signal is attenuated with distance faster than the direct path
  (``distance_attenuation``), because a reverb tail that does not decay with
  distance smears the perceived source position;
* the pre-delay is short by default (12 ms), since a long pre-delay separates the
  wet signal enough to be heard as a distinct second source.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import signal as sps

from ..core.configuration import ReverbConfig
from .dsp import clamp, sanitize_scalar
from .smoothing import SmoothedParam

__all__ = ["ReverbProcessor", "ENVIRONMENTS"]


#: Per-environment (decay_s, damping, pre_delay_ms, size_scale).
#: ``size_scale`` multiplies the delay-line lengths, which is what actually
#: changes the perceived room size; T60 alone just changes how long it rings.
ENVIRONMENTS: Dict[str, Tuple[float, float, float, float]] = {
    "open":       (0.35, 0.55,  8.0, 0.80),
    "outdoor":    (0.25, 0.70, 12.0, 0.75),
    "small_room": (0.55, 0.45, 10.0, 0.70),
    "large_room": (1.30, 0.35, 22.0, 1.30),
    "corridor":   (0.90, 0.25, 14.0, 1.00),
}

#: Base delay lengths in milliseconds, before the environment size scale.
#: Mutually prime-ish so the lines do not align into a periodic comb.
_BASE_DELAYS_MS = (17.3, 23.7, 31.1, 41.9)

#: Normalised Hadamard mixing matrix: orthogonal, so the feedback is lossless
#: apart from the decay gain, which keeps the tail smooth and avoids the
#: resonances a non-orthogonal matrix would produce.
_HADAMARD4 = 0.5 * np.array([
    [1.0, 1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0, 1.0],
], dtype=np.float64)

#: Output tap signs, chosen so the left and right wet signals are decorrelated.
_TAPS_L = np.array([+1.0, -1.0, +1.0, -1.0])
_TAPS_R = np.array([+1.0, +1.0, -1.0, -1.0])


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    for divisor in range(3, limit + 1, 2):
        if n % divisor == 0:
            return False
    return True


def _next_prime(n: int) -> int:
    """Smallest prime >= ``n``.  Always terminates, so it is safe in setup code."""
    candidate = max(2, int(n))
    while not _is_prime(candidate):
        candidate += 1
    return candidate


class _DelayLine:
    """A ring buffer whose length equals its delay, read before written.

    Reading at the write position *before* overwriting returns exactly the
    sample from ``delay`` samples ago, which is what makes the per-block
    recursion correct.
    """

    __slots__ = ("buf", "delay", "pos", "damping_state", "_d")

    def __init__(self, delay: int, damping: float) -> None:
        self.delay = int(delay)
        self.buf = np.zeros(self.delay, dtype=np.float64)
        self.pos = 0
        self._d = clamp(sanitize_scalar(damping, default=0.4), 0.0, 0.999)
        # lfilter state for the one-pole damping filter.
        self.damping_state = np.zeros(1, dtype=np.float64)

    def read(self, n: int, out: np.ndarray) -> None:
        """Copy the delayed block into ``out[:n]``."""
        pos, delay = self.pos, self.delay
        end = pos + n
        if end <= delay:
            out[:n] = self.buf[pos:end]
        else:
            first = delay - pos
            out[:first] = self.buf[pos:delay]
            out[first:n] = self.buf[: n - first]

    def write(self, block: np.ndarray, n: int) -> None:
        """Overwrite the block just read with new data, advancing the position."""
        pos, delay = self.pos, self.delay
        end = pos + n
        if end <= delay:
            self.buf[pos:end] = block[:n]
        else:
            first = delay - pos
            self.buf[pos:delay] = block[:first]
            self.buf[: n - first] = block[first:n]
        self.pos = end % delay

    def damp(self, block: np.ndarray, n: int) -> None:
        """One-pole low-pass in place, representing surface absorption.

        High frequencies decay faster than low ones in a real room, which is what
        makes a tail sound like a room rather than like a metallic ring.
        """
        d = self._d
        if d <= 0.0:
            return
        y, self.damping_state = sps.lfilter([1.0 - d], [1.0, -d], block[:n],
                                            zi=self.damping_state)
        block[:n] = y


class ReverbProcessor:
    """Stereo reverb from a mono input, via a four-line FDN.

    Disabled by default.  When disabled, :meth:`process` is a no-op and costs one
    boolean test per block.
    """

    def __init__(self, config: ReverbConfig, sample_rate: float,
                 block_size: int) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)
        self.enabled = bool(config.enabled)

        # Environment preset supplies defaults; explicit config wins.
        decay, damping, pre_delay_ms, size_scale = ENVIRONMENTS.get(
            config.environment, ENVIRONMENTS["open"])
        if config.decay_s > 0.0:
            decay = config.decay_s
        if config.damping > 0.0:
            damping = config.damping
        if config.pre_delay_ms > 0.0:
            pre_delay_ms = config.pre_delay_ms

        self.decay_s = float(decay)
        self.damping = float(damping)
        self.size_scale = float(size_scale)

        # -- delay lengths --------------------------------------------------- #
        # Requirements: each delay must be at least one block long, so the read
        # never overlaps the region about to be written and the feedback stays
        # explicit (see the module docstring); and the four delays must be
        # mutually prime, so their echo patterns never coincide.
        #
        # Coprimality with the *block size* is deliberately not required.  An
        # earlier version required it and searched for a suitable value, which
        # could not terminate: with a power-of-two block size any even step keeps
        # the candidate even, so gcd(candidate, block_size) is never 1.  Choosing
        # primes instead makes mutual coprimality automatic and the search
        # bounded.
        minimum = 2 * self.block_size
        delays = []
        used: set[int] = set()
        for base_ms in _BASE_DELAYS_MS:
            desired = max(minimum, int(round(base_ms * size_scale * 1e-3 * self.sample_rate)))
            delay = _next_prime(desired)
            while delay in used:
                delay = _next_prime(delay + 1)
            used.add(delay)
            delays.append(delay)
        self.delays = tuple(delays)

        # Per-line decay gain from the T60: after delay samples the energy has
        # dropped by 60 dB, so the per-pass gain is 10^(-3*D/(T60*fs)).
        self._decay_gains = np.array([
            float(10.0 ** (-3.0 * d / (self.decay_s * self.sample_rate)))
            for d in self.delays
        ], dtype=np.float64)

        self._lines = [_DelayLine(d, self.damping) for d in self.delays]

        self._pre_delay_samples = max(1, int(round(pre_delay_ms * 1e-3 * self.sample_rate)))
        self._pre = np.zeros(self._pre_delay_samples, dtype=np.float64)
        self._pre_pos = 0

        self._mix = SmoothedParam(sample_rate, 0.15, initial=config.mix if config.enabled else 0.0)
        self._wet_atten = SmoothedParam(sample_rate, 0.2, initial=1.0)

        # Scratch, all preallocated.
        self._delayed = np.zeros((4, block_size), dtype=np.float64)
        self._feedback = np.zeros((4, block_size), dtype=np.float64)
        self._pre_out = np.zeros(block_size, dtype=np.float64)
        self._dry = np.zeros(block_size, dtype=np.float64)
        self._mix_ramp = np.empty(block_size, dtype=np.float64)
        self._atten_ramp = np.empty(block_size, dtype=np.float64)

        self.last_wet_db = -120.0

    # -- control thread ----------------------------------------------------- #

    def set_distance(self, distance_m: float) -> None:
        """Attenuate the wet path with distance.  Control thread.

        The wet signal decays faster than the direct path, so the perceived
        direction stays anchored to the direct sound instead of being smeared by
        an equally loud diffuse tail.
        """
        if not self.enabled or not self.config.distance_attenuation:
            return
        d = max(0.0, sanitize_scalar(distance_m, default=1.0))
        reference = 1.0
        # Roughly -6 dB per doubling relative to the reference distance, on top
        # of... nothing else: the direct path's own attenuation is separate.
        atten = reference / max(d, reference)
        self._wet_atten.target = clamp(atten, 1e-3, 1.0)

    def set_environment(self, name: str) -> None:
        """Switch environment preset.  Control thread.  Rebuilds delay lines."""
        if name not in ENVIRONMENTS:
            raise ValueError(f"unknown environment {name!r}; "
                             f"choose from {sorted(ENVIRONMENTS)}")
        self.config.environment = name
        self.__init__(self.config, self.sample_rate, self.block_size)  # noqa: PLC2801

    # -- audio thread ------------------------------------------------------- #

    def process(self, mono: np.ndarray, out: np.ndarray) -> None:
        """Add reverb from ``mono`` (dry, ``n`` samples) into stereo ``out``.

        Audio thread.  ``out`` already contains the dry spatialized signal; this
        method *adds* the wet component, so the caller controls the dry/wet
        balance via the mix parameter.
        """
        n = mono.shape[0]
        if not self.enabled or n == 0:
            return
        if self.config.mix <= 0.0:
            return

        # -- pre-delay ------------------------------------------------------- #
        pre = self._pre
        pre_n = self._pre_delay_samples
        pos = self._pre_pos
        pre_out = self._pre_out[:n]
        if pos + n <= pre_n:
            pre_out[:] = pre[pos:pos + n]
            pre[pos:pos + n] = mono
        else:
            first = pre_n - pos
            pre_out[:first] = pre[pos:pre_n]
            pre_out[first:n] = pre[: n - first]
            pre[pos:pre_n] = mono[:first]
            pre[: n - first] = mono[first:n]
        self._pre_pos = (pos + n) % pre_n

        # -- feedback delay network ------------------------------------------ #
        delayed = self._delayed
        for i, line in enumerate(self._lines):
            block = delayed[i, :n]
            line.read(n, block)
            line.damp(block, n)

        # Feedback: orthogonal mixing, then per-line decay gain.
        feedback = self._feedback
        np.dot(_HADAMARD4, delayed[:, :n], out=feedback[:, :n])
        feedback[:, :n] *= self._decay_gains[:, None]

        # Write the lines back with the network input added.
        for i, line in enumerate(self._lines):
            w = feedback[i, :n]
            np.add(w, pre_out, out=w)
            line.write(w, n)

        # -- stereo wet output ----------------------------------------------- #
        wet_l = _TAPS_L @ delayed[:, :n]
        wet_r = _TAPS_R @ delayed[:, :n]
        # Normalise the tap sum so the wet level does not depend on line count.
        np.multiply(wet_l, 0.5, out=wet_l)
        np.multiply(wet_r, 0.5, out=wet_r)

        atten = self._atten_ramp[:n]
        self._wet_atten.fill(atten)
        np.multiply(wet_l, atten, out=wet_l)
        np.multiply(wet_r, atten, out=wet_r)

        mix = self._mix_ramp[:n]
        self._mix.fill(mix)
        np.multiply(wet_l, mix, out=wet_l)
        np.multiply(wet_r, mix, out=wet_r)

        # Add to the dry signal; the mix law keeps the dry path at unity so
        # adding reverb never reduces the direct sound's level.
        np.add(out[:, 0], wet_l, out=out[:, 0])
        np.add(out[:, 1], wet_r, out=out[:, 1])

        peak = float(np.max(np.abs(wet_l))) if n else 0.0
        self.last_wet_db = 20.0 * math.log10(peak) if peak > 1e-12 else -120.0

    # -- introspection ------------------------------------------------------ #

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return (f"{self.config.environment} T60={self.decay_s:.2f}s "
                f"mix={self.config.mix:.2f} wet={self.last_wet_db:+5.1f}dB")

    @property
    def delay_lengths_ms(self) -> Tuple[float, ...]:
        return tuple(1e3 * d / self.sample_rate for d in self.delays)
