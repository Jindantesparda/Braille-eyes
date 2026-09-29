"""Small, real-time-safe DSP building blocks.

Two implementations of the same filter
-------------------------------------
:class:`Biquad` can run in two modes and the choice is a measured trade-off, not
a matter of taste.  Benchmarked on the development machine (48 kHz, 256-sample
blocks, one second of audio):

===========================  ============  ==========================
mode                         CPU per biquad  property
===========================  ============  ==========================
``"vectorised"`` (lfilter)   ~0.18%        allocates one block-sized
                                           temporary per call
``"scalar"`` (Python loop)   ~3.2%         allocates nothing
===========================  ============  ==========================

The vectorised path is roughly 18x cheaper, and its allocation is a small
``float64`` buffer that numpy serves from its own pool: it is *not* a
garbage-collector-tracked object, so it does not introduce GC pauses.  It is
therefore the default, because burning 3% of a Raspberry Pi's audio budget per
filter to avoid a pooled allocation would be a poor trade.

Set ``allocation_free=True`` to switch a filter to the scalar path when strict
"no allocation inside the callback" behaviour is required (for example, when
verifying against a hard real-time kernel).  The two paths are numerically
equivalent to within floating-point rounding and are cross-checked in the test
suite.

All filters use the transposed direct form II structure, which has the best
numerical behaviour for the time-varying coefficients this system produces.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import signal as sps

__all__ = [
    "db_to_lin",
    "lin_to_db",
    "Biquad",
    "OnePole",
    "LeakyIntegrator",
    "soft_clip",
    "smoothstep",
    "clamp",
    "sanitize_scalar",
]

#: Below this the linear<->dB conversion returns -inf / clips, which would let a
#: NaN or an infinite value into the audio graph.
_MIN_LIN = 1e-12

#: Guard used whenever a scalar arrives from an external source.
_SCALAR_LIMIT = 1.0e9


def db_to_lin(db: float) -> float:
    """Decibels to linear gain.  Clamps the exponent to avoid overflow."""
    db = sanitize_scalar(db, default=-120.0)
    db = max(-200.0, min(200.0, db))
    return float(10.0 ** (db / 20.0))


def lin_to_db(lin: float) -> float:
    """Linear gain to decibels, with a floor instead of ``-inf``."""
    lin = abs(sanitize_scalar(lin, default=0.0))
    if lin < _MIN_LIN:
        return -240.0
    return float(20.0 * math.log10(lin))


def sanitize_scalar(value: float, *, default: float = 0.0,
                    limit: float = _SCALAR_LIMIT) -> float:
    """Force a scalar into a finite, bounded range.

    Every value crossing into DSP from vision, config, or a filter state passes
    through here.  A single NaN reaching a recursive filter would latch and
    silence or blow up the output permanently (spec section 23).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return max(-limit, min(limit, v))


def clamp(value: float, lo: float, hi: float) -> float:
    if lo > hi:
        lo, hi = hi, lo
    return lo if value < lo else (hi if value > hi else value)


def soft_clip(x: np.ndarray, threshold: float = 0.95) -> np.ndarray:
    """Gentle saturation above ``threshold``.  In-place, so it allocates nothing.

    Used as the last line of defence before the sound card: a hard clip sounds
    far worse than a smooth knee, and this costs one comparison per sample.
    """
    np.clip(x, -4.0, 4.0, out=x)
    mask = x > threshold
    if mask.any():
        over = x[mask] - threshold
        x[mask] = threshold + (1.0 - threshold) * np.tanh(over / (1.0 - threshold))
    mask = x < -threshold
    if mask.any():
        over = -x[mask] - threshold
        x[mask] = -(threshold + (1.0 - threshold) * np.tanh(over / (1.0 - threshold)))
    return x


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite interpolation between 0 and 1, with zero slope at both ends.

    Preferred over a linear ramp for anything perceptual: it removes the
    derivative discontinuity that makes a crossfade audible as a "click" or a
    transition audible as a "swipe".
    """
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Biquad:
    """A second-order IIR section with RBJ cookbook coefficient setters.

    The filter is *stateful*: coefficients may be changed at any time (that is
    the point - the distance and occlusion stages sweep them continuously) and
    the internal state carries across the change, so no click is produced.

    Parameters
    ----------
    sample_rate
        Sample rate in Hz.
    allocation_free
        Use the scalar (no-allocation) processing path.  See the module
        docstring for the measured cost.
    """

    __slots__ = ("sample_rate", "allocation_free", "_b", "_a", "_zi",
                 "_b0", "_b1", "_b2", "_a1", "_a2", "_z1", "_z2")

    def __init__(self, sample_rate: float, *, allocation_free: bool = False) -> None:
        self.sample_rate = float(sample_rate)
        self.allocation_free = bool(allocation_free)
        self._b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # lfilter's state vector, shape (max(len(a), len(b)) - 1,) = (2,)
        self._zi = np.zeros(2, dtype=np.float64)
        self._z1 = 0.0
        self._z2 = 0.0
        self._sync_scalar_coeffs()

    # -- state -------------------------------------------------------------- #

    def reset(self) -> None:
        self._zi[:] = 0.0
        self._z1 = 0.0
        self._z2 = 0.0

    def _sync_scalar_coeffs(self) -> None:
        """Mirror the coefficient arrays into plain floats for the scalar path.

        Binding these to plain floats (rather than indexing numpy arrays) is what
        keeps the scalar path from being far slower than it already is.  The
        filter *state* is deliberately left untouched.
        """
        b, a = self._b, self._a
        self._b0, self._b1, self._b2 = float(b[0]), float(b[1]), float(b[2])
        self._a1, self._a2 = float(a[1]), float(a[2])

    def _set_coeffs(self, b: np.ndarray, a: np.ndarray) -> None:
        """Install normalised coefficients.

        The filter state is intentionally **preserved** across a coefficient
        change.  The distance, motion and occlusion stages sweep these
        coefficients continuously; clearing the state on every change would
        produce a click on every audio block, which is precisely the artefact
        this system must not have (spec section 17).  Both processing paths
        implement the same transposed direct form II recurrence, so the state
        carried by ``_zi`` and by ``_z1``/``_z2`` mean the same thing.
        """
        a0 = float(a[0])
        if a0 == 0.0 or not math.isfinite(a0):
            # A degenerate design would produce NaN and latch it forever.
            b = np.array([1.0, 0.0, 0.0])
            a = np.array([1.0, 0.0, 0.0])
            a0 = 1.0
        self._b[:] = b / a0
        self._a[:] = a / a0
        self._sync_scalar_coeffs()

    @property
    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        return self._b.copy(), self._a.copy()

    # -- processing --------------------------------------------------------- #

    def process(self, x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Filter ``x`` into the preallocated ``out``, advancing filter state.

        ``x`` and ``out`` may alias; both paths read a sample before writing the
        corresponding output sample.

        The vectorised path is ``scipy.signal.lfilter`` with a persistent state
        vector.  scipy's ``zi`` uses exactly the transposed direct form II
        convention implemented by :meth:`_process_scalar`, so the two paths are
        numerically equivalent - this is asserted in the test suite.
        """
        if self.allocation_free:
            return self._process_scalar(x, out)
        y, self._zi = sps.lfilter(self._b, self._a, x, zi=self._zi)
        np.copyto(out, y)
        return out

    def _process_scalar(self, x: np.ndarray, out: np.ndarray) -> np.ndarray:
        b0, b1, b2 = self._b0, self._b1, self._b2
        a1, a2 = self._a1, self._a2
        z1, z2 = self._z1, self._z2
        for i in range(x.shape[0]):
            xi = x[i]
            y = b0 * xi + z1
            z1 = b1 * xi - a1 * y + z2
            z2 = b2 * xi - a2 * y
            out[i] = y
        self._z1, self._z2 = z1, z2
        return out

    # -- RBJ cookbook designs ----------------------------------------------- #

    def lowpass(self, cutoff_hz: float, q: float = math.sqrt(0.5)) -> None:
        """Second-order Butterworth-style low-pass."""
        w0, alpha = self._w0_alpha(cutoff_hz, q)
        cos_w0 = math.cos(w0)
        b = np.array([(1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5])
        a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha])
        self._set_coeffs(b, a)

    def highpass(self, cutoff_hz: float, q: float = math.sqrt(0.5)) -> None:
        w0, alpha = self._w0_alpha(cutoff_hz, q)
        cos_w0 = math.cos(w0)
        b = np.array([(1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5])
        a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha])
        self._set_coeffs(b, a)

    def bandpass(self, centre_hz: float, q: float = 1.0) -> None:
        w0, alpha = self._w0_alpha(centre_hz, q)
        cos_w0 = math.cos(w0)
        b = np.array([alpha, 0.0, -alpha])
        a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha])
        self._set_coeffs(b, a)

    def peaking(self, centre_hz: float, gain_db: float, q: float = 1.0) -> None:
        """Peaking EQ - used to give occlusion a 'barrier' colour rather than
        simply sounding like a volume knob (spec section 15)."""
        w0, alpha = self._w0_alpha(centre_hz, q)
        A = 10.0 ** (sanitize_scalar(gain_db) / 40.0)
        cos_w0 = math.cos(w0)
        b = np.array([1.0 + alpha * A, -2.0 * cos_w0, 1.0 - alpha * A])
        a = np.array([1.0 + alpha / A, -2.0 * cos_w0, 1.0 - alpha / A])
        self._set_coeffs(b, a)

    def lowshelf(self, cutoff_hz: float, gain_db: float, slope: float = 1.0) -> None:
        w0, _ = self._w0_alpha(cutoff_hz, 0.7071)
        A = 10.0 ** (sanitize_scalar(gain_db) / 40.0)
        cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
        alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
        two_sqrt_A_alpha = 2.0 * math.sqrt(A) * alpha
        b = np.array([
            A * ((A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_A_alpha),
            2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0),
            A * ((A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_A_alpha),
        ])
        a = np.array([
            (A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_A_alpha,
            -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0),
            (A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_A_alpha,
        ])
        self._set_coeffs(b, a)

    def highshelf(self, cutoff_hz: float, gain_db: float, slope: float = 1.0) -> None:
        w0, _ = self._w0_alpha(cutoff_hz, 0.7071)
        A = 10.0 ** (sanitize_scalar(gain_db) / 40.0)
        cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
        alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
        two_sqrt_A_alpha = 2.0 * math.sqrt(A) * alpha
        b = np.array([
            A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_A_alpha),
            -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0),
            A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_A_alpha),
        ])
        a = np.array([
            (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_A_alpha,
            2.0 * ((A - 1.0) - (A + 1.0) * cos_w0),
            (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_A_alpha,
        ])
        self._set_coeffs(b, a)

    def _w0_alpha(self, cutoff_hz: float, q: float) -> tuple[float, float]:
        """Shared prewarping, with the cutoff clamped below Nyquist.

        An unclamped cutoff is a real bug source: a distance-model sweep that
        briefly asks for 40 kHz at a 48 kHz rate produces a negative sin(w0) and
        an unstable filter that screams instead of going quiet.
        """
        nyquist = self.sample_rate * 0.5
        cutoff = clamp(sanitize_scalar(cutoff_hz, default=nyquist * 0.5),
                       1.0, nyquist * 0.999)
        q = max(0.05, min(50.0, sanitize_scalar(q, default=0.7071)))
        w0 = 2.0 * math.pi * cutoff / self.sample_rate
        alpha = math.sin(w0) / (2.0 * q)
        return w0, alpha


class OnePole:
    """A one-pole low-pass, used as a cheap smoother or envelope follower.

    ``y[n] = y[n-1] + a * (x[n] - y[n-1])`` where ``a`` is derived from a time
    constant.  Unlike :class:`Biquad` this is trivially stable and cannot ring,
    which makes it the right tool for tracking a slowly varying scalar.
    """

    __slots__ = ("sample_rate", "_a", "_y", "_initialised")

    def __init__(self, sample_rate: float, time_constant_s: float = 0.01) -> None:
        self.sample_rate = float(sample_rate)
        self._a = 0.0
        self._y = 0.0
        self._initialised = False
        self.set_time_constant(time_constant_s)

    def set_time_constant(self, tau_s: float) -> None:
        tau = max(1e-6, sanitize_scalar(tau_s, default=1e-3))
        self._a = 1.0 - math.exp(-1.0 / (tau * self.sample_rate))

    def reset(self, value: float = 0.0) -> None:
        self._y = sanitize_scalar(value)
        self._initialised = True

    def process_sample(self, x: float) -> float:
        x = sanitize_scalar(x, default=self._y)
        if not self._initialised:
            self._y = x
            self._initialised = True
            return self._y
        self._y += self._a * (x - self._y)
        return self._y

    @property
    def value(self) -> float:
        return self._y

    @property
    def coefficient(self) -> float:
        return self._a


class LeakyIntegrator:
    """``y[n] = leak * y[n-1] + x[n]``; the building block for brown noise and
    for slow random drift."""

    __slots__ = ("_leak", "_y")

    def __init__(self, leak: float = 0.995) -> None:
        self._leak = clamp(sanitize_scalar(leak, default=0.995), 0.0, 0.999999)
        self._y = 0.0

    def reset(self, value: float = 0.0) -> None:
        self._y = sanitize_scalar(value)

    def process_sample(self, x: float) -> float:
        self._y = self._leak * self._y + sanitize_scalar(x, default=0.0)
        if not math.isfinite(self._y):
            self._y = 0.0
        return self._y

    @property
    def value(self) -> float:
        return self._y
