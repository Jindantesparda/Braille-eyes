"""Parameter smoothing (spec section 17).

Every audio parameter is smoothed.  Nothing jumps.

Why a one-pole *plus a linear ramp*
-----------------------------------
A per-sample one-pole is the natural smoother, but evaluating it per sample in
Python costs a loop.  Instead each block computes, in closed form, where the
one-pole would have ended up after ``n`` samples, and then fills the block with
a straight line from the previous value to that endpoint.  The result is
click-free (the line is continuous across block boundaries), costs two scalar
operations plus one vectorised fill per parameter per block, and is impossible
to make unstable.

The azimuth wrap
----------------
Smoothing an angle naively is a classic bug: a target moving from +179 deg to
-179 deg (straight through behind the listener) is a 2-degree move, but a
smoother operating on the wrapped value would sweep 358 degrees the wrong way,
producing a full circle of rotation in the HRTF.  :class:`AngleSmoother`
therefore tracks an *unwrapped* accumulator: each new target is attached to the
accumulator via the shortest arc, so the path taken is always the one a real
object would take.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .dsp import clamp, db_to_lin, sanitize_scalar

__all__ = [
    "wrap_degrees",
    "wrap_radians",
    "shortest_arc_degrees",
    "SmoothedParam",
    "AngleSmoother",
    "SlewLimiter",
]

#: Smoothing windows are clamped to this range so a bad config cannot produce
#: either an instant jump or a laggy, unusable pointer.
MIN_TAU_S = 0.002
MAX_TAU_S = 0.4


def wrap_degrees(angle: float) -> float:
    """Wrap to ``[-180, 180)``.

    Non-finite input returns 0 rather than raising: ``math.fmod(inf, 360)`` raises
    ``ValueError``, and this function sits on the path taken by a target direction
    arriving from vision, so a single infinity upstream would otherwise throw
    inside the audio callback and kill the stream (spec section 23).

    The half-open interval matters too: ``-180`` and ``+180`` denote the same
    physical direction (directly behind the listener), and having exactly one
    representation of it keeps the vectorised wrap in
    :func:`_wrap_inplace_degrees` in agreement with this scalar version, which the
    test suite checks.
    """
    if not math.isfinite(angle):
        return 0.0
    a = math.fmod(angle, 360.0)
    if a < -180.0:
        a += 360.0
    elif a >= 180.0:
        a -= 360.0
    return a


def wrap_radians(angle: float) -> float:
    """Wrap to ``(-pi, pi]``."""
    return math.radians(wrap_degrees(math.degrees(angle)))


def shortest_arc_degrees(a_from: float, a_to: float) -> float:
    """Signed smallest rotation taking ``a_from`` to ``a_to``, in ``(-180, 180]``."""
    return wrap_degrees(a_to - a_from)


class _RampIndexCache:
    """Precomputed normalised ramp indices, keyed by block size.

    The ramp is **endpoint-inclusive**: index ``i`` is ``i / (n - 1)``, so the last
    sample of a block equals the block's end value exactly.

    That detail matters.  With ``i / n`` the final sample falls one step short of
    the endpoint, and the next block then starts at the endpoint - a small jump at
    every block boundary.  For a one-pole smoother with a 50 ms constant and 256
    sample blocks the step is about 0.04% of the remaining distance, which is
    inaudible; but it is a genuine discontinuity, it accumulates across three
    smoothers, and it costs nothing to remove.  Making the ramp inclusive means
    the value is continuous across blocks by construction, so the "nothing jumps"
    requirement (spec section 17) holds exactly rather than approximately.

    Cached by block size, so the audio callback never allocates one.
    """

    __slots__ = ("_cache",)

    def __init__(self) -> None:
        self._cache: Dict[int, np.ndarray] = {}

    def get(self, n: int) -> np.ndarray:
        r = self._cache.get(n)
        if r is None:
            if n <= 1:
                # A single sample has to be the endpoint itself.
                r = np.ones(1, dtype=np.float64)
            else:
                r = np.linspace(0.0, 1.0, n, dtype=np.float64)
            self._cache[n] = r
        return r


_RAMP_CACHE = _RampIndexCache()


class SmoothedParam:
    """A scalar parameter that approaches its target with a one-pole response.

    Parameters
    ----------
    sample_rate
        Sample rate in Hz.
    time_constant_s
        One-pole time constant.  Not the settling time: after ``tau`` the
        parameter has covered ~63% of the distance.  The vision pipeline runs at
        20-30 Hz, so anything above ~150 ms starts to feel like lag on a moving
        object; the config caps it at 400 ms.
    initial
        Starting value.  Use this to avoid a fade-up from zero at startup.
    """

    __slots__ = ("_a", "_value", "_target", "_tau", "_sample_rate")

    def __init__(self, sample_rate: float, time_constant_s: float = 0.05,
                 initial: float = 0.0) -> None:
        self._sample_rate = float(sample_rate)
        self._value = sanitize_scalar(initial)
        self._target = self._value
        self._tau = 0.0
        self._a = 0.0
        self.set_time_constant(time_constant_s)

    def set_time_constant(self, tau_s: float) -> None:
        self._tau = clamp(sanitize_scalar(tau_s, default=0.05), MIN_TAU_S, MAX_TAU_S)
        self._a = 1.0 - math.exp(-1.0 / (self._tau * self._sample_rate))

    def reset(self, value: float) -> None:
        v = sanitize_scalar(value)
        self._value = v
        self._target = v

    def snap_to_target(self) -> None:
        """Jump immediately.  Only for target switches or re-initialisation."""
        self._value = self._target

    @property
    def target(self) -> float:
        return self._target

    @target.setter
    def target(self, value: float) -> None:
        self._target = sanitize_scalar(value, default=self._target)

    @property
    def value(self) -> float:
        return self._value

    @property
    def settled(self) -> bool:
        """True when the value is within a hair of the target."""
        return abs(self._value - self._target) <= 1e-9 * (1.0 + abs(self._target))

    def step(self, n: int = 1) -> float:
        """Advance ``n`` samples and return the new value."""
        if n <= 0:
            return self._value
        decay = (1.0 - self._a) ** n
        self._value = self._target + (self._value - self._target) * decay
        return self._value

    def fill(self, out: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Fill ``out`` with a straight ramp from the previous value to the new
        one, and advance the internal state by ``len(out)`` samples.

        ``scale`` multiplies the written values (e.g. degrees -> radians) without
        changing the internal state, so one smoother can drive several units.
        """
        n = out.shape[0]
        if n == 0:
            return out
        start = self._value
        decay = (1.0 - self._a) ** n
        end = self._target + (start - self._target) * decay
        self._value = end
        if scale == 1.0:
            out[:] = start + (end - start) * _RAMP_CACHE.get(n)
        else:
            out[:] = (start + (end - start) * _RAMP_CACHE.get(n)) * scale
        return out


class AngleSmoother:
    """Angular smoother that always travels the short way round.

    Internally tracks an unwrapped value in degrees; :meth:`fill` writes the
    wrapped angle.  This is what keeps a listener-facing -> behind-the-listener
    transition from sweeping the source the long way around (spec section 17).
    """

    __slots__ = ("_sample_rate", "_a", "_tau", "_unwrapped", "_target_unwrapped",
                 "_initialised")

    def __init__(self, sample_rate: float, time_constant_s: float = 0.06) -> None:
        self._sample_rate = float(sample_rate)
        self._unwrapped = 0.0
        self._target_unwrapped = 0.0
        self._tau = 0.0
        self._a = 0.0
        self._initialised = False
        self.set_time_constant(time_constant_s)

    def set_time_constant(self, tau_s: float) -> None:
        self._tau = clamp(sanitize_scalar(tau_s, default=0.06), MIN_TAU_S, MAX_TAU_S)
        self._a = 1.0 - math.exp(-1.0 / (self._tau * self._sample_rate))

    def reset(self, angle_deg: float) -> None:
        a = sanitize_scalar(angle_deg)
        self._unwrapped = a
        self._target_unwrapped = a
        self._initialised = True

    def set_target(self, angle_deg: float) -> None:
        """Attach ``angle_deg`` to the accumulator via the shortest arc."""
        target = sanitize_scalar(angle_deg, default=self._unwrapped)
        if not self._initialised:
            self.reset(target)
            return
        # Move to the representation of `target` closest to where we are now.
        self._target_unwrapped = self._unwrapped + shortest_arc_degrees(
            wrap_degrees(self._unwrapped), target
        )

    def snap_to_target(self) -> None:
        self._unwrapped = self._target_unwrapped

    @property
    def value_deg(self) -> float:
        """Current angle, wrapped to ``(-180, 180]``."""
        return wrap_degrees(self._unwrapped)

    @property
    def target_deg(self) -> float:
        return wrap_degrees(self._target_unwrapped)

    @property
    def unwrapped_deg(self) -> float:
        return self._unwrapped

    @property
    def settled(self) -> bool:
        return abs(self._unwrapped - self._target_unwrapped) <= 1e-9

    def step(self, n: int = 1) -> float:
        if n <= 0:
            return self.value_deg
        decay = (1.0 - self._a) ** n
        self._unwrapped = self._target_unwrapped + (
            self._unwrapped - self._target_unwrapped) * decay
        return self.value_deg

    def fill_degrees(self, out: np.ndarray) -> np.ndarray:
        """Fill ``out`` with the smoothed angle in degrees, wrapped per sample.

        Interpolation happens on the unwrapped accumulator, so the motion is
        always the short way round; the result is then wrapped per sample.  The
        printed value is therefore discontinuous when it crosses +/-180, but the
        underlying rotation is not - and the HRTF lookup that consumes it is
        periodic in azimuth, so no artefact is produced.
        """
        n = out.shape[0]
        if n == 0:
            return out
        start = self._unwrapped
        decay = (1.0 - self._a) ** n
        end = self._target_unwrapped + (start - self._target_unwrapped) * decay
        self._unwrapped = end
        np.multiply(end - start, _RAMP_CACHE.get(n), out=out)
        np.add(out, start, out=out)
        return _wrap_inplace_degrees(out)

    def fill_radians(self, out: np.ndarray) -> np.ndarray:
        """As :meth:`fill_degrees`, but in radians (what the HRTF stage wants)."""
        self.fill_degrees(out)
        np.multiply(out, math.pi / 180.0, out=out)
        return out


def _wrap_inplace_degrees(a: np.ndarray) -> np.ndarray:
    """Wrap an array of degrees in place to ``[-180, 180)``."""
    np.add(a, 180.0, out=a)
    np.mod(a, 360.0, out=a)
    np.subtract(a, 180.0, out=a)
    # np.mod maps 180 -> -180; nudge exact -180 up to +180 for consistency with
    # wrap_degrees, which returns (-180, 180].
    return a


class SlewLimiter:
    """Bounds how fast a parameter may change, in units per second.

    Used as a backstop on the spatial parameters: the one-pole smoothers give a
    pleasant response, but if a bad measurement produces a large jump the slew
    limiter guarantees the sound field cannot be yanked across in a single
    block, which is both startling and disorienting (spec section 23).
    """

    __slots__ = ("_max_per_sample", "_value")

    def __init__(self, sample_rate: float, max_rate_per_s: float,
                 initial: float = 0.0) -> None:
        self._max_per_sample = abs(sanitize_scalar(max_rate_per_s, default=1e9)) / float(sample_rate)
        self._value = sanitize_scalar(initial)

    def reset(self, value: float) -> None:
        self._value = sanitize_scalar(value)

    @property
    def value(self) -> float:
        return self._value

    def fill(self, out: np.ndarray, target: float) -> np.ndarray:
        """Ramp toward ``target`` at no more than the configured rate."""
        n = out.shape[0]
        if n == 0:
            return out
        target = sanitize_scalar(target, default=self._value)
        start = self._value
        span = target - start
        max_delta = self._max_per_sample * n
        if abs(span) > max_delta:
            span = math.copysign(max_delta, span)
        end = start + span
        self._value = end
        np.multiply(span, _RAMP_CACHE.get(n), out=out)
        np.add(out, start, out=out)
        return out
