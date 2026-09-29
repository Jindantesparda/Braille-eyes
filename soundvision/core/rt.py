"""Lock-free(ish) transfer primitives between the vision and audio threads.

Why a seqlock?
--------------
The audio callback must never block.  A ``threading.Lock`` held by the vision
thread would stall the audio thread, and a ``queue.Queue`` allocates.  A seqlock
gives us a single-slot, wait-free-for-the-writer, wait-free-in-practice-for-the-
reader handoff:

* the writer bumps the sequence number to an odd value, writes the payload, then
  bumps it to an even value;
* the reader reads the sequence, copies the payload, and re-reads the sequence.
  If it changed, the copy was torn, so it retries.  If it keeps changing the
  reader simply keeps its previous values, which is always safe here: stale
  target state is strictly better than blocking the audio thread.

The reader never allocates: it copies into a buffer it owns, using
``numpy.copyto`` with an ``out`` argument.

CPython caveat
--------------
Under the GIL, ``int`` attribute increments and single ``float64`` element
stores are already effectively atomic, which is what makes this scheme sound in
practice.  This is *not* a substitute for a proper C implementation, but it is
the correct shape, and swapping in a C extension later requires no API change.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Sequence

import numpy as np

__all__ = ["SeqlockArray", "TripleBuffer", "WaitFreeCounter"]


class SeqlockArray:
    """A single-slot, fixed-size, seqlock-protected array of a given dtype.

    Parameters
    ----------
    size
        Number of elements.
    dtype
        numpy dtype, e.g. ``np.float64`` or ``np.complex64``.
    """

    __slots__ = ("_data", "_seq", "size", "dtype")

    #: Number of read attempts before giving up and keeping the previous value.
    MAX_READ_RETRIES = 4

    def __init__(self, size: int, dtype: object = np.float64) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = int(size)
        self.dtype = np.dtype(dtype)
        self._data = np.zeros(self.size, dtype=self.dtype)
        self._seq = 0

    # -- writer side -------------------------------------------------------- #

    def begin_write(self) -> np.ndarray:
        """Mark a write in progress and return the writable buffer.

        The returned array is owned by this object; do not keep a reference to it
        beyond the matching :meth:`commit`.
        """
        self._seq += 1  # now odd: readers will discard any copy they make
        return self._data

    def commit(self) -> None:
        """Publish the buffer written after the matching :meth:`begin_write`."""
        # Ensure the payload stores are visible before the sequence goes even.
        # CPython's GIL gives us the ordering; keep the call cheap regardless.
        self._seq += 1  # now even: payload is valid

    def publish(self, values: Sequence[float] | np.ndarray) -> None:
        """Convenience: write ``values`` and commit in one call."""
        buf = self.begin_write()
        np.copyto(buf, values, casting="unsafe")
        self.commit()

    @property
    def sequence(self) -> int:
        return self._seq

    # -- reader side -------------------------------------------------------- #

    def read(self, out: np.ndarray, *, retries: Optional[int] = None) -> bool:
        """Copy the current payload into ``out``.

        Returns ``True`` if a consistent snapshot was copied, ``False`` if every
        attempt was torn (``out`` is then untouched).  ``out`` must be a
        preallocated array of the right size and dtype.
        """
        if out.shape != (self.size,):
            raise ValueError(f"out must have shape ({self.size},), got {out.shape}")
        attempts = self.MAX_READ_RETRIES if retries is None else retries
        data = self._data
        for _ in range(attempts):
            s0 = self._seq
            if s0 & 1:
                continue  # a write is in progress
            np.copyto(out, data)
            if self._seq == s0:
                return True
        return False


class TripleBuffer:
    """Wait-free single-slot handoff for objects that must not be rewritten.

    Used for the HRTF filter sets: the control thread builds an interpolated
    filter (which allocates), and the audio thread picks it up by index swap.
    A triple buffer lets the writer replace a pending item even if the reader has
    not consumed the previous one, without ever blocking either side.
    """

    __slots__ = ("_slots", "_write_idx", "_pending", "_lock")

    def __init__(self, slots: Sequence[object]) -> None:
        if len(slots) != 2:
            raise ValueError("TripleBuffer expects exactly 2 preallocated slots")
        self._slots = list(slots)
        # `_pending` is the index the reader should pick up next, or None.
        self._pending: Optional[int] = None
        self._write_idx = 0
        self._lock = threading.Lock()

    def write(self, payload: object) -> None:
        """(Writer thread) Fill the inactive slot and publish it."""
        with self._lock:
            idx = self._write_idx
            np.copyto(self._slots[idx], payload, casting="unsafe")
            self._pending = idx
            self._write_idx = 1 - idx

    def take(self) -> Optional[object]:
        """(Reader thread) Return the newest published slot, or ``None``.

        The returned object stays valid until the next :meth:`take` plus one
        :meth:`write`; the audio thread copies what it needs immediately.
        """
        idx = self._pending
        if idx is None:
            return None
        self._pending = None
        return self._slots[idx]


class WaitFreeCounter:
    """A monotonic counter intended for cross-thread telemetry.

    Writes are plain integer increments; reads are approximate.  Good enough for
    diagnostics, never used for control flow.
    """

    __slots__ = ("_value",)

    def __init__(self, initial: int = 0) -> None:
        self._value = int(initial)

    def increment(self, by: int = 1) -> None:
        self._value += by

    @property
    def value(self) -> int:
        return self._value
