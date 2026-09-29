"""The audio graph the device layer drives (spec sections 18 and 23).

:class:`AudioGraph` is the single object that ``LiveOutput`` and
``OfflineOutput`` both feed.  It owns the spatial source, the optional reverb and
the output limiter, and it exposes the two-method protocol the device layer
needs::

    graph.prepare(sample_rate, block_size)
    graph.render(out)          # -> fills (block, channels), audio thread

Everything that must not happen in an audio callback happens elsewhere: the HRTF
dataset is loaded by :meth:`AudioGraph.load`, the reverb impulse response is
built at construction, and diagnostics are formatted by a separate reporting
thread.

The limiter
-----------
The last stage is a safety net, not a sound-design choice.  It exists because the
specification requires that failure modes cannot produce extreme output:

    Invalid measurements must never produce extreme audio values.

An instantaneous peak limiter with a short release guarantees the output stays
below the configured ceiling regardless of what the upstream stages did, and it
is the last line of defence before the sound card.  It is not a substitute for
the clamping that happens earlier - by the time a value reaches here it should
already be sane; this only catches the case where it is not.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..core.configuration import AudioConfig
from ..core.diagnostics import Diagnostics
from ..core.target_state import TargetState, TargetStateSlot
from .dsp import db_to_lin, soft_clip
from .reverb_processor import ReverbProcessor
from .spatial_source import SpatialSource

__all__ = ["AudioGraph"]


class PeakLimiter:
    """Lookahead-free peak limiter with a smoothed gain envelope.

    Deliberately simple and cheap: one peak scan per block, a smoothed gain, and
    a soft knee.  A true lookahead limiter would need a delay line, which would
    add latency - and the whole point of this system is that it is fast.  Since
    the upstream stages already clamp their parameters, this only has to catch
    the residual case, so the occasional brief overshoot is acceptable.
    """

    def __init__(self, sample_rate: float, block_size: int, ceiling_db: float,
                 release_ms: float) -> None:
        self.sample_rate = float(sample_rate)
        self.ceiling = db_to_lin(ceiling_db)
        # Release only: attack is instantaneous, so the gain is always low enough
        # by the time it is applied.
        self._release = math.exp(-1.0 / max(1.0, release_ms * 1e-3 * sample_rate))
        self._gain = 1.0

    def process(self, out: np.ndarray) -> None:
        n = out.shape[0]
        if n == 0:
            return
        peak = float(np.max(np.abs(out)))
        if peak <= 1e-12:
            # Decay the gain back toward unity and return.
            self._gain += (1.0 - self._gain) * (1.0 - self._release)
            return
        target = 1.0 if peak <= self.ceiling else self.ceiling / peak
        if target < self._gain:
            # Instant attack: clamp the whole block at once.
            self._gain = target
            np.multiply(out, self._gain, out=out)
        else:
            # Slow release back toward unity.
            self._gain = target + (self._gain - target) * self._release
            np.multiply(out, self._gain, out=out)
        soft_clip(out, threshold=min(0.999, self.ceiling))


class AudioGraph:
    """The complete audio pipeline: one noise pointer, plus safety stages."""

    def __init__(self, config: AudioConfig, sample_rate: float, block_size: int,
                 diagnostics: Optional[Diagnostics] = None,
                 slot: Optional[TargetStateSlot] = None) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)
        self.diagnostics = diagnostics
        self.slot = slot if slot is not None else TargetStateSlot()

        self.source = SpatialSource(config, sample_rate, block_size, self.slot)

        self.reverb = ReverbProcessor(config.reverb, sample_rate, block_size)
        self.limiter = (
            PeakLimiter(sample_rate, block_size, config.limiter.ceiling_db,
                        config.limiter.release_ms)
            if config.limiter.enabled else None
        )

        #: Optional raw recording, written by a separate thread (never in the
        #: callback).  Populated by :meth:`prepare_recording`.
        self._record_buffer: Optional[np.ndarray] = None

    # -- setup -------------------------------------------------------------- #

    def load(self, *, verbose: bool = True) -> bool:
        """Load the HRTF dataset.  Call once, before the stream starts."""
        return self.source.load_hrtf(verbose=verbose)

    def prepare(self, sample_rate: float, block_size: int) -> None:
        """Device-layer protocol.  Verifies the negotiated stream parameters."""
        if int(block_size) != self.block_size:
            raise ValueError(
                f"graph built for {self.block_size} samples but device offers "
                f"{block_size}; construct the graph after negotiating the stream"
            )
        if abs(float(sample_rate) - self.sample_rate) > 0.5:
            raise ValueError(
                f"graph built for {sample_rate} Hz but device offers {sample_rate}"
            )

    # -- audio thread ------------------------------------------------------- #

    def render(self, out: np.ndarray) -> None:
        """Render one block.  Audio thread.

        ``out`` is ``(block_size, channels)`` and is fully overwritten.
        """
        # The pointer always runs, target or not (spec section 10).
        self.source.render(out)

        if self.reverb.enabled:
            # The reverb needs the mono *source* signal, not the binaural mix, so
            # that its tail is built from one decorrelated source rather than
            # from a signal that already contains the HRTF's own decorrelation.
            self.reverb.process(self.source._mono[: out.shape[0]], out)

        if self.limiter is not None:
            self.limiter.process(out)

        if self._record_buffer is not None:
            self._capture_recording(out)

        self._publish_telemetry()

    def _publish_telemetry(self) -> None:
        diag = self.diagnostics
        if diag is None:
            return
        src = self.source
        diag.gauge("pointer.azimuth_deg", src.pointer_azimuth_deg)
        diag.gauge("pointer.elevation_deg", src.pointer_elevation_deg)
        diag.gauge("pointer.distance_m", src.pointer_distance_m)
        diag.gauge("pointer.gain_db", src.pointer_gain_db)
        diag.gauge("pointer.occlusion", src.occlusion.last_amount)
        diag.note("pointer", "live" if src.target_present else "no-target")

    # -- optional recording ------------------------------------------------- #

    def prepare_recording(self, seconds: float, path: str) -> None:
        """Capture the binaural output for offline inspection.

        Writes from the audio callback into a preallocated ring which a separate
        thread drains to disk, because the callback must not touch the
        filesystem (spec section 18).
        """
        del path  # the drain thread owns the path; see config.record_path
        frames = int(seconds * self.sample_rate)
        self._record_buffer = np.zeros((frames, self.config.channels), dtype=np.float32)
        self._record_write = 0

    def _capture_recording(self, out: np.ndarray) -> None:
        buf = self._record_buffer
        if buf is None:
            return
        n = out.shape[0]
        pos = self._record_write
        if pos + n > buf.shape[0]:
            return  # buffer full; silently stop rather than wrap over old data
        buf[pos:pos + n] = out
        self._record_write = pos + n

    @property
    def recording(self) -> Optional[np.ndarray]:
        buf = self._record_buffer
        if buf is None:
            return None
        return buf[: self._record_write]

    # -- control-side passthroughs ------------------------------------------ #

    def set_environment(self, name: str) -> None:
        self.reverb.set_environment(name)

    @property
    def noise(self):
        return self.source.noise

    def describe(self) -> str:
        return f"{self.source.describe()} | reverb {self.reverb.describe()}"
