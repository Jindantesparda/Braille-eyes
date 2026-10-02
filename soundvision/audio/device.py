"""Audio device handling and the two output backends (spec sections 18, 20, 21).

Two backends, one graph
-----------------------
:class:`LiveOutput` drives the sound card through PortAudio (``sounddevice``).
:class:`OfflineOutput` renders the *identical* DSP graph to a WAV file as fast as
the CPU allows, with no sound card involved.

That symmetry is deliberate and is what makes the test/simulation mode
(spec section 21) meaningful: the simulator does not have "a test audio path",
it drives the same graph object the real system drives.  A bug that only appears
with live audio cannot hide behind a separate offline implementation, because
there isn't one.

Real-time discipline
--------------------
The audio callback:

* allocates nothing (all buffers are built in :meth:`_prepare_buffers`);
* takes no locks;
* performs no I/O;
* never calls into the vision pipeline - it reads one seqlock snapshot.

The only thing it does beyond DSP is update a handful of floats and integers in
the shared :class:`~soundvision.core.diagnostics.Diagnostics` object.
"""

from __future__ import annotations

import math
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, List, Optional, Protocol

import numpy as np

from ..core.configuration import AudioConfig
from ..core.diagnostics import Diagnostics, RealtimeGuard
from ..core.timing import now

__all__ = [
    "AudioGraphLike",
    "LiveOutput",
    "OfflineOutput",
    "list_devices",
    "describe_devices",
    "resolve_device",
    "estimate_output_latency_s",
]

#: A "graph" is anything exposing ``prepare``/``render``.  Typed structurally so
#: this module never has to import the DSP chain (and thus never creates an
#: import cycle).
class AudioGraphLike(Protocol):  # pragma: no cover - structural typing only
    def prepare(self, sample_rate: float, block_size: int) -> None: ...
    def render(self, out: np.ndarray) -> None: ...


# --------------------------------------------------------------------------- #
# Device discovery
# --------------------------------------------------------------------------- #


def _import_sounddevice():
    """Import sounddevice lazily.

    Keeps the vision-only and offline-render paths importable on a machine with
    no PortAudio at all, which is exactly the situation on a bare Raspberry Pi
    image before ``libportaudio2`` is installed.
    """
    try:
        import sounddevice as sd  # noqa: PLC0415
        return sd
    except (ImportError, OSError) as exc:  # pragma: no cover - env dependent
        raise RuntimeError(
            "sounddevice / PortAudio is unavailable, so live audio output cannot "
            "be used. Install it with `pip install sounddevice` (Linux also needs "
            "`sudo apt install libportaudio2`), or run with "
            "`--render-to-wav out.wav` to render offline instead.\n"
            f"Original error: {exc}"
        ) from exc


def list_devices() -> List[dict]:
    """All audio devices known to PortAudio, with their host API name."""
    sd = _import_sounddevice()
    hostapis = sd.query_hostapis()
    out: List[dict] = []
    for index, dev in enumerate(sd.query_devices()):
        api = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else "?"
        out.append({
            "index": index,
            "name": dev["name"],
            "hostapi": api,
            "max_input_channels": dev["max_input_channels"],
            "max_output_channels": dev["max_output_channels"],
            "default_samplerate": dev["default_samplerate"],
        })
    return out


def describe_devices(*, outputs_only: bool = True) -> str:
    """Human-readable device list, for ``--list-devices``."""
    lines = []
    for dev in list_devices():
        if outputs_only and dev["max_output_channels"] <= 0:
            continue
        lines.append(
            f"  [{dev['index']:3d}] {dev['name'][:44]:46s} "
            f"out={dev['max_output_channels']:<2d} in={dev['max_input_channels']:<2d} "
            f"sr={int(dev['default_samplerate']):<6d} {dev['hostapi']}"
        )
    if not lines:
        return "  (no output devices found)"
    return "\n".join(lines)


#: Substrings that indicate a device worn on the ears. Used only to decide whether
#: to warn; it never changes how anything is rendered.
_EAR_HINTS = ("headphone", "headset", "earphone", "earbud", "buds", "iem", "in-ear")

#: Set once the advisory has been printed, so a long run does not repeat it.
_ear_advisory_shown = False


def is_headphone_like(name: str) -> bool:
    """Whether a device name suggests something worn on the ears."""
    lowered = (name or "").lower()
    return any(hint in lowered for hint in _EAR_HINTS)


def describe_ear_advisory(name: str) -> str:
    """The text to show when the output is probably not headphones.

    One line, deliberately. Speakers are the right choice for the commonest thing
    a developer wants from them - hearing whether anything is playing at all - and
    a paragraph of caveat on every run is noise for that purpose. The detail lives
    in the README; the status line carries ``audio.ears=speakers`` if it is wanted
    at a glance.
    """
    return (f"NOTE: output is {name} - not headphones, so directions will be "
            f"muffled. Fine for checking it plays; use headphones to judge "
            f"spatialisation.")


def resolve_device(spec: Optional[str], *, kind: str = "output") -> Optional[int]:
    """Turn a config device spec into a PortAudio device index.

    ``None`` or ``""`` means "system default".  A string is matched first as an
    exact name, then as a case-insensitive substring, then as a numeric index - in
    that order, because a user who typed ``Headphones`` means the name, whereas a
    user who typed ``14`` has probably seen it in a device listing.

    Prefer names over indices.  PortAudio's device indices are **not stable across
    runs**: they depend on enumeration order, which changes when audio devices are
    plugged in, when a virtual audio driver starts, or when the host API list is
    rebuilt.  An index that pointed at the headphones today can point at a virtual
    loopback device tomorrow, and the failure is silent - the system runs and
    sounds wrong.  A numeric index therefore produces a warning.
    """
    sd = _import_sounddevice()
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return None
    if isinstance(spec, int):
        _warn_device_index(spec, sd, kind)
        return int(spec)
    text = str(spec).strip()
    devices = sd.query_devices()
    max_ch = "max_output_channels" if kind == "output" else "max_input_channels"
    for index, dev in enumerate(devices):
        if dev[max_ch] > 0 and dev["name"] == text:
            return index
    lowered = text.lower()
    for index, dev in enumerate(devices):
        if dev[max_ch] > 0 and lowered in dev["name"].lower():
            return index
    if text.lstrip("-").isdigit():
        index = int(text)
        if 0 <= index < len(devices) and devices[index][max_ch] > 0:
            _warn_device_index(index, sd, kind)
            return index
    raise ValueError(
        f"no {kind} device matches {spec!r}.\nAvailable {kind} devices:\n"
        f"{describe_devices(outputs_only=(kind == 'output'))}"
    )


def _warn_device_index(index: int, sd, kind: str) -> None:
    """Warn that a numeric device index may not be stable.

    The warning names the device the index currently resolves to, because that is
    the information needed to replace the index with a name.
    """
    try:
        name = sd.query_devices(index)["name"]
    except Exception:
        return
    import warnings
    warnings.warn(
        f"audio.device is the numeric index {index}, which currently resolves to "
        f"{name!r}. PortAudio device indices are not stable across runs (they shift "
        f"when devices are added or virtual drivers start), so this may silently "
        f"select a different device later. Prefer a name or a name substring, "
        f"e.g. audio.device = \"{name.split('(')[0].strip()}\".",
        stacklevel=3,
    )


def estimate_output_latency_s(sd, device: Optional[int], block_size: int,
                              sample_rate: int) -> float:
    """Best-effort output latency estimate: PortAudio's report plus one block.

    Reported latency is measured from the *device* clock and does not include
    the block we are about to fill, so one block period is added.  This is an
    estimate for the diagnostics display, not a measurement - clocking the
    round trip properly needs a loopback cable.
    """
    try:
        info = sd.query_devices(device, kind="output")
        reported = float(info.get("default_low_output_latency", 0.0) or 0.0)
    except Exception:
        reported = 0.0
    return reported + block_size / float(sample_rate)


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #


class _OutputBase:
    """Shared bookkeeping for both backends."""

    def __init__(self, config: AudioConfig, graph: AudioGraphLike,
                 diagnostics: Diagnostics) -> None:
        self.config = config
        self.graph = graph
        self.diagnostics = diagnostics
        self.sample_rate = float(config.sample_rate)
        self.block_size = int(config.block_size)
        self.channels = int(config.channels)
        self.block_period_s = self.block_size / self.sample_rate

        self.guard = RealtimeGuard(self.block_period_s)
        self._prepared = False
        self._stop_event = threading.Event()
        self._started = False

    def prepare(self) -> None:
        if not self._prepared:
            self.graph.prepare(self.sample_rate, self.block_size)
            self._prepared = True

    def _record_block(self, elapsed: float) -> None:
        """Publish per-block telemetry.  Called from the audio thread.

        Cost is a handful of dict lookups and float stores - no allocation, and
        no formatting (formatting happens on the reporting thread).
        """
        load = self.guard.record(elapsed)
        diag = self.diagnostics
        diag.gauge("audio.block_ms", elapsed * 1e3)
        diag.gauge("audio.cpu_load", self.guard.cpu_load)
        diag.gauge("audio.cpu_load_peak", load)
        diag.gauge("audio.worst_ms", self.guard.worst_s * 1e3)
        diag.count("audio.blocks")
        diag.tick("audio.block_hz")
        # The RealtimeGuard owns these tallies authoritatively; mirror them so
        # the diagnostics display can show them without reaching into the guard.
        if self.guard.xruns:
            diag.set_counter("audio.xruns", self.guard.xruns)
        if self.guard.late_blocks:
            diag.set_counter("audio.late_blocks", self.guard.late_blocks)


# --------------------------------------------------------------------------- #
# Live output
# --------------------------------------------------------------------------- #


class LiveOutput(_OutputBase):
    """PortAudio output with a hard real-time-safe callback.

    Parameters
    ----------
    on_status
        Optional callback for PortAudio status flags (under/overflow).  Runs on
        PortAudio's thread, so it must not do anything expensive.
    """

    #: Number of consecutive failing blocks before the graph is declared dead.
    MAX_CONSECUTIVE_FAILURES = 16

    def __init__(self, config: AudioConfig, graph: AudioGraphLike,
                 diagnostics: Diagnostics,
                 on_status: Optional[Callable[[str], None]] = None) -> None:
        super().__init__(config, graph, diagnostics)
        self._sd = _import_sounddevice()
        self._stream = None
        self._on_status = on_status
        self._status_counts = {"input_overflow": 0, "output_underflow": 0, "priming_output": 0}
        self._callback_error: Optional[BaseException] = None
        self._consecutive_failures = 0
        self._fatal = False
        self.device_index: Optional[int] = None
        #: Set once the first callback has run, so callers can wait for audio.
        self.first_callback = threading.Event()

    # -- setup -------------------------------------------------------------- #

    def _device_kwargs(self) -> dict:
        """Resolve device, latency and exclusivity settings for PortAudio."""
        cfg = self.config
        device = resolve_device(cfg.device, kind="output")
        self.device_index = device
        kwargs: dict = {}
        if device is not None:
            kwargs["device"] = device

        # Check the requested rate is actually supported; falling back silently
        # would make every latency number in the diagnostics wrong.
        try:
            self._sd.check_output_settings(device=device, channels=self.channels,
                                           dtype=cfg.dtype, samplerate=self.sample_rate)
        except Exception as exc:
            raise RuntimeError(
                f"output device cannot do {self.channels}ch {self.sample_rate} Hz "
                f"{cfg.dtype}: {exc}\nAvailable devices:\n{describe_devices()}"
            ) from exc

        if cfg.latency is not None:
            kwargs["latency"] = float(cfg.latency)
        elif cfg.exclusive:
            # WASAPI exclusive mode needs an explicit low latency request.
            kwargs["latency"] = self.block_period_s * 2.0

        if cfg.exclusive and sys.platform.startswith("win"):
            try:
                kwargs["extra_settings"] = self._sd.WasapiSettings(exclusive=True)
            except Exception as exc:
                # Not fatal: shared mode still works, it is just higher latency.
                # Recorded rather than raised so the user sees why the latency
                # number is worse than they asked for.
                self.diagnostics.note("audio.exclusive", f"unavailable ({type(exc).__name__})")
        return kwargs

    def start(self) -> None:
        self.prepare()
        cfg = self.config
        kwargs = self._device_kwargs()
        if cfg.exclusive:
            # PortAudio maps a blocksize of 0 to "optimal", which defeats the
            # whole point when the caller explicitly asked for low latency.
            kwargs["blocksize"] = self.block_size

        self._stream = self._sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=self.channels,
            dtype=cfg.dtype,
            callback=self._callback,
            finished_callback=None,
            **kwargs,
        )
        self._stream.start()
        self._started = True

        latency = None
        try:
            latency = float(self._stream.latency)
        except Exception:
            latency = estimate_output_latency_s(self._sd, self.device_index,
                                               self.block_size, self.config.sample_rate)
        self.diagnostics.gauge("audio.latency_ms", latency * 1e3)
        device_name = self._describe_active_device()
        self.diagnostics.note("audio.device", device_name)

        # Say so when the output cannot carry the spatial cues. Printing to
        # speakers works, but the directions will be much weaker and the user
        # would otherwise read that as the spatialisation being wrong.
        global _ear_advisory_shown
        if not _ear_advisory_shown and not is_headphone_like(device_name):
            print()
            print(describe_ear_advisory(device_name))
            print()
            _ear_advisory_shown = True
            self.diagnostics.note("audio.ears", "speakers")
        self._apply_thread_priority()

    def _describe_active_device(self) -> str:
        """Name the device sound is actually going to.

        When no device was requested PortAudio uses the system default, and
        reporting that as the string "default" tells the user nothing at all -
        least of all whether it is the speakers or the headphones. The default is
        resolvable, so resolve it.
        """
        index = self.device_index
        try:
            if index is None:
                index = self._sd.default.device[1]
            dev = self._sd.query_devices(index)
            api = self._sd.query_hostapis(dev["hostapi"])["name"]
            return f"{dev['name'][:30]}({api})"
        except Exception:
            return "default"

    def _apply_thread_priority(self) -> None:
        """Best-effort priority bump for the audio thread.

        On Linux this is a no-op unless the process has the privileges to change
        scheduling policy, in which case a warning in the log is more useful than
        an exception.  Real deployment on a Pi wants ``chrt``/``rtkit`` rather
        than anything we can do from here; this is a nudge, not a guarantee.
        """
        if self.config.thread_priority == "normal":
            return
        try:  # pragma: no cover - platform dependent
            if sys.platform.startswith("win"):
                import ctypes
                handle = ctypes.windll.kernel32.GetCurrentThread()
                # THREAD_PRIORITY_TIME_CRITICAL = 15, ABOVE_NORMAL = 1
                level = 15 if self.config.thread_priority == "realtime" else 2
                ctypes.windll.kernel32.SetThreadPriority(handle, level)
            else:
                import os
                if hasattr(os, "sched_setscheduler"):
                    policy = (os.SCHED_RR if self.config.thread_priority == "realtime"
                              else os.SCHED_OTHER)
                    param = os.sched_param(0)
                    os.sched_setscheduler(0, policy, param)
        except Exception as exc:
            self.diagnostics.note("audio.priority", f"unavailable ({type(exc).__name__})")

    # -- real-time callback ------------------------------------------------- #

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any,
                  status: Any) -> None:
        """The audio callback.

        Contract: no allocation, no locks, no I/O, and - importantly - **no
        exception may escape**, because letting one propagate terminates the
        PortAudio stream.

        A single bad block is therefore absorbed: the error is recorded, the
        block is filled with digital silence, and audio continues.  Only after
        ``MAX_CONSECUTIVE_FAILURES`` consecutive failures do we stop trying and
        flag a fatal condition for the control thread, because at that point the
        graph is genuinely broken and continuing would just emit nonsense
        (spec section 23).
        """
        t0 = time.perf_counter()
        try:
            if status:
                if status.output_underflow:
                    self._status_counts["output_underflow"] += 1
                if status.input_overflow:
                    self._status_counts["input_overflow"] += 1
                if status.priming_output:
                    self._status_counts["priming_output"] += 1
                if self._on_status is not None:
                    self._on_status(str(status))

            self.graph.render(outdata)
            self._consecutive_failures = 0
        except BaseException as exc:  # noqa: BLE001 - must not escape the callback
            self._callback_error = exc
            self._consecutive_failures += 1
            self._status_counts["graph_errors"] = self._status_counts.get("graph_errors", 0) + 1
            outdata.fill(0.0)
            if self._consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES:
                # Stop producing garbage and let the control loop handle it.
                self._fatal = True
        finally:
            self._record_block(time.perf_counter() - t0)
            if not self.first_callback.is_set():
                self.first_callback.set()

    # -- teardown ----------------------------------------------------------- #

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._started = False

    def check_healthy(self) -> None:
        """Raise if the audio graph has failed fatally.

        Called from the control loop.  Transient single-block errors are
        reported through :attr:`status_counts` instead, so they degrade the
        sound rather than taking the system down.
        """
        if self._fatal:
            raise RuntimeError(
                f"audio graph failed {self._consecutive_failures} blocks in a row: "
                f"{self._callback_error!r}"
            ) from self._callback_error

    @property
    def status_counts(self) -> dict:
        return dict(self._status_counts)

    @property
    def is_running(self) -> bool:
        return self._started

    def __enter__(self) -> "LiveOutput":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Offline output
# --------------------------------------------------------------------------- #


class OfflineOutput(_OutputBase):
    """Render the same graph to a WAV file, faster than real time.

    Used by ``--render-to-wav`` and by the automated tests, where determinism
    matters more than wall-clock timing.  Timing telemetry is still recorded, so
    the CPU cost of the graph is measured even when no sound card is involved -
    that is how the "will this fit on a Pi?" question gets answered without a Pi.
    """

    def __init__(self, config: AudioConfig, graph: AudioGraphLike,
                 diagnostics: Diagnostics, path: str | Path,
                 duration_s: float = 10.0, *, realtime: bool = False) -> None:
        super().__init__(config, graph, diagnostics)
        self.path = Path(path)
        self.duration_s = float(duration_s)
        self.realtime = bool(realtime)
        self.blocks_rendered = 0

    def start(self) -> None:
        self.prepare()
        self._started = True

    def run(self, per_block: Optional[Callable[[int, float], None]] = None) -> Path:
        """Render the requested duration and write the file.

        Parameters
        ----------
        per_block
            Optional callback invoked before each block as
            ``per_block(index, timestamp)``.  This is how the caller drives a
            simulated target in lock-step with the render, which makes offline
            output deterministic: the scenario advances by exactly one update
            interval per N blocks rather than whenever the CPU happens to get
            there.  Using this hook rather than reimplementing the loop keeps
            block timing and telemetry in one place.
        """
        self.start()
        n_blocks = int(math.ceil(self.duration_s * self.sample_rate / self.block_size))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        block = np.zeros((self.block_size, self.channels), dtype=np.float32)

        with wave.open(str(self.path), "wb") as wav:
            wav.setnchannels(self.channels)
            wav.setsampwidth(2)  # 16-bit: enough for inspection, half the size
            wav.setframerate(int(self.sample_rate))
            for index in range(n_blocks):
                if per_block is not None:
                    per_block(index, index * self.block_period_s)
                t0 = time.perf_counter()
                block.fill(0.0)
                self.graph.render(block)
                self._record_block(time.perf_counter() - t0)
                self.blocks_rendered += 1
                # Clip only at the writing boundary; the graph works in floats.
                pcm = np.clip(block, -1.0, 1.0)
                wav.writeframes((pcm * 32767.0).astype("<i2").tobytes())
                if self.realtime:
                    target = t0 + self.block_period_s
                    delay = target - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
        self._started = False
        return self.path

    def stop(self) -> None:
        self._started = False

    @property
    def is_running(self) -> bool:
        return self._started

    def __enter__(self) -> "OfflineOutput":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Live target-state pump for offline/headless use
# --------------------------------------------------------------------------- #


class NullOutput:
    """Render the audio graph and discard the samples.

    Exists so the system can be watched on a machine with no sound card at all.
    Deliberately still renders rather than skipping audio: the pointer position,
    the smoothing and the motion cues are all produced by the render, so a version
    that skipped it would show every target as absent and teach the user nothing.

    The pacing is wall-clock, matching what a real device would demand, so the
    reported CPU load is the load the real thing would see.
    """

    def __init__(self, config, graph, diagnostics) -> None:
        self.config = config
        self.graph = graph
        self.diagnostics = diagnostics
        self.block_size = int(config.block_size)
        self.channels = int(config.channels)
        self.sample_rate = float(config.sample_rate)
        self.block_period_s = self.block_size / self.sample_rate
        self.blocks_rendered = 0
        self.worst_block_ms = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self.diagnostics.note("audio.device", "none (--no-audio) - samples discarded")
        self._thread = threading.Thread(target=self._run, name="null-output",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import time
        block = np.zeros((self.block_size, self.channels), dtype=np.float32)
        period_ms = self.block_period_s * 1e3
        next_block = time.perf_counter()
        while not self._stop_event.is_set():
            started = time.perf_counter()
            block.fill(0.0)
            self.graph.render(block)
            elapsed_ms = (time.perf_counter() - started) * 1e3
            self.blocks_rendered += 1
            self.worst_block_ms = max(self.worst_block_ms, elapsed_ms)
            self.diagnostics.gauge("audio.latency_ms", 0.0)
            self.diagnostics.gauge("audio.block_ms", elapsed_ms)
            self.diagnostics.gauge("audio.cpu_load", elapsed_ms / period_ms)
            self.diagnostics.gauge("audio.worst_ms", self.worst_block_ms)

            next_block += self.block_period_s
            delay = next_block - time.perf_counter()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                # Fell behind: resynchronise rather than accumulating a backlog.
                next_block = time.perf_counter()

    def check_healthy(self) -> None:
        """Nothing to check: no device, so no xruns and no disconnects."""

    def describe(self) -> str:
        return (f"no output device; {self.blocks_rendered} blocks rendered, "
                f"worst {self.worst_block_ms:.2f} ms")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


class TargetPublisher:
    """Drives a vision/simulation source in a background thread and publishes
    its :class:`~soundvision.core.target_state.TargetState` into a slot.

    The audio callback then runs unchanged, reading the slot exactly as it does
    with a real camera.  This is the single mechanism behind spec section 21:
    simulation and real vision differ only in what fills the slot.
    """

    def __init__(self, source: Callable[[], Any], slot: Any, *,
                 update_hz: float = 30.0, diagnostics: Optional[Diagnostics] = None,
                 on_update: Optional[Callable[[Any], None]] = None) -> None:
        self.source = source
        self.slot = slot
        self.period_s = 1.0 / update_hz if update_hz > 0 else 0.0
        self.diagnostics = diagnostics
        self.on_update = on_update
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.updates = 0

    def _run(self) -> None:
        next_t = now()
        while not self._stop.is_set():
            try:
                state = self.source()
                if state is not None:
                    self.slot.publish(state)
                    self.updates += 1
                    if self.on_update is not None:
                        self.on_update(state)
                    if self.diagnostics is not None:
                        self.diagnostics.tick("vision.frame_hz")
            except Exception as exc:  # keep the pump alive; report and continue
                if self.diagnostics is not None:
                    self.diagnostics.note("target.source_error", f"{type(exc).__name__}")
            next_t += self.period_s
            sleep_for = next_t - now()
            if sleep_for > 0:
                self._stop.wait(sleep_for)
            else:
                # Fell behind: resynchronise rather than accumulating lag.
                next_t = now()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="target-publisher",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "TargetPublisher":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
