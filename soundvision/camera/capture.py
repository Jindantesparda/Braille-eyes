"""Camera capture (spec sections 2 and 3).

Two cameras, one timestamped frame each, paired as tightly as the hardware
allows.  The design decisions that matter:

**Timestamp at capture, not at use.**  A frame is stamped the instant
``read()`` returns.  Stamping later would fold the pipeline's own latency into
the pairing decision and hide exactly the problem the timestamps exist to detect.

**Warm-up frames are discarded.**  Consumer cameras deliver the first several
frames with auto-exposure and auto-white-balance still settling.  Those frames
have different photometry from the steady state, which corrupts stereo matching
(a disparity search assumes both images see the same scene radiometrically), so
the capture layer throws them away rather than letting them reach the disparity
stage.

**Auto-exposure and auto-focus are disabled by default.**  Both cause the
photometry to drift *between* the two cameras of a pair, which is the single
most damaging thing that can happen to stereo matching.  They are configurable
because some hardware refuses to disable them and refusing to run would be worse.

**The backend is selected, not assumed.**  V4L2, MSMF and DSHOW behave
differently, especially about whether they honour a requested resolution and
frame rate.  The layer verifies what it actually got and reports the difference
rather than silently running at the wrong resolution - which would invalidate the
calibration, since intrinsics are resolution-specific.

Threading: a camera owns a reader thread so that a slow or blocking driver read
cannot stall the processing loop.  The reader thread only stores the newest frame
and its timestamp; no image processing happens there.
"""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import CameraConfig

__all__ = [
    "Frame",
    "CameraDevice",
    "StereoCameraPair",
    "list_cameras",
    "describe_cameras",
    "open_backend",
]


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "OpenCV is required for camera capture. Install it with "
            "`pip install opencv-python` (on a Raspberry Pi prefer "
            "`sudo apt install python3-opencv` for the hardware-accelerated build)."
        ) from exc


#: Backend preference per platform, best first.  V4L2 is the only one on Linux
#: that reliably reports and honours frame timestamps and disables auto-exposure.
_BACKEND_PREFERENCE = {
    "linux": ("V4L2", "ANY"),
    "win32": ("MSMF", "DSHOW", "ANY"),
    "darwin": ("AVFOUNDATION", "ANY"),
}


def open_backend(name: str) -> int:
    """Map a backend name to an OpenCV capture API constant."""
    cv2 = _import_cv2()
    mapping = {
        "ANY": cv2.CAP_ANY,
        "V4L2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "MSMF": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "DSHOW": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "AVFOUNDATION": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
        "GSTREAMER": getattr(cv2, "CAP_GSTREAMER", cv2.CAP_ANY),
    }
    key = name.upper()
    if key not in mapping:
        raise ValueError(f"unknown camera backend {name!r}; "
                         f"choose from {sorted(mapping)}")
    return mapping[key]


def _platform_key() -> str:
    system = platform.system().lower()
    if system.startswith("win"):
        return "win32"
    if system.startswith("darwin"):
        return "darwin"
    return "linux"


def list_cameras(max_index: int = 8, *, probe: bool = True) -> List[dict]:
    """Enumerate camera indices that can actually deliver a frame.

    Probing with a real ``read()`` is slower than checking ``isOpened()`` but is
    the only reliable method: several Windows backends report a device as opened
    and then never produce a frame.
    """
    cv2 = _import_cv2()
    found: List[dict] = []
    for index in range(max_index):
        cap = None
        try:
            cap = cv2.VideoCapture(index, cv2.CAP_ANY)
            if not cap.isOpened():
                continue
            if not probe:
                found.append({"index": index, "opened": True})
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            found.append({
                "index": index,
                "opened": True,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "channels": int(frame.shape[2]) if frame.ndim == 3 else 1,
            })
        except Exception:
            continue
        finally:
            if cap is not None:
                cap.release()
    return found


def describe_cameras(max_index: int = 8) -> str:
    """Human-readable camera list, for ``run.py cameras``."""
    cameras = list_cameras(max_index=max_index)
    lines = ["Camera devices found by probing indices 0..%d:" % (max_index - 1)]
    if not cameras:
        lines.append("  (none)")
        lines.append("")
        lines.append("Check that the cameras are connected and not in use by another "
                     "application. On Linux, ensure the user is in the 'video' group.")
        return "\n".join(lines)
    for cam in cameras:
        if cam.get("probe_failed"):
            lines.append(f"  [{cam['index']:2d}] opened but produced no frame")
        else:
            lines.append(f"  [{cam['index']:2d}] {cam.get('width', '?'):>4} x "
                         f"{cam.get('height', '?'):<4}")
    lines.append("")
    lines.append("Note: two indices may be the same physical device exposed twice. "
                 "Verify by covering one lens.")
    return "\n".join(lines)


@dataclass
class Frame:
    """One captured image plus everything needed to reason about its timing."""

    image: np.ndarray
    #: Monotonic capture time, seconds.
    timestamp: float
    #: Frame number as reported by the driver, if available.
    index: int = -1
    #: Which camera produced it ("left" / "right").
    role: str = ""
    #: True if the frame was synthesised because the camera failed.
    synthetic: bool = False

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.image.shape)

    @property
    def size(self) -> Tuple[int, int]:
        """``(width, height)``."""
        return int(self.image.shape[1]), int(self.image.shape[0])


@dataclass
class StereoPair:
    """A time-matched left/right frame pair (spec section 2)."""

    left: Frame
    right: Frame
    #: |t_left - t_right| in seconds; the quantity the sync policy gates on.
    dt_s: float = 0.0
    #: True when the pair came from a shared hardware trigger.
    hardware_synced: bool = False

    @property
    def dt_ms(self) -> float:
        return self.dt_s * 1e3

    @property
    def timestamp(self) -> float:
        """Pair timestamp: the later of the two, so nothing is used before it
        was captured."""
        return max(self.left.timestamp, self.right.timestamp)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.left.shape


class CameraDevice:
    """One camera, with a reader thread that keeps only the newest frame."""

    def __init__(self, index: int, config: CameraConfig, role: str,
                 *, backend: str = "auto") -> None:
        self.cv2 = _import_cv2()
        self.index = int(index)
        self.config = config
        self.role = role
        self.requested_backend = backend
        self.backend_name = ""
        self.cap = None

        self._frame: Optional[Frame] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.frames_captured = 0
        self.read_failures = 0
        #: Measured resolution, which may differ from what was requested.
        self.width = 0
        self.height = 0
        self.actual_fps = 0.0
        self._last_ts = 0.0
        self._fps_estimate = 0.0

    # -- lifecycle ---------------------------------------------------------- #

    def open(self) -> None:
        """Open the device and apply the requested settings."""
        backends = ([self.requested_backend] if self.requested_backend != "auto"
                    else list(_BACKEND_PREFERENCE[_platform_key()]))
        last_error: Optional[Exception] = None

        for name in backends:
            try:
                api = open_backend(name)
            except (ValueError, AttributeError):
                continue
            cap = self.cv2.VideoCapture(self.index, api)
            if not cap.isOpened():
                cap.release()
                continue
            if self._configure(cap):
                self.cap = cap
                self.backend_name = name
                return
            cap.release()
            last_error = RuntimeError(f"{name} opened but could not be configured")

        raise RuntimeError(
            f"could not open {self.role} camera at index {self.index} with any of "
            f"{backends}. Last error: {last_error}. "
            f"Available cameras:\n{describe_cameras()}"
        )

    def _configure(self, cap) -> bool:
        """Apply resolution, frame rate and the photometry settings."""
        cv2 = self.cv2
        cfg = self.config
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)

        # Disable the automatic controls, which are actively harmful for stereo:
        # two cameras settling independently produce different photometry, and a
        # disparity search assumes both images see the same scene the same way.
        # These properties are ignored by some drivers, which is not an error.
        for prop_name, value in (
            ("CAP_PROP_AUTOFOCUS", 0),
            ("CAP_PROP_AUTO_EXPOSURE", 0),
            ("CAP_PROP_AUTO_WB", 0),
        ):
            prop = getattr(cv2, prop_name, None)
            if prop is not None:
                try:
                    cap.set(prop, value)
                except Exception:
                    pass

        if cfg.fourcc:
            fourcc = cv2.VideoWriter_fourcc(*cfg.fourcc[:4].ljust(4))
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        # Ask the driver to hold only one frame, so read() returns the newest
        # frame instead of working through a backlog.  A backlog is the largest
        # single source of avoidable latency in a capture pipeline.
        for prop_name in ("CAP_PROP_BUFFERSIZE",):
            prop = getattr(cv2, prop_name, None)
            if prop is not None:
                try:
                    cap.set(prop, 1)
                except Exception:
                    pass

        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        if self.width <= 0 or self.height <= 0:
            # Fall back to a probe read, which some drivers need before they
            # report the geometry.
            ok, frame = cap.read()
            if not ok or frame is None:
                return False
            self.height, self.width = int(frame.shape[0]), int(frame.shape[1])
        return True

    def start(self) -> None:
        if self.cap is None:
            self.open()
        self._stop.clear()
        # Discard the warm-up frames before the reader starts, so the first frame
        # the pipeline ever sees is already in the steady state.
        self.warm_up()
        self._thread = threading.Thread(target=self._run, name=f"cam-{self.role}",
                                        daemon=True)
        self._thread.start()

    def warm_up(self, count: int = 8) -> None:
        """Read and discard frames while auto-exposure settles."""
        if self.cap is None:
            return
        for _ in range(max(0, count)):
            self.cap.read()

    def _run(self) -> None:
        """Reader thread: store the newest frame and its timestamp.

        No processing happens here.  The timestamp is taken immediately after
        ``read()`` returns, because that is the closest available proxy for the
        moment of exposure, and stamping later would fold our own latency into
        the synchronisation decision.
        """
        while not self._stop.is_set():
            ok, image = self.cap.read()
            timestamp = time.perf_counter()
            if not ok or image is None:
                self.read_failures += 1
                # Back off briefly on failure instead of spinning on a dead
                # device, which would burn a core and flood the log.
                self._stop.wait(0.005)
                continue
            frame = Frame(image=image, timestamp=timestamp,
                          index=self.frames_captured, role=self.role)
            with self._lock:
                self._frame = frame
                self.frames_captured += 1
                if self._last_ts > 0.0:
                    dt = timestamp - self._last_ts
                    if dt > 0.0:
                        instant = 1.0 / dt
                        self._fps_estimate = (0.9 * self._fps_estimate + 0.1 * instant
                                              if self._fps_estimate > 0 else instant)
                self._last_ts = timestamp

    def read(self) -> Optional[Frame]:
        """Newest frame, or ``None`` if nothing new has arrived."""
        with self._lock:
            return self._frame

    def snapshot(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.image

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # -- diagnostics -------------------------------------------------------- #

    @property
    def measured_fps(self) -> float:
        return self._fps_estimate

    def describe(self) -> str:
        return (f"{self.role} idx{self.index} {self.width}x{self.height} "
                f"{self.backend_name} {self.measured_fps:.1f}fps "
                f"(req {self.config.width}x{self.config.height} "
                f"{self.config.fps:.0f}fps)")

    def resolution_matches_request(self) -> bool:
        return (self.width == self.config.width and self.height == self.config.height)


class StereoCameraPair:
    """Two :class:`CameraDevice` objects plus the pairing policy.

    The synchronisation policy lives in
    :class:`soundvision.camera.synchronization.StereoPairer`; this class only
    owns the devices and forwards newest frames to it.
    """

    def __init__(self, config: CameraConfig, *, backend: str = "auto") -> None:
        self.config = config
        self.left = CameraDevice(config.left_index, config, "left", backend=backend)
        self.right = CameraDevice(config.right_index, config, "right", backend=backend)

    def start(self) -> None:
        # Open both before starting either reader, so a failure on the second
        # camera does not leave the first one streaming into nothing.
        self.left.open()
        self.right.open()
        self.left.start()
        self.right.start()

    def stop(self) -> None:
        for device in (self.left, self.right):
            try:
                device.stop()
            except Exception:
                pass

    def newest(self) -> Tuple[Optional[Frame], Optional[Frame]]:
        return self.left.read(), self.right.read()

    def check_resolutions(self) -> List[str]:
        """Warn if a camera is not running at the requested resolution.

        This matters more than it looks: intrinsics are resolution-specific, so a
        camera that quietly falls back to 640x480 while the calibration was done
        at 1280x720 produces systematically wrong depth.
        """
        problems = []
        for device in (self.left, self.right):
            if device.width <= 0:
                continue
            if not device.resolution_matches_request():
                problems.append(
                    f"{device.role} camera is running at {device.width}x{device.height} "
                    f"but {self.config.width}x{self.config.height} was requested; "
                    f"recalibrate at the resolution actually in use"
                )
        return problems

    def describe(self) -> str:
        return (f"left:  {self.left.describe()}\n"
                f"right: {self.right.describe()}\n"
                f"baseline: set by calibration")

    def __enter__(self) -> "StereoCameraPair":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
