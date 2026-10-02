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
def gui_available(cv2_module) -> bool:
    """Whether this OpenCV build can actually open a window.

    The headless wheels leave imshow out entirely, which is a build property, not
    a fault. Checking for it here means callers can say so instead of raising an
    AttributeError from inside a render loop.
    """
    return hasattr(cv2_module, "imshow") and hasattr(cv2_module, "waitKey")


GUI_UNAVAILABLE_MESSAGE = (
    "This OpenCV build cannot open windows (opencv-python-headless).\n"
    "  The camera preview and the control panel need the GUI build.\n"
    "  Everything else works headless: use --no-ui, --no-show, or save frames\n"
    "  with tools/grab_frames.py."
)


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
                 *, backend: Optional[str] = None,
                 request_size: Optional[Tuple[int, int]] = None) -> None:
        self.cv2 = _import_cv2()
        self.index = int(index)
        self.config = config
        self.role = role
        # None means "whatever the config says".  A literal default of "auto" here
        # would silently override camera.backend for every caller that did not pass
        # one, which is all of them - so the setting looked supported while doing
        # nothing.  It matters: on Windows the auto preference resolves to MSMF,
        # which opens some devices, reports the right resolution, and then never
        # delivers a frame.
        self.requested_backend = backend if backend is not None else config.backend
        # Some layouts need a device opened at a size other than the per-view
        # config size: a single-device stereo module must be asked for the whole
        # frame, which is twice as wide (or tall) as one view.  None means "use
        # the config", which is the two-device case.
        self._request_size = request_size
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

    def _delivers_frames(self, cap, attempts: int = 12) -> bool:
        """Whether an opened, configured capture actually produces an image.

        A backend that opens and reports the right resolution but never delivers a
        frame is not usable, and on Windows that is exactly what MSMF does with
        this class of stereo module. Without this check the backend loop accepted
        MSMF and never reached DSHOW, so `camera.backend` had to be hardcoded per
        platform. Requiring a frame makes "auto" correct everywhere.

        The frames read here are discarded; the reader thread re-reads from
        scratch, and the warm-up would have thrown them away regardless.
        """
        for _ in range(max(1, attempts)):
            try:
                ok, frame = cap.read()
            except Exception:
                return False
            if ok and frame is not None and frame.size > 0:
                return True
        return False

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
            if self._configure(cap) and self._delivers_frames(cap):
                self.cap = cap
                self.backend_name = name
                return
            cap.release()
            last_error = RuntimeError(
                f"{name} opened but never produced a usable frame")

        if len(backends) > 1:
            # Every candidate was tried. Say which, because "could not open" is
            # misleading when the real cause is a backend that opened and then
            # stayed silent.
            print(f"WARNING: no working backend for camera index {self.index} "
                  f"(tried {', '.join(backends)})")

        raise RuntimeError(
            f"could not open {self.role} camera at index {self.index} with any of "
            f"{backends}. Last error: {last_error}. "
            f"Available cameras:\n{describe_cameras()}"
        )

    def _configure(self, cap) -> bool:
        """Apply resolution, frame rate and the photometry settings."""
        cv2 = self.cv2
        cfg = self.config
        want_w, want_h = self.request_size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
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

    @property
    def request_size(self) -> Tuple[int, int]:
        """``(width, height)`` asked of the driver.

        This is the per-view config size for a two-device setup, and the full
        (double-width or double-height) frame for a single-device stereo module.
        """
        if self._request_size is not None:
            return self._request_size
        return int(self.config.width), int(self.config.height)

    def describe(self) -> str:
        want_w, want_h = self.request_size
        return (f"{self.role} idx{self.index} {self.width}x{self.height} "
                f"{self.backend_name} {self.measured_fps:.1f}fps "
                f"(req {want_w}x{want_h} {self.config.fps:.0f}fps)")

    def resolution_matches_request(self) -> bool:
        want_w, want_h = self.request_size
        return self.width == want_w and self.height == want_h


class StereoCameraPair:
    """Two :class:`CameraDevice` objects plus the pairing policy.

    The synchronisation policy lives in
    :class:`soundvision.camera.synchronization.StereoPairer`; this class only
    owns the devices and forwards newest frames to it.
    """

    def __init__(self, config: CameraConfig, *, backend: Optional[str] = None) -> None:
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

    @property
    def request_size(self) -> Tuple[int, int]:
        """What each device is asked for. Both views, so the per-view size."""
        return int(self.config.width), int(self.config.height)

    @property
    def view_size(self) -> Tuple[int, int]:
        """Size of ONE view, in pixels.

        The layout-independent way to ask. With two devices it is simply what the
        left camera is running at; with one device carrying both views it is half
        the frame. Calibration, rectification and the intrinsics all describe a
        single view, so this - not the frame size - is what they need.

        Falls back to the configured size before the camera has been opened, the
        same way SingleDeviceStereo does, so the two are interchangeable in code
        that reads this without having started capture.
        """
        if self.left.width > 0 and self.left.height > 0:
            return int(self.left.width), int(self.left.height)
        return int(self.config.width), int(self.config.height)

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


# --------------------------------------------------------------------------- #
# Single-device stereo: both views carried in one frame
# --------------------------------------------------------------------------- #

def split_frame(image: np.ndarray, layout: str, fraction: float = 0.5,
                inner_margin: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Split one frame carrying both views into two images.

    ``layout`` is ``"side-by-side"`` (left half, right half) or ``"top-bottom"``
    (upper half, lower half).  ``fraction`` is where the split falls: 0.5 is
    exactly the middle.

    ``inner_margin`` discards this many pixels from the inner edge of *each* view,
    for a module whose two sensors are not adjacent and which therefore has a band
    of dead pixels down the middle of the frame.  A single cut point cannot express
    that on its own, because the dead band has to fall inside one view or the
    other.  Leaving it in place is not harmless either: the disparity search would
    match that flat band against real texture and report a confident, wrong depth
    along one edge of the view.  In an assistive device that is a phantom obstacle.

    The two results are cropped to a common size.  They can only differ by one
    pixel, when the split dimension is odd, but they must be identical for
    rectification and the disparity search to work at all - so this fails safe
    rather than leaving the mismatch for the depth stage to trip over.
    """
    height, width = image.shape[:2]
    margin = max(0, int(inner_margin))
    if layout == "side-by-side":
        if width < 2:
            raise ValueError(f"frame is {width}px wide, too narrow to split")
        cut = max(1, min(width - 1, int(round(width * fraction))))
        first, second = image[:, :cut], image[:, cut:]
        if margin:
            if cut - margin < 1 or second.shape[1] - margin < 1:
                raise ValueError(
                    f"inner_margin of {margin}px would empty a view of a "
                    f"{width}px frame split at {cut}")
            first, second = first[:, :-margin], second[:, margin:]
    elif layout == "top-bottom":
        if height < 2:
            raise ValueError(f"frame is {height}px tall, too short to split")
        cut = max(1, min(height - 1, int(round(height * fraction))))
        first, second = image[:cut, :], image[cut:, :]
        if margin:
            if cut - margin < 1 or second.shape[0] - margin < 1:
                raise ValueError(
                    f"inner_margin of {margin}px would empty a view of a "
                    f"{height}px frame split at {cut}")
            first, second = first[:-margin, :], second[margin:, :]
    else:
        raise ValueError(f"unknown stereo layout {layout!r}")

    rows = min(first.shape[0], second.shape[0])
    cols = min(first.shape[1], second.shape[1])
    if first.shape[0] != rows or first.shape[1] != cols:
        first = first[:rows, :cols]
    if second.shape[0] != rows or second.shape[1] != cols:
        second = second[:rows, :cols]
    return first, second


class SingleDeviceStereo:
    """Both stereo views from one capture device, in a single frame.

    Same interface as :class:`StereoCameraPair`, so the rest of the pipeline does
    not care which is in use.

    Two things make this layout different, and both are in its favour:

    **Timing.** The two views come out of one frame, so they were captured
    simultaneously by construction.  ``dt_s`` is exactly zero and the pair is
    genuinely hardware synchronised, rather than two USB cameras whose streams
    drift apart and whose rolling shutters expose the scene at measurably
    different moments.  This is the one advantage the single-device modules have,
    and it is a real one for depth.

    **Resolution.** One sensor readout is shared, so asking for two N-wide views
    means asking the driver for a 2N-wide frame.  ``camera.width``/``height`` in
    the config stay the *per-view* size, which keeps calibration, rectification
    and the depth maths identical between the two layouts.  Getting this wrong is
    easy and shows up only as wrong depth, so ``check_resolutions`` compares
    against the full requested size.
    """

    def __init__(self, config: CameraConfig, *, backend: Optional[str] = None) -> None:
        self.config = config
        if config.layout == "side-by-side":
            full = (int(config.width) * 2, int(config.height))
        elif config.layout == "top-bottom":
            full = (int(config.width), int(config.height) * 2)
        else:
            raise ValueError(
                f"SingleDeviceStereo does not handle layout {config.layout!r}; "
                f"use open_stereo_camera()")
        self.request_size = full
        self.source = CameraDevice(config.device_index, config, "stereo",
                                   backend=backend, request_size=full)
        self.frames_split = 0
        #: Set when the driver returns something other than the requested frame.
        self.actual_view_size: Optional[Tuple[int, int]] = None

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        self.source.open()
        self.source.start()

    def stop(self) -> None:
        try:
            self.source.stop()
        except Exception:
            pass

    # -- frames ------------------------------------------------------------- #

    def newest(self) -> Tuple[Optional[Frame], Optional[Frame]]:
        frame = self.source.read()
        if frame is None:
            return None, None
        left_image, right_image = split_frame(
            frame.image, self.config.layout, self.config.split_fraction,
            self.config.inner_margin_px)
        if self.config.swap_eyes:
            left_image, right_image = right_image, left_image
        self.actual_view_size = (int(left_image.shape[1]), int(left_image.shape[0]))
        # Identical timestamp and index: these are one readout, not two.  Giving the
        # right eye the left eye's timestamp is not an approximation here, it is
        # exactly correct, and it makes the pairing stage a no-op.
        left = Frame(left_image, frame.timestamp, frame.index, "left",
                     frame.synthetic)
        right = Frame(right_image, frame.timestamp, frame.index, "right",
                      frame.synthetic)
        self.frames_split += 1
        return left, right

    @property
    def view_size(self) -> Tuple[int, int]:
        """Size of ONE view, in pixels. See StereoCameraPair.view_size."""
        if self.actual_view_size is not None:
            return self.actual_view_size
        return int(self.config.width), int(self.config.height)

    def check_resolutions(self) -> List[str]:
        problems: List[str] = []
        if self.source.width <= 0:
            return problems
        want_w, want_h = self.request_size
        if (self.source.width, self.source.height) != (want_w, want_h):
            problems.append(
                f"stereo device gave {self.source.width}x{self.source.height} but "
                f"{want_w}x{want_h} was requested for the '{self.config.layout}' "
                f"layout; the views will not be "
                f"{self.config.width}x{self.config.height}, so recalibrate at the "
                f"resolution actually in use"
            )
        elif self.actual_view_size is not None and self.actual_view_size != (
                int(self.config.width), int(self.config.height)):
            problems.append(
                f"views are {self.actual_view_size[0]}x{self.actual_view_size[1]} "
                f"but the config says {self.config.width}x{self.config.height}"
            )
        return problems

    def describe(self) -> str:
        view = self.actual_view_size
        per_view = (f"{view[0]}x{view[1]}" if view
                    else f"{self.config.width}x{self.config.height} (requested)")
        eyes = "right,left (swapped)" if self.config.swap_eyes else "left,right"
        margin = (f", inner margin {self.config.inner_margin_px}px"
                  if self.config.inner_margin_px else "")
        return (f"single device idx{self.source.index}, layout "
                f"'{self.config.layout}' at {self.config.split_fraction:.3f}"
                f"{margin}, eyes {eyes}\n"
                f"  source: {self.source.describe()}\n"
                f"  per view: {per_view}\n"
                f"  baseline: set by calibration")

    def __enter__(self) -> "SingleDeviceStereo":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def open_stereo_camera(config: CameraConfig, *, backend: Optional[str] = None):
    """Build whichever capture object ``camera.layout`` asks for.

    ``"dual"`` (the default) opens two devices - ``left_index`` and
    ``right_index``.  ``"side-by-side"`` and ``"top-bottom"`` open a single device
    at ``device_index`` and split each frame.
    """
    if config.layout == "dual":
        return StereoCameraPair(config, backend=backend)
    return SingleDeviceStereo(config, backend=backend)

