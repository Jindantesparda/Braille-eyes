"""Interactive control panel for the manual spatial-audio test.

An OpenCV window with two orthogonal views of the space and a set of sliders, so
the object can be placed anywhere and watched while it is heard.  OpenCV is already
a dependency and is the only GUI toolkit here that is present on every target
platform, including a headless Raspberry Pi image with a desktop installed; adding
matplotlib for this would be a new dependency for a debugging aid.

What is on screen
-----------------
::

    +---------------------------+  Plan view (looking down)
    |        rings at 1 m       |    +X right, +Z up the screen
    |      o <- the object      |    a trail shows where it has been
    +---------------------------+
    |                           |  Elevation view (from the side)
    |      o                    |    +Z right, +Y up
    +---------------------------+
    |  d=2.00m az=+0.0 el=+0.0  |  Readout: the numbers the audio is using
    +---------------------------+

The readings are taken from the *snapshot the audio received*, not from the slider
positions, so a discrepancy between what you set and what is being rendered is
visible rather than hidden.  That is the whole point of the panel: it is a
measurement of the pipeline, not a decoration.

Interaction
-----------
Sliders place the object and set the effect strengths.  Keyboard nudges and presets
are faster for the directions that matter.  Press ``h`` in the window for the full
list.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np

from .manual import PRESETS, MotionMode, ManualSnapshot, ManualTargetController

__all__ = ["ControlPanel", "run_panel"]

# Palette, in OpenCV's BGR order.
_BG = (26, 22, 20)
_GRID = (70, 62, 58)
_RING = (96, 88, 80)
_AXIS = (120, 108, 96)
_LISTENER = (255, 220, 60)
_OBJECT = (120, 255, 120)
_TRAIL = (70, 150, 80)
_TEXT = (225, 225, 225)
_MUTED = (150, 150, 150)
_WARN = (80, 170, 255)
_ACCENT = (255, 190, 90)

#: Nudge sizes the user can step through, metres.
_STEPS: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0)

#: Occlusion levels the ``o`` key steps through.
_OCCLUSION_STEPS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _cv2():
    import cv2  # noqa: PLC0415
    return cv2


class ControlPanel:
    """Draws the space and translates mouse/keyboard input into controller calls."""

    WINDOW = "Sound Vision - manual spatial audio test"

    def __init__(self, controller: ManualTargetController, *,
                 far_limit_m: float = 8.0, panel_width: int = 420,
                 panel_height: int = 300) -> None:
        self.controller = controller
        self.far_limit_m = float(far_limit_m)
        self.panel_width = int(panel_width)
        self.panel_height = int(panel_height)

        self.step_index = 2                       # 0.25 m
        self.show_help = True
        self.quit_requested = False
        self.status_lines: List[str] = []

        #: Recent path, so motion is visible on the plan view.  Sampled by distance
        #: rather than by frame: a stationary object would otherwise flush the
        #: history of where it has actually been.
        self._trail: Deque[Tuple[float, float, float]] = deque(maxlen=400)
        self._trail_min_step_m = 0.02

        # Slider bookkeeping.  The sliders are the only widget OpenCV offers, so
        # the position is mirrored into them and tracked by value to work out
        # whether the user has moved one.
        self._ui_position = controller.position
        self._last_slider = self._to_slider(self._ui_position)
        self._push_to_sliders = True
        self._last_occlusion_slider = int(round(controller.occlusion * 100))
        self._last_speed_slider = int(round(controller.speed_mps * 100))
        self._last_rate_slider = int(round(controller.rate_deg_s))

        self._initialised = False

    # -- slider mapping ----------------------------------------------------- #

    def _slider_span_cm(self) -> int:
        return int(round(self.far_limit_m * 100.0))

    def _to_slider(self, position: np.ndarray) -> Tuple[int, int, int]:
        """Metres -> slider integers (centimetres, offset to stay non-negative)."""
        span = self._slider_span_cm()
        return (int(round(position[0] * 100)) + span,
                int(round(position[1] * 100)) + span,
                int(round(position[2] * 100)) + span)

    def _from_slider(self, values: Tuple[int, int, int]) -> np.ndarray:
        span = self._slider_span_cm()
        return np.array([(values[0] - span) / 100.0,
                         (values[1] - span) / 100.0,
                         (values[2] - span) / 100.0], dtype=np.float64)

    # -- setup -------------------------------------------------------------- #

    def open(self) -> bool:
        """Create the window and sliders.  Returns False if there is no display."""
        cv2 = _cv2()
        try:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_AUTOSIZE)
        except cv2.error as exc:
            print(f"Could not open a control window: {exc}")
            print("This is expected over SSH or with no display. Use --no-ui and "
                  "--at X,Y,Z to place the object instead.")
            return False

        span = self._slider_span_cm()
        cv2.createTrackbar("X right (cm)", self.WINDOW, self._last_slider[0],
                           2 * span, lambda _v: None)
        cv2.createTrackbar("Y up (cm)", self.WINDOW, self._last_slider[1],
                           2 * span, lambda _v: None)
        cv2.createTrackbar("Z fwd (cm)", self.WINDOW, self._last_slider[2],
                           2 * span, lambda _v: None)
        cv2.createTrackbar("occlusion %", self.WINDOW,
                           self._last_occlusion_slider, 100, lambda _v: None)
        cv2.createTrackbar("speed cm/s", self.WINDOW, self._last_speed_slider,
                           800, lambda _v: None)
        cv2.createTrackbar("rate deg/s", self.WINDOW, self._last_rate_slider,
                           180, lambda _v: None)
        self._initialised = True
        return True

    def close(self) -> None:
        if not self._initialised:
            return
        try:
            _cv2().destroyWindow(self.WINDOW)
        except Exception:
            try:
                _cv2().destroyAllWindows()
            except Exception:
                pass
        self._initialised = False

    # -- input -------------------------------------------------------------- #

    def _sync_sliders(self) -> None:
        """Reconcile the sliders with the controller.  Called once per frame."""
        cv2 = _cv2()
        span = self._slider_span_cm()

        def read(name: str) -> int:
            return int(cv2.getTrackbarPos(name, self.WINDOW))

        def write(name: str, value: int) -> None:
            cv2.setTrackbarPos(name, self.WINDOW, int(np.clip(value, 0, 2 * span)))

        if self._push_to_sliders:
            # The position changed from somewhere other than a slider (a keyboard
            # nudge, a preset, or the automatic motion).  Show the truth.
            write("X right (cm)", self._last_slider[0])
            write("Y up (cm)", self._last_slider[1])
            write("Z fwd (cm)", self._last_slider[2])
            self._push_to_sliders = False
        else:
            current = (read("X right (cm)"), read("Y up (cm)"), read("Z fwd (cm)"))
            if current != self._last_slider:
                # The user moved a slider.  Sliders command absolute position, so
                # a drag is measured motion and produces a real motion cue.
                self._last_slider = current
                self._ui_position = self._from_slider(current)
                self.controller.set_position(self._ui_position)
                if self.controller.motion_mode is not MotionMode.HOLD:
                    self.controller.set_motion_mode(MotionMode.HOLD)

        # In an automatic mode the controller owns the position, so the sliders
        # follow it rather than the other way round.
        if self.controller.motion_mode is not MotionMode.HOLD:
            self._ui_position = self.controller.position
            self._last_slider = self._to_slider(self._ui_position)
            self._push_to_sliders = True

        occlusion = read("occlusion %")
        if occlusion != self._last_occlusion_slider:
            self._last_occlusion_slider = occlusion
            self.controller.set_occlusion(occlusion / 100.0)

        speed = read("speed cm/s")
        if speed != self._last_speed_slider:
            self._last_speed_slider = speed
            self.controller.speed_mps = max(0.01, speed / 100.0)

        rate = read("rate deg/s")
        if rate != self._last_rate_slider:
            self._last_rate_slider = rate
            self.controller.rate_deg_s = max(1.0, float(rate))

    def handle_keys(self, wait_ms: int = 1) -> bool:
        """Process one key press.  Returns False when the user wants to quit."""
        cv2 = _cv2()
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == 255:
            return True

        step = _STEPS[self.step_index]

        if key in (ord("q"), 27):
            self.quit_requested = True
            return False

        # Movement.  w/s move along the line of sight so that holding a key gives a
        # clean approach or recede; a/d strafe relative to the bearing; r/f are
        # absolute up/down.
        if key == ord("w"):
            self.controller.nudge_local(forward_m=step)
        elif key == ord("s"):
            self.controller.nudge_local(forward_m=-step)
        elif key == ord("a"):
            self.controller.nudge_local(right_m=-step)
        elif key == ord("d"):
            self.controller.nudge_local(right_m=step)
        elif key == ord("r"):
            self.controller.nudge_local(up_m=step)
        elif key == ord("f"):
            self.controller.nudge_local(up_m=-step)

        # Presets.
        elif chr(key) in PRESETS:
            label, distance, azimuth, elevation = PRESETS[chr(key)]
            # A preset is a teleport, not motion: jumping from left to behind is
            # not a 2 m/s movement and must not produce a motion cue.
            self.controller.set_spherical(distance, azimuth, elevation,
                                          measure_velocity=False)
            self.status_lines = [f"preset: {label} "
                                 f"(d={distance:.1f}m az={azimuth:+.0f} el={elevation:+.0f})"]

        elif key == ord(" "):
            self.controller.set_spherical(2.0, 0.0, 0.0, measure_velocity=False)
            self.status_lines = ["reset to 2 m ahead"]

        elif key == ord("m"):
            self.controller.set_motion_mode(
                MotionMode.cycle(self.controller.motion_mode, 1))
            self.status_lines = [f"motion: {self.controller.motion_mode.value}"]
        elif key == ord("M"):
            self.controller.set_motion_mode(
                MotionMode.cycle(self.controller.motion_mode, -1))
            self.status_lines = [f"motion: {self.controller.motion_mode.value}"]

        elif key in (ord(","), ord("<")):
            self.controller.speed_mps = max(0.05, self.controller.speed_mps - 0.25)
            self.controller.rate_deg_s = max(2.0, self.controller.rate_deg_s - 10.0)
        elif key in (ord("."), ord(">")):
            self.controller.speed_mps = min(8.0, self.controller.speed_mps + 0.25)
            self.controller.rate_deg_s = min(180.0, self.controller.rate_deg_s + 10.0)

        elif key == ord("o"):
            current = self.controller.occlusion
            index = min(range(len(_OCCLUSION_STEPS)),
                        key=lambda i: abs(_OCCLUSION_STEPS[i] - current))
            nxt = _OCCLUSION_STEPS[(index + 1) % len(_OCCLUSION_STEPS)]
            self.controller.set_occlusion(nxt)
            self.status_lines = [f"occlusion: {nxt * 100:.0f}%"]

        elif key == ord("g"):
            self.controller.set_dropout(not self.controller.dropout)
            self.status_lines = [
                "dropout ON - the grace period, prediction and fade-out are running"
                if self.controller.dropout else "dropout off"]

        elif key in (ord("["), ord("{")):
            self.step_index = max(0, self.step_index - 1)
            self.status_lines = [f"step: {_STEPS[self.step_index] * 100:.0f} cm"]
        elif key in (ord("]"), ord("}")):
            self.step_index = min(len(_STEPS) - 1, self.step_index + 1)
            self.status_lines = [f"step: {_STEPS[self.step_index] * 100:.0f} cm"]

        elif key == ord("h"):
            self.show_help = not self.show_help

        elif key == ord("p"):
            # The status line is the bare argument so it can be copied straight into
            # the command line; it is also printed, because the window may be covered.
            here = self.controller.position
            text = f"--at {here[0]:.2f},{here[1]:.2f},{here[2]:.2f}"
            self.status_lines = [text]
            print(text)

        # Any key that moved the object means the sliders are now stale.
        self._push_to_sliders = True
        self._ui_position = self.controller.position
        self._last_slider = self._to_slider(self._ui_position)
        return True

    # -- drawing ------------------------------------------------------------ #

    def render(self, snapshot: ManualSnapshot, extra: Optional[List[str]] = None
               ) -> np.ndarray:
        """Compose the panel image."""
        cv2 = _cv2()
        width = self.panel_width * 2
        height = self.panel_height + 118
        canvas = np.full((height, width, 3), _BG, dtype=np.uint8)

        # Record the path by distance, not by frame, so a stationary object does
        # not fill the buffer with repeats of one point.
        point = (float(snapshot.position[0]), float(snapshot.position[1]),
                 float(snapshot.position[2]))
        if (not self._trail
                or float(np.linalg.norm(np.array(point) - np.array(self._trail[-1])))
                >= self._trail_min_step_m):
            self._trail.append(point)
        self._draw_plan(canvas, snapshot, 0, 0, self.panel_width, self.panel_height,
                        "top view   (looking down, +Z forward)")
        self._draw_elevation(canvas, snapshot, self.panel_width, 0,
                             self.panel_width, self.panel_height,
                             "side view  (from the right)")
        self._draw_readout(canvas, snapshot, self.panel_height, width,
                           height - self.panel_height, extra)
        if self.show_help:
            self._draw_help(canvas)
        return canvas

    def _draw_plan(self, canvas, snap: ManualSnapshot, x0: int, y0: int,
                   width: int, height: int, title: str) -> None:
        cv2 = _cv2()
        cx, cy = x0 + width // 2, y0 + height // 2
        margin = 26
        scale = (min(width, height) / 2.0 - margin) / self.far_limit_m

        # Range rings.
        for metres in range(1, int(self.far_limit_m) + 1):
            radius = int(metres * scale)
            colour = _RING if metres % 2 else _GRID
            cv2.circle(canvas, (cx, cy), radius, colour, 1, cv2.LINE_AA)
            if metres % 2 == 0:
                cv2.putText(canvas, f"{metres}m", (cx + radius - 22, cy - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, _MUTED, 1, cv2.LINE_AA)

        # Axes: forward is up the screen, right is right.
        cv2.line(canvas, (cx, y0 + 12), (cx, y0 + height - 12), _AXIS, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0 + 12, cy), (x0 + width - 12, cy), _AXIS, 1, cv2.LINE_AA)
        cv2.putText(canvas, "front", (cx + 5, y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "right", (x0 + width - 44, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "behind", (cx - 34, y0 + height - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "left", (x0 + 8, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)

        # Trail.
        points = [(int(cx + p[0] * scale), int(cy - p[2] * scale))
                  for p in self._trail]
        for i in range(1, len(points)):
            cv2.line(canvas, points[i - 1], points[i], _TRAIL, 1, cv2.LINE_AA)

        # Listener and line of sight.
        cv2.circle(canvas, (cx, cy), 6, _LISTENER, -1, cv2.LINE_AA)
        ox = int(cx + snap.position[0] * scale)
        oy = int(cy - snap.position[2] * scale)
        cv2.line(canvas, (cx, cy), (ox, oy), _ACCENT, 1, cv2.LINE_AA)

        # The object.  Its radius encodes distance a little, which makes a radial
        # approach visible even when the bearing does not change.
        radius = int(np.clip(9 - snap.distance_m * 0.5, 4, 9))
        cv2.circle(canvas, (ox, oy), radius, _OBJECT, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"az {snap.azimuth_deg:+.0f}", (ox + 12, oy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, _TEXT, 1, cv2.LINE_AA)

        self._title(canvas, title, x0 + 8, y0, width)

    def _draw_elevation(self, canvas, snap: ManualSnapshot, x0: int, y0: int,
                        width: int, height: int, title: str) -> None:
        cv2 = _cv2()
        cx, cy = x0 + width // 2, y0 + height // 2
        margin = 26
        scale = (height / 2.0 - margin) / self.far_limit_m

        for metres in range(1, int(self.far_limit_m) + 1):
            radius = int(metres * scale)
            colour = _RING if metres % 2 else _GRID
            cv2.circle(canvas, (cx, cy), radius, colour, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0 + 12, cy), (x0 + width - 12, cy), _AXIS, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, y0 + 12), (cx, y0 + height - 12), _AXIS, 1, cv2.LINE_AA)
        cv2.putText(canvas, "front", (x0 + width - 46, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "up", (cx + 5, y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)

        for p in self._trail:
            px = int(cx + p[2] * scale)
            py = int(cy - p[1] * scale)
            cv2.circle(canvas, (px, py), 1, _TRAIL, -1, cv2.LINE_AA)

        cv2.circle(canvas, (cx, cy), 6, _LISTENER, -1, cv2.LINE_AA)
        ox = int(cx + snap.position[2] * scale)
        oy = int(cy - snap.position[1] * scale)
        cv2.line(canvas, (cx, cy), (ox, oy), _ACCENT, 1, cv2.LINE_AA)
        cv2.circle(canvas, (ox, oy), 8, _OBJECT, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"el {snap.elevation_deg:+.0f}", (ox + 12, oy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, _TEXT, 1, cv2.LINE_AA)

        self._title(canvas, title, x0 + 8, y0, width)

    def _title(self, canvas, text: str, x: int, y: int, width: int) -> None:
        cv2 = _cv2()
        cv2.putText(canvas, text, (x, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, _MUTED, 1, cv2.LINE_AA)

    def _draw_readout(self, canvas, snap: ManualSnapshot, y0: int, width: int,
                      height: int, extra: Optional[List[str]]) -> None:
        cv2 = _cv2()
        cv2.line(canvas, (0, y0), (width, y0), _GRID, 1)

        radial = snap.radial_velocity_mps
        motion = ("approaching" if radial < -0.05 else
                  "receding" if radial > 0.05 else "stationary")
        mode = snap.motion_mode.value

        if snap.dropout:
            state, colour = "LOST - dropout (grace period running)", _WARN
        else:
            state, colour = "live", _OBJECT

        left = [
            (f"distance   {snap.distance_m:6.2f} m", _TEXT),
            (f"azimuth    {snap.azimuth_deg:+6.1f} deg", _TEXT),
            (f"elevation  {snap.elevation_deg:+6.1f} deg", _TEXT),
            (f"position   {snap.position[0]:+.2f}, {snap.position[1]:+.2f}, "
             f"{snap.position[2]:+.2f} m", _MUTED),
        ]
        right = [
            (f"radial v   {radial:+6.2f} m/s  {motion}", _ACCENT),
            (f"occlusion  {snap.occlusion * 100:5.0f} %", _TEXT),
            (f"motion     {mode}", _TEXT),
            (f"speed      {snap.speed_mps:5.2f} m/s   rate {snap.rate_deg_s:5.0f} deg/s",
             _MUTED),
        ]

        for index, (text, colour) in enumerate(left):
            cv2.putText(canvas, text, (12, y0 + 24 + index * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)
        for index, (text, colour) in enumerate(right):
            cv2.putText(canvas, text, (width // 2 + 12, y0 + 24 + index * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)

        cv2.putText(canvas, f"status: {state}", (width // 2 + 12, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 1, cv2.LINE_AA)
        del height

        # The last action, so a keypress is acknowledged even if the object was
        # already at the requested position.
        if self.status_lines:
            cv2.putText(canvas, self.status_lines[0], (12, y0 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, _ACCENT, 1, cv2.LINE_AA)
        if extra:
            for index, text in enumerate(extra[:1]):
                cv2.putText(canvas, text, (12, y0 + 108 + index * 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, _MUTED, 1, cv2.LINE_AA)

    def _draw_help(self, canvas) -> None:
        cv2 = _cv2()
        lines = [
            "w/s  along line of sight      a/d  strafe        r/f  up/down",
            f"1-9,0  presets               space reset         [{_STEPS[self.step_index] * 100:g}cm] step",
            "m/M  motion mode             ,/.  slower/faster",
            "o  occlusion                 g  toggle dropout",
            "p  print --at                h  hide this help     q  quit",
        ]
        height, width = canvas.shape[:2]
        top = height - 92
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, top), (width, height), (16, 14, 12), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        for index, text in enumerate(lines):
            cv2.putText(canvas, text, (12, top + 20 + index * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, _MUTED, 1, cv2.LINE_AA)


def run_panel(controller: ManualTargetController, *, far_limit_m: float = 8.0,
              on_frame=None, update_hz: float = 60.0, realtime: bool = True,
              duration_s: Optional[float] = None) -> int:
    """Run the control panel until the user quits.

    ``on_frame(dt)`` is called once per frame *after* the input has been processed
    and before the panel is drawn, which is where the caller steps the scenario and
    the audio.  Doing it in that order means the panel always shows the state the
    audio has just been given, rather than a frame behind it.
    """
    import time as _time

    cv2 = _cv2()
    panel = ControlPanel(controller, far_limit_m=far_limit_m)
    if not panel.open():
        return 2

    period = 1.0 / max(1.0, update_hz)
    started = _time.monotonic()
    extra: List[str] = []
    frame = 0

    try:
        while True:
            frame_started = _time.monotonic()
            if not panel.handle_keys(1):
                break
            panel._sync_sliders()

            if on_frame is not None:
                on_frame(period)

            snapshot = controller.snapshot()
            image = panel.render(snapshot, extra)
            cv2.imshow(ControlPanel.WINDOW, image)

            frame += 1
            if duration_s is not None and (frame_started - started) >= duration_s:
                break
            if realtime:
                remaining = period - (_time.monotonic() - frame_started)
                if remaining > 0:
                    _time.sleep(remaining)
    finally:
        panel.close()

    print()
    print(f"Panel closed after {frame} frames "
          f"({_time.monotonic() - started:.1f} s).")
    return 0
