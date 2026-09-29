"""Hand-controlled simulated target, for testing the spatial audio without cameras.

This is the whole effect with no hardware: one object in a 3D space, moved by the
user, driving the identical audio graph that the stereo camera drives.  Nothing here
is a special audio path - the controller produces :class:`TargetState` objects and
publishes them into the same slot the vision pipeline publishes into, so what you
hear is what the camera path would produce.

Why it exists
-------------
The camera path cannot be used to judge the audio, because when something sounds
wrong there is no way to tell whether the fault is in the depth estimate, the
tracking, the mounting transform or the spatializer.  Driving the audio from a
position the user typed removes every upstream variable, and leaves only the
question the ear can actually answer: *does that direction sound like that
direction?*

Three things are worth separating, and the mode list follows them:

* **static position** - is the direction right?  Drag the object anywhere.
* **sustained motion** - is approaching audible?  A drag cannot answer this,
  because it is over before the ear has judged it.  ``toward``/``away``/``to-fro``
  hold the cue steady for as long as you want.
* **non-radial motion** - ``circle`` and ``elevate`` move the object with *zero*
  radial velocity, which is the case a naive implementation gets wrong by
  reporting motion that is not there.

Occlusion and detection dropouts are controllable here too, because they are two of
the required percepts and neither can be produced on demand with a real camera.

Threading
---------
The controller is owned by the control loop that also steps the scenario, so it
needs no locking.  The audio callback never touches it: the scenario publishes a
snapshot into the same seqlock the vision pipeline uses (spec section 18).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.target_state import (
    SourceKind,
    TargetState,
    cartesian_from_spherical,
    spherical_from_cartesian,
)
from .scenarios import Scenario
from .target import SimulatedTarget

__all__ = [
    "MotionMode",
    "ManualTargetController",
    "ManualScenario",
    "PRESETS",
    "DEFAULT_POSITION",
]


#: Starting position: 2 m ahead, at ear level.  Chosen because it is the position
#: every other percept is judged against, and because it is the one the mounting
#: calibration drives to "centred".
DEFAULT_POSITION = np.array([0.0, 0.0, 2.0], dtype=np.float64)

#: Named positions, for a single keypress.  These are the directions the ear is
#: most likely to reveal a convention error in, so they are the ones worth one key.
PRESETS: Dict[str, Tuple[float, float, float]] = {
    "1": ("front", 2.0, 0.0, 0.0),
    "2": ("right", 2.0, 90.0, 0.0),
    "3": ("behind", 2.0, 180.0, 0.0),
    "4": ("left", 2.0, -90.0, 0.0),
    "5": ("front-right", 2.0, 45.0, 0.0),
    "6": ("front-left", 2.0, -45.0, 0.0),
    "7": ("above", 2.0, 0.0, 60.0),
    "8": ("below", 2.0, 0.0, -40.0),
    "9": ("near", 0.5, 0.0, 0.0),
    "0": ("far", 8.0, 0.0, 0.0),
}


class MotionMode(str, Enum):
    """How the object moves when the user is not dragging it.

    The radial modes exist because the approaching/receding cue is sustained in
    reality and cannot be judged from a transient.  The angular modes exist because
    they produce motion with **zero radial velocity**, which is what separates a
    correct implementation from one that reads speed instead of the component along
    the line of sight.
    """

    HOLD = "hold"
    """Stay where it is.  Drag or nudge with the keyboard."""

    TOWARD = "toward"
    """Approach along the current line of sight, then hold at the near limit."""

    AWAY = "away"
    """Recede along the current line of sight, then hold at the far limit."""

    TO_FRO = "to-fro"
    """Ping-pong radially between the near and far limits, so both cues alternate."""

    CIRCLE = "circle"
    """Orbit horizontally at the current radius.  Purely angular motion."""

    ELEVATE = "elevate"
    """Sweep up and down through the current azimuth.  Purely angular motion."""

    @classmethod
    def parse(cls, text) -> "MotionMode":
        """Accept a mode name or a member, for the CLI, the panel and the tests."""
        if isinstance(text, cls):
            return text
        key = str(text).strip().lower()
        for mode in cls:
            if mode.value == key:
                return mode
        raise ValueError(
            f"unknown motion mode {text!r}. Choose one of: "
            f"{', '.join(m.value for m in cls)}"
        )

    @classmethod
    def cycle(cls, current: "MotionMode", step: int = 1) -> "MotionMode":
        modes = list(cls)
        return modes[(modes.index(current) + step) % len(modes)]


@dataclass
class ManualSnapshot:
    """One coherent read of the controller, for diagnostics and drawing."""

    timestamp: float
    position: np.ndarray
    velocity: np.ndarray
    distance_m: float
    azimuth_deg: float
    elevation_deg: float
    radial_velocity_mps: float
    occlusion: float
    motion_mode: MotionMode
    speed_mps: float
    rate_deg_s: float
    dropout: bool


class ManualTargetController:
    """Owns the simulated object's position, velocity and the effects around it.

    Parameters
    ----------
    near_limit_m, far_limit_m
        Bounds for the radial modes.  ``near_limit_m`` must stay above the point
        where the HRTF starts to change very fast with distance, or the cues
        collapse into each other at the end of every approach.
    max_elevation_deg
        Elevation clamp for the vertical sweep and for hand-set positions.
    """

    def __init__(self, *, near_limit_m: float = 0.4, far_limit_m: float = 8.0,
                 max_elevation_deg: float = 85.0,
                 speed_mps: float = 1.5, rate_deg_s: float = 40.0) -> None:
        self.near_limit_m = float(max(0.1, near_limit_m))
        self.far_limit_m = float(max(self.near_limit_m + 0.2, far_limit_m))
        self.max_elevation_deg = float(max_elevation_deg)

        self._position = DEFAULT_POSITION.copy()
        self._velocity = np.zeros(3, dtype=np.float64)

        self._mode = MotionMode.HOLD
        self.speed_mps = float(speed_mps)
        self.rate_deg_s = float(rate_deg_s)
        #: Direction the radial modes are currently travelling: -1 toward, +1 away.
        self._radial_sign = -1.0
        #: Direction of the elevation sweep.
        self._vertical_sign = 1.0

        #: Simulated occlusion, 0..1, set by the user to hear the occlusion cue.
        self.occlusion = 0.0
        #: When True, the scenario reports the target as lost, so the grace period,
        #: prediction and fade can be heard on demand.
        self.dropout = False

        # Drag velocity estimation.  A drag is measured rather than assumed, so the
        # motion cue responds to how fast the user actually moves the object.  The
        # measurement is taken in update() against the control clock, which keeps the
        # controller deterministic and therefore testable.
        self._drag_velocity = np.zeros(3, dtype=np.float64)
        self._position_at_last_update = self._position.copy()
        #: Time constant of the drag-velocity low-pass, seconds.  Long enough to
        #: smooth a hand-driven pointer, short enough that dragging one way and then
        #: the other is heard as a reversal rather than as a gradual fade.  At 80 ms
        #: a reversal is reported within about a quarter of a second.
        self._drag_decay_s = 0.08
        self._max_velocity_mps = 12.0

        self._timestamp = 0.0
        self._last_update_timestamp: Optional[float] = None

    # -- position control --------------------------------------------------- #

    @property
    def position(self) -> np.ndarray:
        return self._position.copy()

    @property
    def velocity(self) -> np.ndarray:
        return self._velocity.copy()

    def set_position(self, position, *, measure_velocity: bool = True) -> None:
        """Place the object at an absolute position, in the head frame (metres).

        The velocity is *measured* rather than assumed, so dragging the object
        produces the same motion cue a real moving object would.  Pass
        ``measure_velocity=False`` to teleport without a motion cue, which is what
        the presets do: jumping from left to behind is not a movement and must not
        sound like one.

        The measurement itself happens in :meth:`update`, against the control clock
        rather than against wall-clock time.  Measuring against wall-clock time here
        would tie the cue to how fast the GUI happens to be redrawing and would make
        the controller non-deterministic - so an offline render could not be
        reproduced and the motion cue could not be asserted at all.
        """
        new = np.asarray(position, dtype=np.float64).reshape(3).copy()
        if not np.isfinite(new).all():
            return
        new[1] = float(np.clip(new[1], -self.far_limit_m, self.far_limit_m))
        if float(np.linalg.norm(new)) < 1e-3:
            # Exactly at the listener the direction is undefined; nudge it forward
            # rather than letting a degenerate bearing reach the HRTF.
            new = np.array([0.0, 0.0, self.near_limit_m])
        if not measure_velocity:
            # A teleport: clear any pending drag so the next update cannot mistake
            # the jump for motion.
            self._drag_velocity[:] = 0.0
            self._position_at_last_update = new.copy()
        self._position = new

    def set_spherical(self, distance_m: float, azimuth_deg: float,
                      elevation_deg: float, *, measure_velocity: bool = False) -> None:
        """Place the object using the system's own spherical convention."""
        elevation_deg = float(np.clip(elevation_deg, -self.max_elevation_deg,
                                      self.max_elevation_deg))
        distance_m = float(np.clip(distance_m, self.near_limit_m, self.far_limit_m))
        self.set_position(
            cartesian_from_spherical(distance_m, azimuth_deg, elevation_deg),
            measure_velocity=measure_velocity)

    def nudge(self, delta, *, measure_velocity: bool = True) -> None:
        """Move by an offset in the head frame (metres)."""
        self.set_position(self._position + np.asarray(delta, dtype=np.float64),
                          measure_velocity=measure_velocity)

    def nudge_local(self, forward_m: float = 0.0, right_m: float = 0.0,
                    up_m: float = 0.0) -> None:
        """Move relative to the *current bearing*, not to the head axes.

        Keyboard forward/back should move the object along the line of sight, so a
        sustained keypress produces a clean approach or recede whatever direction
        the object happens to be in; and strafe/up should be relative to that
        bearing, so the keys keep meaning what they say wherever the object is.

        The basis is built from the world up vector: ``right = up x forward`` and
        ``up = forward x right``.  Note that "right of the object" only coincides
        with "right of the listener" when the object is straight ahead, which is why
        this cannot be done by rotating the head axes.
        """
        distance = float(np.linalg.norm(self._position))
        if distance < 1e-6:
            line_of_sight = np.array([0.0, 0.0, 1.0])
        else:
            line_of_sight = self._position / distance

        right = np.cross(np.array([0.0, 1.0, 0.0]), line_of_sight)
        norm = float(np.linalg.norm(right))
        if norm > 1e-6:
            right = right / norm
        else:
            # Looking straight up or straight down: the cross product with world up
            # degenerates.  Pick a stable horizontal axis so the keys keep working
            # rather than producing a non-finite basis.
            right = np.array([1.0, 0.0, 0.0])
        up = np.cross(line_of_sight, right)
        up_norm = float(np.linalg.norm(up))
        if up_norm > 1e-6:
            up = up / up_norm
        else:
            up = np.array([0.0, 0.0, 1.0])
        self.nudge(line_of_sight * forward_m + right * right_m + up * up_m)

    # -- effect control ----------------------------------------------------- #

    def set_occlusion(self, amount: float) -> None:
        """Set the simulated occlusion fraction, clamped to ``[0, 1]``."""
        value = float(amount)
        if not math.isfinite(value):
            return
        self.occlusion = float(np.clip(value, 0.0, 1.0))

    def set_dropout(self, active: bool) -> None:
        """Simulate losing the object entirely, to hear the grace period."""
        self.dropout = bool(active)

    # -- motion ------------------------------------------------------------- #

    @property
    def motion_mode(self) -> MotionMode:
        return self._mode

    def set_motion_mode(self, mode) -> None:
        """Set the motion mode, resetting the travel direction when it changes."""
        resolved = mode if isinstance(mode, MotionMode) else MotionMode.parse(mode)
        if resolved is not self._mode:
            self._radial_sign = -1.0
            self._vertical_sign = 1.0
            # Clear both the drag state and the resolved velocity: a leftover
            # velocity would make the new mode begin with a phantom approach.
            self._drag_velocity[:] = 0.0
            self._velocity[:] = 0.0
            self._position_at_last_update = self._position.copy()
        self._mode = resolved

    def update(self, timestamp: float) -> None:
        """Advance the automatic motion and resolve the velocity.

        Called by the scenario once per control frame, in the same order as
        :meth:`Scenario.advance`, so the published state is the state after the
        motion rather than one frame behind it.
        """
        self._timestamp = float(timestamp)
        previous = self._last_update_timestamp
        self._last_update_timestamp = self._timestamp
        dt = 0.0 if previous is None else max(0.0, self._timestamp - previous)
        # A first call or a large gap has no meaningful dt; the automatic modes
        # simply skip that frame rather than jumping.
        if dt <= 0.0 or dt > 1.0:
            if self._mode is MotionMode.HOLD:
                self._velocity[:] = 0.0
            return

        if self._mode is MotionMode.HOLD:
            # No automatic motion, so the only source of velocity is a drag.  It is
            # measured from the position change over this control interval and
            # low-passed, because a hand-driven pointer is jittery and the motion cue
            # is judged on the trend rather than on one frame.
            measured = (self._position - self._position_at_last_update) / dt
            alpha = 1.0 - math.exp(-dt / self._drag_decay_s)
            self._drag_velocity += (measured - self._drag_velocity) * alpha
            speed = float(np.linalg.norm(self._drag_velocity))
            if speed > self._max_velocity_mps:
                self._drag_velocity *= self._max_velocity_mps / speed
            elif speed < 1e-3:
                # Snap a negligible residue to zero, so "stationary" is reported
                # exactly rather than as a vanishing approach.
                self._drag_velocity[:] = 0.0
            self._velocity[:] = self._drag_velocity
            self._position_at_last_update = self._position.copy()
            return

        before = self._position.copy()
        self._advance_automatic(dt)

        if self._mode in (MotionMode.CIRCLE, MotionMode.ELEVATE):
            # These modes are *defined* to be purely angular, so the radial
            # component is removed rather than left to floating-point error from the
            # spherical<->cartesian round trip.  The residual would be tiny, but an
            # implementation that claims zero radial motion should report zero: the
            # whole point of these modes is to test that the motion cue is derived
            # from the component along the line of sight and not from speed.
            step = (self._position - before) / dt
            distance = float(np.linalg.norm(self._position))
            if distance > 1e-9:
                line_of_sight = self._position / distance
                step -= line_of_sight * float(np.dot(step, line_of_sight))
            self._velocity[:] = step
        else:
            self._velocity[:] = (self._position - before) / dt
        self._position_at_last_update = self._position.copy()

    def _advance_automatic(self, dt: float) -> None:
        """Integrate the selected motion mode by ``dt``."""
        if self._mode in (MotionMode.TOWARD, MotionMode.AWAY, MotionMode.TO_FRO):
            self._advance_radial(dt)
        elif self._mode is MotionMode.CIRCLE:
            self._advance_circle(dt)
        elif self._mode is MotionMode.ELEVATE:
            self._advance_elevate(dt)

    def _advance_radial(self, dt: float) -> None:
        """Move along the line of sight, with limits and direction reversal.

        Integrating along the *current* line of sight each frame, rather than
        along a fixed axis, keeps the motion purely radial even as the bearing
        changes: an object approaching from the left stays on its bearing and gets
        closer, instead of sliding across the field.
        """
        distance = float(np.linalg.norm(self._position))
        if distance < 1e-6:
            self._position[:] = np.array([0.0, 0.0, self.near_limit_m])
            return
        line_of_sight = self._position / distance

        if self._mode is MotionMode.TOWARD:
            self._radial_sign = -1.0
        elif self._mode is MotionMode.AWAY:
            self._radial_sign = 1.0

        step = self._radial_sign * self.speed_mps * dt
        new_distance = distance + step

        # At a limit, either hold (single-direction modes) or reverse (to-fro).
        if new_distance <= self.near_limit_m or new_distance >= self.far_limit_m:
            if self._mode is MotionMode.TO_FRO:
                self._radial_sign = -self._radial_sign
                new_distance = float(np.clip(distance - step,
                                             self.near_limit_m, self.far_limit_m))
            else:
                new_distance = float(np.clip(new_distance,
                                             self.near_limit_m, self.far_limit_m))

        self._position[:] = line_of_sight * new_distance

    def _advance_circle(self, dt: float) -> None:
        """Rotate about the vertical axis through the listener.

        The radius and height are preserved exactly, so the radial velocity is
        identically zero - which is the point of the mode.
        """
        distance, azimuth_deg, elevation_deg = spherical_from_cartesian(*self._position)
        if not math.isfinite(azimuth_deg):
            return
        azimuth_deg += self.rate_deg_s * dt
        self._position[:] = cartesian_from_spherical(distance, azimuth_deg,
                                                     elevation_deg)

    def _advance_elevate(self, dt: float) -> None:
        """Sweep in the vertical plane, reversing at the elevation limits."""
        distance, azimuth_deg, elevation_deg = spherical_from_cartesian(*self._position)
        if not math.isfinite(elevation_deg):
            return
        elevation_deg += self._vertical_sign * self.rate_deg_s * dt
        if elevation_deg > self.max_elevation_deg:
            elevation_deg = self.max_elevation_deg
            self._vertical_sign = -1.0
        elif elevation_deg < -self.max_elevation_deg:
            elevation_deg = -self.max_elevation_deg
            self._vertical_sign = 1.0
        self._position[:] = cartesian_from_spherical(distance, azimuth_deg,
                                                     elevation_deg)

    # -- introspection ------------------------------------------------------ #

    def snapshot(self) -> ManualSnapshot:
        """One coherent read, for the panel and the diagnostics line."""
        distance, azimuth_deg, elevation_deg = spherical_from_cartesian(*self._position)
        if math.isfinite(distance) and distance > 1e-9:
            radial = float(np.dot(self._velocity, self._position / distance))
        else:
            radial = 0.0
        return ManualSnapshot(
            timestamp=self._timestamp,
            position=self._position.copy(),
            velocity=self._velocity.copy(),
            distance_m=distance,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            radial_velocity_mps=radial,
            occlusion=self.occlusion,
            motion_mode=self._mode,
            speed_mps=self.speed_mps,
            rate_deg_s=self.rate_deg_s,
            dropout=self.dropout,
        )

    def describe(self) -> str:
        snap = self.snapshot()
        if self.dropout:
            return "LOST (dropout)"
        direction = ("approaching" if snap.radial_velocity_mps < -0.05 else
                     "receding" if snap.radial_velocity_mps > 0.05 else "stationary")
        return (f"d={snap.distance_m:5.2f}m az={snap.azimuth_deg:+6.1f} "
                f"el={snap.elevation_deg:+5.1f} "
                f"v={snap.radial_velocity_mps:+5.2f}m/s {direction:11s} "
                f"occ={snap.occlusion * 100:3.0f}% {snap.motion_mode.value}")


class ManualScenario(Scenario):
    """A :class:`Scenario` whose single target is driven by the controller.

    Reusing ``Scenario`` rather than writing a bespoke path means the manual mode
    also gets the measurement noise, the occlusion plumbing, the dropout injector
    and the selector for free - and, more importantly, means the audio pipeline
    receives byte-identical ``TargetState`` objects whichever way the position was
    produced.
    """

    name = "manual"
    update_hz = 60.0

    def __init__(self, controller: ManualTargetController, *,
                 noise_std_m: float = 0.0, **kwargs) -> None:
        super().__init__(
            name="manual",
            description="hand-controlled target; no cameras involved",
            targets=[SimulatedTarget(track_id=1, class_name="object")],
            noise_std_m=noise_std_m,
            duration_s=kwargs.pop("duration_s", 1e9),
            **kwargs,
        )
        self.controller = controller
        # The base class obtains occlusion from occlusion_fn, so the controller's
        # value is published through the existing path rather than by duplicating the
        # state assembly here.
        self.occlusion_fn = lambda _timestamp: controller.occlusion

    def advance(self, dt: float) -> None:
        """Copy the controller's state into the target.

        The controller owns the motion rather than the scenario, so ``dt`` is
        unused here; the controller timestamps itself so that its motion does not
        depend on the scenario's update rate.
        """
        del dt
        self.controller.update(self.time_s)
        self.targets[0].position[:] = self.controller.position
        self.targets[0].velocity[:] = self.controller.velocity

    def prime(self) -> None:
        self.advance(0.0)

    def candidate_states(self, timestamp: float) -> List[TargetState]:
        """Publish with the user's chosen occlusion, or report a loss."""
        if self.controller.dropout:
            return [TargetState(
                timestamp=timestamp, valid=False, source=SourceKind.SIMULATION,
                reason="simulated dropout (user)",
                track_id=self.targets[0].track_id,
                occlusion=self.controller.occlusion,
            )]
        return super().candidate_states(timestamp)
