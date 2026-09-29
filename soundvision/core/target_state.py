"""The single data contract shared by the vision and audio halves of the system.

Coordinate conventions (fixed for the entire project)
----------------------------------------------------
Two frames exist, and the difference matters.

**Camera / vision frame** (follows OpenCV, so that ``cv2.reprojectImageTo3D``
and the calibration maths work unmodified)::

    X  ->  right
    Y  ->  down
    Z  ->  forward (away from the camera, along the optical axis)

This frame is *left-handed*.

**Head / listener frame** (used by every audio calculation)::

    X  ->  right
    Y  ->  up
    Z  ->  forward (the direction the listener is facing)

This frame is *right-handed*.  Azimuth and elevation are defined here:

* ``azimuth_deg``   0 = straight ahead, **+90 = to the listener's right**,
  -90 = left, +180/-180 = directly behind.  Range ``(-180, 180]``.
* ``elevation_deg`` 0 = ear level, **+90 = straight up**, -90 = straight down.
  Range ``[-90, 90]``.
* ``distance_m``    Euclidean distance from the ear centre (frame origin).

The map between the two frames is the axis flip ``diag(1, -1, 1)`` followed by
the proper rotation describing how the camera is mounted on the head.  That
whole chain lives in :mod:`soundvision.geometry.camera_to_head`; nothing else in
the codebase is allowed to re-derive it.

The audio thread only ever sees head-frame values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .rt import SeqlockArray

__all__ = [
    "TargetState",
    "TargetStateSlot",
    "SLOT_FIELDS",
    "SLOT_SIZE",
    "SourceKind",
    "spherical_from_cartesian",
    "cartesian_from_spherical",
    "sanitize_vector",
]

#: Sentinel for "no usable measurement" in the audio path.
NAN = float("nan")

#: Largest coordinate magnitude the system will entertain, in metres.  Anything
#: beyond this is a broken measurement (spec section 23).
MAX_COORD_M = 1.0e4


class SourceKind:
    """Where a :class:`TargetState` came from."""

    NONE = 0
    SIMULATION = 1
    VISION = 2

    _NAMES = {0: "none", 1: "simulation", 2: "vision"}

    @classmethod
    def name(cls, value: int) -> str:
        return cls._NAMES.get(int(value), f"unknown({value})")


# --------------------------------------------------------------------------- #
# Geometry helpers (also used by the tracker and the simulator)
# --------------------------------------------------------------------------- #


def sanitize_vector(v: np.ndarray, *, limit: float = MAX_COORD_M) -> np.ndarray:
    """Replace non-finite entries with 0 and clamp magnitudes.

    A single NaN reaching the HRTF stage would poison every subsequent filter
    state, so every vector entering the pipeline passes through here.
    """
    out = np.asarray(v, dtype=np.float64).reshape(3).copy()
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = 0.0
    return np.clip(out, -limit, limit)


def spherical_from_cartesian(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Head-frame Cartesian -> ``(distance, azimuth_deg, elevation_deg)``.

    Returns ``(nan, 0.0, 0.0)`` for a degenerate (all-zero or non-finite) input
    rather than raising, because the audio path must not be able to throw.
    """
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return NAN, 0.0, 0.0
    distance = math.sqrt(x * x + y * y + z * z)
    if distance <= 1e-9:
        return NAN, 0.0, 0.0
    # atan2(X, Z): +90 deg when X>0, Z=0 -> to the right.  Correct for our frame.
    azimuth = math.degrees(math.atan2(x, z))
    # asin is safe because |y| <= distance by construction.
    ratio = max(-1.0, min(1.0, y / distance))
    elevation = math.degrees(math.asin(ratio))
    return distance, azimuth, elevation


def cartesian_from_spherical(distance: float, azimuth_deg: float,
                             elevation_deg: float) -> tuple[float, float, float]:
    """Inverse of :func:`spherical_from_cartesian`."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cos_el = math.cos(el)
    x = distance * cos_el * math.sin(az)
    y = distance * math.sin(el)
    z = distance * cos_el * math.cos(az)
    return x, y, z


# --------------------------------------------------------------------------- #
# The control-side state object
# --------------------------------------------------------------------------- #


@dataclass
class TargetState:
    """Everything the audio side needs to know about the chosen object.

    Instances are cheap to create and are *not* used inside the audio callback -
    they are the currency of the vision/control threads.  The audio callback
    reads the packed form held by :class:`TargetStateSlot`.

    All positions are in the **head frame**, metres.
    """

    #: Monotonic timestamp of the newest *real* observation feeding this state.
    timestamp: float = 0.0
    #: False => the vision system has no confident target (spec section 22/23).
    valid: bool = False
    #: Head-frame position, metres.
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    #: Head-frame velocity, m/s.
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    #: Detector/tracker confidence in ``[0, 1]``.
    confidence: float = 0.0
    #: Tracker identity; changes only when the tracker switches objects.
    track_id: int = -1
    #: Detector class index, or -1.
    class_id: int = -1
    class_name: str = ""
    #: Occlusion scalar in ``[0, 1]``: 0 = clear line of sight, 1 = fully blocked.
    occlusion: float = 0.0
    #: How long since the last real observation, seconds.  Grows during a
    #: dropout and drives the grace-period behaviour.
    age_s: float = 0.0
    #: True while this state is being extrapolated rather than observed.
    predicted: bool = False
    #: 0 = none, 1 = simulation, 2 = vision (see :class:`SourceKind`).
    source: int = SourceKind.NONE
    #: Human-readable explanation, surfaced by diagnostics when ``valid`` is
    #: False so a silent failure is never truly silent.
    reason: str = ""

    # -- derived quantities ------------------------------------------------- #

    @property
    def distance_m(self) -> float:
        return float(np.linalg.norm(self.position))

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def radial_velocity_mps(self) -> float:
        """Rate of change of distance, m/s.

        Negative = approaching, positive = receding (spec section 14).  Computed
        as the projection of velocity onto the unit line-of-sight vector, which
        is the correct instantaneous definition and is well behaved at zero
        distance.
        """
        distance = self.distance_m
        if distance <= 1e-9:
            return 0.0
        los = self.position / distance
        return float(np.dot(self.velocity, los))

    def spherical(self) -> tuple[float, float, float]:
        """``(distance_m, azimuth_deg, elevation_deg)`` in the head frame."""
        return spherical_from_cartesian(*self.position)

    @property
    def azimuth_deg(self) -> float:
        return self.spherical()[1]

    @property
    def elevation_deg(self) -> float:
        return self.spherical()[2]

    # -- constructors ------------------------------------------------------- #

    @classmethod
    def invalid(cls, timestamp: float, *, source: int = SourceKind.NONE,
                reason: str = "") -> "TargetState":
        """A well-formed 'no target' state.

        Never ``None``: the audio thread must always have valid data available
        (spec section 18), and an explicit invalid state is how that is
        expressed.
        """
        return cls(timestamp=timestamp, valid=False, source=source, reason=reason)

    def extrapolated(self, at_time: float, *, max_speed: float = 6.0,
                     max_horizon_s: float = 0.5) -> "TargetState":
        """Constant-velocity prediction of this state at ``at_time``.

        Used during the grace period when observations stop (spec section 22).
        Speed is clamped so a bad velocity estimate cannot fling the source
        across the sound field, and the horizon is bounded so prediction never
        runs away.
        """
        dt = at_time - self.timestamp
        if dt <= 0.0:
            return self
        dt = min(dt, max_horizon_s)
        speed = self.speed_mps
        velocity = self.velocity
        if speed > max_speed:
            velocity = velocity * (max_speed / speed)
        position = sanitize_vector(self.position + velocity * dt)
        out = replace(self, position=position, velocity=velocity,
                      timestamp=at_time, age_s=self.age_s + dt, predicted=True)
        return out

    def clamped(self) -> "TargetState":
        """Return a copy with all numeric fields forced into sane ranges.

        Called on every publish, so the audio thread can rely on the invariant
        that nothing it receives is NaN, infinite, or absurdly large.
        """
        position = sanitize_vector(self.position)
        velocity = sanitize_vector(self.velocity)
        confidence = self.confidence
        if not math.isfinite(confidence):
            confidence = 0.0
        occlusion = self.occlusion
        if not math.isfinite(occlusion):
            occlusion = 1.0  # unknown occlusion is treated as fully blocked
        return replace(
            self,
            position=position,
            velocity=velocity,
            confidence=min(1.0, max(0.0, confidence)),
            occlusion=min(1.0, max(0.0, occlusion)),
            age_s=max(0.0, self.age_s if math.isfinite(self.age_s) else 0.0),
        )


# --------------------------------------------------------------------------- #
# Real-time transfer layout
# --------------------------------------------------------------------------- #

#: Field order of the packed float64 payload.  Adding a field means appending
#: here and bumping nothing else - the slot is rebuilt from this tuple.
SLOT_FIELDS: tuple[str, ...] = (
    "valid",          # 0/1
    "timestamp",
    "x", "y", "z",
    "vx", "vy", "vz",
    "confidence",
    "occlusion",
    "age_s",
    "class_id",
    "track_id",
    "source",
    "distance_m",
    "azimuth_deg",
    "elevation_deg",
    "radial_velocity_mps",
    "predicted",      # 0/1
)

SLOT_SIZE = len(SLOT_FIELDS)
_FIELD_INDEX = {name: i for i, name in enumerate(SLOT_FIELDS)}


class TargetStateSlot:
    """The vision -> audio handoff (spec section 18).

    One writer (the vision/control thread), one reader (the audio callback).
    The reader copies into a buffer it owns and never allocates or blocks.

    The packed payload is complemented by a monotonically increasing
    ``generation`` counter the reader can compare to decide whether anything
    changed, which lets the audio thread skip redundant work entirely.
    """

    __slots__ = ("_seqlock", "_generation", "_scratch", "read_scratch")

    def __init__(self) -> None:
        self._seqlock = SeqlockArray(SLOT_SIZE, dtype=np.float64)
        self._generation = 0
        # Scratch owned by the audio thread, so reads allocate nothing.
        self._scratch = np.zeros(SLOT_SIZE, dtype=np.float64)
        #: Reusable TargetState for the audio thread to fill; never allocate in
        #: the callback, so the audio side mutates this object in place.
        self.read_scratch = TargetState()

    # -- writer ------------------------------------------------------------- #

    def publish(self, state: TargetState) -> None:
        """Pack ``state`` and make it visible to the audio thread."""
        state = state.clamped()
        distance, azimuth, elevation = state.spherical()
        radial = state.radial_velocity_mps

        buf = self._seqlock.begin_write()
        buf[0] = 1.0 if state.valid else 0.0
        buf[1] = state.timestamp if math.isfinite(state.timestamp) else 0.0
        buf[2] = state.position[0]
        buf[3] = state.position[1]
        buf[4] = state.position[2]
        buf[5] = state.velocity[0]
        buf[6] = state.velocity[1]
        buf[7] = state.velocity[2]
        buf[8] = state.confidence
        buf[9] = state.occlusion
        buf[10] = state.age_s
        buf[11] = float(state.class_id)
        buf[12] = float(state.track_id)
        buf[13] = float(state.source)
        buf[14] = distance if math.isfinite(distance) else -1.0
        buf[15] = azimuth
        buf[16] = elevation
        buf[17] = radial if math.isfinite(radial) else 0.0
        buf[18] = 1.0 if state.predicted else 0.0
        self._seqlock.commit()
        self._generation += 1

    # -- reader ------------------------------------------------------------- #

    @property
    def generation(self) -> int:
        return self._generation

    def read(self) -> Optional[TargetState]:
        """Return the newest consistent state, or ``None`` if torn.

        On ``None`` the caller should reuse whatever it used last time.  The
        returned object is the shared ``read_scratch`` instance and is
        overwritten by the next call to :meth:`read` - copy it if it must
        outlive that call.
        """
        if not self._seqlock.read(self._scratch):
            return None
        s = self.read_scratch
        buf = self._scratch
        s.valid = buf[0] != 0.0
        s.timestamp = buf[1]
        s.position[0] = buf[2]
        s.position[1] = buf[3]
        s.position[2] = buf[4]
        s.velocity[0] = buf[5]
        s.velocity[1] = buf[6]
        s.velocity[2] = buf[7]
        s.confidence = buf[8]
        s.occlusion = buf[9]
        s.age_s = buf[10]
        s.class_id = int(buf[11])
        s.track_id = int(buf[12])
        s.source = int(buf[13])
        s.predicted = buf[18] != 0.0
        return s
