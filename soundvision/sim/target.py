"""Simulated moving targets, expressed in the head frame.

A :class:`SimulatedTarget` is a small kinematic model: a position, a velocity,
and an optional acceleration.  It is deliberately *not* a physics engine.  Its
job is to produce plausible 3D trajectories at a controlled update rate so that
the audio pipeline can be exercised exactly as a camera would exercise it.

All positions are in the **head frame** (``+X`` right, ``+Y`` up, ``+Z``
forward, metres) - the same frame the vision pipeline outputs after the camera
to head transform.  Working in the head frame here means the simulator cannot
accidentally hide a bug in the camera->head transform, because it does not use
one.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..core.target_state import (
    SourceKind,
    TargetState,
    cartesian_from_spherical,
    spherical_from_cartesian,
)

__all__ = ["SimulatedTarget"]


class SimulatedTarget:
    """A kinematic point target with configurable motion.

    Parameters
    ----------
    track_id
        Identity reported to the audio side.  Changing it between targets is what
        exercises the target-switch hysteresis and transition envelope.
    class_id, class_name
        Detector class, so the selection relevance weights can be exercised.
    confidence
        Reported confidence; can be modulated to test the confidence threshold.
    """

    def __init__(self, *, track_id: int = 1, class_id: int = 0,
                 class_name: str = "object", confidence: float = 0.9,
                 position: Optional[np.ndarray] = None,
                 velocity: Optional[np.ndarray] = None) -> None:
        self.track_id = int(track_id)
        self.class_id = int(class_id)
        self.class_name = class_name
        self.confidence = float(confidence)
        self.position = (np.zeros(3, dtype=np.float64) if position is None
                         else np.asarray(position, dtype=np.float64).reshape(3).copy())
        self.velocity = (np.zeros(3, dtype=np.float64) if velocity is None
                         else np.asarray(velocity, dtype=np.float64).reshape(3).copy())
        self.acceleration = np.zeros(3, dtype=np.float64)

    # -- placement helpers -------------------------------------------------- #

    def place_spherical(self, distance_m: float, azimuth_deg: float,
                        elevation_deg: float) -> "SimulatedTarget":
        """Position the target using the system's own spherical convention."""
        self.position[:] = cartesian_from_spherical(distance_m, azimuth_deg, elevation_deg)
        return self

    def velocity_spherical(self, speed_mps: float, azimuth_deg: float,
                           elevation_deg: float) -> "SimulatedTarget":
        """Set a velocity given as a direction and speed."""
        direction = np.array(cartesian_from_spherical(1.0, azimuth_deg, elevation_deg))
        self.velocity[:] = direction * speed_mps
        return self

    def set_velocity_towards_origin(self, speed_mps: float) -> "SimulatedTarget":
        """Approach the listener at ``speed_mps`` along the current line of sight."""
        distance = float(np.linalg.norm(self.position))
        if distance <= 1e-9:
            self.velocity[:] = 0.0
        else:
            self.velocity[:] = -(self.position / distance) * speed_mps
        return self

    def set_velocity_away_from_origin(self, speed_mps: float) -> "SimulatedTarget":
        """Recede from the listener at ``speed_mps``."""
        return self.set_velocity_towards_origin(-speed_mps)

    def set_velocity_across(self, speed_mps: float, *, lateral: bool = True
                            ) -> "SimulatedTarget":
        """Move perpendicular to the line of sight.

        Useful for exactly the case the radial-velocity definition is designed
        for: a source that is moving fast but neither approaching nor receding.
        """
        distance = float(np.linalg.norm(self.position))
        if distance <= 1e-9:
            self.velocity[:] = 0.0
            return self
        los = self.position / distance
        # Pick an axis not parallel to the line of sight.
        axis = np.array([1.0, 0.0, 0.0]) if lateral else np.array([0.0, 1.0, 0.0])
        if abs(float(np.dot(axis, los))) > 0.9:
            axis = np.array([0.0, 0.0, 1.0])
        perp = axis - los * float(np.dot(axis, los))
        norm = float(np.linalg.norm(perp))
        if norm <= 1e-9:
            self.velocity[:] = 0.0
        else:
            self.velocity[:] = (perp / norm) * speed_mps
        return self

    # -- motion ------------------------------------------------------------- #

    def step(self, dt: float) -> None:
        """Advance the kinematics by ``dt`` seconds.

        Simple semi-implicit Euler: velocity first, then position.  Accuracy is
        irrelevant here; the trajectories only need to be smooth and stable.
        """
        if dt <= 0.0:
            return
        self.velocity += self.acceleration * dt
        self.position += self.velocity * dt

    def bounce_within(self, radius_m: float) -> None:
        """Reflect the target back inside a sphere, for looping scenarios.

        Keeps long-running scenes from drifting out of range, without a scripted
        loop that would create an implausible discontinuity at the wrap point.
        """
        distance = float(np.linalg.norm(self.position))
        if distance <= radius_m or distance <= 1e-9:
            return
        normal = self.position / distance
        # Reflect position and velocity about the sphere surface.
        self.position[:] = normal * radius_m
        v_dot_n = float(np.dot(self.velocity, normal))
        if v_dot_n > 0.0:
            self.velocity -= 2.0 * v_dot_n * normal

    # -- output ------------------------------------------------------------- #

    def state(self, timestamp: float, *, valid: bool = True,
              occlusion: float = 0.0, predicted: bool = False,
              age_s: float = 0.0) -> TargetState:
        """Snapshot as a :class:`TargetState` for publishing to the audio slot."""
        return TargetState(
            timestamp=timestamp,
            valid=valid,
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            confidence=self.confidence,
            track_id=self.track_id,
            class_id=self.class_id,
            class_name=self.class_name,
            occlusion=occlusion,
            age_s=age_s,
            predicted=predicted,
            source=SourceKind.SIMULATION,
        )

    def spherical(self) -> tuple[float, float, float]:
        return spherical_from_cartesian(*self.position)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        d, az, el = self.spherical()
        return (f"SimulatedTarget(id={self.track_id}, {self.class_name}, "
                f"d={d:.2f}m az={az:+.1f} el={el:+.1f})")
