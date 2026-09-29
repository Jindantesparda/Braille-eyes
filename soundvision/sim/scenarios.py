"""Test scenarios for the simulated target (spec section 21).

The specification lists the behaviours to be able to demonstrate.  Each one is a
named scenario here, so "does the system do X?" is answered by running one
command rather than by building a temporary script.

Required movements::

    front, back, left, right, front-left, front-right, back-left, back-right,
    above, below, toward listener, away from listener, stationary, slow, fast,
    target switching, two equally distant targets, temporary detection loss,
    occlusion, invalid depth

Scenarios are time-driven and deterministic: :meth:`Scenario.step` advances by a
supplied ``dt`` and takes a supplied timestamp.  Nothing reads a clock, so a
scenario produces byte-identical output whether it is driven in real time, in a
fixed-step loop, or as fast as the CPU allows.  That property is what makes the
regression tests meaningful.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import DropoutConfig, SimulationConfig
from ..core.target_state import SourceKind, TargetState
from ..vision.target_selection import TargetSelector
from .target import SimulatedTarget

__all__ = [
    "Scenario",
    "DropoutInjector",
    "SCENARIOS",
    "available_scenarios",
    "build_scenario",
]


class DropoutInjector:
    """Simulates temporary loss of the target (spec section 22).

    Two modes, because they test different things:

    * ``at_times_s`` - deterministic, scheduled dropouts.  Used by tests, where
      reproducibility matters.
    * ``probability`` - random dropouts.  Used interactively, where the point is
      to be surprised by an edge case.
    """

    def __init__(self, config: DropoutConfig, seed: int = 0) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self._active_until: float = -1.0
        self._last_dropout: float = -1e9
        self.dropouts_started = 0

    def active(self, timestamp: float) -> bool:
        """True while a dropout is in progress."""
        if timestamp < self._active_until:
            return True

        # Deterministic schedule.
        for start in self.config.at_times_s:
            if start <= timestamp < start + self.config.duration_s:
                self._active_until = start + self.config.duration_s
                self.dropouts_started += 1
                return True

        # Random schedule.
        if (self.config.probability > 0.0
                and timestamp - self._last_dropout >= self.config.min_interval_s
                and self._rng.random() < self.config.probability):
            self._last_dropout = timestamp
            self._active_until = timestamp + self.config.duration_s
            self.dropouts_started += 1
            return True
        return False


@dataclass
class Scenario:
    """A time-parameterised collection of targets plus optional fault injection.

    Subclasses (or the factory functions below) populate :attr:`targets` and set
    :attr:`duration_s`.  :meth:`step` advances the kinematics and returns the
    :class:`TargetState` the audio pipeline should follow, or a state with
    ``valid=False``.
    """

    name: str = "scenario"
    description: str = ""
    update_hz: float = 30.0
    duration_s: float = 20.0
    #: Whether to run the selection/hysteresis stage.  Single-target scenarios
    #: leave it off so the trajectory reaches the audio stage unmodified.
    use_selection: bool = False
    #: Injected measurement noise, metres (isotropic).
    noise_std_m: float = 0.0
    #: Probability per frame that depth is reported invalid.
    depth_invalid_probability: float = 0.0
    seed: int = 7
    targets: List[SimulatedTarget] = field(default_factory=list)
    dropouts: Optional[DropoutInjector] = None
    #: Scripted occlusion, as a function of time.  None = never occluded.
    occlusion_fn: Optional[Callable[[float], float]] = None

    #: Set by :meth:`step`.
    time_s: float = 0.0
    frame: int = 0
    selector: Optional[TargetSelector] = None
    _rng: Optional[np.random.Generator] = None

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        if self.selector is None and self.use_selection:
            from ..core.configuration import SelectionConfig
            self.selector = TargetSelector(SelectionConfig())

    # -- motion ------------------------------------------------------------- #

    def advance(self, dt: float) -> None:
        """Update the targets' kinematics.  Override for scripted motion."""
        for target in self.targets:
            target.step(dt)

    def prime(self) -> None:
        """Evaluate the initial placement without advancing time.

        Scenario subclasses usually position their targets in :meth:`advance`,
        which only runs once the clock starts.  Calling this straight after
        construction means diagnostics report the real starting position instead
        of an unplaced origin, and the audio pipeline sees a valid target on its
        first block rather than fading up from nothing.
        """
        self.advance(0.0)

    def candidate_states(self, timestamp: float) -> List[TargetState]:
        """This frame's observed targets, with measurement noise applied."""
        states: List[TargetState] = []
        occlusion = self.occlusion_fn(timestamp) if self.occlusion_fn else 0.0

        for target in self.targets:
            noisy = SimulatedTarget(
                track_id=target.track_id,
                class_id=target.class_id,
                class_name=target.class_name,
                confidence=target.confidence,
            )
            noisy.position[:] = target.position
            noisy.velocity[:] = target.velocity
            if self.noise_std_m > 0.0 and self._rng is not None:
                noisy.position += self._rng.normal(0.0, self.noise_std_m, 3)

            valid = True
            if (self.depth_invalid_probability > 0.0 and self._rng is not None
                    and self._rng.random() < self.depth_invalid_probability):
                # Model an unusable depth estimate: the object is reported, but
                # with no trustworthy position.  The vision pipeline signals this
                # as an invalid state, which is what the audio side must survive.
                valid = False

            states.append(noisy.state(timestamp, valid=valid, occlusion=occlusion))
        return states

    def step(self, dt: float, timestamp: float) -> TargetState:
        """Advance the scenario and produce the state to publish."""
        self.advance(dt)
        self.time_s = timestamp
        self.frame += 1

        if self.dropouts is not None and self.dropouts.active(timestamp):
            return TargetState.invalid(timestamp, source=SourceKind.SIMULATION,
                                       reason="simulated dropout")

        candidates = self.candidate_states(timestamp)

        if self.selector is not None:
            chosen = self.selector.update(candidates, timestamp)
            if chosen is None:
                return TargetState.invalid(timestamp, source=SourceKind.SIMULATION,
                                           reason="no acceptable candidate")
            return chosen

        if not candidates:
            return TargetState.invalid(timestamp, source=SourceKind.SIMULATION,
                                       reason="no targets")
        return candidates[0]

    # -- introspection ------------------------------------------------------ #

    def summarize(self) -> str:
        lines = [f"scenario {self.name!r}: {self.description}",
                 f"  duration {self.duration_s:.1f}s at {self.update_hz:.0f} Hz, "
                 f"{len(self.targets)} target(s), selection="
                 f"{'on' if self.selector else 'off'}"]
        for t in self.targets:
            lines.append(f"  - {t!r}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Scenario builders
# --------------------------------------------------------------------------- #


def _sweep_target() -> SimulatedTarget:
    """A target that visits every required direction in turn."""
    return SimulatedTarget(track_id=1, class_name="object", confidence=0.9)


class DirectionSweep(Scenario):
    """Visits each named direction, holding still at each one.

    Covers: front, back, left, right, the four diagonals, above, below.
    """

    #: (label, distance, azimuth, elevation, hold seconds)
    WAYPOINTS: Tuple[Tuple[str, float, float, float, float], ...] = (
        ("front",       2.0,     0.0,   0.0, 2.0),
        ("right",       2.0,    90.0,   0.0, 2.0),
        ("back",        2.0,   180.0,   0.0, 2.0),
        ("left",        2.0,   -90.0,   0.0, 2.0),
        ("front-right", 2.0,    45.0,   0.0, 2.0),
        ("front-left",  2.0,   -45.0,   0.0, 2.0),
        ("back-right",  2.0,   135.0,   0.0, 2.0),
        ("back-left",   2.0,  -135.0,   0.0, 2.0),
        ("above",       2.0,     0.0,  60.0, 2.0),
        ("below",       2.0,     0.0, -35.0, 2.0),
    )

    def __init__(self, **kwargs) -> None:
        target = _sweep_target()
        total = sum(w[4] for w in self.WAYPOINTS)
        # An explicit duration_s must win over the sum of the waypoint holds, and
        # must be removed from kwargs either way or it would be passed twice.
        duration = kwargs.pop("duration_s", total)
        super().__init__(
            name="directions",
            description="holds still at each required direction in turn",
            duration_s=duration,
            targets=[target],
            **kwargs,
        )

    def advance(self, dt: float) -> None:
        """Teleport between waypoints with a minimum-jerk blend.

        The blend matters: stepping the position instantly would be a fair test
        of nothing, since the real pipeline never receives a discontinuity.  A
        smooth blend exercises the smoothing and crossfade stages the way real
        motion does.
        """
        t = 0.0
        for label, distance, azimuth, elevation, hold in self.WAYPOINTS:
            if t <= self.time_s < t + hold:
                # Blend over the first 20% of each hold, then sit still.
                blend_time = max(0.2, hold * 0.2)
                u = min(1.0, (self.time_s - t) / blend_time)
                smooth = u * u * (3.0 - 2.0 * u)
                index = self.WAYPOINTS.index((label, distance, azimuth, elevation, hold))
                previous = self.WAYPOINTS[index - 1] if index > 0 else self.WAYPOINTS[0]
                d = previous[1] + (distance - previous[1]) * smooth
                # Interpolate angles the short way round.
                delta = _wrap180(azimuth - previous[2])
                az = previous[2] + delta * smooth
                el = previous[3] + (elevation - previous[3]) * smooth
                self.targets[0].place_spherical(d, az, el)
                self.targets[0].velocity[:] = 0.0
                return
            t += hold


class Orbit(Scenario):
    """A target circling the listener, with a slow vertical oscillation.

    Exercises continuous angular motion across the front/back boundary, which is
    where a naive azimuth smoother sweeps the long way round.
    """

    def __init__(self, *, radius_m: float = 2.5, period_s: float = 12.0,
                 elevation_amplitude_deg: float = 25.0, **kwargs) -> None:
        super().__init__(
            name="orbit",
            description=(f"circles at {radius_m:.1f} m every {period_s:.0f} s with "
                         f"+/-{elevation_amplitude_deg:.0f} deg elevation"),
            duration_s=kwargs.pop("duration_s", period_s * 2),
            targets=[_sweep_target()],
            **kwargs,
        )
        self.radius_m = radius_m
        self.period_s = period_s
        self.elevation_amplitude_deg = elevation_amplitude_deg

    def advance(self, dt: float) -> None:
        omega = 2.0 * math.pi / self.period_s
        amplitude_rad = math.radians(self.elevation_amplitude_deg)
        azimuth = math.degrees(omega * self.time_s)
        # el(t) = A sin(2 omega t)  =>  el'(t) = 2 omega A cos(2 omega t)
        elevation = self.elevation_amplitude_deg * math.sin(2.0 * omega * self.time_s)
        elevation_rate = 2.0 * omega * amplitude_rad * math.cos(2.0 * omega * self.time_s)
        self.targets[0].place_spherical(self.radius_m, _wrap180(azimuth), elevation)
        # Analytic velocity, so the motion cues see a correct radial velocity
        # rather than a numerically differentiated (and noisy) one.
        self.targets[0].velocity[:] = _spherical_velocity(
            self.radius_m, azimuth, elevation, omega, elevation_rate
        )


class ApproachRecede(Scenario):
    """Moves towards the listener, then away, repeatedly."""

    def __init__(self, *, near_m: float = 0.7, far_m: float = 6.0,
                 period_s: float = 10.0, azimuth_deg: float = 20.0, **kwargs) -> None:
        super().__init__(
            name="approach",
            description=(f"moves between {near_m:.1f} m and {far_m:.1f} m every "
                         f"{period_s:.0f} s"),
            duration_s=kwargs.pop("duration_s", period_s * 2),
            targets=[_sweep_target()],
            **kwargs,
        )
        self.near_m = near_m
        self.far_m = far_m
        self.period_s = period_s
        self.azimuth_deg = azimuth_deg

    def advance(self, dt: float) -> None:
        phase = 2.0 * math.pi * self.time_s / self.period_s
        # Cosine so it starts at the far point and arrives smoothly.
        u = 0.5 - 0.5 * math.cos(phase)
        distance = self.far_m + (self.near_m - self.far_m) * u
        self.targets[0].place_spherical(distance, self.azimuth_deg, 0.0)
        radial = (self.near_m - self.far_m) * 0.5 * math.sin(phase) * (2.0 * math.pi / self.period_s)
        self.targets[0].set_velocity_towards_origin(-radial)


class Stationary(Scenario):
    """A fixed target, to check that nothing drifts or modulates."""

    def __init__(self, *, distance_m: float = 2.0, azimuth_deg: float = 0.0,
                 elevation_deg: float = 0.0, **kwargs) -> None:
        super().__init__(
            name="stationary",
            description=f"fixed at {distance_m:.1f} m, az {azimuth_deg:+.0f} deg",
            duration_s=kwargs.pop("duration_s", 5.0),
            targets=[_sweep_target()],
            **kwargs,
        )
        self.targets[0].place_spherical(distance_m, azimuth_deg, elevation_deg)

    def advance(self, dt: float) -> None:
        pass


class TwoEquidistant(Scenario):
    """Two targets at nearly the same distance, one drifting closer.

    This is the scenario that hysteresis exists for: without it, the selection
    would swap back and forth as the estimates cross.  The test harness counts
    the switches.
    """

    def __init__(self, *, distance_m: float = 2.0, swap_after_s: float = 6.0,
                 **kwargs) -> None:
        near = SimulatedTarget(track_id=1, class_name="object", confidence=0.9)
        far = SimulatedTarget(track_id=2, class_name="object", confidence=0.9)
        near.place_spherical(distance_m, -25.0, 0.0)
        far.place_spherical(distance_m + 0.05, 25.0, 0.0)
        super().__init__(
            name="two-targets",
            description=("two targets ~equidistant, then one becomes clearly "
                         "closer; hysteresis must prevent flapping"),
            use_selection=True,
            duration_s=kwargs.pop("duration_s", 14.0),
            targets=[near, far],
            **kwargs,
        )
        self.base_distance = distance_m
        self.swap_after_s = swap_after_s

    def advance(self, dt: float) -> None:
        # A small continuous wobble on both: this is what defeats a selector that
        # only has hysteresis and no stability requirement.
        wobble = 0.06 * math.sin(2.0 * math.pi * self.time_s / 1.7)
        self.targets[0].place_spherical(self.base_distance + wobble, -25.0, 0.0)
        # The second target closes decisively after swap_after_s.
        if self.time_s > self.swap_after_s:
            progress = min(1.0, (self.time_s - self.swap_after_s) / 2.0)
            second = self.base_distance + 0.05 - 0.8 * progress
        else:
            second = self.base_distance + 0.05 - wobble
        self.targets[1].place_spherical(second, 25.0, 0.0)


class OcclusionPass(Scenario):
    """Occlusion rises from clear to fully blocked and back."""

    def __init__(self, *, period_s: float = 12.0, **kwargs) -> None:
        super().__init__(
            name="occlusion",
            description="occlusion sweeps 0 -> 1 -> 0 continuously",
            duration_s=kwargs.pop("duration_s", period_s * 2),
            targets=[_sweep_target()],
            occlusion_fn=lambda t: 0.5 - 0.5 * math.cos(2.0 * math.pi * t / period_s),
            **kwargs,
        )
        self.targets[0].place_spherical(2.5, -30.0, 0.0)


class FastCrossing(Scenario):
    """A target crossing quickly at close range.

    Stresses the smoothing and crossfade stages: the azimuth rate is high enough
    that a per-block quantised crossfade would be audible.
    """

    def __init__(self, *, distance_m: float = 1.6, period_s: float = 3.0, **kwargs) -> None:
        super().__init__(
            name="fast",
            description=f"fast lateral crossing at {distance_m:.1f} m, period {period_s:.0f} s",
            duration_s=kwargs.pop("duration_s", period_s * 3),
            targets=[_sweep_target()],
        )
        self.distance_m = distance_m
        self.period_s = period_s

    def advance(self, dt: float) -> None:
        # Sweep a full circle fast enough that the angular rate is large.
        omega = 2.0 * math.pi / self.period_s
        azimuth = math.degrees(omega * self.time_s)
        self.targets[0].place_spherical(self.distance_m, _wrap180(azimuth), 0.0)
        self.targets[0].velocity[:] = _spherical_velocity(
            self.distance_m, azimuth, 0.0, omega, 0.0)


class DepthNoise(Scenario):
    """Valid target but intermittently unusable depth.

    Covers the "invalid depth" requirement: the object is detected and tracked,
    but the stereo measurement is sometimes garbage.  The audio output must stay
    smooth through it.
    """

    def __init__(self, *, probability: float = 0.25, **kwargs) -> None:
        super().__init__(
            name="bad-depth",
            description=f"{probability:.0%} of frames report invalid depth",
            duration_s=kwargs.pop("duration_s", 12.0),
            targets=[_sweep_target()],
            depth_invalid_probability=probability,
            noise_std_m=0.05,
        )
        self.targets[0].place_spherical(2.0, 30.0, 0.0)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def _make_directions(**kw) -> Scenario:
    return DirectionSweep(**kw)


def _make_orbit(**kw) -> Scenario:
    return Orbit(**kw)


def _make_approach(**kw) -> Scenario:
    return ApproachRecede(**kw)


def _make_stationary(**kw) -> Scenario:
    return Stationary(**kw)


def _make_two_targets(**kw) -> Scenario:
    return TwoEquidistant(**kw)


def _make_occlusion(**kw) -> Scenario:
    return OcclusionPass(**kw)


def _make_fast(**kw) -> Scenario:
    return FastCrossing(**kw)


def _make_bad_depth(**kw) -> Scenario:
    return DepthNoise(**kw)


def _make_dropouts(**kw) -> Scenario:
    """Orbit with scheduled dropouts, to exercise the grace period."""
    cfg = DropoutConfig(at_times_s=[4.0, 9.0, 15.0], duration_s=0.8)
    scenario = Orbit(**kw)
    scenario.name = "dropouts"
    scenario.description = "orbit with 0.8 s detection dropouts at 4/9/15 s"
    scenario.dropouts = DropoutInjector(cfg, seed=scenario.seed)
    return scenario


def _make_all(**kw) -> Scenario:
    """Everything at once: motion, switching, occlusion, dropouts, bad depth."""
    cfg = DropoutConfig(at_times_s=[7.0, 16.0], duration_s=0.7)
    near = SimulatedTarget(track_id=1, class_name="person", confidence=0.85)
    far = SimulatedTarget(track_id=2, class_name="object", confidence=0.8)
    near.place_spherical(1.5, -40.0, 0.0)
    far.place_spherical(4.5, 50.0, 10.0)
    scenario = Scenario(
        name="all",
        description="orbit + switching + occlusion + dropouts + bad depth",
        use_selection=True,
        targets=[near, far],
        duration_s=kw.pop("duration_s", 30.0),
        noise_std_m=0.04,
        depth_invalid_probability=0.15,
        occlusion_fn=lambda t: max(0.0, math.sin(2.0 * math.pi * t / 9.0)) * 0.8,
    )
    scenario.dropouts = DropoutInjector(cfg, seed=scenario.seed)
    return scenario


SCENARIOS: Dict[str, Callable[..., Scenario]] = {
    "directions": _make_directions,
    "orbit": _make_orbit,
    "approach": _make_approach,
    "stationary": _make_stationary,
    "two-targets": _make_two_targets,
    "occlusion": _make_occlusion,
    "fast": _make_fast,
    "bad-depth": _make_bad_depth,
    "dropouts": _make_dropouts,
    "all": _make_all,
}


def available_scenarios() -> List[str]:
    return sorted(SCENARIOS)


def build_scenario(name: str, **kwargs) -> Scenario:
    """Instantiate a scenario by name.

    ``kwargs`` are forwarded, so ``build_scenario("orbit", duration_s=5)`` works.
    """
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; available: {available_scenarios()}")
    scenario = SCENARIOS[name](**kwargs)
    scenario.update_hz = kwargs.get("update_hz", scenario.update_hz)
    # Place the targets at t=0 so diagnostics and the first audio block see a
    # real position rather than an unplaced origin.
    scenario.prime()
    return scenario


def scenario_from_config(config: SimulationConfig, **kwargs) -> Scenario:
    """Build the scenario named by a :class:`SimulationConfig`."""
    scenario = build_scenario(config.scene, **kwargs)
    if config.dropouts.probability > 0.0 or config.dropouts.at_times_s:
        scenario.dropouts = DropoutInjector(config.dropouts, seed=config.seed)
    if config.noise_std_m > 0.0:
        scenario.noise_std_m = config.noise_std_m
    if config.depth_invalid_probability > 0.0:
        scenario.depth_invalid_probability = config.depth_invalid_probability
    return scenario


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _wrap180(angle: float) -> float:
    a = math.fmod(angle, 360.0)
    if a < -180.0:
        a += 360.0
    elif a >= 180.0:
        a -= 360.0
    return a


def _spherical_velocity(radius: float, azimuth_deg: float, elevation_deg: float,
                        azimuth_rate_rad_s: float,
                        elevation_rate_rad_s: float) -> np.ndarray:
    """Analytic ``d/dt`` of a constant-radius spherical trajectory.

    With ``x = r cos(el) sin(az)``, ``y = r sin(el)`` and ``z = r cos(el) cos(az)``
    and constant ``r``:

    ``dx/dt = r (-sin(el) el' sin(az) + cos(el) cos(az) az')``
    ``dy/dt = r  cos(el) el'``
    ``dz/dt = r (-sin(el) el' cos(az) - cos(el) sin(az) az')``

    Differentiating the trajectory analytically rather than differencing
    consecutive positions matters: a finite difference adds noise that the motion
    processor would faithfully reproduce as spurious modulation.
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cos_el, sin_el = math.cos(el), math.sin(el)
    cos_az, sin_az = math.cos(az), math.sin(az)

    dx = radius * (-sin_el * sin_az * elevation_rate_rad_s
                   + cos_el * cos_az * azimuth_rate_rad_s)
    dy = radius * cos_el * elevation_rate_rad_s
    dz = radius * (-sin_el * cos_az * elevation_rate_rad_s
                   - cos_el * sin_az * azimuth_rate_rad_s)
    return np.array([dx, dy, dz], dtype=np.float64)
