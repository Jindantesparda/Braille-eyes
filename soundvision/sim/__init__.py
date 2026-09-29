"""Simulated 3D targets and test scenarios (spec section 21).

The point of this package is a specific guarantee:

    The simulated target must feed the exact same audio pipeline used by the
    real camera system.

This is achieved structurally rather than by discipline.  A scenario produces
plain :class:`~soundvision.core.target_state.TargetState` objects, and they reach
the audio graph through exactly the same
:class:`~soundvision.core.target_state.TargetStateSlot` that the vision pipeline
writes to.  There is no "simulation mode" branch anywhere in
:mod:`soundvision.audio`; if there were, it would be a place for the two paths to
diverge, and the simulation would stop being evidence about the real system.

So the only difference between simulation and a real camera is what fills the
slot.
"""

from __future__ import annotations

from .scenarios import (
    SCENARIOS,
    DropoutInjector,
    Scenario,
    available_scenarios,
    build_scenario,
)
from .target import SimulatedTarget

__all__ = [
    "SCENARIOS",
    "DropoutInjector",
    "Scenario",
    "SimulatedTarget",
    "available_scenarios",
    "build_scenario",
]
