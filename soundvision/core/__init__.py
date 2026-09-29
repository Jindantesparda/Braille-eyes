"""Core types shared by every other module.

Nothing in here may import from :mod:`soundvision.audio`,
:mod:`soundvision.vision` or :mod:`soundvision.camera`: the dependency arrow
points one way only, from the domain modules into the core.
"""

from __future__ import annotations

from .configuration import (
    Config,
    ConfigError,
    DEFAULT_CONFIG_PATH,
    load_config,
    save_config,
)
from .diagnostics import Diagnostics, RealtimeGuard
from .rt import SeqlockArray, TripleBuffer, WaitFreeCounter
from .target_state import (
    SLOT_FIELDS,
    SLOT_SIZE,
    SourceKind,
    TargetState,
    TargetStateSlot,
    cartesian_from_spherical,
    sanitize_vector,
    spherical_from_cartesian,
)
from .timing import (
    RateLimiter,
    RateMeter,
    RollingStats,
    StageTimer,
    Stopwatch,
    now,
    wall_time,
)

__all__ = [
    "Config",
    "ConfigError",
    "DEFAULT_CONFIG_PATH",
    "Diagnostics",
    "RealtimeGuard",
    "RateLimiter",
    "RateMeter",
    "RollingStats",
    "SLOT_FIELDS",
    "SLOT_SIZE",
    "SeqlockArray",
    "SourceKind",
    "StageTimer",
    "Stopwatch",
    "TargetState",
    "TargetStateSlot",
    "TripleBuffer",
    "WaitFreeCounter",
    "cartesian_from_spherical",
    "load_config",
    "now",
    "sanitize_vector",
    "save_config",
    "spherical_from_cartesian",
    "wall_time",
]
