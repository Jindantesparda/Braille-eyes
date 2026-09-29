"""Sound Vision - real-time assistive spatial-audio navigation system.

A calibrated stereo camera pair detects objects, estimates their 3D positions,
selects the nearest relevant one, and represents it to the user as **one
continuous, HRTF-spatialized white-noise source** over headphones.

The package is organised so each stage of the pipeline is independently
testable; see :mod:`soundvision.core` for the shared data contract and the
project README for the stage-by-stage development order.

Sub-packages
------------
:mod:`soundvision.core`
    Configuration, target state, timing, diagnostics, real-time primitives.
:mod:`soundvision.geometry`
    Coordinate conventions and the camera -> head transform.
:mod:`soundvision.audio`
    Device handling, the persistent noise source, HRTF rendering and DSP.
:mod:`soundvision.camera`
    Capture, synchronisation, calibration and rectification.
:mod:`soundvision.vision`
    Detection, disparity, depth, tracking and target selection.
:mod:`soundvision.sim`
    Simulated targets that feed the identical audio pipeline.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
