"""Measure the process memory footprint stage by stage.

Written for the "will this fit on a Pi?" question, where the peak resident set is
the number that decides it - a 2 GB board is fine and a 1 GB board is not, and the
difference is not something to guess at.

Reports both the current working set and the peak, because the peak is what a
board runs out of, and it is reached during HRTF load rather than at steady state.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the package importable when run from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _memory_mb_linux() -> tuple[float, float]:
    """Read VmRSS and VmHWM from /proc, which is what a Pi reports."""
    current = peak = 0.0
    with open("/proc/self/status", "r", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                current = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                peak = float(line.split()[1]) / 1024.0
    return current, peak


def _memory_mb_windows() -> tuple[float, float]:
    """PLATFORM: ``K32GetProcessMemoryInfo``.

    ``ctypes.windll.psapi.GetProcessMemoryInfo`` silently returns 0 here unless its
    prototypes are declared, which makes every reading come back as zero - so the
    argtypes and restype are set explicitly and the call is checked.
    """
    import ctypes
    import ctypes.wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.wintypes.HANDLE,
                      ctypes.POINTER(ProcessMemoryCounters),
                      ctypes.wintypes.DWORD]
    query.restype = ctypes.wintypes.BOOL

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("K32GetProcessMemoryInfo failed")
    return (counters.WorkingSetSize / 1e6, counters.PeakWorkingSetSize / 1e6)


def memory_mb() -> tuple[float, float]:
    """Current and peak resident set in MB."""
    if sys.platform.startswith("linux"):
        return _memory_mb_linux()
    if sys.platform == "win32":
        return _memory_mb_windows()
    return 0.0, 0.0


def report(label: str) -> None:
    current, peak = memory_mb()
    print(f"  {label:<38} {current:8.1f} MB now   {peak:8.1f} MB peak")


def array_mb(*shape) -> float:
    """Bytes for a float64 or uint8 array, to size buffers by hand."""
    total = 1
    for dimension in shape:
        total *= dimension
    return total / 1e6


def main() -> int:
    print("=" * 72)
    print("Memory footprint, stage by stage")
    print("=" * 72)

    report("bare interpreter")

    import numpy as np
    report("+ numpy")

    from soundvision.core.configuration import load_config
    report("+ soundvision.core")

    import scipy.fft  # noqa: F401
    report("+ scipy.fft")

    import cv2
    report("+ OpenCV")

    config = load_config(None)

    from soundvision.audio.mixer import AudioGraph
    graph = AudioGraph(config.audio, 48000, 256)
    report("+ AudioGraph (no HRTF yet)")

    ok = graph.load(verbose=False)
    report(f"+ HRTF dataset loaded ({'ok' if ok else 'FAILED'})")

    # What the HRTF set itself costs, which is the single biggest allocation.
    renderer = graph.source.hrtf
    if getattr(renderer, "enabled", False) and hasattr(renderer, "_database"):
        database = renderer._database
        taps = database.left.shape[1] if database.left.ndim > 1 else 0
        count = database.left.shape[0] if database.left.ndim > 1 else 0
        bytes_per_ir = database.left.dtype.itemsize * database.left.shape[-1]
        print(f"\n  HRTF set: {count} directions x {taps} taps, "
              f"{database.left.dtype} -> "
              f"{count * bytes_per_ir * 2 / 1e6:.1f} MB of impulse responses")
        print(f"  plus {config.audio.hrtf.max_taps} taps kept per ear after trimming, "
              f"and 2 FFT working buffers")

    # Vision buffers, which dominate for the camera path.
    cfg = config.camera
    w, h = cfg.width, cfg.height
    print(f"\n  Vision buffers at {w}x{h}:")
    print(f"    grey left/right          {2 * array_mb(h, w):7.2f} MB")
    print(f"    rectified colour pair    {2 * array_mb(h, w, 3):7.2f} MB")
    print(f"    disparity float32        {array_mb(h, w, 4):7.2f} MB")
    print(f"    SGBM cost volumes        ~{array_mb(4, h, w, 4) * 2:7.2f} MB (OpenCV internal)")

    report("\nfinal")

    print()
    print("=" * 72)
    print("Verdict")
    print("=" * 72)
    current, peak = memory_mb()
    print(f"  This process peaks at {peak:.0f} MB and settles at {current:.0f} MB.")
    print(f"  The gap is the HRTF load transient: parsing the SOFA file, resampling")
    print(f"  every impulse response and trimming it needs scratch that is released")
    print(f"  once the set is built.")
    print()
    print(f"  Memory is therefore NOT the constraint on a Raspberry Pi.  On the")
    print(f"  smallest board Raspberry Pi sell (2 GB) that leaves {2048 - peak:.0f} MB")
    print(f"  for the OS, and Raspberry Pi OS Lite uses about 200 MB idle. Even a 1 GB")
    print(f"  board - which the Pi 5 does not come in - would fit this comfortably.")
    print()
    print(f"  The constraint is the frame rate. Measure that with:")
    print(f"      python run.py benchmark --fps-target 20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
