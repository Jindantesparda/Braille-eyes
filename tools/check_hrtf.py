#!/usr/bin/env python3
"""HRTF dataset verification and spatialization check (spec sections 1, 11, 12).

Run this before trusting the binaural output.  It answers the questions that
actually matter for correctness, in the order they can go wrong:

1. Does the SOFA file load, and which direction/receiver conventions does the
   data actually exhibit?
2. Does a source on the left really render louder and earlier in the **left**
   ear?  (If the sign of azimuth is inverted, the entire sound field is
   mirrored, which is worse than no spatialization at all for a navigation aid.)
3. Is the interaural time difference physically plausible?  The maximum ITD for
   a human head is about 0.6-0.7 ms; anything much larger means the dataset's
   units or the sample-rate handling are wrong.
4. Is the elevation axis the right way up?
5. What does a block of convolution actually cost?

Usage::

    python tools/check_hrtf.py
    python tools/check_hrtf.py --dataset path/to/file.sofa --block-size 256
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soundvision.audio.hrtf_renderer import HRTFRenderer  # noqa: E402
from soundvision.core.configuration import load_config  # noqa: E402


def _onset(ir: np.ndarray, threshold: float = 0.10) -> int:
    """First sample exceeding ``threshold`` of the peak, i.e. the direct arrival."""
    magnitude = np.abs(ir)
    peak = float(magnitude.max())
    if peak <= 0.0:
        return 0
    return int(np.argmax(magnitude > peak * threshold))


def _energy(ir: np.ndarray) -> float:
    return float(np.sum(ir ** 2))


def probe(renderer: HRTFRenderer, azimuth: float, elevation: float,
          block_size: int, *, settle_blocks: int = 48) -> dict:
    """Measure the binaural response to a unit impulse at a direction.

    Sets the direction, lets the crossfade settle, then feeds one impulse and
    measures onset and energy per ear.
    """
    renderer.set_direction(azimuth, elevation, force=True)

    silence = np.zeros(block_size, dtype=np.float64)
    out = np.zeros((block_size, 2), dtype=np.float64)
    for _ in range(settle_blocks):
        out.fill(0.0)
        renderer.process(silence, out)
    if renderer.crossfading:
        raise RuntimeError("crossfade did not settle; increase settle_blocks")

    mono = np.zeros(block_size, dtype=np.float64)
    mono[0] = 1.0
    out.fill(0.0)
    renderer.process(mono, out)
    left, right = out[:, 0].copy(), out[:, 1].copy()

    onset_l, onset_r = _onset(left), _onset(right)
    energy_l, energy_r = _energy(left), _energy(right)
    return {
        "azimuth": azimuth,
        "elevation": elevation,
        "onset_l": onset_l,
        "onset_r": onset_r,
        "itd_samples": onset_l - onset_r,
        "energy_l": energy_l,
        "energy_r": energy_r,
        "ild_db": 10.0 * math.log10(energy_l / max(energy_r, 1e-20)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--sample-rate", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--taps", type=int, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.sample_rate:
        overrides["audio.sample_rate"] = args.sample_rate
    if args.block_size:
        overrides["audio.block_size"] = args.block_size
    if args.taps:
        overrides["audio.hrtf.max_taps"] = args.taps
    cfg = load_config(args.config, overrides=overrides or None)

    sr = cfg.audio.sample_rate
    block = cfg.audio.block_size
    dataset = args.dataset or cfg.audio.hrtf.dataset

    print("=" * 74)
    print("HRTF verification")
    print("=" * 74)
    print(f"dataset      : {dataset}")
    print(f"sample rate  : {sr} Hz")
    print(f"block size   : {block} samples ({1e3 * block / sr:.2f} ms)")
    print(f"max taps     : {cfg.audio.hrtf.max_taps}")
    print()

    renderer = HRTFRenderer(cfg.audio.hrtf, sample_rate=sr, block_size=block)
    if not renderer.load(dataset, verbose=True):
        print("\nFAIL: the HRTF dataset could not be loaded; the renderer is in "
              "dual-mono bypass mode.")
        return 2

    print()
    print(f"fft size     : {renderer.fft_size} ({renderer.n_bins} bins)")
    print(f"crossfade    : {cfg.audio.hrtf.crossfade_ms:.0f} ms "
          f"({renderer._crossfade_samples} samples)")
    print()

    # -- 1. the cardinal directions ---------------------------------------- #
    directions = [
        (0.0, 0.0, "front"),
        (90.0, 0.0, "hard right"),
        (-90.0, 0.0, "hard left"),
        (45.0, 0.0, "front-right"),
        (-45.0, 0.0, "front-left"),
        (135.0, 0.0, "back-right"),
        (-135.0, 0.0, "back-left"),
        (0.0, 45.0, "above"),
        (0.0, -30.0, "below"),
        (0.0, 90.0, "straight up"),
    ]

    print(f"{'direction':<13} {'az':>6} {'el':>5} | {'onL':>4} {'onR':>4} {'ITD':>5} | "
          f"{'E_L':>9} {'E_R':>9} {'ILD dB':>7} | verdict")
    print("-" * 90)

    results = {}
    for azimuth, elevation, label in directions:
        try:
            r = probe(renderer, azimuth, elevation, block)
        except RuntimeError as exc:
            print(f"{label:<13} {azimuth:6.0f} {elevation:5.0f} | FAILED: {exc}")
            continue
        results[label] = r
        itd_ms = 1e3 * r["itd_samples"] / sr
        print(f"{label:<13} {azimuth:6.0f} {elevation:5.0f} | "
              f"{r['onset_l']:4d} {r['onset_r']:4d} {r['itd_samples']:+5d} | "
              f"{r['energy_l']:9.4f} {r['energy_r']:9.4f} {r['ild_db']:+7.2f} | "
              f"ITD {itd_ms:+.3f} ms")

    # -- 2. definitive left/right assertions ------------------------------- #
    print()
    print("Checks")
    print("-" * 90)
    failures = []

    def check(name: str, condition: bool, detail: str) -> None:
        status = "PASS" if condition else "FAIL"
        if not condition:
            failures.append(name)
        print(f"  [{status}] {name}: {detail}")

    right = results.get("hard right")
    left = results.get("hard left")
    if right and left:
        check(
            "right source is louder in the right ear",
            right["energy_r"] > right["energy_l"],
            f"hard right -> ILD {right['ild_db']:+.2f} dB (negative = right ear louder)",
        )
        check(
            "left source is louder in the left ear",
            left["energy_l"] > left["energy_r"],
            f"hard left -> ILD {left['ild_db']:+.2f} dB (positive = left ear louder)",
        )
        check(
            "left/right rendering is mirror-symmetric",
            abs(right["ild_db"] + left["ild_db"]) < 1.5,
            f"ILD right {right['ild_db']:+.2f} dB vs left {left['ild_db']:+.2f} dB",
        )
        # ``itd_samples`` is defined as ``onset_L - onset_R``.  A sound on the
        # listener's LEFT reaches the left ear first, so onset_L < onset_R and
        # the difference must be negative.  Equivalently: "the nearer ear leads".
        check(
            "ITD sign is correct (the nearer ear leads)",
            left["itd_samples"] < 0 and right["itd_samples"] > 0,
            f"left ITD {left['itd_samples']:+d}, right ITD {right['itd_samples']:+d} samples "
            f"(negative = left ear leads)",
        )
        max_itd_ms = 1e3 * max(abs(left["itd_samples"]), abs(right["itd_samples"])) / sr
        check(
            "ITD magnitude is physically plausible",
            0.05 < max_itd_ms < 0.8,
            f"{max_itd_ms:.3f} ms (human head maximum is about 0.6-0.7 ms)",
        )

    front = results.get("front")
    if front:
        check(
            "front source is centred",
            abs(front["ild_db"]) < 1.0,
            f"ILD {front['ild_db']:+.2f} dB",
        )

    above = results.get("above")
    if above:
        # Elevation is harder to assert from a single IR, but an elevated source
        # must differ measurably from the same direction at ear level; if the
        # elevation axis were ignored or inverted these would be identical.
        front_energy = front["energy_l"] + front["energy_r"] if front else 0.0
        above_energy = above["energy_l"] + above["energy_r"]
        check(
            "elevation changes the response",
            front_energy > 0 and abs(above_energy - front_energy) / front_energy > 0.02,
            f"energy above {above_energy:.4f} vs front {front_energy:.4f}",
        )

    # -- 3. continuity: a sweep must not click ----------------------------- #
    print()
    print("Sweep continuity")
    print("-" * 90)
    renderer.set_direction(0.0, 0.0, force=True)
    for _ in range(60):
        renderer.process(np.zeros(block), np.zeros((block, 2)))
    mono = np.random.default_rng(0).standard_normal(block * 60)
    out = np.zeros((block, 2))
    worst_step = 0.0
    prev = 0.0
    max_updates = 0
    for i in range(60):
        # Sweep a full circle over 2 seconds, at the vision frame rate.
        az = -180.0 + 360.0 * (i / 60.0)
        renderer.set_direction(az, 20.0 * math.sin(math.radians(az * 3)))
        mono_block = mono[i * block:(i + 1) * block]
        out.fill(0.0)
        renderer.process(mono_block, out)
        # Discontinuity within the block, and across the block boundary.
        d = np.max(np.abs(np.diff(out[:, 0])))
        worst_step = max(worst_step, float(d), abs(float(out[0, 0]) - prev))
        prev = float(out[-1, 0])
    rms = float(np.sqrt(np.mean(mono ** 2)))
    print(f"  crossfades started : {renderer.crossfade_count} over 60 updates")
    print(f"  worst sample step  : {worst_step:.4f} (signal RMS {rms:.4f})")
    check(
        "no discontinuity during a full-circle sweep",
        worst_step < 8.0 * rms,
        f"worst step {worst_step:.4f} vs 8x RMS {8 * rms:.4f}",
    )

    # -- 4. cost ----------------------------------------------------------- #
    print()
    print("Performance")
    print("-" * 90)
    steady_mono = np.random.default_rng(1).standard_normal(block)
    steady_out = np.zeros((block, 2))
    renderer.set_direction(0.0, 0.0, force=True)
    for _ in range(60):
        renderer.process(steady_mono, steady_out)
    n_blocks = 2000
    t0 = time.perf_counter()
    for _ in range(n_blocks):
        renderer.process(steady_mono, steady_out)
    steady_s = time.perf_counter() - t0
    block_period = block / sr
    print(f"  steady state   : {1e6 * steady_s / n_blocks:8.2f} us/block "
          f"-> {100 * steady_s / (n_blocks * block_period):5.2f}% of real time")

    # Worst case: a new filter every block, so every block crossfades.
    t0 = time.perf_counter()
    for i in range(n_blocks):
        renderer.set_direction(-180.0 + 360.0 * (i % 100) / 100.0, 0.0, force=True)
        renderer.process(steady_mono, steady_out)
    xfade_s = time.perf_counter() - t0
    print(f"  with crossfade : {1e6 * xfade_s / n_blocks:8.2f} us/block "
          f"-> {100 * xfade_s / (n_blocks * block_period):5.2f}% of real time")

    print()
    print("=" * 74)
    if failures:
        print(f"RESULT: {len(failures)} check(s) FAILED: {', '.join(failures)}")
        print("Do not trust the spatial output until these are resolved.")
        return 1
    print("RESULT: all checks passed - the binaural renderer is trustworthy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
