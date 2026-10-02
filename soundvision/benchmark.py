#!/usr/bin/env python3
"""Performance and latency budget measurement (spec sections 19 and 20).

The question this answers is the one that decides whether the system can run on a
Raspberry Pi:

    how much of each real-time deadline does each stage consume?

It measures the audio and vision stages separately and then together, because
they run on different threads and their costs add in the deadline sense but not in
the latency sense - the number that matters is the *audio* figure, since the audio
callback is the only hard deadline in the system.  Vision being slow degrades
smoothness; audio being slow produces dropouts.

Method
------
Synthetic frames and a synthetic target, sized to match the configured resolution.
Everything runs as fast as the CPU allows, so the reported percentages are a
measure of work per unit of audio, not wall-clock behaviour.  That makes the
result comparable between machines - which is the point, since the target machine
is not the development machine.

``--json`` writes the results out for tracking across changes.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .core.configuration import Config
from .core.diagnostics import Diagnostics
from .core.target_state import SourceKind, TargetState

__all__ = ["run_benchmark", "benchmark_results"]


@dataclass
class StageResult:
    """Timing for one measured stage."""

    name: str
    iterations: int = 0
    total_s: float = 0.0
    #: Per-iteration timings, for the percentiles.
    samples: List[float] = field(default_factory=list)
    #: Real-time budget each iteration must fit into, if applicable.
    budget_s: float = 0.0

    @property
    def mean_ms(self) -> float:
        return 1e3 * self.total_s / self.iterations if self.iterations else 0.0

    @property
    def worst_ms(self) -> float:
        return 1e3 * max(self.samples) if self.samples else 0.0

    def percentile_ms(self, q: float) -> float:
        if not self.samples:
            return 0.0
        return 1e3 * float(np.percentile(self.samples, q))

    @property
    def budget_fraction(self) -> float:
        """Fraction of the real-time budget consumed, at the mean."""
        if self.budget_s <= 0:
            return 0.0
        return (self.total_s / self.iterations) / self.budget_s if self.iterations else 0.0

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "iterations": self.iterations,
            "mean_ms": round(self.mean_ms, 4),
            "p50_ms": round(self.percentile_ms(50), 4),
            "p95_ms": round(self.percentile_ms(95), 4),
            "worst_ms": round(self.worst_ms, 4),
            "budget_ms": round(self.budget_s * 1e3, 4),
            "budget_percent": round(self.budget_fraction * 100, 2),
        }


def _measure(name: str, fn, iterations: int, *, budget_s: float = 0.0,
             warmup: int = 3) -> StageResult:
    """Time ``fn`` over ``iterations`` calls, discarding ``warmup`` calls.

    Warm-up matters: the first invocation of anything involving numpy or OpenCV
    pays for lazy initialisation, and including it would make a fast stage look
    slow on the first run.
    """
    result = StageResult(name=name, budget_s=budget_s)
    for _ in range(warmup):
        fn()
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        result.samples.append(dt)
        result.total_s += dt
        result.iterations += 1
    return result


def benchmark_results(config: Config, *, duration_s: float = 2.0,
                      verbose: bool = True) -> Dict:
    """Measure every stage and return the results as a dictionary."""
    from .audio.mixer import AudioGraph
    from .core.target_state import TargetStateSlot
    from .sim import build_scenario

    sample_rate = config.audio.sample_rate
    block_size = config.audio.block_size
    block_budget = block_size / sample_rate
    width, height = config.camera.width, config.camera.height

    # -- audio -------------------------------------------------------------- #
    diag = Diagnostics(config.diagnostics)
    slot = TargetStateSlot()
    graph = AudioGraph(config.audio, sample_rate, block_size, diag, slot)

    # A moving target, so the HRTF crossfade path is exercised rather than only
    # the steady-state convolution.  A steady-state-only measurement would
    # understate the cost by roughly 2.5x.
    scenario = build_scenario("fast", duration_s=duration_s)
    scenario.update_hz = 30.0
    timestamp = 0.0

    def update_target() -> None:
        nonlocal timestamp
        timestamp += 1.0 / scenario.update_hz
        slot.publish(scenario.step(1.0 / scenario.update_hz, timestamp))

    try:
        graph.load(verbose=False)
    except Exception:
        pass

    audio_out = np.zeros((block_size, config.audio.channels), dtype=np.float64)
    hrtf_loaded = graph.source.hrtf.enabled

    def audio_block() -> None:
        update_target()
        audio_out.fill(0.0)
        graph.render(audio_out)

    n_audio = max(200, int(duration_s * sample_rate / block_size))
    audio_result = _measure("audio.render", audio_block, n_audio, budget_s=block_budget)

    # -- HRTF in isolation ------------------------------------------------- #
    from .audio.hrtf_renderer import HRTFRenderer
    renderer = HRTFRenderer(config.audio.hrtf, sample_rate, block_size)
    renderer.load(verbose=False) if hrtf_loaded else None
    mono = np.random.default_rng(0).standard_normal(block_size)
    stereo = np.zeros((block_size, 2))
    azimuth = [0.0]

    def hrtf_block() -> None:
        azimuth[0] = (azimuth[0] + 7.0) % 360.0 - 180.0
        renderer.set_direction(azimuth[0], 0.0)
        renderer.process(mono, stereo)

    hrtf_result = _measure("hrtf.render", hrtf_block, n_audio, budget_s=block_budget)

    # -- noise generation in isolation -------------------------------------- #
    from .audio.noise_generator import NoiseGenerator
    noise = NoiseGenerator(sample_rate, config.audio.noise, block_size)
    noise.start()
    noise_out = np.zeros(block_size)
    noise_result = _measure("noise.generate", lambda: noise.render(noise_out),
                            n_audio, budget_s=block_budget)

    # -- vision ------------------------------------------------------------- #
    vision_results: List[StageResult] = []
    try:
        import cv2  # noqa: F401,PLC0415
        vision_results = _benchmark_vision(config, duration_s, verbose)
    except ImportError:
        if verbose:
            print("  (OpenCV not available; vision stages not measured)")

    # -- report ------------------------------------------------------------- #
    results = {
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "audio": {
            "sample_rate": sample_rate,
            "block_size": block_size,
            "block_budget_ms": round(block_budget * 1e3, 4),
            "hrtf_loaded": hrtf_loaded,
            "stages": [r.to_dict() for r in
                       (audio_result, hrtf_result, noise_result)],
        },
        "vision": {
            "resolution": [width, height],
            "stages": [r.to_dict() for r in vision_results],
        },
    }

    if verbose:
        _print_report(results, config)

    return results


def _benchmark_vision(config: Config, duration_s: float,
                      verbose: bool) -> List[StageResult]:
    """Measure the vision stages on synthetic frames.

    Synthetic rather than real frames so the result is reproducible and does not
    depend on what happens to be in front of the camera.  A textured random-noise
    image is used because stereo matching cost depends on image content: a flat
    image would match trivially and understate the cost substantially.
    """
    import cv2

    from .vision.depth import ObjectDepthEstimator
    from .vision.detection import Detection, create_detector
    from .vision.disparity import DisparityEngine, suggest_num_disparities

    width, height = config.camera.width, config.camera.height
    results: List[StageResult] = []

    # -- synthetic rectified pair ------------------------------------------- #
    rng = np.random.default_rng(12345)
    # Multi-scale texture: pure white noise is unrealistically hard to match while
    # a smooth gradient is unrealistically easy.  Blurred noise is in between and
    # is what a real scene resembles.
    base = rng.integers(0, 255, size=(height, width), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    left = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    # The right image is a horizontal shift of the left, which is exactly what a
    # rectified pair is.
    shift = 24
    right = np.zeros_like(left)
    right[:, :-shift] = left[:, shift:]
    right[:, -shift:] = left[:, -shift:]

    # -- a stand-in rectifier, so the depth stage can be measured without a
    # -- camera or a calibration file ---------------------------------------- #
    class _StubRectifier:
        """Minimal rectifier with plausible geometry and an identity remap.

        The benchmark measures *speed*, not accuracy, so the maps are identity and
        the intrinsics are nominal.  Being explicit about that keeps the numbers
        honest: they are the cost of the maths, not of a particular rig.
        """

        def __init__(self, width_px: int, height_px: int, baseline_m: float,
                     camera_config) -> None:
            self.fx = float(width_px) * 0.8
            self.fy = float(width_px) * 0.8
            self.cx = width_px * 0.5
            self.cy = height_px * 0.5
            self.baseline_m = float(baseline_m)
            self.config = camera_config
            self.camera_to_head = None

        def focal_length_px(self) -> float:
            return 0.5 * (self.fx + self.fy)

        def disparity_to_depth(self, d):
            return (0.5 * (self.fx + self.fy) * self.baseline_m) / np.asarray(
                d, dtype=np.float64)

        def rectify(self, a, b):
            return a, b

    stub = _StubRectifier(width, height, 0.06, config.camera)
    disparity = DisparityEngine(config.vision.disparity, stub)

    def disparity_step() -> None:
        disparity.compute(left, right)

    blocks = max(30, int(duration_s * 30))
    results.append(_measure("vision.disparity", disparity_step, blocks,
                            budget_s=1.0 / 30.0))

    # -- detection ---------------------------------------------------------- #
    detector = create_detector(config.vision.detector)
    results.append(_measure("vision.detect", lambda: detector.detect(left), blocks,
                            budget_s=1.0 / 30.0))

    # -- depth -------------------------------------------------------------- #
    disp_map = disparity.compute(left, right)
    estimator = ObjectDepthEstimator(config.vision.depth, stub)
    detection = Detection(0, "test", 0.9, width // 4, height // 4,
                          width // 2, height // 2)

    def depth_step() -> None:
        estimator.estimate(disp_map, detection)

    results.append(_measure("vision.depth", depth_step, blocks * 4,
                            budget_s=1.0 / 30.0))

    if verbose:
        for r in results:
            print(f"  {r.name:20s} {r.mean_ms:8.2f} ms mean, "
                  f"{r.percentile_ms(95):8.2f} ms p95")
    return results


def _print_report(results: Dict, config: Config) -> None:
    banner = "=" * 74
    print()
    print(banner)
    print("Benchmark")
    print(banner)
    platform_info = results["platform"]
    print(f"  machine : {platform_info['system']} {platform_info['machine']} "
          f"{platform_info['processor'][:40]}")
    print(f"  python  : {platform_info['python']}")

    audio = results["audio"]
    budget_ms = audio["block_budget_ms"]
    print()
    print(f"Audio (budget {budget_ms:.2f} ms per {audio['block_size']}-sample block "
          f"at {audio['sample_rate']} Hz)")
    print(f"  HRTF dataset loaded: {audio['hrtf_loaded']}")
    print(f"  {'stage':<22} {'mean':>9} {'p95':>9} {'worst':>9} {'budget':>9}")
    total = 0.0
    for stage in audio["stages"]:
        total += stage["budget_percent"]
        print(f"  {stage['name']:<22} {stage['mean_ms']:8.3f}ms "
              f"{stage['p95_ms']:8.3f}ms {stage['worst_ms']:8.3f}ms "
              f"{stage['budget_percent']:8.1f}%")
    print(f"  {'single-stream total':<22} {'':>9} {'':>9} {'':>9} {total:8.1f}%")
    print()
    print("  Note: the stages are measured separately, so this total is a")
    print("  conservative upper bound.  The combined figure is under 'audio.render'.")
    print(f"  The audio callback must fit in {budget_ms:.2f} ms; headroom is what")
    print(f"  determines how much of a slower machine this will run on.")

    if results.get("vision", {}).get("stages"):
        vision = results["vision"]
        print()
        print(f"Vision (synthetic {vision['resolution'][0]}x{vision['resolution'][1]} "
              f"frames at 30 Hz target)")
        print(f"  {'stage':<22} {'mean':>9} {'p95':>9} {'worst':>9} {'budget':>9}")
        vision_total = 0.0
        for stage in vision["stages"]:
            vision_total += stage["budget_percent"]
            print(f"  {stage['name']:<22} {stage['mean_ms']:8.3f}ms "
                  f"{stage['p95_ms']:8.3f}ms {stage['worst_ms']:8.3f}ms "
                  f"{stage['budget_percent']:8.1f}%")
        print(f"  {'vision total':<22} {'':>9} {'':>9} {'':>9} {vision_total:8.1f}%")
        print()
        print("  Vision has no hard deadline: being slow lowers the target update")
        print("  rate and adds smoothing, but does not cause audio dropouts. Reduce")
        print("  the load with vision.detector.every_n_frames, a smaller")
        print("  camera rectified size, or a larger disparity block size.")

    print()
    print(banner)
    print("Verdict")
    print(banner)
    callback = next((s for s in audio["stages"] if s["name"] == "audio.render"), None)
    if callback is None:
        print("  audio not measured")
        return
    load = callback["budget_percent"]
    if load < 25:
        verdict = ("comfortable - this should run on a Raspberry Pi 4 or better "
                   "with room to spare")
    elif load < 50:
        verdict = ("workable - expect a Raspberry Pi 4 to cope at this block size; "
                   "a Pi Zero would not")
    elif load < 80:
        verdict = ("tight - reduce the load: raise audio.block_size, lower "
                   "audio.hrtf.max_taps, or shorten the crossfade")
    else:
        verdict = ("too high - the audio callback is at risk of missing its "
                   "deadline. Raise audio.block_size first.")
    print(f"  audio callback uses {load:.1f}% of its deadline: {verdict}")
    print(f"  worst observed block: {callback['worst_ms']:.3f} ms of "
          f"{budget_ms:.3f} ms")
    if callback["worst_ms"] > budget_ms:
        print("  WARNING: the worst block exceeded the deadline, which would be "
              "an audible dropout.")


def _make_textured_pair(width: int, height: int, shift: int = 24):
    """A synthetic rectified stereo pair with multi-scale texture.

    Pure white noise is unrealistically hard to match and a smooth gradient is
    unrealistically easy; blurred noise sits in between and is what a real scene
    resembles.  The right image is a horizontal shift of the left, which is exactly
    what a rectified pair is.
    """
    import cv2

    rng = np.random.default_rng(12345)
    base = rng.integers(0, 255, size=(height, width), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 0)
    left = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    right = np.zeros_like(left)
    shift = max(1, min(shift, width // 4))
    right[:, :-shift] = left[:, shift:]
    right[:, -shift:] = left[:, -shift:]
    return left, right


class _BenchRectifier:
    """Stand-in rectifier with plausible geometry and *real* remap maps.

    The benchmark measures speed, not accuracy, so the maps are identity and the
    intrinsics are nominal - but the remap is real, because rectification is a
    significant share of the frame cost and skipping it would make the frame rate
    figure optimistic.  The focal length scales with the image, which is what makes
    the resolution comparison honest: at half the resolution the same physical scene
    produces half the disparity.
    """

    def __init__(self, width_px: int, height_px: int, baseline_m: float,
                 camera_config) -> None:
        self.width = int(width_px)
        self.height = int(height_px)
        self.fx = float(width_px) * 0.8
        self.fy = float(width_px) * 0.8
        self.cx = width_px * 0.5
        self.cy = height_px * 0.5
        self.baseline_m = float(baseline_m)
        self.config = camera_config
        self.camera_to_head = None
        self._mapx, self._mapy = np.meshgrid(
            np.arange(self.width, dtype=np.float32),
            np.arange(self.height, dtype=np.float32))

    def focal_length_px(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def disparity_to_depth(self, d):
        return (0.5 * (self.fx + self.fy) * self.baseline_m) / np.asarray(
            d, dtype=np.float64)

    def rectify(self, a, b):
        """Real remaps, so rectification is included in the frame time."""
        import cv2
        return (cv2.remap(a, self._mapx, self._mapy, cv2.INTER_LINEAR),
                cv2.remap(b, self._mapx, self._mapy, cv2.INTER_LINEAR))


def benchmark_frame_rate(config: Config, *, target_fps: float = 20.0,
                         cpu_scale: Optional[float] = None,
                         verbose: bool = True) -> Dict:
    """Measure the whole vision frame at several settings, for a target rate.

    Answers "will it hit N fps?" by timing rectification, detection, stereo matching
    and depth as one frame, which is what actually has to fit inside the budget.

    ``cpu_scale`` is the assumed ratio between this machine and the deployment
    target.  It is used only to add a clearly labelled estimate column; every
    measured number is this machine's.

    Every configuration compared keeps the **same depth window**, which is the point
    of the comparison: ``Z_near = f B / d_max``, so halving the resolution halves
    the focal length *and* the disparity range needed, leaving the window unchanged.
    Reducing the resolution therefore costs angular precision and field of view, but
    not capability.
    """
    from .vision.depth import ObjectDepthEstimator
    from .vision.detection import Detection, create_detector
    from .vision.disparity import DisparityEngine, suggest_num_disparities

    # If this is already an ARM64 board then it IS the deployment target and there
    # is nothing to extrapolate - dividing by a made-up factor here would understate
    # a real measurement by that factor.
    if cpu_scale is None:
        cpu_scale = 1.0 if platform.machine().lower() in ("aarch64", "arm64") else 5.0
    measured_on_target = abs(cpu_scale - 1.0) < 1e-9

    near_limit = float(config.vision.depth.min_depth_m)
    baseline = 0.06
    base_width = config.camera.width
    base_height = config.camera.height
    # The rectifier scales the frame before any of this work happens, so the size
    # the pipeline actually sees is the captured size times this. Ignoring it made
    # the "as configured" row measure a resolution the system never uses.
    configured_scale = float(getattr(config.camera.rectify, "resize_scale", 1.0) or 1.0)

    candidates = [
        # The first row is what this config actually runs. Everything after it is a
        # cheaper alternative to compare against.
        (f"as configured ({configured_scale:g}x)", configured_scale,
         config.vision.disparity.algorithm, 1),
        ("full resolution", 1.00, config.vision.disparity.algorithm, 1),
        ("half resolution", 0.50, "sgbm", 1),
        ("half res, detect every 2nd", 0.50, "sgbm", 2),
        ("half res, BM stereo", 0.50, "bm", 1),
        ("third resolution", 0.34, "sgbm", 2),
    ]
    seen = set()
    unique = []
    for label, scale, algorithm, every_n in candidates:
        key = (round(scale, 2), algorithm, every_n)
        if key not in seen:
            seen.add(key)
            unique.append((label, scale, algorithm, every_n))

    results = []
    for label, scale, algorithm, every_n in unique:
        width = max(64, int(round(base_width * scale)) // 2 * 2)
        height = max(48, int(round(base_height * scale)) // 2 * 2)
        rectifier = _BenchRectifier(width, height, baseline, config.camera)
        focal = rectifier.focal_length_px()
        total_disparities = suggest_num_disparities(focal, baseline, near_limit)

        disparity_config = config.vision.disparity
        disparity_config.algorithm = algorithm
        disparity_config.num_disparities = total_disparities
        disparity_config.block_size = 5 if algorithm == "sgbm" else 15
        engine = DisparityEngine(disparity_config, rectifier)

        detector = create_detector(config.vision.detector)
        estimator = ObjectDepthEstimator(config.vision.depth, rectifier)
        left, right = _make_textured_pair(width, height)
        detection = Detection(0, "object", 0.9, width // 4, height // 4,
                              width // 2, height // 2)

        for _ in range(2):                      # warm up
            rect_left, rect_right = rectifier.rectify(left, right)
            detector.detect(rect_left)
            engine.compute(rect_left, rect_right)

        samples = []
        for index in range(12):
            started = time.perf_counter()
            rect_left, rect_right = rectifier.rectify(left, right)
            if index % every_n == 0:
                detector.detect(rect_left)
            disparity_map = engine.compute(rect_left, rect_right)
            estimator.estimate(disparity_map, detection)
            samples.append(time.perf_counter() - started)

        samples = np.array(samples)
        mean_s = float(np.mean(samples))
        fps_here = 1.0 / mean_s if mean_s > 0 else 0.0
        fps_there = fps_here / cpu_scale if cpu_scale > 0 else 0.0
        results.append({
            "label": label,
            "resolution": [width, height],
            "megapixels": round(width * height / 1e6, 3),
            "algorithm": algorithm,
            "num_disparities": total_disparities,
            "block_size": disparity_config.block_size,
            "detect_every_n": every_n,
            "near_limit_m": round(focal * baseline / max(1, total_disparities), 3),
            "mean_ms": round(mean_s * 1e3, 2),
            "p95_ms": round(float(np.percentile(samples, 95)) * 1e3, 2),
            "fps_here": round(fps_here, 1),
            "fps_at_target_cpu": round(fps_there, 1),
            "meets_target": fps_there >= target_fps,
        })

    payload = {
        "target_fps": target_fps,
        "cpu_scale_assumed": cpu_scale,
        "measured_on_target": measured_on_target,
        "near_limit_m": near_limit,
        "baseline_m": baseline,
        "configurations": results,
    }
    if verbose:
        _print_frame_rate(payload)
    return payload


def _print_frame_rate(payload: Dict) -> None:
    target = payload["target_fps"]
    scale = payload["cpu_scale_assumed"]
    print()
    print("=" * 74)
    print(f"Vision frame budget for {target:.0f} fps")
    print("=" * 74)
    print(f"  Every configuration below keeps the same "
          f"{payload['near_limit_m']:.2f} m near limit,")
    print("  because halving the resolution halves both the focal length and the")
    print("  disparity range required, so the depth window is unchanged. What")
    print("  changes is angular precision and field of view.")
    print()
    right_column = "measured" if payload.get("measured_on_target") else "est. Pi5"
    print(f"  {'configuration':<28} {'res':>9} {'disp':>5} {'this PC':>8} "
          f"{right_column:>9} {'verdict':>9}")
    for entry in payload["configurations"]:
        resolution = f"{entry['resolution'][0]}x{entry['resolution'][1]}"
        verdict = "OK" if entry["meets_target"] else "below target"
        print(f"  {entry['label']:<28} {resolution:>9} "
              f"{entry['num_disparities']:>5} {entry['fps_here']:>7.1f}  "
              f"{entry['fps_at_target_cpu']:>8.1f} {verdict:>9}")
    print()
    if payload.get("measured_on_target"):
        print("  These are real numbers on the deployment architecture - this")
        print("  machine reports aarch64, so no scaling factor is applied and the")
        print("  verdict uses what was actually measured. That is the point of")
        print("  running the benchmark here rather than on a desktop.")
    else:
        print(f"  'this PC' is measured. 'est. Pi5' divides it by {scale:g}, and the")
        print("  verdict compares that against the target. That factor is an")
        print("  ASSUMPTION, not a measurement: an A76 core is roughly 3-4x slower")
        print("  than a Zen 3 core on SIMD-heavy work, and the Pi 5 has 4 cores")
        print("  against 16 here. Measure on the real board before trusting it:")
        print(f"      python run.py benchmark --fps-target {target:.0f}")
    print()
    meeting = [e for e in payload["configurations"] if e["meets_target"]]
    if meeting:
        best = max(meeting, key=lambda e: e["fps_at_target_cpu"])
        basis = "measured" if payload.get("measured_on_target") else "estimated"
        print(f"  Cheapest configuration that reaches {target:.0f} fps: "
              f"{best['label']}")
        print(f"  at {best['resolution'][0]}x{best['resolution'][1]}, "
              f"{basis} {best['fps_at_target_cpu']:.0f} fps")
    else:
        print(f"  No measured configuration reaches {target:.0f} fps at the assumed")
        print("  scaling. Reduce the resolution further, enlarge the stereo block")
        print("  size, or accept a lower rate - the audio does not depend on it.")


def run_benchmark(config: Config, *, duration_s: float = 2.0,
                  json_path: Optional[str] = None,
                  fps_target: Optional[float] = None,
                  cpu_scale: float = 5.0) -> int:
    """CLI entry point."""
    results = benchmark_results(config, duration_s=duration_s, verbose=True)
    if fps_target:
        results["frame_rate"] = benchmark_frame_rate(
            config, target_fps=fps_target, cpu_scale=cpu_scale, verbose=True)
    if json_path:
        target = Path(json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {target}")
    return 0

