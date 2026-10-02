#!/usr/bin/env python3
"""Sound Vision - command-line entry point.

Every stage of the pipeline is independently runnable, in the order the
specification's development order builds them::

    python run.py noise                     stage 1  - one continuous white noise
    python run.py check-hrtf                stage 2  - verify the HRTF dataset
    python run.py simulate --scene orbit    stages 3-7, 16-17 - scripted target
    python run.py explore                   the whole experience, no cameras needed
    python run.py devices                   list audio devices
    python run.py cameras                   list camera devices
    python run.py calibrate                 stereo calibration workflow
    python run.py validate-calibration      reprojection error / epipolar check
    python run.py calibrate-mount           camera -> head mounting calibration
    python run.py live                      the full system: cameras -> audio
    python run.py benchmark                 measure the CPU budget

``explore`` is the one to reach for first.  It puts a single object in a 3D space
that you move by hand, so the spatial audio, the distance and motion cues, the
occlusion cue and the grace period can all be heard and judged with no hardware at
all.  When something sounds wrong, this is how you find out whether the fault is in
the sound or in the camera.

``simulate`` is the scripted counterpart: the same audio graph, driven by a
reproducible trajectory rather than by you.

Run ``python run.py --help`` or ``python run.py <command> --help`` for details.

Common options
--------------
``--config PATH``        configuration JSON (default: ``config/default.json``)
``--device SPEC``        output device: index, exact name, or name substring
``--render-to-wav PATH`` skip the sound card and render a WAV instead.  This
                         drives the *identical* DSP graph, so it is a valid way
                         to check the pipeline without headphones - and the only
                         way to run the tests.
``--duration S``         how long to run
``-v/--verbose``         more diagnostics
"""

from __future__ import annotations

import argparse
import contextlib
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Make the package importable when run from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from soundvision.core.configuration import ConfigError, load_config  # noqa: E402
from soundvision.core.diagnostics import Diagnostics  # noqa: E402
from soundvision.core.target_state import SourceKind, TargetState  # noqa: E402
from soundvision.core.timing import RateLimiter  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _apply_common_overrides(cfg, args) -> None:
    """Fold CLI options into a loaded config."""
    if getattr(args, "device", None):
        cfg.audio.device = args.device
    if getattr(args, "block_size", None):
        cfg.audio.block_size = args.block_size
    if getattr(args, "sample_rate", None):
        cfg.audio.sample_rate = args.sample_rate
    if getattr(args, "latency", None) is not None:
        cfg.audio.latency = args.latency
    if getattr(args, "exclusive", False):
        cfg.audio.exclusive = True
    if getattr(args, "no_hrtf", False):
        # Bypass mode: useful for isolating the non-spatial stages.
        cfg.audio.hrtf.dataset = "__disabled__"
    if getattr(args, "reverb", None):
        cfg.audio.reverb.enabled = True
        cfg.audio.reverb.environment = args.reverb
    if getattr(args, "distance_model", None):
        cfg.audio.distance.model = args.distance_model
    if getattr(args, "noise_db", None) is not None:
        cfg.audio.noise.gain_db = args.noise_db
    if getattr(args, "master_db", None) is not None:
        cfg.audio.master_gain_db = args.master_db
    cfg.validate()


def _load(args, *, validate: bool = True):
    overrides = None
    if getattr(args, "set", None):
        overrides = {}
        for item in args.set:
            if "=" not in item:
                raise SystemExit(f"--set expects key=value, got {item!r}")
            key, value = item.split("=", 1)
            try:
                value = float(value)
            except ValueError:
                pass
            overrides[key.strip()] = value
    cfg = load_config(getattr(args, "config", None), overrides=overrides,
                      validate=validate)
    _apply_common_overrides(cfg, args)
    return cfg


def _make_diagnostics(cfg, *, audio: bool = True) -> Diagnostics:
    diag = Diagnostics(cfg.diagnostics)
    if not audio:
        diag.register_rate("vision.frame_hz")
    return diag


@contextlib.contextmanager
def _sigint_as_exception():
    """Turn Ctrl+C into an exception so cleanup always runs."""
    original = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            signal.signal(signal.SIGINT, original)


class _Reporter(threading.Thread):
    """Prints the diagnostics status line at a fixed rate.

    Deliberately a separate thread: formatting strings and writing to a console
    are exactly the things that must not happen inside the audio callback
    (spec section 18).
    """

    def __init__(self, diag: Diagnostics, *, audio: bool = True,
                 extra: str = "") -> None:
        super().__init__(name="reporter", daemon=True)
        self.diag = diag
        self.audio = audio
        self.extra = extra
        self._stop = threading.Event()
        rate = diag.config.print_hz if diag.config.enabled else 0.0
        self._limiter = RateLimiter(rate) if rate > 0 else None

    def run(self) -> None:
        while not self._stop.wait(0.05):
            if self._limiter is None:
                continue
            if self._limiter.ready():
                line = self.diag.format_line(audio=self.audio)
                if self.extra:
                    line = f"{line} | {self.extra}"
                sys.stdout.write("\r" + line[:200].ljust(200))
                sys.stdout.flush()
                self.diag.write_json()

    def stop(self) -> None:
        self._stop.set()
        if self.is_alive():
            self.join(timeout=1.0)
        sys.stdout.write("\n")
        sys.stdout.flush()

    def __enter__(self) -> "_Reporter":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Stage 1: audio device + persistent white noise
# --------------------------------------------------------------------------- #


def _publish_static_target(graph) -> None:
    """Publish a stationary target straight ahead.

    Stage 1 has no vision, but the graph is silent while the slot holds no valid
    target - correct for the live system, where silence means "no object", and
    wrong here, where it made the simplest sound test in the project produce
    nothing at all. The pointer then genuinely has something to point at.
    """
    import time as _time

    import numpy as _np

    from soundvision.core.target_state import SourceKind, TargetState

    graph.slot.publish(TargetState(
        timestamp=_time.monotonic(),
        valid=True,
        position=_np.array([0.0, 0.0, 1.0]),
        velocity=_np.zeros(3),
        confidence=1.0,
        track_id=0,
        class_name="noise",
        source=SourceKind.SIMULATION,
    ))


def cmd_noise(args) -> int:
    """Play the single continuous white-noise source, with no spatialization."""
    cfg = _load(args)
    diag = _make_diagnostics(cfg)

    from soundvision.audio.device import LiveOutput, OfflineOutput, describe_devices
    from soundvision.audio.mixer import AudioGraph

    if args.list_devices:
        print("Audio output devices:")
        print(describe_devices(outputs_only=True))
        return 0

    graph = AudioGraph(cfg.audio, cfg.audio.sample_rate, cfg.audio.block_size, diag)
    # No HRTF: dual-mono bypass.  Stage 1 is about the source and the device.
    graph.load(verbose=args.verbose)

    print(f"Noise source: {cfg.audio.noise.color}, "
          f"{cfg.audio.noise.gain_db:+.1f} dB, seed {cfg.audio.noise.seed}")
    print("The source is created once and never restarted. Press Ctrl+C to stop.")

    if args.render_to_wav:
        _publish_static_target(graph)
        out = OfflineOutput(cfg.audio, graph, diag, args.render_to_wav,
                            args.duration, realtime=False)
        with _sigint_as_exception(), _Reporter(diag) as reporter:
            out.run()
            reporter.stop()
        print(f"Wrote {out.blocks_rendered} blocks to {args.render_to_wav}")
        return 0

    output = LiveOutput(cfg.audio, graph, diag)
    _publish_static_target(graph)
    try:
        with _sigint_as_exception():
            output.start()
            print(f"Opened: {diag._strings.get('audio.device', 'default')} "
                  f"(latency ~{diag.gauge_value('audio.latency_ms'):.1f} ms)")
            reporter = _Reporter(diag)
            reporter.start()
            try:
                deadline = time.perf_counter() + args.duration
                next_publish = 0.0
                while time.perf_counter() < deadline:
                    time.sleep(0.1)
                    output.check_healthy()
                    # Re-publish periodically: the state carries an age, and the
                    # source fades a target that has gone stale.
                    now = time.perf_counter()
                    if now >= next_publish:
                        _publish_static_target(graph)
                        next_publish = now + 0.05
            except KeyboardInterrupt:
                pass
            finally:
                reporter.stop()
    finally:
        output.stop()

    print(f"Rendered {diag.counter('audio.blocks')} blocks, "
          f"{graph.noise.samples_generated} noise samples, "
          f"xruns {output.guard.xruns}, worst block "
          f"{output.guard.worst_s * 1e3:.2f} ms (budget "
          f"{output.block_period_s * 1e3:.2f} ms)")
    return 0


# --------------------------------------------------------------------------- #
# Stage 2: HRTF verification
# --------------------------------------------------------------------------- #


def cmd_check_hrtf(args) -> int:
    from tools.check_hrtf import main as check_main
    argv = ["--dataset", args.dataset] if args.dataset else []
    if args.sample_rate:
        argv += ["--sample-rate", str(args.sample_rate)]
    if args.block_size:
        argv += ["--block-size", str(args.block_size)]
    old = sys.argv
    sys.argv = ["check_hrtf"] + argv
    try:
        return check_main()
    finally:
        sys.argv = old


# --------------------------------------------------------------------------- #
# Stages 3-7, 16-17: simulated target through the real audio pipeline
# --------------------------------------------------------------------------- #


def cmd_simulate(args) -> int:
    """Drive the audio pipeline from a simulated 3D target."""
    cfg = _load(args)
    diag = _make_diagnostics(cfg)

    from soundvision.audio.device import LiveOutput, OfflineOutput
    from soundvision.audio.mixer import AudioGraph
    from soundvision.sim import available_scenarios, build_scenario

    if args.list_scenes:
        print("Available scenarios:")
        for name in available_scenarios():
            scenario = build_scenario(name)
            print(f"  {name:12s} {scenario.description} "
                  f"({scenario.duration_s:.0f}s)")
        return 0

    scenario = build_scenario(args.scene, duration_s=args.duration)
    scenario.update_hz = args.update_hz
    if scenario.selector is not None:
        scenario.selector.config = cfg.vision.selection
    scenario.noise_std_m = args.noise if args.noise is not None else scenario.noise_std_m

    print(scenario.summarize())
    print()

    graph = AudioGraph(cfg.audio, cfg.audio.sample_rate, cfg.audio.block_size, diag)
    if not graph.load(verbose=args.verbose):
        print("WARNING: HRTF unavailable - running in dual-mono bypass. "
              "The distance/motion/occlusion stages are still active.")

    diag.register_rate("vision.frame_hz")
    diag.note("scenario", scenario.name)

    duration = args.duration if args.duration else scenario.duration_s
    dt = 1.0 / scenario.update_hz

    def publish_loop(stop_event: threading.Event) -> None:
        """Scenario update thread: fills the slot the audio thread reads."""
        t0 = time.perf_counter()
        next_t = t0
        frame = 0
        while not stop_event.is_set():
            now = time.perf_counter()
            if args.fixed_step:
                # Deterministic: advance by exactly dt regardless of wall clock.
                timestamp = frame * dt
                elapsed = timestamp
            else:
                elapsed = now - t0
                timestamp = elapsed
            try:
                state = scenario.step(dt, timestamp)
            except Exception as exc:  # keep the pump alive
                diag.note("scenario.error", f"{type(exc).__name__}: {exc}")
                state = TargetState.invalid(timestamp, source=SourceKind.SIMULATION,
                                            reason=str(exc))
            graph.slot.publish(state)
            diag.tick("vision.frame_hz", timestamp)
            frame += 1
            next_t += dt
            # Detect a stall, so the loop resynchronises instead of spinning.
            if stop_event.wait(max(0.0, next_t - time.perf_counter())):
                break
            if time.perf_counter() - next_t > dt:
                next_t = time.perf_counter()

    if args.render_to_wav:
        out = OfflineOutput(cfg.audio, graph, diag, args.render_to_wav, duration,
                            realtime=args.realtime)
        # Offline: step the scenario once every N blocks so the render is
        # deterministic and independent of how fast the CPU happens to be.
        blocks_per_update = max(1, int(round(
            (cfg.audio.block_size / cfg.audio.sample_rate) / dt)))

        def per_block(index: int, timestamp: float) -> None:
            if index % blocks_per_update == 0:
                graph.slot.publish(scenario.step(dt, timestamp))
                diag.tick("vision.frame_hz", timestamp)

        out.run(per_block)
        print(f"Rendered {out.blocks_rendered} blocks ({duration:.1f}s) "
              f"to {args.render_to_wav}")
        print(f"CPU: {diag.gauge_value('audio.cpu_load') * 100:.2f}% of real time "
              f"({diag.gauge_value('audio.worst_ms'):.2f} ms worst block, "
              f"budget {out.block_period_s * 1e3:.2f} ms)")
        _print_summary(diag, graph, out)
        return 0

    output = LiveOutput(cfg.audio, graph, diag)
    stop_event = threading.Event()
    publisher = threading.Thread(target=publish_loop, args=(stop_event,),
                                name="scenario", daemon=True)
    try:
        with _sigint_as_exception():
            output.start()
            print(f"Opened: {diag._strings.get('audio.device', 'default')} "
                  f"(latency ~{diag.gauge_value('audio.latency_ms'):.1f} ms)")
            print("Wear headphones. Press Ctrl+C to stop.\n")
            reporter = _Reporter(diag)
            reporter.start()
            publisher.start()
            try:
                deadline = time.perf_counter() + duration
                while time.perf_counter() < deadline:
                    time.sleep(0.1)
                    output.check_healthy()
            except KeyboardInterrupt:
                pass
            finally:
                stop_event.set()
                publisher.join(timeout=1.0)
                reporter.stop()
    finally:
        output.stop()

    _print_summary(diag, graph, output)
    return 0


def _parse_position(text: str):
    """Parse ``"X,Y,Z"`` in metres, or ``"sph:d,az,el"`` for distance/bearing."""
    import numpy as np

    raw = text.strip()
    if raw.lower().startswith("sph:"):
        parts = [p for p in raw[4:].replace(" ", "").split(",") if p]
        if len(parts) != 3:
            raise SystemExit(f"--at sph: expects 'd,az,el', got {text!r}")
        try:
            distance, azimuth, elevation = (float(p) for p in parts)
        except ValueError as exc:
            raise SystemExit(
                f"--at could not parse {text!r}: {exc}. "
                f"Use 'sph:distance,azimuth,elevation' in metres and degrees."
            ) from None
        from soundvision.core.target_state import cartesian_from_spherical
        return np.array(cartesian_from_spherical(distance, azimuth, elevation))
    parts = [p for p in raw.replace(" ", "").split(",") if p]
    if len(parts) != 3:
        raise SystemExit(
            f"--at expects 'X,Y,Z' in metres, or 'sph:d,az,el'. Got {text!r}")
    try:
        return np.array([float(p) for p in parts], dtype=np.float64)
    except ValueError as exc:
        raise SystemExit(
            f"--at could not parse {text!r}: {exc}. "
            f"Use 'X,Y,Z' in metres or 'sph:d,az,el'.") from None


def cmd_explore(args) -> int:
    """Hand-controlled 3D object through the full audio pipeline, with no cameras.

    This is the "test the whole effect without the hardware" path.  The object's
    position is owned by the user instead of by the stereo camera, and it is
    published into the *same* ``TargetStateSlot`` the vision pipeline writes to, so
    every downstream stage - motion, distance, occlusion, HRTF, grace period,
    limiter - runs exactly as it does in ``live``.
    """
    from soundvision.audio.device import LiveOutput, OfflineOutput
    from soundvision.audio.mixer import AudioGraph
    from soundvision.sim.manual import ManualScenario, ManualTargetController, MotionMode

    cfg = _load(args)
    diag = _make_diagnostics(cfg)

    graph = AudioGraph(cfg.audio, cfg.audio.sample_rate, cfg.audio.block_size, diag)
    hrtf_ok = graph.load(verbose=args.verbose)
    if not hrtf_ok:
        print("WARNING: HRTF unavailable - running in dual-mono bypass.")
        print("         Direction will not be audible at all, which defeats the")
        print("         purpose of this mode. Fix the HRTF dataset first:")
        print("             python run.py check-hrtf")

    # The far limit defaults to the vision pipeline's own far depth limit, so the
    # manual test covers the same depth window the cameras would produce.  Testing
    # a range the real system cannot reach would be reassuring and useless.
    far_limit = (args.far_limit if args.far_limit
                 else max(2.0, float(cfg.vision.depth.max_depth_m)))
    controller = ManualTargetController(
        near_limit_m=cfg.vision.depth.min_depth_m,
        far_limit_m=far_limit,
        speed_mps=args.speed,
        rate_deg_s=args.rate,
    )
    if args.at:
        controller.set_position(_parse_position(args.at))
    if args.motion:
        controller.set_motion_mode(MotionMode.parse(args.motion))
    if args.occlusion is not None:
        controller.set_occlusion(args.occlusion)
    if args.dropout:
        controller.set_dropout(True)

    scenario = ManualScenario(controller, noise_std_m=args.noise or 0.0)
    diag.note("mode", "manual (no cameras)")

    position = controller.position
    print("=" * 74)
    print("Manual spatial audio test - no cameras, no hardware")
    print("=" * 74)
    print(f"  depth window : {cfg.vision.depth.min_depth_m:.2f} m to {far_limit:.2f} m")
    print(f"  HRTF         : {'loaded' if graph.source.hrtf.enabled else 'BYPASSED'}")
    print(f"  motion       : {controller.motion_mode.value} "
          f"(speed {controller.speed_mps:.2f} m/s, rate {controller.rate_deg_s:.0f} deg/s)")
    print(f"  start        : x={position[0]:+.2f}  y={position[1]:+.2f}  "
          f"z={position[2]:+.2f} m")
    print()
    print("  The object is driven by you, not by a camera.  Move it and listen: this")
    print("  is the same audio graph `live` uses, so what you hear here is what the")
    print("  cameras will produce.")
    print()

    record_path = args.record
    if record_path and not args.render_to_wav:
        seconds = args.duration if args.duration else 300.0
        graph.prepare_recording(seconds, record_path)
        print(f"  Recording up to {seconds:.0f} s of binaural output to {record_path}")
        print()

    # -- offline render ----------------------------------------------------- #
    if args.render_to_wav:
        duration = args.duration if args.duration else 20.0
        out = OfflineOutput(cfg.audio, graph, diag, args.render_to_wav, duration,
                            realtime=args.realtime)
        # In the automatic modes the object still moves, so an offline render is
        # meaningful; in HOLD it renders a stationary source.
        dt = 1.0 / max(1.0, args.update_hz)
        blocks_per_update = max(1, int(round(out.block_period_s / dt)))

        def per_block(index: int, timestamp: float) -> None:
            if index % blocks_per_update == 0:
                graph.slot.publish(scenario.step(dt, timestamp))
                diag.tick("vision.frame_hz", timestamp)

        out.run(per_block)
        print(f"Rendered {out.blocks_rendered} blocks ({duration:.1f}s) "
              f"to {args.render_to_wav}")
        _print_summary(diag, graph, out)
        return 0

    # -- headless live ------------------------------------------------------ #
    if args.no_ui:
        if not args.at and not args.motion:
            print("NOTE: --no-ui with no --at or --motion holds the object still.")
            print("      Add --motion to-fro (or --at X,Y,Z) to make it move.")
            print()
        return _explore_headless(args, cfg, graph, diag, scenario, controller)

    # -- interactive panel -------------------------------------------------- #
    from soundvision.sim.panel import run_panel

    output = LiveOutput(cfg.audio, graph, diag)
    dt = 1.0 / max(1.0, args.update_hz)

    def on_frame(period: float) -> None:
        """Step the scenario once per panel frame, then publish to the audio slot.

        The panel frame *is* the control loop here, which is why the scenario is
        stepped from it rather than from a separate thread: the object cannot move
        between the user's input and the audio being told about it.
        """
        del period
        scenario.time_s += dt
        graph.slot.publish(scenario.step(dt, scenario.time_s))
        diag.tick("vision.frame_hz", scenario.time_s)

    code = 0
    try:
        with _sigint_as_exception():
            output.start()
            print(f"Opened: {diag._strings.get('audio.device', 'default')} "
                  f"(latency ~{diag.gauge_value('audio.latency_ms'):.1f} ms)")
            print()
            code = run_panel(controller, far_limit_m=far_limit, on_frame=on_frame,
                             update_hz=args.update_hz, realtime=True,
                             duration_s=args.duration if args.wall_clock else None)
    except KeyboardInterrupt:
        code = 0
    finally:
        output.stop()

    _store_recording(args, graph, cfg)
    _print_summary(diag, graph, output)
    return code


def _explore_headless(args, cfg, graph, diag, scenario, controller) -> int:
    """Run the manual scenario with no window, for SSH and for scripted checks.

    Still fully live audio; only the control panel is omitted.  The automatic motion
    modes make this genuinely useful without a display - "does approaching sound
    like approaching?" needs no window at all.
    """
    from soundvision.audio.device import LiveOutput

    duration = args.duration if args.duration else 10.0
    output = LiveOutput(cfg.audio, graph, diag)
    dt = 1.0 / max(1.0, args.update_hz)
    timestamp = 0.0
    next_frame = time.perf_counter()

    print(f"Running headless for {duration:.0f}s. Press Ctrl+C to stop.")
    print()
    try:
        with _sigint_as_exception():
            output.start()
            print(f"Opened: {diag._strings.get('audio.device', 'default')} "
                  f"(latency ~{diag.gauge_value('audio.latency_ms'):.1f} ms)")
            deadline = time.perf_counter() + duration
            last_report = 0.0
            while time.perf_counter() < deadline:
                now = time.perf_counter()
                if now >= next_frame:
                    timestamp = now
                    graph.slot.publish(scenario.step(dt, timestamp))
                    diag.tick("vision.frame_hz", timestamp)
                    next_frame += dt
                    if next_frame < now:       # fell behind; resynchronise
                        next_frame = now + dt
                if timestamp - last_report >= 1.0:
                    last_report = timestamp
                    print(f"  {controller.describe()}")
                time.sleep(0.002)
    except KeyboardInterrupt:
        print()
    finally:
        output.stop()

    _store_recording(args, graph, cfg)
    _print_summary(diag, graph, output)
    return 0


def _store_recording(args, graph, cfg) -> None:
    """Write the captured binaural buffer to a WAV, if one was requested."""
    path = getattr(args, "record", None)
    if not path:
        return
    captured = graph.recording
    if captured is None or captured.shape[0] == 0:
        print("\nNo audio was captured, so nothing was written.")
        return
    import wave
    from pathlib import Path as _Path

    target = _Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # The graph's limiter already holds the output below full scale, so the clip is
    # a guard against a bug rather than an expected event.
    pcm = (np.clip(captured, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(pcm.shape[1] if pcm.ndim > 1 else 1)
        handle.setsampwidth(2)
        handle.setframerate(int(cfg.audio.sample_rate))
        handle.writeframes(pcm.tobytes())
    seconds = captured.shape[0] / cfg.audio.sample_rate
    print(f"\nWrote {seconds:.1f} s to {target}")


def _print_summary(diag: Diagnostics, graph, output) -> None:
    print()
    print("=" * 74)
    print("Summary")
    print("=" * 74)
    print(f"  rendered blocks     : {diag.counter('audio.blocks')}")
    print(f"  noise samples       : {graph.noise.samples_generated}")
    print(f"  pointer updates     : {graph.source.hrtf.direction_updates} "
          f"(crossfades {graph.source.hrtf.crossfade_count})")
    print(f"  target switches     : {graph.source.switch_count}")
    print(f"  prediction frames   : {graph.source.prediction_frames}")
    print(f"  blocks > 80% budget : {diag.counter('audio.late_blocks')}")
    print(f"  xruns               : {diag.counter('audio.xruns')}")
    print(f"  worst block         : {output.guard.worst_s * 1e3:.2f} ms "
          f"(budget {output.block_period_s * 1e3:.2f} ms)")
    print(f"  mean CPU load       : {diag.gauge_value('audio.cpu_load') * 100:.2f}%")


# --------------------------------------------------------------------------- #
# Device / camera enumeration
# --------------------------------------------------------------------------- #


def cmd_devices(args) -> int:
    from soundvision.audio.device import describe_devices, list_devices
    cfg = _load(args)
    print(f"Configured: device={cfg.audio.device!r} "
          f"{cfg.audio.block_size} samples @ {cfg.audio.sample_rate} Hz "
          f"({cfg.audio.block_size / cfg.audio.sample_rate * 1e3:.2f} ms)")
    print()
    print("Output devices:")
    print(describe_devices(outputs_only=True))
    if args.all:
        print("\nAll devices:")
        for dev in list_devices():
            print(f"  [{dev['index']:3d}] {dev['name'][:44]:46s} "
                  f"in={dev['max_input_channels']:<2d} out={dev['max_output_channels']:<2d} "
                  f"{dev['hostapi']}")
    return 0


def cmd_cameras(args) -> int:
    from soundvision.camera.capture import describe_cameras
    print(describe_cameras(max_index=args.max_index))
    return 0


def cmd_calibrate(args) -> int:
    from soundvision.camera.calibration import CalibrationSession, save_calibration
    cfg = _load(args)
    session = CalibrationSession(cfg, board=args.board,
                                 squares_x=args.squares_x,
                                 squares_y=args.squares_y,
                                 square_size_m=args.square_size)
    result = session.run()
    if result is None:
        print("Calibration aborted; nothing was written.")
        return 1
    path = save_calibration(result, cfg.resolve(cfg.camera.calibration_file))
    print(f"\nWrote {path}")
    print(f"baseline {result.baseline_m * 100:.2f} cm, "
          f"left RMS {result.left_rms_px:.3f} px, "
          f"right RMS {result.right_rms_px:.3f} px, "
          f"stereo RMS {result.stereo_rms_px:.3f} px")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    return 0


def cmd_validate_calibration(args) -> int:
    from soundvision.camera.rectification import validate_calibration
    cfg = _load(args)
    return validate_calibration(cfg, show=not args.no_show,
                                save_prefix=args.save_prefix)


def cmd_calibrate_mount(args) -> int:
    from soundvision.geometry.mount_calibration import calibrate_mount
    cfg = _load(args)
    return calibrate_mount(cfg, distance_m=args.distance, save=not args.no_save)


def cmd_live(args) -> int:
    from soundvision.runtime import run_live
    cfg = _load(args)
    return run_live(cfg, duration_s=args.duration, render_to_wav=args.render_to_wav,
                    show=not args.no_show, verbose=args.verbose,
                    realtime=args.realtime, no_audio=args.no_audio)


def cmd_benchmark(args) -> int:
    from soundvision.benchmark import run_benchmark
    cfg = _load(args)
    return run_benchmark(cfg, duration_s=args.duration, json_path=args.json,
                         fps_target=getattr(args, "fps_target", None),
                         cpu_scale=getattr(args, "cpu_scale", 5.0))


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Sound Vision - real-time assistive spatial-audio navigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=None,
                       help="configuration JSON (default: config/default.json)")
        p.add_argument("--duration", type=float, default=20.0,
                       help="how long to run, seconds (default: 20)")
        p.add_argument("--device", default=None,
                       help="output device: index, name, or name substring")
        p.add_argument("--block-size", type=int, default=None)
        p.add_argument("--sample-rate", type=int, default=None)
        p.add_argument("--latency", type=float, default=None,
                       help="PortAudio latency hint, seconds")
        p.add_argument("--exclusive", action="store_true",
                       help="request exclusive-mode output (WASAPI)")
        p.add_argument("--render-to-wav", default=None, metavar="PATH",
                       help="render offline to a WAV instead of using the sound card")
        p.add_argument("--realtime", action="store_true",
                       help="with --render-to-wav, render at wall-clock speed")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override any config key, e.g. --set audio.block_size=512")
        p.add_argument("-v", "--verbose", action="store_true")

    p = sub.add_parser("noise", help="stage 1: persistent white noise only")
    common(p)
    p.add_argument("--list-devices", action="store_true")
    p.set_defaults(func=cmd_noise)

    p = sub.add_parser("check-hrtf", help="stage 2: verify the HRTF dataset")
    common(p)
    p.add_argument("--dataset", default=None)
    p.set_defaults(func=cmd_check_hrtf)

    p = sub.add_parser("simulate", help="simulated 3D target through the full pipeline")
    common(p)
    p.add_argument("--scene", default="orbit")
    p.add_argument("--update-hz", type=float, default=30.0,
                   help="scenario update rate (default: 30)")
    p.add_argument("--fixed-step", action="store_true",
                   help="advance the scenario deterministically, ignoring wall clock")
    p.add_argument("--noise", type=float, default=None,
                   help="add isotropic measurement noise, metres")
    p.add_argument("--list-scenes", action="store_true")
    p.add_argument("--no-hrtf", action="store_true",
                   help="disable spatialization, to isolate the other stages")
    p.add_argument("--reverb", default=None,
                   help="enable reverb: open|small_room|large_room|corridor|outdoor")
    p.add_argument("--distance-model", default=None,
                   help="inverse|rolled|exponential|linear")
    p.add_argument("--noise-db", type=float, default=None,
                   help="noise source gain in dB")
    p.add_argument("--master-db", type=float, default=None)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser(
        "explore",
        help="place an object by hand in 3D and hear it - no cameras needed",
        description=(
            "Manual spatial audio test. A single object in a 3D space is moved by "
            "you instead of by the stereo camera, and drives the identical audio "
            "graph that 'live' uses. Use it to judge the spatialization, and to "
            "hear occlusion and dropouts on demand, with no hardware at all."
        ))
    common(p)
    p.add_argument("--at", default=None, metavar="X,Y,Z",
                   help="starting position in metres, or 'sph:d,az,el' "
                        "(default: 0,0,2, i.e. two metres ahead)")
    p.add_argument("--motion", default=None,
                   choices=["hold", "toward", "away", "to-fro", "circle", "elevate"],
                   help="automatic motion, so a cue can be held steady "
                        "(default: hold)")
    p.add_argument("--speed", type=float, default=1.5, metavar="MPS",
                   help="radial speed for the automatic modes (default: 1.5)")
    p.add_argument("--rate", type=float, default=40.0, metavar="DEG_S",
                   help="angular rate for circle/elevate (default: 40)")
    p.add_argument("--occlusion", type=float, default=None, metavar="0..1",
                   help="simulate partial occlusion and hear the effect")
    p.add_argument("--dropout", action="store_true",
                   help="start with the object lost, to hear the grace period")
    p.add_argument("--far-limit", type=float, default=None, metavar="M",
                   help="far edge of the space (default: the vision far depth limit)")
    p.add_argument("--noise", type=float, default=None, metavar="M",
                   help="add isotropic position noise of this standard deviation in "
                        "metres, to test the smoothing and the jump rejection")
    p.add_argument("--update-hz", type=float, default=60.0,
                   help="control and scenario update rate (default: 60)")
    p.add_argument("--no-ui", action="store_true",
                   help="no window: run headless and print the state "
                        "(for SSH, or together with --motion)")
    p.add_argument("--wall-clock", action="store_true",
                   help="with --duration, stop after that many seconds of real time")
    p.add_argument("--record", default=None, metavar="PATH",
                   help="also write the binaural output to a WAV")
    p.set_defaults(func=cmd_explore)

    p = sub.add_parser("devices", help="list audio devices")
    common(p)
    p.add_argument("--all", action="store_true", help="include input devices")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("cameras", help="list camera devices")
    common(p)
    p.add_argument("--max-index", type=int, default=6)
    p.set_defaults(func=cmd_cameras)

    p = sub.add_parser("calibrate", help="stereo calibration from a checkerboard")
    common(p)
    p.add_argument("--board", default="checkerboard", choices=["checkerboard"])
    p.add_argument("--squares-x", type=int, default=9,
                   help="inner corners along x (default: 9)")
    p.add_argument("--squares-y", type=int, default=6,
                   help="inner corners along y (default: 6)")
    p.add_argument("--square-size", type=float, default=0.025,
                   help="square edge length in metres (default: 0.025)")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("validate-calibration",
                       help="reprojection error and epipolar alignment check")
    common(p)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save-prefix", default=None,
                   help="write rectified image pairs with this prefix")
    p.set_defaults(func=cmd_validate_calibration)

    p = sub.add_parser("calibrate-mount",
                       help="camera -> head mounting calibration")
    common(p)
    p.add_argument("--distance", type=float, default=2.0,
                   help="distance to the reference target, metres (default: 2)")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_calibrate_mount)

    p = sub.add_parser("live", help="the full system: cameras -> detection -> audio")
    common(p)
    p.add_argument("--no-show", action="store_true",
                   help="do not open the OpenCV debug window")
    p.add_argument("--no-audio", action="store_true",
                   help="run with no sound card: the audio graph still renders so "
                        "the pointer tracks and the numbers are real, but the "
                        "samples are discarded")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("benchmark", help="measure the CPU and latency budget")
    common(p)
    p.add_argument("--json", default=None, help="write results as JSON")
    p.add_argument("--fps-target", type=float, default=None, metavar="FPS",
                   help="also analyse the vision frame rate against this target, "
                        "e.g. --fps-target 20")
    p.add_argument("--cpu-scale", type=float, default=5.0, metavar="N",
                   help="with --fps-target, the assumed ratio between this machine "
                        "and the deployment target (default: 5, roughly a Pi 5)")
    p.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Defaults for options only some subcommands define.
    for name, value in (("device", None), ("block_size", None), ("sample_rate", None),
                        ("latency", None), ("exclusive", False), ("render_to_wav", None),
                        ("realtime", False), ("set", None), ("verbose", False),
                        ("config", None), ("duration", 20.0), ("no_hrtf", False),
                        ("reverb", None), ("distance_model", None), ("noise_db", None),
                        ("master_db", None)):
        if not hasattr(args, name):
            setattr(args, name, value)

    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
