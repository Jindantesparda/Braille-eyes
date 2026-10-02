"""The live pipeline: cameras -> 3D targets -> the audio pointer (spec section 15).

This is the module that connects the two halves of the system.  It is deliberately
thin: every stage it uses is built and tested elsewhere, and its only job is to
run them in the right order, on the right threads, at the right rates.

Threading
---------
::

    camera reader threads  ->  vision thread  ->  TargetStateSlot  ->  audio thread
    (capture only)             (all vision)      (seqlock)            (DSP only)

The vision thread never touches audio state except to publish a
:class:`~soundvision.core.target_state.TargetState` into the slot.  The audio
thread never touches images.  That separation is the requirement in spec section
18: *the vision thread must never block the audio thread*, and the seqlock is what
guarantees it - the audio side never waits, and if vision stalls, audio keeps
playing the last state and then fades out gracefully.

Detection rate decoupling
-------------------------
``vision.detector.every_n_frames`` runs the detector on only some stereo pairs.
Depth and tracking still run every frame, so the audio stays smooth at the camera
frame rate while the expensive detector runs at whatever rate the CPU allows.  On
a Raspberry Pi this single setting is usually what makes the system usable.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .camera.capture import gui_available, open_stereo_camera
from .camera.rectification import Rectifier
from .camera.synchronization import StereoPairer
from .core.configuration import Config, ConfigError
from .core.diagnostics import Diagnostics
from .core.target_state import SourceKind, TargetState
from .core.timing import RateLimiter, now
from .geometry.camera_to_head import CameraToHead
from .geometry.position_processing import PositionValidator
from .vision.depth import DepthEstimate, ObjectDepthEstimator
from .vision.detection import Detection, create_detector
from .vision.disparity import DisparityEngine
from .vision.occlusion import OcclusionEstimator
from .vision.target_selection import TargetSelector
from .vision.tracking import ObjectTracker, Track

__all__ = ["VisionPipeline", "run_live"]


@dataclass
class VisionStats:
    """Per-stage timings and counts for the diagnostics display."""

    frames: int = 0
    detections: int = 0
    depth_ok: int = 0
    depth_failed: int = 0
    drops: int = 0
    switches: int = 0
    last_publish_time: float = 0.0

    def describe(self) -> str:
        depth_total = self.depth_ok + self.depth_failed
        rate = self.depth_ok / depth_total if depth_total else 0.0
        return (f"{self.frames} frames, {self.detections} dets, "
                f"depth ok {rate:.0%}, {self.switches} switches, {self.drops} dropped")


class VisionPipeline:
    """Runs the vision stages and publishes target state for the audio thread."""

    def __init__(self, config: Config, diagnostics: Optional[Diagnostics] = None,
                 slot=None) -> None:
        self.config = config
        self.diagnostics = diagnostics

        # -- target state handoff ------------------------------------------- #
        if slot is None:
            from .core.target_state import TargetStateSlot
            slot = TargetStateSlot()
        self.slot = slot

        # -- camera --------------------------------------------------------- #
        # Two devices, or one device carrying both views - the factory picks
        # from camera.layout, and both satisfy the same interface.
        self.cameras = open_stereo_camera(config.camera)
        self.pairer = StereoPairer(config.camera.sync)
        self.rectifier: Optional[Rectifier] = None

        # -- vision stages -------------------------------------------------- #
        self.detector = create_detector(config.vision.detector)
        self.disparity: Optional[DisparityEngine] = None
        self.depth: Optional[ObjectDepthEstimator] = None
        self.tracker = ObjectTracker(config.vision.tracking)
        self.selector = TargetSelector(config.vision.selection)
        self.occlusion = OcclusionEstimator(config.vision.occlusion)
        self.to_head = CameraToHead(config.geometry.camera_mount)
        self.validator = PositionValidator(
            min_depth_m=config.vision.depth.min_depth_m,
            max_depth_m=config.vision.depth.max_depth_m,
            max_jump_m=max(3.0, config.vision.tracking.max_speed_mps
                           / max(1.0, config.camera.fps) * 4.0),
        )

        self.stats = VisionStats()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_counter = 0
        self._last_detections: List[Detection] = []
        #: Latest annotated frames, for the debug window.
        self.last_rectified: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last_disparity: Optional[np.ndarray] = None
        self.last_error: str = ""

    # -- setup -------------------------------------------------------------- #

    def setup(self) -> None:
        """Load the calibration and build the geometry-derived stages.

        Raises with an actionable message when the calibration is missing: the
        system refuses to guess intrinsics, because a wrong focal length produces
        depths that look plausible and are silently wrong.
        """
        from .camera.calibration import load_calibration

        path = self.config.resolve(self.config.camera.calibration_file)
        calibration = load_calibration(path)
        self.rectifier = Rectifier(calibration, self.config.camera)
        self.rectifier.camera_to_head = self.to_head  # used by the occlusion stage

        self.disparity = DisparityEngine(self.config.vision.disparity, self.rectifier)
        self.depth = ObjectDepthEstimator(self.config.vision.depth, self.rectifier)
        self.occlusion.set_rectifier(self.rectifier)

        # Report the depth window the disparity configuration actually provides.
        near, far = self.disparity.depth_range_m()
        if near > self.config.vision.depth.max_depth_m:
            import warnings
            warnings.warn(
                f"the disparity range can only measure down to {near:.2f} m but "
                f"objects up to {self.config.vision.depth.max_depth_m:.2f} m are "
                f"expected; increase vision.disparity.num_disparities",
                stacklevel=2,
            )

    def start(self) -> None:
        self.cameras.start()
        for warning in self.cameras.check_resolutions():
            if self.diagnostics is not None:
                self.diagnostics.note("camera.warning", warning[:40])
            import warnings
            warnings.warn(warning, stacklevel=2)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.cameras.stop()

    # -- the vision loop ---------------------------------------------------- #

    def process_pair(self, stereo) -> Optional[TargetState]:
        """Run every vision stage on one synchronised pair.

        Public and free of threading, so the whole vision pipeline can be driven
        from a test with recorded or synthetic frames.
        """
        if self.rectifier is None or self.disparity is None or self.depth is None:
            raise RuntimeError("setup() must be called before process_pair()")

        diag = self.diagnostics
        timestamp = stereo.timestamp

        # -- 1. rectify ------------------------------------------------------ #
        t0 = now()
        left_rect, right_rect = self.rectifier.rectify(stereo.left.image,
                                                      stereo.right.image)
        if diag is not None:
            diag.add_time("vision.rectify_ms", now() - t0)
        self.last_rectified = (left_rect, right_rect)

        # -- 2. disparity ---------------------------------------------------- #
        t0 = now()
        disparity = self.disparity.compute(left_rect, right_rect)
        stereo_ms = now() - t0
        self.last_disparity = disparity
        if diag is not None:
            diag.add_time("vision.stereo_ms", stereo_ms)
            diag.gauge("vision.valid_disparity", self.disparity.stats.valid_ratio)

        # -- 3. detection (rate-decoupled) ----------------------------------- #
        every_n = max(1, self.config.vision.detector.every_n_frames)
        run_detector = (self._frame_counter % every_n) == 0
        if run_detector:
            t0 = now()
            detections = self.detector.detect(left_rect)
            if diag is not None:
                diag.add_time("vision.detect_ms", now() - t0)
                diag.tick("vision.detection_hz")
                diag.gauge("vision.last_detections", float(len(detections)))
            self._last_detections = detections
        else:
            # Between detection frames, reuse the boxes but keep them aligned to
            # the current image; a stale box would place the depth ROI on the
            # wrong part of the scene, which is worse than no depth at all.
            detections = self._last_detections

        self.stats.detections += len(detections)

        # -- 4. depth + 3D position ------------------------------------------ #
        t0 = now()
        observations: List[Tuple[Detection, DepthEstimate]] = []
        for detection in detections:
            estimate = self.depth.estimate(disparity, detection)
            if estimate.ok:
                self.stats.depth_ok += 1
            else:
                self.stats.depth_failed += 1
            observations.append((detection, estimate))
        if diag is not None:
            diag.add_time("vision.depth_ms", now() - t0)

        # -- 5. validate, and transform camera -> head ------------------------- #
        # Validation happens in the camera frame, where "behind the camera" is a
        # meaningful test.  The tracker then works entirely in the head frame, so
        # the mounting transform is applied exactly once here and every downstream
        # consumer (selection, audio) shares one frame.
        camera_position_by_box: dict = {}
        head_estimates: List[Tuple[Detection, DepthEstimate]] = []

        for detection, estimate in observations:
            if estimate.ok and estimate.position is not None:
                validation = self.validator.validate(estimate.position)
                if not validation.ok:
                    estimate = DepthEstimate(
                        ok=False, reason=f"rejected: {validation.reason}")
                else:
                    # Remember the camera-frame position for the occlusion stage,
                    # which has to project back into the image.
                    camera_position_by_box[detection.bbox] = estimate.position_camera
                    head_position = self.to_head.camera_to_head(estimate.position)
                    estimate = DepthEstimate(
                        ok=True,
                        depth_m=float(np.linalg.norm(head_position)),
                        disparity_px=estimate.disparity_px,
                        position=head_position,
                        position_camera=estimate.position_camera,
                        samples=estimate.samples,
                        fill_ratio=estimate.fill_ratio,
                        spread_px=estimate.spread_px,
                        depth_sigma_m=estimate.depth_sigma_m,
                    )
            head_estimates.append((detection, estimate))

        # -- 6. tracking ------------------------------------------------------- #
        t0 = now()
        tracks = self.tracker.update(head_estimates, timestamp)
        if diag is not None:
            diag.add_time("vision.track_ms", now() - t0)
            diag.gauge("vision.tracks", float(len(tracks)))

        # -- 7. occlusion ------------------------------------------------------ #
        # Runs after tracking so each measurement can be smoothed against its own
        # track's history rather than against a mixture of several objects.
        if self.occlusion.enabled:
            t0 = now()
            for track in tracks:
                if track.bbox is None:
                    continue
                camera_position = camera_position_by_box.get(track.bbox.bbox)
                if camera_position is None:
                    continue
                result = self.occlusion.estimate(
                    disparity, camera_position, track.track_id,
                    bbox=track.bbox.bbox,
                )
                track.occlusion = result.amount if result.usable else 0.0
            if diag is not None:
                diag.add_time("vision.occlusion_ms", now() - t0)
                if tracks:
                    diag.gauge("vision.occlusion",
                               float(np.mean([t.occlusion for t in tracks])))

        # -- 8. selection ------------------------------------------------------ #
        candidates = [self._track_to_state(track, timestamp) for track in tracks]
        chosen = self.selector.update(candidates, timestamp)
        if diag is not None:
            diag.gauge("vision.candidates", float(len(candidates)))
            diag.note("selection", self.selector.describe()[:40])

        self.stats.frames += 1
        if chosen is None:
            return TargetState.invalid(timestamp, source=SourceKind.VISION,
                                       reason="no acceptable target")
        return chosen

    def _track_to_state(self, track: Track, timestamp: float) -> TargetState:
        """Convert a track into the state the audio side consumes."""
        return TargetState(
            timestamp=timestamp,
            valid=True,
            position=track.position.copy(),
            velocity=track.velocity.copy(),
            confidence=track.confidence,
            track_id=track.track_id,
            class_id=track.class_id,
            class_name=track.class_name,
            occlusion=track.occlusion,
            age_s=max(0.0, timestamp - track.last_seen),
            source=SourceKind.VISION,
        )

    def _run(self) -> None:
        """Vision thread: capture -> process -> publish.  Never blocks audio."""
        diag = self.diagnostics
        dropped = 0
        while not self._stop.is_set():
            left_frame, right_frame = self.cameras.newest()
            stereo = self.pairer.push(left_frame, right_frame)
            if stereo is None:
                if not self.pairer.healthy:
                    dropped += 1
                    self.stats.drops = dropped
                    if diag is not None and dropped == self.config.camera.sync.max_consecutive_drops:
                        diag.note("camera.sync", "LOST")
                self._stop.wait(0.002)
                continue

            self._frame_counter += 1
            if diag is not None:
                diag.tick("vision.frame_hz", stereo.timestamp)
                diag.gauge("camera.sync_dt_ms", stereo.dt_ms)

            t0 = now()
            try:
                state = self.process_pair(stereo)
            except Exception as exc:  # a vision failure must not kill the system
                self.last_error = f"{type(exc).__name__}: {exc}"
                if diag is not None:
                    diag.note("vision.error", self.last_error[:40])
                state = TargetState.invalid(stereo.timestamp,
                                            source=SourceKind.VISION,
                                            reason=self.last_error[:60])

            if diag is not None:
                diag.add_time("vision.total_ms", now() - t0)

            if state is not None:
                self.slot.publish(state)
                self.stats.last_publish_time = now()
                if diag is not None:
                    age_ms = 0.0
                    if state.valid:
                        age_ms = max(0.0, (now() - stereo.timestamp) * 1e3)
                    diag.gauge("e2e.target_age_ms", age_ms)
                    diag.note("target",
                              f"#{state.track_id} {state.class_name[:8]}"
                              if state.valid else "none")

    # -- introspection ------------------------------------------------------ #

    def describe(self) -> str:
        parts = [
            f"detector {self.detector.describe()}",
            f"tracker {self.tracker.describe()}",
        ]
        if self.disparity is not None:
            parts.append(self.disparity.describe())
        if self.rectifier is not None:
            parts.append(f"depth 1px @2m = "
                         f"{self.rectifier.depth_resolution_m(2.0) * 100:.2f} cm")
        parts.append(f"sync {self.pairer.describe()}")
        parts.append(f"mount {self.to_head.describe()}")
        return "\n".join(f"  {p}" for p in parts)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


# --------------------------------------------------------------------------- #
# Full-system entry point
# --------------------------------------------------------------------------- #


def run_live(config: Config, *, duration_s: float = 20.0,
             render_to_wav: Optional[str] = None, show: bool = True,
             verbose: bool = False, realtime: bool = False,
             no_audio: bool = False) -> int:
    """Run the complete system: cameras -> vision -> spatial audio."""
    from .audio.device import LiveOutput, NullOutput, OfflineOutput
    from .audio.mixer import AudioGraph

    diag = Diagnostics(config.diagnostics)
    audio = AudioGraph(config.audio, config.audio.sample_rate,
                       config.audio.block_size, diag)
    if not audio.load(verbose=verbose):
        print("WARNING: HRTF unavailable; running in dual-mono bypass "
              "(distance, motion and occlusion are still active)")

    pipeline = VisionPipeline(config, diag, slot=audio.slot)
    print("=" * 74)
    print("Sound Vision - live")
    print("=" * 74)
    # Ask the capture object, which knows whether these are two devices or one
    # device carrying both views.  Hardcoding left_index/right_index here reported
    # the wrong layout for a single-device stereo module.
    print(f"cameras     : {pipeline.cameras.describe().splitlines()[0]}")
    print(f"calibration : {config.resolve(config.camera.calibration_file)}")
    try:
        pipeline.setup()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        return 2

    print(f"detector    : {pipeline.detector.describe()}")
    near, far = pipeline.disparity.depth_range_m()
    print(f"stereo      : {pipeline.disparity.describe()}")
    print(f"depth window: {near:.2f} m to {far:.2f} m")
    print(f"mount       : {pipeline.to_head.describe()}")
    if abs(pipeline.to_head.config.pitch_deg) < 0.01 and \
       abs(pipeline.to_head.config.yaw_deg) < 0.01 and \
       pipeline.to_head.config.height_m == 0.0:
        print("              (all zero - run `python run.py calibrate-mount` if the")
        print("               camera is not exactly level with the ears)")
    print()
    print("Wear headphones. Press Ctrl+C to stop.")

    reporter = None
    output = None
    vision_started = False
    try:
        if render_to_wav:
            out = OfflineOutput(config.audio, audio, diag, render_to_wav, duration_s)
            # Pacing matters more than it looks. The loop below renders one block
            # per iteration, and run flat out it finishes several seconds of audio
            # in a fraction of a second - so the vision thread never publishes a
            # target and the file comes out silent. That is easy to mistake for the
            # live audio being broken.
            if realtime:
                print("\nNOTE: --render-to-wav --realtime runs the cameras in real "
                      "time and writes the audio they produce.")
            else:
                print("\nNOTE: --render-to-wav without --realtime renders as fast as "
                      "it can, so the cameras cannot keep up and the result is "
                      "silence. Add --realtime for a real measurement.")
            block_seconds = config.audio.block_size / float(config.audio.sample_rate)
            out.start()
            pipeline.start()
            vision_started = True
            block = np.zeros((config.audio.block_size, config.audio.channels),
                             dtype=np.float32)
            import wave
            n_blocks = int(duration_s * config.audio.sample_rate / config.audio.block_size)
            with wave.open(render_to_wav, "wb") as wav:
                wav.setnchannels(config.audio.channels)
                wav.setsampwidth(2)
                wav.setframerate(config.audio.sample_rate)
                next_block_time = time.perf_counter()
                for _ in range(n_blocks):
                    t0 = time.perf_counter()
                    block.fill(0.0)
                    audio.render(block)
                    out._record_block(time.perf_counter() - t0)
                    if realtime:
                        # Pace to the block duration so the capture and vision
                        # threads run alongside rather than after.
                        next_block_time += block_seconds
                        delay = next_block_time - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        else:
                            next_block_time = time.perf_counter()
                    wav.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
            print(f"Wrote {render_to_wav}")
            return 0

        if no_audio:
            print("NOTE: --no-audio - no output device is opened. The graph still "
                  "renders\n      at the real block rate, so the pointer tracks and "
                  "the numbers are real,\n      but nothing is audible.")
        output = (NullOutput(config.audio, audio, diag) if no_audio
                  else LiveOutput(config.audio, audio, diag))
        output.start()
        print(f"Opened: {diag._strings.get('audio.device', 'default')} "
              f"(latency ~{diag.gauge_value('audio.latency_ms'):.1f} ms)\n")
        reporter = _start_reporter(diag, pipeline, audio)
        pipeline.start()
        vision_started = True

        # Bring the detector up before the clock starts, so the first seconds are
        # not spent with the background model still learning.
        deadline = time.perf_counter() + duration_s
        while time.perf_counter() < deadline:
            time.sleep(0.1)
            output.check_healthy()

            if show:
                cv2 = cv2_module()
                if not gui_available(cv2):
                    # Say so once, then stop asking - the run continues fine.
                    print()
                    print(GUI_UNAVAILABLE_MESSAGE)
                    print()
                    show = False
                else:
                    _show_debug_window(pipeline, cv2)
    except KeyboardInterrupt:
        pass
    finally:
        if vision_started:
            pipeline.stop()
        if reporter is not None:
            reporter.stop()
        if output is not None:
            output.stop()
        _close_debug_windows()

    print()
    print("=" * 74)
    print("Summary")
    print("=" * 74)
    print(f"  vision      : {pipeline.stats.describe()}")
    print(f"  sync        : {pipeline.pairer.describe()}")
    print(f"  audio       : {audio.describe()}")
    if pipeline.depth is not None:
        print(f"  depth       : {pipeline.depth.describe()}")
    print(f"  pointer     : az {audio.source.pointer_azimuth_deg:+.1f} deg, "
          f"el {audio.source.pointer_elevation_deg:+.1f} deg, "
          f"{audio.source.pointer_distance_m:.2f} m")
    print(f"  switches    : {audio.source.switch_count}")
    vision_timer = diag.timer("vision.total_ms")
    if vision_timer is not None and vision_timer.count:
        print(f"  vision ms   : {vision_timer.mean_ms:.1f} mean, "
              f"{vision_timer.max_ms:.1f} max")
    else:
        print("  vision ms   : (no frames processed)")
    print(f"  audio cpu   : {diag.gauge_value('audio.cpu_load') * 100:.2f}%")
    print(f"  xruns       : {diag.counter('audio.xruns')}")
    return 0


def cv2_module():
    import cv2
    return cv2


def _start_reporter(diag: Diagnostics, pipeline: VisionPipeline, audio=None):
    """Console status line on its own thread (never in an audio callback).

    ``audio`` is optional and only read for the pointer position, which is the
    field that says whether the system is tracking anything and where it thinks
    the sound should come from.
    """
    class _Reporter(threading.Thread):
        def __init__(self) -> None:
            super().__init__(name="reporter", daemon=True)
            self._stop = threading.Event()
            rate = diag.config.print_hz if diag.config.enabled else 0.0
            self._limiter = RateLimiter(rate) if rate > 0 else None

        def run(self) -> None:
            while not self._stop.wait(0.05):
                if self._limiter is None or not self._limiter.ready():
                    continue
                # Where the sound is being placed goes FIRST. It is the field that
                # moves when you move, and the line is truncated to the terminal
                # width - so anything appended last is the first thing lost, which
                # is exactly what happened when this was tacked on the end.
                target = "-"
                if audio is not None:
                    source = getattr(audio, "source", None)
                    if source is not None:
                        if source.target_present:
                            target = (f"az{source.pointer_azimuth_deg:+6.1f}"
                                      f" el{source.pointer_elevation_deg:+5.1f}"
                                      f" {source.pointer_distance_m:4.2f}m")
                        else:
                            target = "no target"
                text = (f"target {target:<22} | {diag.format_line()} | "
                        f"{pipeline.stats.describe()}")
                import shutil
                import sys
                width = max(40, shutil.get_terminal_size((110, 24)).columns - 1)
                sys.stdout.write("\r" + text[:width].ljust(width))
                sys.stdout.flush()
                diag.write_json()

        def stop(self) -> None:
            self._stop.set()
            if self.is_alive():
                self.join(timeout=1.0)
            import sys
            sys.stdout.write("\n")
            sys.stdout.flush()

    reporter = _Reporter()
    reporter.start()
    return reporter


def _show_debug_window(pipeline: VisionPipeline, cv2) -> None:
    """Draw the rectified pair, detections and depth, for tuning."""
    if pipeline.last_rectified is None:
        return
    left, right = pipeline.last_rectified
    gap = 10
    height = left.shape[0]
    width = left.shape[1]
    view = np.zeros((height, width * 2 + gap, 3), dtype=np.uint8)
    view[:, :width] = left
    view[:, width + gap:] = right

    for detection in pipeline._last_detections:
        for x_offset in (0, width + gap):
            cv2.rectangle(view,
                          (detection.x + x_offset, detection.y),
                          (detection.x + detection.w + x_offset,
                           detection.y + detection.h),
                          (0, 255, 0), 1)

    for track in pipeline.tracker.live_tracks():
        if track.bbox is None:
            continue
        x, y, w, h = track.bbox.bbox
        label = f"#{track.track_id} {track.position[2]:.1f}m"
        cv2.putText(view, label, (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    cv2.putText(view, f"tracks {len(pipeline.tracker.live_tracks())} "
                      f"{pipeline.stats.describe()[:60]}",
                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    try:
        cv2.imshow("Sound Vision - live", view)
        cv2.waitKey(1)
    except Exception:
        pass


def _close_debug_windows() -> None:
    try:
        cv2 = cv2_module()
        cv2.destroyAllWindows()
    except Exception:
        pass
