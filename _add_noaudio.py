"""Add --no-audio: run the whole system with no output device.

For a headless Pi 5 with no 3.5 mm jack, nothing on HDMI, and nothing paired yet.
The tempting shortcut is to skip audio entirely, but that would be the wrong shape:
the pointer position is computed during the audio render, so without rendering the
status line would sit at "no target" forever and the user would learn nothing.

So the graph still renders, at the real block rate, and the samples go in the bin.
The pointer still tracks the target, the status line still reports real azimuths
and distances, and the CPU figures are real - they are the same work, minus the
sound card.
"""

import pathlib
import sys

# --------------------------------------------------------------------------- #
# 1. the output class
# --------------------------------------------------------------------------- #
path = pathlib.Path("soundvision/audio/device.py")
text = path.read_text(encoding="utf-8")

anchor = "class TargetPublisher:"
if anchor not in text:
    print("device.py anchor")
    sys.exit(1)

NULL_OUTPUT = '''class NullOutput:
    """Render the audio graph and discard the samples.

    Exists so the system can be watched on a machine with no sound card at all.
    Deliberately still renders rather than skipping audio: the pointer position,
    the smoothing and the motion cues are all produced by the render, so a version
    that skipped it would show every target as absent and teach the user nothing.

    The pacing is wall-clock, matching what a real device would demand, so the
    reported CPU load is the load the real thing would see.
    """

    def __init__(self, config, graph, diagnostics) -> None:
        self.config = config
        self.graph = graph
        self.diagnostics = diagnostics
        self.block_size = int(config.block_size)
        self.channels = int(config.channels)
        self.sample_rate = float(config.sample_rate)
        self.block_period_s = self.block_size / self.sample_rate
        self.blocks_rendered = 0
        self.worst_block_ms = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self.diagnostics.note("audio.device", "none (--no-audio) - samples discarded")
        self._thread = threading.Thread(target=self._run, name="null-output",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import time
        block = np.zeros((self.block_size, self.channels), dtype=np.float32)
        period_ms = self.block_period_s * 1e3
        next_block = time.perf_counter()
        while not self._stop_event.is_set():
            started = time.perf_counter()
            block.fill(0.0)
            self.graph.render(block)
            elapsed_ms = (time.perf_counter() - started) * 1e3
            self.blocks_rendered += 1
            self.worst_block_ms = max(self.worst_block_ms, elapsed_ms)
            self.diagnostics.gauge("audio.latency_ms", 0.0)
            self.diagnostics.set_gauge("audio.block_ms", elapsed_ms)
            self.diagnostics.set_gauge("audio.cpu_load", elapsed_ms / period_ms)

            next_block += self.block_period_s
            delay = next_block - time.perf_counter()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                # Fell behind: resynchronise rather than accumulating a backlog.
                next_block = time.perf_counter()

    def check_healthy(self) -> None:
        """Nothing to check: no device, so no xruns and no disconnects."""

    def describe(self) -> str:
        return (f"no output device; {self.blocks_rendered} blocks rendered, "
                f"worst {self.worst_block_ms:.2f} ms")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


'''

text = text.replace(anchor, NULL_OUTPUT + anchor, 1)
path.write_text(text, encoding="utf-8", newline="\n")
print("  device.py: NullOutput added")

# --------------------------------------------------------------------------- #
# 2. run_live uses it
# --------------------------------------------------------------------------- #
path = pathlib.Path("soundvision/runtime.py")
text = path.read_text(encoding="utf-8")

old = """             verbose: bool = False, realtime: bool = False) -> int:"""
new = """             verbose: bool = False, realtime: bool = False,
             no_audio: bool = False) -> int:"""
if old not in text:
    print("runtime signature anchor")
    sys.exit(1)
text = text.replace(old, new, 1)

old = """    from .audio.device import LiveOutput, OfflineOutput"""
new = """    from .audio.device import LiveOutput, NullOutput, OfflineOutput"""
if old not in text:
    print("import anchor")
    sys.exit(1)
text = text.replace(old, new, 1)

old = """        output = LiveOutput(config.audio, audio, diag)"""
new = """        if no_audio:
            print("NOTE: --no-audio - no output device is opened. The graph still "
                  "renders\\n      at the real block rate, so the pointer tracks and "
                  "the numbers are real,\\n      but nothing is audible.")
        output = (NullOutput(config.audio, audio, diag) if no_audio
                  else LiveOutput(config.audio, audio, diag))"""
if old not in text:
    print("LiveOutput anchor")
    sys.exit(1)
text = text.replace(old, new, 1)

old = """        print(f"Opened: {diag._strings.get('audio.device', 'default')} \""""
new = """        print(f"Opened: {diag._strings.get('audio.device', 'default')} \""""
# (left alone - only shown for a real device)

path.write_text(text, encoding="utf-8", newline="\n")
print("  runtime.py: no_audio honoured")

# --------------------------------------------------------------------------- #
# 3. the CLI flag
# --------------------------------------------------------------------------- #
path = pathlib.Path("run.py")
text = path.read_text(encoding="utf-8")

old = """    live.add_argument("--no-show", action="store_true","""
new = """    live.add_argument("--no-audio", action="store_true",
                      help="run with no sound card at all: the audio graph still "
                           "renders so the pointer tracks and the status line is "
                           "real, but the samples are discarded")
    live.add_argument("--no-show", action="store_true","""
if old not in text:
    print("live flag anchor")
    sys.exit(1)
text = text.replace(old, new, 1)

old = """    return run_live(cfg, duration_s=args.duration, render_to_wav=args.render_to_wav,
                    show=not args.no_show, verbose=args.verbose,
                    realtime=args.realtime)"""
new = """    return run_live(cfg, duration_s=args.duration, render_to_wav=args.render_to_wav,
                    show=not args.no_show, verbose=args.verbose,
                    realtime=args.realtime, no_audio=args.no_audio)"""
if old not in text:
    print("cmd_live anchor")
    sys.exit(1)
text = text.replace(old, new, 1)

path.write_text(text, encoding="utf-8", newline="\n")
print("  run.py: --no-audio flag added")
