"""Grab a stereo frame and write it out so you can actually look at it.

Written for the question "is the Pi delivering the same thing the desktop did?",
which is otherwise hard to answer: the numbers can all look right while the driver
is silently cropping, letterboxing, scaling, or putting the two views somewhere
other than where the split assumes they are.

What it writes
--------------
    combined.png   the raw frame exactly as the driver delivered it
    left.png       the left half the code will use, with a grid over it
    right.png      the right half

The grid is thirds, the split boundary is drawn as a bright line, and each view
gets a centre crosshair. Cropping shows up immediately: content that was visible
on the desktop but missing here, or views whose centres are not where the
crosshair is, or a split line that does not fall on a seam.

Run it on the Pi, then copy the PNGs back::

    python3 tools/grab_frames.py --config config/stereo-single-pi.json --out ~/frames
    # then, on the PC:
    scp -r braille@PI_IP:~/frames .

It runs on the desktop too, so you can compare the two directly - which is the
whole point of the exercise.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import cv2
except ImportError:
    print("OpenCV is required.")
    raise SystemExit(2)

from soundvision.camera.capture import open_stereo_camera          # noqa: E402
from soundvision.camera.synchronization import StereoPairer        # noqa: E402
from soundvision.core.configuration import load_config             # noqa: E402


def annotate(view: np.ndarray, label: str, split_px: Optional[int] = None) -> np.ndarray:
    """Draw a thirds grid, a centre crosshair and a label on a view."""
    out = view.copy()
    height, width = out.shape[:2]
    thin = max(1, width // 400)
    grid = (0, 200, 255)          # amber: reference marks
    for fraction in (1 / 3, 2 / 3):
        x = int(width * fraction)
        y = int(height * fraction)
        cv2.line(out, (x, 0), (x, height - 1), grid, thin)
        cv2.line(out, (0, y), (width - 1, y), grid, thin)
    # Centre crosshair: where the principal point should be, near enough.
    cx, cy = width // 2, height // 2
    arm = max(6, width // 25)
    cv2.line(out, (cx - arm, cy), (cx + arm, cy), (0, 0, 255), thin + 1)
    cv2.line(out, (cx, cy - arm), (cx, cy + arm), (0, 0, 255), thin + 1)
    cv2.rectangle(out, (0, 0), (width - 1, 24), (0, 0, 0), -1)
    cv2.putText(out, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    if split_px is not None:
        # Mark where the split actually fell, in the original frame's coordinates.
        cv2.line(out, (split_px, 0), (split_px, height - 1), (0, 255, 0), thin + 1)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/stereo-single-pi.json")
    parser.add_argument("--out", default="frames", help="where to write the PNGs")
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--index", type=int, default=None,
                        help="override camera.device_index")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.index is not None:
        config.camera.device_index = args.index
    camera = open_stereo_camera(config.camera)

    requested = camera.request_size
    print("=" * 72)
    print("Stereo frame grab")
    print("=" * 72)
    print(f"  layout        : {config.camera.layout}")
    print(f"  device index  : {config.camera.device_index}")
    print(f"  requested     : {requested[0]}x{requested[1]} "
          f"({config.camera.width}x{config.camera.height} per view)")

    pairer = StereoPairer(config.camera.sync)
    camera.start()
    views = None
    deadline = time.perf_counter() + args.timeout
    try:
        while time.perf_counter() < deadline:
            stereo = pairer.push(*camera.newest())
            if stereo is not None:
                views = (stereo.left, stereo.right)
                break
            time.sleep(0.01)
    finally:
        camera.stop()

    if views is None:
        print("\n  No stereo pair arrived. Check the index with:")
        print("      python3 tools/probe_camera.py")
        return 1

    left, right = views
    actual = camera.source.width, camera.source.height
    print(f"  delivered     : {actual[0]}x{actual[1]}")
    if actual != requested:
        print()
        print(f"  WARNING: the driver gave {actual[0]}x{actual[1]} but "
              f"{requested[0]}x{requested[1]} was asked for.")
        print("  Either it is scaling, or it refused the mode. Intrinsics are")
        print("  resolution-specific, so the depth will be wrong until this matches.")
    else:
        print("  -> the driver honoured the request exactly")

    print(f"  view size     : {left.image.shape[1]}x{left.image.shape[0]} each")
    expected_view = (config.camera.width, config.camera.height)
    if (left.image.shape[1], left.image.shape[0]) != expected_view:
        print(f"  WARNING: views are not the configured "
              f"{expected_view[0]}x{expected_view[1]}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The raw frame, untouched: this is what you compare against the desktop.
    raw = np.concatenate([left.image, right.image], axis=1)
    cv2.imwrite(str(out_dir / "combined.png"), raw)
    cv2.imwrite(str(out_dir / "left.png"), annotate(left.image, "left", 0))
    cv2.imwrite(str(out_dir / "right.png"),
                annotate(right.image, "right", left.image.shape[1] - 1))

    print()
    print(f"  wrote to {out_dir.resolve()}")
    for name in ("combined.png", "left.png", "right.png"):
        print(f"    {name}")
    print()
    # Print the real command, not a placeholder. The user is on the other end of an
    # ssh session and cannot act on YOURUSER@PI_IP: that was a template that made it
    # into the shipped output, and it is useless at exactly the moment it is shown.
    import getpass
    import socket
    try:
        # UDP connect sends no packets; it only asks the OS which local address it
        # would route from, which is the one the PC needs.
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        this_ip = probe.getsockname()[0]
        probe.close()
    except Exception:
        this_ip = "raspberrypi.local"
    print("  Copy them back and look - run this on your PC, not here:")
    print(f"      scp -r {getpass.getuser()}@{this_ip}:{out_dir} .")
    print()
    print("  What to check in left.png and right.png:")
    print("    - the amber thirds grid should sit on image content, not on a border")
    print("    - the red crosshair should be roughly in the middle of what the")
    print("      camera sees; well off-centre means the split is in the wrong place")
    print("    - the green line marks the split; on combined.png it should fall on")
    print("      the seam between the two views, not through the middle of one")
    print("    - compare with the same files from the desktop: identical sizes and")
    print("      framing means the calibration transfers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
