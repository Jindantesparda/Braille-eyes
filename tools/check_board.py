"""Work out why the calibration board is not being detected.

The calibration session gives almost no feedback: SPACE captures only when both
views find the board, and if neither does, nothing happens at all.  "No views
captured" is the same message whether the board is out of frame, the wrong size,
or too blurred to resolve - so this prints the actual reason.

It answers three questions:

1. **Is the image sharp enough?**  Measured as the variance of the Laplacian.
   These stereo modules are fixed focus at roughly 0.5 m to infinity, so a board
   held close enough to fill a useful fraction of the frame can easily be out of
   focus.  A blurred board is not detectable no matter how well it is framed, and
   this is the single most common cause.

2. **What pattern does the board actually have?**  Tried against a range of
   corner counts.  Printing a board with 9x6 *squares* gives 8x5 *inner corners*,
   and a session configured for 9x6 will never detect it.

3. **How big does it appear?**  A board spanning too few pixels has too little
   positional information per corner to calibrate well, even when it is found.

Usage::

    python tools/check_board.py --config config/stereo-single.json
    python tools/check_board.py --config config/stereo-single.json --save-dir shots
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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

#: Corner counts to try, most likely first.  A board printed from a "9x6" label
#: usually has 8x5 inner corners, because the label counts squares.
CANDIDATE_PATTERNS: List[Tuple[int, int]] = [
    (9, 6), (8, 5), (7, 5), (8, 6), (6, 4), (9, 7), (10, 7), (11, 7),
    (5, 8), (6, 8), (7, 9), (6, 9), (5, 4), (4, 3), (10, 6), (12, 8),
]


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: lower means blurrier.

    Rule of thumb for a 640-wide frame: above ~100 is comfortably sharp, 30-100
    is soft, below ~30 is too blurred for reliable corner detection.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def find_with(gray: np.ndarray, pattern: Tuple[int, int]) -> Optional[np.ndarray]:
    """Try every detector the calibration uses, return corners or None."""
    for flags in (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                  | cv2.CALIB_CB_FAST_CHECK,
                  cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE):
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
        if ok:
            return corners
    sector = getattr(cv2, "findChessboardCornersSB", None)
    if sector is not None:
        try:
            ok, corners = sector(gray, pattern, 0)
            if ok:
                return corners
        except cv2.error:
            pass
    return None


def extent(corners: np.ndarray) -> Tuple[int, int]:
    """Pixel span of the detected corners.

    reshape(-1, 2) because the two detectors disagree on shape: the classic one
    returns (N, 1, 2) and the sector-based one (N, 2).  Indexing [:, 0, 0] works
    for only one of them.
    """
    points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    xs, ys = points[:, 0], points[:, 1]
    return int(xs.max() - xs.min()), int(ys.max() - ys.min())



# --------------------------------------------------------------------------- #
# Live aiming mode
# --------------------------------------------------------------------------- #

def run_live(config, patterns) -> int:
    """Two preview windows with detection drawn on, for aiming the camera."""
    from soundvision.camera.capture import open_stereo_camera
    from soundvision.camera.synchronization import StereoPairer

    camera = open_stereo_camera(config.camera)
    pairer = StereoPairer(config.camera.sync)

    print("=" * 74)
    print("Live preview")
    print("=" * 74)
    print(f"  layout {config.camera.layout}, backend {config.camera.backend}")
    print(f"  per-view {config.camera.width}x{config.camera.height}")
    print()
    print("  Aim so the WHOLE board is inside both views, centred, and filling a")
    print("  third to two thirds of the frame. Green corners means found.")
    print()
    print("  Keys:  SPACE run the full pattern search    q quit")
    print()

    camera.start()
    frames_until_detect = 0
    cached = (None, None)
    best = None
    try:
        while True:
            stereo = pairer.push(*camera.newest())
            if stereo is None:
                time.sleep(0.005)
                continue

            left_gray = cv2.cvtColor(stereo.left.image, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(stereo.right.image, cv2.COLOR_BGR2GRAY)

            # Cheap pass, throttled: see the module docstring. The video below is
            # never held back by this, only the overlaid detection.
            if frames_until_detect <= 0:
                # The same cheap first pass the calibration preview uses, tried
                # against the configured corner count first.
                cheap_left = _cheap(left_gray, patterns[0])
                cheap_right = _cheap(right_gray, patterns[0])
                cached = (cheap_left, cheap_right)
                both = cheap_left is not None and cheap_right is not None
                frames_until_detect = 1 if both else 4
            else:
                frames_until_detect -= 1
                cheap_left, cheap_right = cached

            ok = cheap_left is not None and cheap_right is not None
            colour = (0, 220, 0) if ok else (0, 0, 220)

            display = []
            for frame, corners, label in ((stereo.left, cheap_left, "left"),
                                          (stereo.right, cheap_right, "right")):
                image = frame.image.copy()
                if corners is not None:
                    cv2.drawChessboardCorners(image, patterns[0], corners, True)
                cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 26), (0, 0, 0), -1)
                cv2.putText(image, f"{label}: {'BOARD OK' if ok else 'searching...'}",
                            (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
                display.append(image)

            sharp = min(sharpness(left_gray), sharpness(right_gray))
            cv2.putText(display[0], f"sharpness {sharp:.0f}", (6, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 220, 0) if sharp >= 100 else (0, 165, 255), 2)
            if best:
                cv2.putText(display[1], f"board {best[0]}x{best[1]}", (6, 470),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)

            cv2.imshow("left", display[0])
            cv2.imshow("right", display[1])

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            # Closing the window with the X must also exit. Without this the loop
            # spins forever against destroyed windows, which looks like a hang and
            # leaves the camera streaming.
            try:
                alive = (cv2.getWindowProperty("left", cv2.WND_PROP_VISIBLE) >= 1
                         or cv2.getWindowProperty("right", cv2.WND_PROP_VISIBLE) >= 1)
            except cv2.error:
                alive = False
            if not alive:
                print("  windows closed")
                break
            if key == ord(" "):
                print("  searching all patterns on this view...")
                for name, gray in (("left", left_gray), ("right", right_gray)):
                    matches = []
                    for pattern in patterns:
                        corners = find_with(gray, pattern)
                        if corners is not None:
                            w, h = extent(corners)
                            matches.append((pattern, w, h))
                    if not matches:
                        print(f"    {name}: no pattern matched")
                        continue
                    matches.sort(key=lambda t: -t[0][0] * t[0][1])
                    best = matches[0][0]
                    for pattern, w, h in matches[:3]:
                        print(f"    {name}: {pattern[0]}x{pattern[1]} corners, "
                              f"spans {w}x{h} px")
                if best:
                    print(f"  most likely board: {best[0]}x{best[1]} corners")
                    print(f"  calibrate with:  --squares-x {best[0]} "
                          f"--squares-y {best[1]}")
                    print(f"  (sharpness {sharp:.0f}; below ~100 the board may be "
                          f"too soft to detect reliably)")
                print()
    finally:
        cv2.destroyAllWindows()
        camera.stop()
    return 0


def _cheap(gray, pattern):
    """One pass of the classic detector, matching what the preview needs."""
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return None
    return corners



def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/stereo-single.json")
    parser.add_argument("--pattern", default=None, metavar="X,Y",
                        help="the corner count you configured, tried first")
    parser.add_argument("--save-dir", default=None,
                        help="write the captured views here as PNG")
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--live", action="store_true",
                        help="open live preview windows so you can aim the camera; "
                             "press SPACE to run the full pattern search on the "
                             "current view, q to quit")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    patterns = list(CANDIDATE_PATTERNS)
    if args.pattern:
        x, y = (int(v) for v in args.pattern.split(","))
        patterns = [(x, y)] + [p for p in patterns if p != (x, y)]

    if args.live:
        return run_live(config, patterns)

    print("=" * 74)
    print("Board check")
    print("=" * 74)
    camera = open_stereo_camera(config.camera)
    print(f"  layout {config.camera.layout}, backend {config.camera.backend}")
    print(f"  per-view {config.camera.width}x{config.camera.height}")
    print()
    print("  Point the camera at the board and hold it still...")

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
        print("\n  No stereo pair arrived. Check the device index with")
        print("  python tools/probe_camera.py - it moves when cameras are added.")
        return 1

    left, right = views
    print(f"  captured a pair at {left.image.shape[1]}x{left.image.shape[0]} per view")
    print()

    results = {}
    for name, frame in (("left", left), ("right", right)):
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        blur = sharpness(gray)
        verdict = ("sharp" if blur >= 100 else
                   "soft" if blur >= 30 else "TOO BLURRED to detect")
        print(f"  {name}: sharpness {blur:7.1f}  ({verdict})")
        results[name] = (gray, blur)

    worst = min(blur for _g, blur in results.values())
    print()
    if worst < 30:
        print("  The image is too blurred for corner detection. For a fixed-focus")
        print("  module the usual cause is holding the board closer than the lens")
        print("  can focus. Print a LARGER board so it can be further away: doubling")
        print("  the square size lets you stand at twice the distance for the same")
        print("  apparent size. 50 mm squares instead of 25 mm is a good start.")
        print()

    print("  Which corner count does the board actually have?")
    found_any = False
    for name in ("left", "right"):
        gray, _blur = results[name]
        print(f"    {name}:")
        matches = []
        for pattern in patterns:
            corners = find_with(gray, pattern)
            if corners is not None:
                w, h = extent(corners)
                matches.append((pattern, w, h))
        if not matches:
            print("      no pattern matched")
            continue
        found_any = True
        for pattern, w, h in matches[:4]:
            print(f"      {pattern[0]}x{pattern[1]} corners  "
                  f"spans {w}x{h} px  ({w * h / (gray.shape[0] * gray.shape[1]) * 100:.0f}% "
                  f"of the frame area)")

    print()
    if not found_any:
        print("  No board pattern was detected in either view. In order of")
        print("  likelihood:")
        print("    1. The board is out of focus - see the sharpness note above.")
        print("    2. The board is not fully inside BOTH views at once. These")
        print("       modules have a ~60 mm baseline, so a board near the edge of")
        print("       one view is outside the other. Centre it.")
        print("    3. The board is not actually black-and-white with equal squares,")
        print("       or is printed on glossy paper catching a reflection.")
        print("    4. Glare or a shadow across the board. Diffuse, even light.")
    else:
        print("  Use the corner count that matched, for example:")
        print("      python run.py calibrate --config %s --squares-x N --squares-y M"
              % args.config)
        print("  Note: if it matched 8x5 but you configured 9x6, you printed a board")
        print("  with 9x6 SQUARES. The setting wants inner CORNERS, one less in each")
        print("  direction; --squares-x/--squares-y take the corner count.")

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in (("left", left), ("right", right)):
            path = out / f"{name}.png"
            cv2.imwrite(str(path), frame.image)
            print(f"\n  wrote {path}")

    return 0 if found_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
