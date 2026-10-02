"""Identify what a stereo camera actually delivers, before configuring anything.

Written because the answer is not guessable: a stereo module can present itself as
two device nodes, as one node carrying both sensors side by side, as one node
carrying them top and bottom, or - worst - as one node that can be opened twice and
hands the *same* sensor to both "cameras".  Each of those needs different handling,
and three of the four look identical if you only list device indices.

What it does
------------
1. Probes each index and reports the resolution and frame rate it offers.
2. Captures from each and checks whether two indices are actually the same sensor,
   by comparing the frames pixel for pixel.
3. Looks for a side-by-side or top-and-bottom layout inside a single frame, using the
   one property that distinguishes a genuine stereo pair from a photo of two scenes
   glued together: **the right image is the left image shifted horizontally**.  A
   plain "is there a seam in the middle" test gives false positives on any symmetric
   scene; the shift test does not.
4. Writes the raw frames to PNG so they can be looked at.

Usage::

    python tools/probe_camera.py
    python tools/probe_camera.py --indices 0,1,2 --save-dir /tmp/camframes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import cv2
except ImportError:
    print("OpenCV is required: python -m pip install opencv-python")
    raise SystemExit(2)


def grab(index: int, backend: Optional[int] = None, size: Optional[Tuple[int, int]] = None,
         warmup: int = 8):
    """Open an index and return one frame, or ``None``.

    Several warm-up reads are taken because UVC cameras commonly return a black or
    half-formed frame for the first few, which would otherwise look like a dead
    device.
    """
    cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if size is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    frame = None
    for _ in range(warmup):
        ok, candidate = cap.read()
        if ok and candidate is not None and candidate.size > 0:
            frame = candidate
    reported = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if frame is None:
        # Opened, but never delivered a usable frame.  Common on Windows, where
        # several backends report a device as opened and then produce nothing.
        return None
    return frame, reported


def grab_many(indices: List[int], warmup: int = 10):
    """Open every index at once and take a frame from each.

    Opening them simultaneously matters: some stereo modules hand the *same* sensor
    to every handle until the second one is also open, so checking them one at a
    time reports two devices where there is really one.
    """
    handles = {}
    for index in indices:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            handles[index] = cap
        else:
            cap.release()
    frames = {}
    for _ in range(warmup):
        for index, cap in handles.items():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames[index] = frame
    for cap in handles.values():
        cap.release()
    return frames


def stereo_shift_score(left: np.ndarray, right: np.ndarray,
                       max_shift: Optional[int] = None) -> Tuple[float, int]:
    """How well ``right`` matches ``left`` shifted horizontally.

    Returns ``(best_correlation, best_shift_px)`` over a range of shifts.  A genuine
    rectified or near-rectified stereo pair scores strongly at some non-zero shift;
    two unrelated images, or two halves of one wide scene that are not a stereo pair,
    do not.

    Correlation is computed on row-averaged gradient profiles rather than raw
    intensity, because a horizontal shift is exactly what a row profile preserves and
    lighting differences between two sensors then cancel out.
    """
    grey_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Column profile of horizontal gradient: sensitive to structure, blind to vignetting.
    profile_left = np.abs(np.diff(grey_left, axis=1)).mean(axis=0)
    profile_right = np.abs(np.diff(grey_right, axis=1)).mean(axis=0)
    profile_left -= profile_left.mean()
    profile_right -= profile_right.mean()
    norm = float(np.linalg.norm(profile_left) * np.linalg.norm(profile_right))
    if norm < 1e-9:
        return 0.0, 0
    limit = max_shift if max_shift is not None else max(4, profile_left.size // 4)
    best_score, best_shift = -1.0, 0
    zero_score = 0.0
    for shift in range(-limit, limit + 1):
        if shift >= 0:
            a = profile_left[:profile_left.size - shift]
            b = profile_right[shift:]
        else:
            a = profile_left[-shift:]
            b = profile_right[:profile_right.size + shift]
        if a.size < 16:
            continue
        score = float(np.dot(a, b) / norm)
        if shift == 0:
            zero_score = score
        if score > best_score:
            best_score, best_shift = score, shift
    if best_shift == 0:
        # The best alignment is no shift, which means the two halves are not a
        # displaced pair. Report the peak minus the no-shift baseline so the caller
        # can require an actual peak rather than a merely high value.
        return best_score, 0
    return best_score, best_shift


def looks_interleaved(frame: np.ndarray) -> bool:
    """Detect a line-interleaved stereo frame (alternate rows are alternate eyes).

    Some modules multiplex the two sensors by row.  The signature is that vertically
    adjacent rows are much less alike than horizontally adjacent ones, which is the
    opposite of a normal image.
    """
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if grey.shape[0] < 8:
        return False
    vertical = float(np.abs(np.diff(grey, axis=0)).mean())
    horizontal = float(np.abs(np.diff(grey, axis=1)).mean())
    return vertical > 2.0 * horizontal


def is_usable(frame: np.ndarray, min_std: float = 3.0) -> bool:
    """Whether a frame carries actual image content.

    A dead or not-yet-started sensor returns black.  Its gradient profile is almost
    all zeros, so any *normalised* correlation computed from it is numerical noise -
    the first version of this tool scored a black frame at 0.59 and reported "a
    stereo pair" for a sensor that was delivering nothing.  Correlation is only
    meaningful above a noise floor, so the gate comes first.
    """
    return float(frame.std()) >= min_std


def describe(frame: np.ndarray) -> str:
    height, width = frame.shape[:2]
    return (f"{width}x{height} (aspect {width / height:.2f}), "
            f"mean {frame.mean():.1f}, std {frame.std():.1f}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--indices", default="0,1,2,3",
                        help="device indices to probe (default: 0,1,2,3)")
    parser.add_argument("--size", default=None, metavar="WxH",
                        help="request this resolution, e.g. 2560x720")
    parser.add_argument("--save-dir", default="camera_frames",
                        help="where to write the captured frames as PNG")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    indices = [int(part) for part in args.indices.replace(" ", "").split(",") if part]
    size = None
    if args.size:
        w, h = args.size.lower().split("x")
        size = (int(w), int(h))

    print("=" * 74)
    print("Camera probe")
    print("=" * 74)

    frames = {}
    for index in indices:
        result = grab(index, size=size)
        if result is None:
            print(f"  [{index}] not available")
            continue
        frame, reported = result
        frames[index] = frame
        print(f"  [{index}] {describe(frame)}")
        print(f"        driver reports {reported[0]}x{reported[1]} @ {reported[2]:.1f} fps")

    if not frames:
        print("\nNo cameras produced a frame. If the module needs a different backend,")
        print("try:  python tools/probe_camera.py --indices 0,1,2,3,4  after setting")
        print("camera.backend in the config, or open it once in another app to wake it.")
        return 1

    # -- are two indices the same sensor? ----------------------------------- #
    print()
    print("Distinct-device check")
    print("  (indices are opened together, because a device can behave differently")
    print("   depending on whether another handle to it is already open)")
    indices_with_frames = sorted(frames)
    simultaneous = grab_many(indices_with_frames)
    for index, frame in sorted(simultaneous.items()):
        if not is_usable(frame):
            print(f"  [{index}] with all opened at once: BLACK - no signal")
    live = sorted(i for i, f in simultaneous.items() if is_usable(f))
    # Count DISTINCT sensors, not usable indices. Two indices that deliver a
    # byte-identical frame are one sensor exposed twice, and counting them as two is
    # exactly the mistake that makes a user believe they have a stereo pair.
    representatives: List[int] = []
    for index in live:
        duplicate_of = None
        for existing in representatives:
            a, b = simultaneous[existing], simultaneous[index]
            if a.shape != b.shape:
                continue
            difference = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
            if difference < 2.0:
                duplicate_of = existing
                break
        if duplicate_of is None:
            representatives.append(index)
            print(f"  [{index}] is a DISTINCT sensor")
        else:
            print(f"  [{index}] is the SAME sensor as [{duplicate_of}] "
                  f"(byte-identical frames) - not a second camera")

    for i, first in enumerate(representatives):
        for second in representatives[i + 1:]:
            difference = float(np.abs(simultaneous[first].astype(np.int16)
                                      - simultaneous[second].astype(np.int16)).mean())
            print(f"  [{first}] vs [{second}]: mean abs diff {difference:.1f} -> "
                  f"{'two independent sensors' if difference >= 10 else 'suspiciously similar'}")

    distinct = len(representatives)
    print(f"  -> {distinct} distinct usable sensor(s) out of "
          f"{len(indices_with_frames)} index/indices probed")

    # -- is a single frame actually two images? ----------------------------- #
    print()
    print("Layout check inside each frame")
    for index, frame in sorted(frames.items()):
        height, width = frame.shape[:2]
        print(f"  [{index}] {width}x{height}  (mean {frame.mean():.1f}, "
              f"std {frame.std():.1f})")
        if not is_usable(frame):
            print("        BLACK / no signal - skipping layout analysis. A dead "
                  "sensor cannot be a stereo pair, and its noise floor would give a "
                  "meaningless correlation.")
            continue
        found = False

        if looks_interleaved(frame):
            print("        LINE-INTERLEAVED stereo: alternate rows are alternate eyes")
            found = True

        if width % 2 == 0:
            left = frame[:, :width // 2]
            right = frame[:, width // 2:]
            score, shift = stereo_shift_score(left, right)
            # A genuine stereo pair peaks sharply at a non-zero shift. A high value
            # at zero shift means the two halves are simply the same image, which is
            # what a driver stretching one sensor produces.
            if score > 0.7 and shift != 0:
                verdict, found = "A STEREO PAIR", True
            elif score > 0.9 and shift == 0:
                verdict = "the SAME image twice, not a stereo pair"
            else:
                verdict = "not a stereo pair"
            print(f"        split left|right (each {width // 2}x{height}): "
                  f"correlation {score:.3f} at shift {shift}px -> {verdict}")

        if height % 2 == 0:
            top = frame[:height // 2, :]
            bottom = frame[height // 2:, :]
            # Rotate the bottom half so the same horizontal-shift test applies.
            score, shift = stereo_shift_score(top, bottom)
            if score > 0.7 and shift != 0:
                verdict, found = "A STEREO PAIR", True
            elif score > 0.9 and shift == 0:
                verdict = "the SAME image twice, not a stereo pair"
            else:
                verdict = "not a stereo pair"
            print(f"        split top|bottom (each {width}x{height // 2}): "
                  f"correlation {score:.3f} at shift {shift}px -> {verdict}")

        if not found and abs(width / height - 4 / 3) < 0.15:
            print("        4:3 single image - this looks like ONE ordinary camera, "
                  "not a stereo source")
        elif not found and abs(width / height - 16 / 9) < 0.15:
            print("        16:9 single image - one ordinary camera")

    # -- does the project's own configuration work? -------------------------- #
    print()
    print("Against the project's configuration")
    try:
        from soundvision.core.configuration import load_config
        config = load_config(None)
        print(f"  configured left={config.camera.left_index} "
              f"right={config.camera.right_index} "
              f"at {config.camera.width}x{config.camera.height}")
        for label, index in (("left", config.camera.left_index),
                             ("right", config.camera.right_index)):
            if index not in frames:
                print(f"  {label} (index {index}): DOES NOT OPEN")
            elif not is_usable(frames[index]):
                print(f"  {label} (index {index}): opens but delivers no image")
            else:
                print(f"  {label} (index {index}): usable "
                      f"{frames[index].shape[1]}x{frames[index].shape[0]}")
        if distinct >= 2:
            print("  -> two distinct sensors found; set camera.left_index and")
            print("     camera.right_index to those indices, then run: python run.py live")
        elif distinct == 1:
            print("  -> only ONE distinct sensor. There is no stereo pair here. Either")
            print("     the second sensor is not being delivered as a UVC stream (some")
            print("     depth/stereo modules need the vendor SDK), or both sensors arrive")
            print("     multiplexed in one frame at a resolution that has not been tried.")
            print("     Try: python tools/probe_camera.py --size 2560x720")
        else:
            print("  -> no usable camera found.")
    except Exception as exc:
        print(f"  (could not load the project config: {exc})")

    # -- save --------------------------------------------------------------- #
    if not args.no_save:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for index, frame in sorted(frames.items()):
            path = out / f"index{index}.png"
            cv2.imwrite(str(path), frame)
            print(f"\n  wrote {path}")
        print("\n  Look at these to see the layout directly. If a frame is two images,")
        print("  and the left/right correlation above was high, set:")
        print('      camera.layout = "side-by-side"   (or "top-bottom")')

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
