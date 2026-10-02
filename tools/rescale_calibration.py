"""Correct a calibration's scale without recapturing it.

When the board's real square size differs from the one passed to the solver, the
solve is still correct in every respect except scale.  Focal lengths and distortion
are angular quantities and are entirely unaffected; only the translation - and so
the baseline - is wrong, by exactly the ratio of the two square sizes.

That matters because the fix does not require forty more captures.  Given the
baseline measured physically on the module, the whole calibration can be rescaled
in place.

What is scaled, and why
-----------------------
    stereo.translation          x k    the camera-to-camera offset, in metres
    stereo.baseline_m           x k    its magnitude
    projection_right[i][3]      x k    these hold -f * T terms
    disparity_to_depth[3][2]    / k    this holds 1/B, so it moves the other way

Everything else - focal lengths, principal points, distortion, rectification
rotations, projection_left - is scale-free and must NOT be touched.

Usage::

    python tools/rescale_calibration.py --true-baseline 0.060
    python tools/rescale_calibration.py --true-baseline 0.060 --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List


def load(path: Path) -> dict:
    if not path.exists():
        print(f"no calibration at {path}")
        raise SystemExit(1)
    return json.loads(path.read_text(encoding="utf-8"))


def scale_all(matrix: List[List[float]], factor: float) -> List[List[float]]:
    """Multiply every element by ``factor``.

    Used for the translation, which is a displacement in metres - every component
    scales with the board size, not just the dominant one.
    """
    return [[float(v) * factor for v in row] for row in matrix]


def scale_columns(matrix: List[List[float]], factor: float,
                  columns) -> List[List[float]]:
    """Multiply the named columns by ``factor``, leaving the rest alone.

    Used for the projection, which holds -f*T in its last column only.
    """
    out = [[float(v) for v in row] for row in matrix]
    for row in out:
        for column in columns:
            if column < len(row):
                row[column] *= factor
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", default="config/calibration.json")
    parser.add_argument("--true-baseline", type=float, required=True,
                        help="the real lens-centre separation in metres, "
                             "measured on the module with a ruler")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    path = Path(args.file)
    document = load(path)
    stereo = document.get("stereo") or {}
    current = float(stereo.get("baseline_m") or 0.0)
    if current <= 0.0:
        print("the calibration has no usable baseline; nothing to rescale")
        return 1

    factor = args.true_baseline / current
    print(f"  baseline as solved : {current * 1e3:.3f} mm")
    print(f"  measured on module : {args.true_baseline * 1e3:.3f} mm")
    print(f"  scale factor       : {factor:.6f}")
    if abs(factor - 1.0) < 1e-6:
        print("  already correct, nothing to do")
        return 0

    print()
    # Every element of the translation scales: it is a displacement in metres.
    print(f"  stereo.translation       x {factor:.6f}")
    stereo["translation"] = scale_all(stereo.get("translation") or [], factor)
    print(f"  stereo.baseline_m        x {factor:.6f}")
    stereo["baseline_m"] = current * factor

    # The projection holds -f*T in its last column, so only that column moves.
    if stereo.get("projection_right"):
        print(f"  projection_right col 3   x {factor:.6f}")
        stereo["projection_right"] = scale_columns(stereo["projection_right"],
                                                   factor, columns=(3,))

    # Only the single 1/B element moves here, and it moves the other way. Scaling
    # the whole matrix would corrupt the ones and the principal-point offsets.
    if stereo.get("disparity_to_depth"):
        table = [[float(v) for v in row] for row in stereo["disparity_to_depth"]]
        if len(table) > 3 and len(table[3]) > 2:
            print(f"  disparity_to_depth[3][2] / {factor:.6f}")
            table[3][2] /= factor
            stereo["disparity_to_depth"] = table
    document["stereo"] = stereo
    document["rescaled_from_baseline_m"] = current

    if args.dry_run:
        print("\n  dry run - nothing written")
        return 0

    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"\n  wrote {path}")
    print(f"  previous version saved as {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
