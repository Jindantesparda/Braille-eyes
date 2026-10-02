"""A dependency-free test runner.

Works with ``pytest`` if it is installed, and without it otherwise::

    python tests/run_tests.py          # no dependencies needed
    pytest tests/                      # if pytest is available

The project targets constrained hardware, so its tests should not require an
extra framework to run.  The convention is simply that every module in this
package exposes ``test_*`` functions that raise on failure.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

TESTS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TESTS_ROOT))

#: Modules run by the runner.  Order matters only for readability.
MODULES = (
    "test_core",
    "test_audio",
    "test_vision",
    "test_camera_layout",
    "test_calibration_board",
    "test_manual",
    "test_integration",
)


def _collect(module) -> List[Tuple[str, Callable[[], None]]]:
    found = []
    for name, obj in inspect.getmembers(module, inspect.isfunction):
        if name.startswith("test_") and obj.__module__ == module.__name__:
            found.append((name, obj))
    return found


def main(argv: List[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[0] if argv else None

    total = 0
    failures: List[Tuple[str, str]] = []
    errors: List[Tuple[str, str]] = []
    started = time.perf_counter()

    for module_name in MODULES:
        if only and only not in module_name:
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            errors.append((module_name, traceback.format_exc()))
            print(f"\n{module_name}: FAILED TO IMPORT")
            continue

        tests = _collect(module)
        if not tests:
            continue

        print(f"\n{module_name}")
        print("-" * 74)
        for name, fn in tests:
            total += 1
            label = f"  {name}"
            try:
                fn()
            except AssertionError as exc:
                failures.append((f"{module_name}::{name}", str(exc)))
                print(f"{label:<58} FAIL")
                if str(exc):
                    for line in str(exc).splitlines():
                        print(f"        {line}")
            except Exception:
                errors.append((f"{module_name}::{name}", traceback.format_exc()))
                print(f"{label:<58} ERROR")
            else:
                print(f"{label:<58} ok")

    elapsed = time.perf_counter() - started
    print()
    print("=" * 74)
    if errors:
        print(f"{len(errors)} test(s) raised an unexpected exception:")
        for name, tb in errors:
            print(f"\n--- {name} ---")
            print(tb)
    if failures:
        print(f"{len(failures)} failure(s):")
        for name, message in failures:
            first = message.splitlines()[0] if message else "(no message)"
            print(f"  {name}: {first}")
    print(f"{total} tests, {len(failures)} failed, {len(errors)} errored, "
          f"{elapsed:.2f}s")

    if not failures and not errors:
        # Run the HRTF verification as a final, heavier check.
        print("\nRunning the HRTF verification tool as a final check...")
        try:
            from tools.check_hrtf import main as check_hrtf_main
            code = check_hrtf_main()
            if code != 0:
                print("HRTF verification reported a problem.")
                return code
        except Exception as exc:  # pragma: no cover
            print(f"HRTF verification could not run: {exc}")

    print("ALL TESTS PASSED" if not failures and not errors else "TESTS FAILED")
    return 0 if not failures and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
