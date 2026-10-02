"""Install the project's Python dependencies from locally-supplied wheels.

Written for a Pi behind a connection that resets sustained HTTP transfers. apt
needs several hundred megabytes for OpenCV and its dependency tree; the equivalent
aarch64 wheels are about 95 MB, they come from PyPI rather than the Debian mirror,
and pip resumes and retries far more gracefully than apt does.

The wheels are fetched on the PC, which cannot run the Pi's apt but CAN ask pip for
another platform's wheels::

    python -m pip download --dest pi_wheels \\
        --platform manylinux2014_aarch64 --python-version 3.13 \\
        --only-binary=:all: numpy scipy opencv-python h5py sounddevice

Then copied across and installed here.

Why a venv
----------
Installing into the system interpreter on Debian Trixie is refused (PEP 668). A
plain venv sidesteps that and keeps these versions away from anything apt installed.
No --system-site-packages: everything comes from the wheels, so there is exactly one
numpy on the path rather than a pip one shadowing an apt one.

What is NOT a wheel
-------------------
libportaudio2, which sounddevice binds to. It is a shared library, not a Python
package, so it must come from apt (or as a .deb). It is small - tens of kilobytes
plus a couple of dependencies - so even a poor connection usually manages it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# opencv-python-headless, not opencv-python. The GUI build links against libGL, and
# on Debian that drags in the entire Mesa/LLVM/Vulkan stack - libllvm19, libz3-4,
# mesa-vulkan-drivers and dozens more, several hundred MB - to display a window a
# headless Pi cannot show anyway. The headless wheel is 14 MB smaller too. Pass
# --gui if you genuinely want imshow on this machine.
PACKAGES = ("numpy", "scipy", "opencv-python-headless", "h5py", "sounddevice")

#: Imported as ``import X``. opencv-python installs as cv2, not opencv_python.
IMPORT_NAMES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "opencv-python-headless": "cv2",
    "h5py": "h5py",
    "sounddevice": "sounddevice",
}


def run(cmd, **kwargs) -> int:
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    return subprocess.call([str(c) for c in cmd], **kwargs)


def is_arm64_wheel(path: Path) -> bool:
    """Whether a wheel filename targets aarch64 or is pure Python."""
    name = path.name.lower()
    if name.endswith("-none-any.whl"):
        return True
    return "aarch64" in name or "arm64" in name


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wheels", default=str(Path.home() / "pi_wheels"),
                        help="directory holding the downloaded wheels")
    parser.add_argument("--venv", default=".venv")
    parser.add_argument("--python", default="python3")
    args = parser.parse_args(argv)

    wheels = Path(args.wheels).expanduser().resolve()
    print("=" * 72)
    print("Install from local wheels")
    print("=" * 72)

    if not wheels.is_dir():
        print(f"  no wheel directory at {wheels}")
        print(f"  Fetch them on the PC first, then copy the directory across.")
        return 1

    found = sorted(wheels.glob("*.whl"))
    print(f"  {len(found)} wheels in {wheels}")
    if not found:
        return 1

    # A wheel built for the wrong architecture installs without complaint and then
    # fails at import with an unhelpful message, so check first.
    wrong = [w for w in found if not is_arm64_wheel(w)]
    if wrong:
        print()
        print("  WARNING: these do not look like aarch64 wheels:")
        for w in wrong[:5]:
            print(f"    {w.name}")
        print("  They were probably fetched without --platform manylinux2014_aarch64.")
        print("  Continuing anyway, but the imports will likely fail.")

    total_mb = sum(w.stat().st_size for w in found) / 1048576
    print(f"  total size: {total_mb:.1f} MB")

    venv = Path(args.venv).resolve()
    if not (venv / "bin" / "python").exists():
        print()
        print(f"  creating {venv}")
        if run([args.python, "-m", "venv", str(venv)]) != 0:
            print("  could not create the venv - is python3-venv installed?")
            return 1

    pip = venv / "bin" / "pip"
    python = venv / "bin" / "python"

    print()
    print("  installing")
    # --no-index so nothing is fetched even if the network is up: the point of this
    # path is that everything is already here.
    code = run([pip, "install", "--no-index", "--find-links", str(wheels),
                "--disable-pip-version-check", *PACKAGES])
    if code != 0:
        print()
        print("  pip failed. The most likely cause is a missing wheel for this")
        print("  Python version - check that the wheels were fetched with")
        print("  --python-version matching `python3 --version` on this machine.")
        return code

    print()
    print("  verifying imports")
    failed = []
    for package, module in IMPORT_NAMES.items():
        probe = subprocess.run([str(python), "-c", f"import {module}"],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            print(f"    {package:16s} ok")
        else:
            # cv2 from the GUI wheel needs libGL, which a Lite image does not carry.
            last = (probe.stderr or "").strip().splitlines()[-1:] or [""]
            print(f"    {package:16s} FAILED: {last[0][:70]}")
            failed.append(package)

    if failed:
        print()
        print("  Some imports failed. If cv2 mentions libGL.so.1 or libgthread, the")
        print("  GUI build of OpenCV needs system graphics libraries that a Lite")
        print("  image omits. They are small:")
        print()
        print("      sudo apt install -y libgl1 libglib2.0-0")
        print()
        print("  If apt cannot manage even that, fetch those two .debs on the PC")
        print("  from deb.debian.org and `sudo dpkg -i` them here.")

    print()
    print("  Now check the sound library, which is not a wheel:")
    print("      python3 -c \"import sounddevice; print(sounddevice.query_devices())\"")
    print("  If that fails, portaudio is missing:")
    print("      sudo apt install -y libportaudio2")
    print()
    print(f"  Use the venv:  {venv}/bin/python run.py ...")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
