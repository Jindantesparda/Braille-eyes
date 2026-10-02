#!/usr/bin/env bash
#
# Install Sound Vision on Raspberry Pi OS (64-bit).
#
#     bash tools/install_pi.sh
#
# Why apt and not pip
# -------------------
# Every dependency this project needs is packaged for Raspberry Pi OS.  Installing
# them with apt avoids three problems at once:
#
#   1. Bookworm and later ship an "externally managed" Python, so a plain
#      `pip install` into the system interpreter is refused (PEP 668).  The usual
#      workaround, `--break-system-packages`, can break the OS tooling that shares
#      that interpreter.
#   2. The apt builds of numpy, scipy and OpenCV are compiled for the Pi's NEON
#      vector units.  On this workload OpenCV's stereo matcher is SIMD-bound, so the
#      apt build is measurably faster than the generic PyPI wheel.
#   3. Nothing has to be compiled.  A source build of scipy on a Pi takes the better
#      part of an hour and needs build dependencies that are easy to get wrong.
#
# The script is safe to re-run: apt and the checks are idempotent.

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WITH_HRTF=1
SKIP_TESTS=0
WITH_BLUETOOTH=0

for arg in "$@"; do
    case "$arg" in
        --no-hrtf)   WITH_HRTF=0 ;;
        --no-tests)  SKIP_TESTS=1 ;;
        --bluetooth) WITH_BLUETOOTH=1 ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            echo "Options: --no-hrtf  --no-tests  --bluetooth"
            exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

if [ "$WITH_BLUETOOTH" = "1" ]; then
    cat <<'EOF'

  Bluetooth headphones: read this before judging the result.

  AirPods speak AAC over Bluetooth and add roughly 150-250 ms of latency, against
  a 10.7 ms block deadline. This project is a real-time navigation aid, so that
  delay is not a detail: at walking speed it is about 30 cm of position error, and
  it breaks the link between what you hear and what is happening. Anything with a
  3.5 mm plug will beat Bluetooth by an order of magnitude - but the Pi 5 has no
  jack, so USB or HDMI is the low-latency option here.

  Bluetooth is still fine for confirming that audio flows, that left and right are
  the right way round, and that distance changes the sound. It is not fine for
  judging whether the spatialisation feels immediate.

  After pairing, watch the reported latency:  python3 run.py noise
  If it prints a figure in the hundreds of ms, that is Bluetooth, not the code.

EOF
fi

banner() { printf '\n\033[1m%s\033[0m\n' "$*"; }
note()   { printf '  %s\n' "$*"; }
warn()   { printf '  \033[33m%s\033[0m\n' "$*"; }
ok()     { printf '  \033[32m%s\033[0m\n' "$*"; }

banner "Sound Vision - Raspberry Pi setup"
note "project directory: $APP_DIR"

# --------------------------------------------------------------------------- #
# Sanity: are we where we think we are?
# --------------------------------------------------------------------------- #
if [[ ! -f "$APP_DIR/run.py" ]]; then
    echo "ERROR: run.py not found in $APP_DIR - is this the project root?" >&2
    exit 1
fi

if ! command -v apt-get >/dev/null 2>&1; then
    echo "ERROR: apt-get not found. This script is for Raspberry Pi OS / Debian." >&2
    echo "On another system, install from requirements.txt instead." >&2
    exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "armv7l" ]]; then
    warn "architecture is $ARCH, not aarch64/armv7l - this does not look like a Pi."
    warn "Continuing anyway, since a Pi in a container reports the host's arch."
fi
if [[ "$ARCH" == "armv7l" ]]; then
    warn "32-bit userland detected.  Use the 64-bit Raspberry Pi OS image:"
    warn "the 32-bit build cannot address enough memory for the vision buffers,"
    warn "and the OpenCV builds are slower."
fi

# --------------------------------------------------------------------------- #
# System packages
# --------------------------------------------------------------------------- #
banner "1. System packages"

PKGS=(
    python3-numpy        # arrays
    python3-scipy        # FFT and IIR filtering
    python3-opencv       # stereo matching, camera capture - NEON-optimised build
    python3-h5py         # reads the SOFA HRTF file
    python3-sounddevice  # PortAudio bindings
    libportaudio2        # the library sounddevice binds to
    alsa-utils           # aplay/amixer/speaker-test, to prove audio works at all
    curl                 # for the HRTF download
)
if [ "$WITH_BLUETOOTH" = "1" ]; then
    # The Pi 5 has no 3.5 mm jack, so a headset is USB, HDMI or Bluetooth. A Lite
    # image carries none of the Bluetooth audio plumbing, so the AirPods will pair
    # and then never appear as an output device.
    PKGS+=(
        bluez                     # the Bluetooth daemon and bluetoothctl
        pulseaudio                # sound server; the ALSA bluetooth plugin alone is fragile
        pulseaudio-module-bluetooth
        libspa-0.2-bluetooth      # PipeWire's bluetooth support, if PipeWire is in use
    )
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
    PKGS+=(python3-venv)  # not required, but useful for the player's own scripts
fi

note "requesting: ${PKGS[*]}"
if ! sudo apt-get update -qq; then
    warn "apt-get update failed. If this is a fresh install and the Pi has no"
    warn "network, see the 'Headless setup' section of the README - the Pi needs"
    warn "an internet connection once, to install these packages."
    exit 1
fi

# Install one at a time so a single unavailable package does not abort the rest,
# and report which ones had to be skipped.
MISSING=()
for pkg in "${PKGS[@]}"; do
    if dpkg -s "$pkg" >/dev/null 2>&1; then
        ok "$pkg (already installed)"
    elif sudo apt-get install -y -qq "$pkg" >/dev/null 2>&1; then
        ok "$pkg"
    else
        warn "$pkg - NOT AVAILABLE"
        MISSING+=("$pkg")
    fi
done

# --------------------------------------------------------------------------- #
# Fallback: anything apt could not provide, via pip in a venv
# --------------------------------------------------------------------------- #
banner "2. Python dependencies"

if python3 -c "
import importlib.util, sys
missing = [m for m in ('numpy', 'scipy', 'cv2', 'h5py', 'sounddevice')
           if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
" 2>/dev/null; then
    ok "all five imports resolve with the system Python - nothing else needed"
    PYTHON=python3
else
    warn "some imports are still missing; falling back to a virtual environment"
    note "(this is the PEP 668 situation: the system Python is externally managed,"
    note " so pip is only allowed inside a venv)"

    VENV="$APP_DIR/.venv"
    if [[ ! -d "$VENV" ]]; then
        if ! python3 -m venv --system-site-packages "$VENV" 2>/dev/null; then
            sudo apt-get install -y python3-venv python3-pip
            python3 -m venv --system-site-packages "$VENV"
        fi
    fi
    # --system-site-packages keeps the apt builds visible, so pip only fills gaps.
    "$VENV/bin/pip" install --quiet --upgrade pip
    "$VENV/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"
    PYTHON="$VENV/bin/python3"
    ok "venv ready at $VENV"
fi

note "verifying imports with $PYTHON"
"$PYTHON" - <<'PYCHECK'
import importlib, sys
names = {"numpy": "numpy", "scipy": "scipy", "cv2": "OpenCV",
         "h5py": "h5py", "sounddevice": "sounddevice"}
failed = []
for module, label in names.items():
    try:
        m = importlib.import_module(module)
        version = getattr(m, "__version__", "?")
        print(f"    {label:<12} {version}")
    except Exception as exc:
        print(f"    {label:<12} FAILED: {exc}")
        failed.append(label)
sys.exit(1 if failed else 0)
PYCHECK

# --------------------------------------------------------------------------- #
# HRTF dataset
# --------------------------------------------------------------------------- #
banner "3. HRTF dataset"

HRTF="$APP_DIR/data/hrtf/mit_kemar_normal_pinna.sofa"
if [[ -f "$HRTF" ]]; then
    ok "already present: $(du -h "$HRTF" | cut -f1)"
elif [[ "$WITH_HRTF" -eq 0 ]]; then
    warn "skipped (--no-hrtf). Spatialization will be dual-mono until it is present."
else
    note "downloading MIT KEMAR (~1.2 MB)..."
    mkdir -p "$(dirname "$HRTF")"
    if curl -fsSL -o "$HRTF" \
        "https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa"; then
        ok "downloaded $(du -h "$HRTF" | cut -f1)"
    else
        warn "download failed. Without it the system runs, but every sound is"
        warn "centred - there is no direction at all. Get the file onto the Pi by"
        warn "any means and put it at:"
        warn "    data/hrtf/mit_kemar_normal_pinna.sofa"
        warn "Source: https://sofacoustics.org/data/database/mit/"
    fi
fi

# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #
banner "4. Verification"

note "running the test suite (~15 s)..."
if (cd "$APP_DIR" && "$PYTHON" tests/run_tests.py >/tmp/sv_tests.log 2>&1); then
    ok "$(grep -E '^[0-9]+ tests,' /tmp/sv_tests.log | tail -1)"
else
    warn "tests did not pass. Last lines:"
    tail -20 /tmp/sv_tests.log | sed 's/^/    /'
    warn "full log: /tmp/sv_tests.log"
fi

note "checking ALSA playback hardware..."
if command -v aplay >/dev/null 2>&1; then
    if aplay -l 2>/dev/null | grep -q "^card"; then
        aplay -l 2>/dev/null | grep "^card" | sed 's/^/    /'
    else
        warn "no ALSA playback devices found. Check that /boot/firmware/config.txt"
        warn "contains 'dtparam=audio=on' and reboot."
    fi
else
    warn "aplay not available; install alsa-utils to test audio independently"
fi

note "listing audio output devices (what the project will use)..."
if (cd "$APP_DIR" && "$PYTHON" run.py devices --all 2>/dev/null | head -14 | sed 's/^/    /'); then
    :
else
    warn "could not enumerate devices"
fi

# --------------------------------------------------------------------------- #
# Next steps
# --------------------------------------------------------------------------- #
banner "Done"
cat <<EOF
  Run the spatial audio test (no cameras, no display needed):

      cd $APP_DIR
      $PYTHON run.py explore --no-ui --motion to-fro --device Headphones

  To hear something, headphones must be plugged into the Pi itself - audio comes
  out of the Pi, not out of the machine you are SSH'd in from.

  Raspberry Pi OS Lite has no sound server: PortAudio talks straight to ALSA.
  That is the good case - fewer layers and lower latency - but it also means
  there is no system-wide "default sink".  The output is chosen per run, by name:

      $PYTHON run.py devices                            # list what ALSA exposes
      $PYTHON run.py explore --no-ui --motion to-fro              --device "bcm2835 Headphones"              # or "Headphones", or the index

  To check the hardware independently of this project:

      speaker-test -c 2 -t sine -D plughw:0,0    # is anything coming out at all?
      alsamixer                                  # unmute and set the level

  Check the performance budget (the frame-rate question):

      $PYTHON run.py benchmark --fps-target 20

  Then the real system:

      $PYTHON run.py cameras
      $PYTHON run.py calibrate
      $PYTHON run.py live --config config/pi5.json --device Headphones

  For low-latency audio, give the process real-time scheduling.  Granting the
  capability to the interpreter affects every Python program on the machine, so
  the per-run form below is preferred:

      sudo chrt -f 80 $PYTHON run.py live --config config/pi5.json
EOF
