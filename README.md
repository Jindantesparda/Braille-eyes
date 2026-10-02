# Sound Vision

A real-time assistive spatial-audio navigation system. A calibrated stereo camera
pair detects objects, estimates their 3D positions, selects the nearest relevant
one, and represents it to the user as **one continuous, HRTF-spatialized
white-noise source** over headphones.

The system behaves like a single auditory pointer attached to the nearest physical
object. The user can perceive whether it is left or right, in front or behind,
above or below, approaching or receding, and whether it has become occluded —
all through one uninterrupted stream of noise whose *position* moves, never one
sound per object.

---

## Contents

- [Quick start](#quick-start)
- [Testing the audio without hardware](#testing-the-audio-without-hardware)
- [What works today](#what-works-today)
- [Pipeline](#pipeline)
- [Commands](#commands)
- [Configuration](#configuration)
- [Coordinate conventions](#coordinate-conventions)
- [Design decisions worth knowing](#design-decisions-worth-knowing)
- [Performance](#performance)
- [Installing on a Raspberry Pi](#installing-on-a-raspberry-pi)
- [Camera layouts](#camera-layouts-two-devices-or-one-frame-with-both-views)
- [Raspberry Pi notes](#raspberry-pi-notes)
- [Troubleshooting](#troubleshooting)
- [Testing](#testing)
- [Project layout](#project-layout)

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Fetch a measured HRTF dataset (MIT KEMAR, about 1 MB)
mkdir -p data/hrtf && curl -L -o data/hrtf/mit_kemar_normal_pinna.sofa \
    https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa

# 3. Verify the HRTF data before trusting it
python run.py check-hrtf

# 4. Hear the one continuous source (no spatialization yet)
python run.py noise --device Headphones

# 5. Hear the full perceptual chain, driven by a scripted 3D target
python run.py simulate --scene orbit --device Headphones

# 6. Put an object anywhere in a 3D space by hand and hear it - no cameras needed
python run.py explore --device Headphones
```

Then, with cameras attached:

```bash
python run.py cameras                    # find your camera indices
python run.py calibrate                  # stereo calibration (checkerboard)
python run.py validate-calibration       # proves corresponding points share a scanline
python run.py calibrate-mount            # camera -> ear-line transform
python run.py live --device Headphones   # the real system
```

**Use device names, not indices.** PortAudio device indices are not stable across
runs — an index that selects your headphones today may select a virtual loopback
device tomorrow, and the failure is silent. `--device Headphones` works.

---

## Testing the audio without hardware

`explore` is a complete spatial-audio test bench with no cameras, no calibration
files and no depth estimation. It puts **one object in a 3D space that you move by
hand**, and drives the *identical* audio graph that `live` drives — the same motion,
distance, occlusion, HRTF, grace-period and limiter stages, in the same order.

That distinction matters. When something sounds wrong with the cameras attached,
there is no way to tell whether the fault is in the depth estimate, the tracking,
the mounting transform or the spatializer. Here the position is one you typed, so
the only thing left to judge is the sound.

```bash
python run.py explore --device Headphones
```

### The controls

The window shows two orthogonal views — a plan view looking down and an elevation
view from the side — with a trail showing where the object has been, and a readout
taken from the state the audio actually received rather than from the slider
positions. A discrepancy between what you set and what is being rendered is
therefore visible instead of hidden.

Sliders place the object and set the effect strengths. The keyboard is faster for
the directions that matter:

| Key | Action |
|---|---|
| `w` / `s` | move along the line of sight (a clean approach / recede) |
| `a` / `d` | strafe left / right of the bearing |
| `r` / `f` | move up / down |
| `1`–`9`, `0` | presets: front, right, behind, left, front-right, front-left, above, below, near, far |
| `space` | reset to 2 m ahead |
| `m` / `M` | cycle the motion mode forward / back |
| `,` / `.` | slower / faster |
| `[` / `]` | nudge size |
| `o` | cycle occlusion 0 → 25 → 50 → 75 → 100 % |
| `g` | toggle a total loss of the object |
| `p` | print the current position as a `--at` argument |
| `h` | hide the help overlay |
| `q` | quit |

### Motion modes

A static position cannot answer "is approaching audible?" — by the time the ear has
judged it, the drag is over. Each mode holds a cue steady for as long as you want:

| Mode | What it holds | Why it is separate |
|---|---|---|
| `hold` | nothing; the object follows the sliders and keys | judges direction |
| `toward` | a sustained approach, then holds at the near limit | judges the approach cue |
| `away` | a sustained recede | judges the recede cue |
| `to-fro` | alternates, so both cues arrive back to back | the most useful for A/B |
| `circle` | orbits horizontally | **zero** radial velocity — see below |
| `elevate` | sweeps up and down | **zero** radial velocity |

`circle` and `elevate` exist because they are the case a naive implementation gets
wrong. An object orbiting you is moving fast but is neither approaching nor
receding, so it must produce *no* motion cue. A system that derives the cue from
speed instead of from the component along the line of sight reports an approach on
every pass. The tests assert this exactly, not approximately.

### Headless and offline

No display is needed for most of it:

```bash
# Held at a position: is the sound where I put it?
python run.py explore --no-ui --at 0,0,2 --duration 20

# In spherical terms: 1.5 m away, 90 degrees to the left
python run.py explore --no-ui --at sph:1.5,-90,0 --duration 20

# A sustained approach, printed once a second
python run.py explore --no-ui --motion to-fro --speed 1.5 --duration 30

# Render to a WAV instead of the sound card - byte-identical every time
python run.py explore --motion circle --duration 10 --render-to-wav circle.wav

# Record a live session so it can be inspected later
python run.py explore --record session.wav --device Headphones

# Add position noise, to hear how the smoothing copes
python run.py explore --noise 0.05 --motion circle
```

With no window OpenCV is never touched, so this works over SSH. `--render-to-wav`
runs the same graph offline and is deterministic: two runs of the same command
produce byte-identical files, which is what makes a listening test reproducible.

### What it deliberately does *not* do

It does not simulate detection. There is no bounding box, no disparity, no
tracking, no mounting transform — those are exactly the parts being excluded. Use
`simulate` for the scripted trajectories that exercise tracking and switching, and
`live` for the real thing.

---

## What works today

Every stage runs and is independently testable.

| Stage | Status | Verified by |
|---|---|---|
| Persistent white-noise source | done | `tests/test_audio.py` — stream continuity counter |
| HRTF spatialization | done | `tools/check_hrtf.py` — ILD ±10.9 dB, ITD 0.54 ms |
| Distance, motion, occlusion DSP | done | unit tests per processor |
| Optional reverb | done (off by default) | `tests/test_audio.py` |
| Simulated 3D target | done | 10 scenarios, all deterministic |
| Hand-controlled 3D object (`explore`) | done | 40 tests; offline renders byte-identical |
| Target selection + hysteresis | done | flapping test with two equidistant targets |
| Camera capture + synchronisation | done | needs hardware to exercise live |
| Stereo calibration + validation | done | interactive; validation measures epipolar error |
| Rectification | done | validation mode measures vertical residual |
| Disparity + robust per-object depth | done | analytic tests with known geometry |
| Object detection | done | 4 backends; `motion` needs no extra dependencies |
| Tracking + 3D positions | done | identity-persistence and dropout tests |
| Camera -> head transform | done | sign convention asserted explicitly |
| Occlusion from stereo | done | ray-sampling, continuous scalar |
| Diagnostics + benchmark | done | `python run.py benchmark` |

**Not yet done:** live camera validation on real hardware (the code is complete and
its geometry is tested analytically, but it has not been run against a physical
stereo rig from this machine). See [Raspberry Pi notes](#raspberry-pi-notes).

---

## Pipeline

```
Stereo cameras
  → synchronisation (discard pairs whose timestamps differ too much)
  → rectification  (undistort + rectify in one remap)
  → detection      (left image only, boxes reused for depth)
  → disparity      (SGBM → pixels, invalid marked NaN)
  → depth          (MAD-robust median over a central ROI)
  → 3D position    (pinhole back-projection, camera frame)
  → camera→head    (mounting transform, applied exactly once)
  → tracking       (constant-velocity, persistent identity)
  → occlusion      (ray sampling in disparity space)
  → selection      (nearest, with hysteresis and a stability window)
  → TargetStateSlot (seqlock handoff, vision thread → audio thread)
  ─────────────────────────────────────────────────────────────
  → one noise source (never stopped)
  → motion          (high-shelf brightness + shallow AM)
  → distance        (air-absorption low-pass + attenuation)
  → occlusion       (low-pass + resonance + attenuation)
  → HRTF            (SOFA dataset, overlap-save FFT, 20 ms crossfade)
  → reverb          (optional, block-based FDN)
  → limiter
  → headphones
```

---

## Commands

All commands accept `--config`, `--set KEY=VALUE`, `--render-to-wav PATH` and
`--duration`.

| Command | Purpose |
|---|---|
| `noise` | Stage 1: the continuous source and the audio device, nothing else |
| `check-hrtf` | Verify the HRTF dataset: sign conventions, ITD, cost |
| `simulate` | Drive the full audio chain from a *scripted* 3D target |
| `explore` | Drive it from a target *you* place by hand — no cameras needed |
| `devices` | List audio devices |
| `cameras` | List camera devices |
| `calibrate` | Interactive stereo calibration |
| `validate-calibration` | Reprojection error and measured epipolar alignment |
| `calibrate-mount` | Measure the camera → ear-line transform |
| `live` | The complete system |
| `benchmark` | Per-stage CPU and latency budget |

Useful variants:

```bash
python run.py simulate --list-scenes                    # all 10 scenarios
python run.py simulate --scene two-targets              # hysteresis in action
python run.py simulate --scene dropouts                 # grace period
python run.py simulate --scene occlusion                # continuous occlusion
python run.py simulate --scene bad-depth                # invalid depth
python run.py simulate --scene all                      # everything at once
python run.py simulate --scene orbit --reverb large_room
python run.py simulate --scene orbit --distance-model rolled   # gentler falloff
python run.py check-hrtf --block-size 128 --taps 256    # try a cheaper config
python run.py benchmark --json results.json
```

`--render-to-wav` runs the **identical** DSP graph without a sound card, so it is a
valid offline check and the only way the automated tests run.

---

## Configuration

`config/default.json` holds every tunable; `config/pi5.json` is the Raspberry Pi 5
profile (see [Raspberry Pi notes](#raspberry-pi-notes)); `config/calibration.json`
holds measured calibration data and is never committed.

Keys beginning with `_` are treated as comments and ignored, so a config can
explain its own values:

The settings that matter most in practice:

```jsonc
{
  "_why": "set to 0.5 on a Pi 5: see the frame-rate analysis in the README",
  "camera": {
    "left_index": 0, "right_index": 1,
    "sync": { "max_dt_ms": 5.0 }         // discard pairs further apart than this
  },
  "vision": {
    "detector": {
      "backend": "motion",               // motion | hog | yolo | null | auto
      "every_n_frames": 1                // run the detector every Nth frame
    },
    "disparity": {
      "num_disparities": 128             // sets the near limit; see below
    },
    "selection": {
      "hysteresis_ratio": 0.85,          // challenger must be 15% closer to win
      "switch_stability_s": 0.35         // ...and stay closer for this long
    }
  },
  "geometry": {
    "camera_mount": { "height_m": 0.0, "forward_offset_m": 0.0,
                      "pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0 }
  },
  "audio": {
    "device": "Headphones",              // name or substring, never an index
    "sample_rate": 48000,
    "block_size": 256,                   // 5.33 ms; raise it if CPU is tight
    "distance": { "model": "rolled" },   // inverse | rolled | exponential | linear
    "grace": { "prediction_s": 0.5, "fade_out_s": 0.7 }
  }
}
```

### The disparity range sets your usable depth window

This is the single most common source of confusion, and the failure is silent —
everything simply reads as "distant". With focal length `f` and baseline `B`:

```
Z_near = f * B / num_disparities
```

At 640×480 with `f ≈ 500 px` and `B = 6 cm`, the default 128 disparities gives a
near limit of about **2.3 m** — too far for obstacle avoidance. Compute what you
need:

```python
from soundvision.vision.disparity import suggest_num_disparities
suggest_num_disparities(focal_length_px=500, baseline_m=0.06, near_limit_m=0.5)
# -> 64
```

`run.py live` prints the actual depth window on startup, and warns if it does not
cover the configured `max_depth_m`.

---

## Coordinate conventions

Two frames, and the difference matters. Both are documented in
`soundvision/geometry/coordinate_transforms.py`, which is the single source of
truth.

**Camera frame** (OpenCV's, so the calibration and stereo maths work unmodified):

```
X → right      Y → down      Z → forward
```

Left-handed.

**Head / listener frame** (everything the audio system uses):

```
X → right      Y → up        Z → forward
```

Right-handed. Azimuth and elevation are defined here:

- **azimuth** `0` = straight ahead, `+90` = the listener's **right**, `±180` =
  directly behind. Range `[-180, 180)`.
- **elevation** `0` = ear level, `+90` = straight **up**.
- The origin is the mid-point between the ears.

The chain is `p_head = R_mount · flip_y(p_camera) + t_mount`, where the flip is an
axis-convention change (not a rotation) and `R_mount` is a proper rotation from
yaw/pitch/roll. Keeping those two steps separate is what makes the mounting
calibration meaningful: the flip is fixed by OpenCV, and `R_mount` is the one thing
that depends on the physical rig.

Mounting angles are defined by **what the user observes**, and each sign is
asserted in `tests/test_core.py`:

- `yaw_deg` positive turns the camera **right**
- `pitch_deg` positive tilts it **up**
- `roll_deg` positive rolls **clockwise** seen from behind

> A sign error here mirrors or tips the whole sound field, and it is essentially
> impossible to notice by ear. That is why the conventions are tested rather than
> documented and trusted.

---

## Design decisions worth knowing

**The noise source cannot be restarted.** `SpatialSource.render` generates noise
unconditionally, before it looks at the target, and `NoiseGenerator.samples_generated`
is a monotonic counter. `tests/test_audio.py` asserts the counter advances by
exactly one block per render across thousands of target changes. The invariant is
structural, not a matter of discipline.

**DSP stages run before the HRTF.** The specification's diagram shows HRTF first.
The three spectral stages (motion, distance, occlusion) apply an *identical* filter
and gain to both ears, and convolution is linear and commutative, so
`HRTF(LP(x)) == LP(HRTF(x))`. Applying them to the mono source first halves their
cost. Reverb is the one stage that must come after, because it needs the binaural
signal to build a decorrelated tail — and it does.

**The HRTF direction is driven at audio rate, not vision rate.** The azimuth and
elevation smoothers run per block inside the callback, so the pointer glides rather
than stepping 30 times a second. The interpolation is allocation-free, so this costs
about 0.1% of the block budget.

**Azimuth smoothing uses an unwrapped accumulator.** A target crossing from +179° to
−179° is a 2° move; a smoother operating on wrapped values would sweep 358° the
wrong way. `AngleSmoother` travels the short arc, and the test measures the total
travelled angle.

**Motion cues use a high-shelf, not a low-pass.** A low-pass has no neutral setting,
so a stationary source would be permanently filtered and there would be no audible
reference for "not moving". A shelf is exactly flat at rest, so stationary means no
effect at all — and the stage can skip its filter entirely.

**Occlusion is a continuous scalar.** Derived by walking the line of sight in
disparity space and counting how much of it is blocked. A binary gate would flicker
as the estimate crossed a threshold, which is worse than no occlusion cue at all.

**The target must be seen more than once.** `tracking.min_hits` stops a single-frame
false positive from taking over the pointer.

**Distinct failure reasons everywhere.** "No depth" has several causes that need
different responses; they are counted and reported rather than collapsed into a
boolean.

---

## Performance

> For the "will it run on a Raspberry Pi?" question specifically, see
> [Raspberry Pi notes](#raspberry-pi-notes) - it has the frame-rate analysis
> and the memory footprint.

Measured on the development machine (Windows, 48 kHz, 256-sample blocks,
5.33 ms budget) with MIT KEMAR and continuous crossfading:

```
stage                       mean       p95     worst    budget
audio.render              0.462ms    0.583ms    0.787ms      8.7%
hrtf.render               0.152ms    0.212ms    0.333ms      2.9%
noise.generate            0.020ms    0.030ms    0.062ms      0.4%

vision.disparity         24.775ms   31.218ms   32.788ms     74.3%   (of 33 ms)
vision.detect (motion)    3.683ms    4.016ms    4.180ms     11.1%
vision.depth              0.181ms    0.338ms    0.459ms      0.5%
```

**Audio is comfortable.** The callback uses well under 10% of its deadline, leaving
roughly 10× headroom for a slower machine. That is the number that decides whether a
Raspberry Pi can run this: audio is the only hard deadline in the system.

**Vision is the bottleneck**, as expected for dense stereo on a CPU. This is not a
dropout risk — slow vision lowers the target update rate and adds smoothing — but it
does limit how responsive the pointer feels. Reduce the load by, in order of
effectiveness:

1. `vision.detector.every_n_frames` — run detection every 2nd or 3rd frame
2. `camera.rectify.resize_scale: 0.5` — halves the pixel count (intrinsics scale
   automatically, the baseline does not)
3. `vision.disparity.algorithm: "bm"` — much cheaper, noticeably noisier
4. `vision.disparity.block_size` — larger blocks are cheaper

```bash
python run.py benchmark --json bench.json
python run.py benchmark --fps-target 20    # frame-rate analysis for a target
```

---

## Installing on a Raspberry Pi

### Do I have to install anything?

Yes, but only once, and there is a script for it:

```bash
git clone <your repo> ~/SoundVision     # or copy the folder over
cd ~/SoundVision
bash tools/install_pi.sh
```

It installs five Python packages plus PortAudio, downloads the HRTF dataset, runs
the test suite and lists your audio devices. It is safe to re-run.

**Everything comes from `apt`, not `pip`**, and that is deliberate. Raspberry Pi OS
Bookworm and later ship an *externally managed* Python, so `pip install` into the
system interpreter is refused (PEP 668) — and the usual workaround,
`--break-system-packages`, can break the OS tooling that shares that interpreter.
Every dependency this project needs is packaged for the Pi:

```bash
sudo apt update
sudo apt install -y python3-numpy python3-scipy python3-opencv                     python3-h5py python3-sounddevice libportaudio2
```

The apt builds of numpy, scipy and OpenCV are also compiled for the Pi's NEON vector
units, which matters here: stereo matching is SIMD-bound, so the apt OpenCV is
measurably faster than the generic PyPI wheel. And nothing has to be compiled — a
source build of scipy on a Pi takes the better part of an hour.

If a package is ever missing from your repos, the script falls back to a virtual
environment with `--system-site-packages`, so the apt libraries stay visible and pip
only fills the gaps.

**Requirements:** 64-bit **Raspberry Pi OS Lite** (Bookworm or newer), Python 3.9+
(Bookworm ships 3.11, Trixie 3.13), and 2 GB of RAM or more. Use the 64-bit Lite
image — see [Which image](#which-image-lite-or-desktop) for why, and note that the
32-bit userland cannot address enough memory for the vision buffers.

### Conda or apt?

There are three ways to install this, and they are not equivalent. Pick by machine:

| Machine | Use | Why |
|---|---|---|
| Raspberry Pi | `tools/install_pi.sh` (apt) | 25 packages, NEON-tuned OpenCV, no Qt |
| Dev machine with conda | `environment.yml` | convenient and reproducible, but heavy |
| Anything else | `pip install -r requirements.txt` | plain |

```bash
# conda
conda env create -f environment.yml
conda activate soundvision
```

The conda environment is verified to solve, and it resolves to **141 packages** —
because conda-forge's `opencv` is built with Qt6, ffmpeg, OpenVINO and OpenEXR
alongside MKL, cairo, pango and librsvg. On a development machine that is merely
large and gives you a full GUI OpenCV, which is what the `explore` control panel
needs. On a Raspberry Pi with 2 GB of RAM and an SD card it is the wrong trade: the
apt `python3-opencv` is a lean build without the Qt and DNN backends, compiled for
the Pi's own NEON units, and it arrives in about a fifth of the space.

So: **apt on the Pi, conda on the desktop.** Both are supported and both run the same
code; only the packaging differs. If you do use conda on a Pi, use
[Miniforge](https://github.com/conda-forge/miniforge) — it defaults to conda-forge and
avoids Anaconda's channel licensing terms.

### Does the Pi need to be online?

**Once, to install. After that, never.** The installed system makes no network calls
at all: the HRTF dataset is a local file and no stage reaches out. Unplug the
ethernet and everything keeps working.

So the only question is how to get the packages on. Three routes:

**1. Ethernet to your router — nothing to do.** The Pi picks up an address by DHCP
and is online automatically. Find it with `ssh user@raspberrypi.local`, or from your
router's list of connected devices if mDNS does not resolve.

**2. Ethernet straight into your laptop — the Pi has a link but no internet.**
You have to share the laptop's connection. Windows: *Settings → Network → Mobile
hotspot*, or right-click the Wi-Fi adapter → Properties → Sharing → "Allow other
network users to connect through this computer's Internet connection", selecting the
ethernet adapter. macOS: *System Settings → General → Sharing → Internet Sharing*,
from Wi-Fi to Ethernet. Linux: a NAT rule or a bridge. The Pi then reaches the
internet through your laptop, and you can SSH to it over the same cable.

**3. No internet on the Pi at all.** Download the `.deb` packages on another machine
for the Pi's architecture and install them with `dpkg -i`, or pre-download the wheels
with `pip download --platform manylinux_2_17_aarch64`. This works but is fiddly —
the apt route with the Pi briefly online is much less trouble.

### Headless setup, no monitor

You never need a screen, including for the first boot. In **Raspberry Pi Imager**,
press the settings gear before writing the card and set the hostname, username,
password, Wi-Fi credentials and *Enable SSH* there. The Pi then comes up reachable:

```bash
ssh youruser@raspberrypi.local
```

If `.local` does not resolve, use the IP from your router, or `ping raspberrypi.local`
to check. Windows 10 1803 and later resolve mDNS natively; older systems need Bonjour.

Once in:

```bash
cd ~/SoundVision
bash tools/install_pi.sh
```

**A headless caveat about the control panel.** `run.py explore` opens an OpenCV
window, which needs a display. Over SSH there is none, so it prints a message and
exits rather than hanging — use `--no-ui` instead:

```bash
python3 run.py explore --no-ui --motion to-fro --device Headphones
```

That is the whole test bench, fully headless: the automatic motion modes mean you can
judge approaching, receding and all the directions without ever seeing a window. Only
dragging by mouse needs a screen.

### Sound comes out of the Pi

Audio plays on the device attached to the **Pi**, not on the machine you are SSH'd
in from. Plug the headphones into the Pi itself — its 3.5 mm jack or a USB adapter.

### Which image: Lite or Desktop

**Use Raspberry Pi OS Lite (64-bit).** It is the headless variant — no desktop, just
the command line — which is exactly what this system wants, and it brings a real
advantage beyond saving RAM: **Lite has no sound server.** PortAudio talks straight
to ALSA, so audio goes to the hardware without PipeWire or PulseAudio in the way.
Fewer layers means lower and more predictable latency, and no sound server to fight
over the device.

The Desktop image also works, but its PipeWire stack sits between PortAudio and the
hardware, adds latency variance, and costs several hundred MB of RAM that a 2 GB
board can use better.

Do **not** use NOOBS. It is officially deprecated and discontinued, replaced by
[Raspberry Pi Imager](https://www.raspberrypi.com/software/) — and more decisively
for a headless setup, NOOBS is an on-device installer that boots into a menu needing
a monitor and keyboard. It has no way to preconfigure SSH or networking, so it
cannot produce the headless system you want. Raspberry Pi Imager can: press the
settings gear before writing the card and set hostname, user, password, Wi-Fi and
*Enable SSH* there.

### Choosing the output, with no sound server

Lite has no system-wide "default sink" — the output is chosen per run:

```bash
python3 run.py devices                                  # what ALSA exposes
python3 run.py explore --no-ui --motion circle         --device "bcm2835 Headphones"                   # 3.5 mm jack
python3 run.py explore --no-ui --motion circle --device "USB"   # USB adapter
```

`--device` accepts a name or any substring, which is more reliable than an index —
PortAudio indices shift between runs.

Test the hardware independently of this project, so you can tell an audio problem
from a program problem:

```bash
speaker-test -c 2 -t sine -D plughw:0,0     # is anything coming out at all?
aplay -l                                    # which cards exist
alsamixer                                   # unmute, and set the level
```

If the jack is silent, check that `/boot/firmware/config.txt` contains
`dtparam=audio=on`, then reboot.

### Low latency

The default will work. For a tighter deadline, give the process real-time
scheduling:

```bash
sudo chrt -f 80 python3 run.py live --config config/pi5.json --device Headphones
```

Granting the capability to the interpreter permanently
(`sudo setcap cap_sys_nice+eps $(readlink -f $(which python3))`) also works, but it
applies to **every** Python program on the machine, including any you did not write.
The per-run `chrt` form above is scoped to the one command.

### Which settings

Use the Pi profile:

```bash
python3 run.py live --config config/pi5.json --device Headphones
```

It halves the rectify resolution, which is the difference between about 9 fps and
about 44 fps, at no cost in depth range. The reasoning and the sensitivity analysis
are in [Raspberry Pi notes](#raspberry-pi-notes).

### Checking it works

```bash
python3 tests/run_tests.py                     # 161 tests, ~15 s, no hardware
python3 run.py check-hrtf                      # verifies the HRTF data
python3 tools/measure_memory.py                # peak RSS: expect ~240 MB
python3 run.py benchmark --fps-target 20       # the frame-rate question, measured
```

## Raspberry Pi notes

**Short answer: yes, 20 fps is comfortably achievable on a Pi 5 - but not with the
default settings.** The default 640x480 configuration with 128 disparities does not
reach 20 fps on a Pi 5 at any plausible scaling factor, even the most optimistic.
Halving the resolution does, with a 2-3x margin, and costs you no depth range.

There is no 1 GB Pi 5; the board comes in 2 / 4 / 8 / 16 GB. It does not matter for
this system either way, because **memory is not the constraint** — see below.

### What actually limits the frame rate

Stereo matching is `O(pixels x disparities)` and dominates everything else. Measured
on a 16-thread Zen 3 desktop, whole frame (rectify + detect + stereo + depth), all
configurations at the same 0.30 m near limit:

| Configuration | Resolution | Disparities | This PC | Est. Pi 5 | 20 fps? |
|---|---|---:|---:|---:|---|
| default | 640x480 | 112 | 46 fps | ~9 fps | no |
| half resolution | 320x240 | 64 | 220 fps | ~44 fps | **yes** |
| half res, detect every 2nd | 320x240 | 64 | 223 fps | ~45 fps | **yes** |
| half res, BM stereo | 320x240 | 64 | 197 fps | ~39 fps | **yes** |
| third resolution | 218x162 | 48 | 453 fps | ~91 fps | **yes** |

The "Est. Pi 5" column divides by 5, which is an **assumption, not a measurement**:
an A76 core is roughly 3-4x slower than a Zen 3 core on SIMD-heavy work, and the Pi
has 4 cores against 16 here. What makes the conclusion robust is the sensitivity,
which you can reproduce:

| Assumed slowdown | default 640x480 | half res 320x240 |
|---|---:|---:|
| 3x | 14 fps — fail | 57 fps — pass |
| 5x | 9 fps — fail | 38 fps — pass |
| 8x | 5 fps — fail | 23 fps — pass |
| 10x | 5 fps — fail | 22 fps — pass |
| 15x | 3 fps — fail | 14 fps — fail |

The default fails at **every** factor. Half resolution passes up to a 10x slowdown —
twice the pessimistic end of the realistic range. That is the whole finding.

```bash
python run.py benchmark --fps-target 20               # measure your own machine
python run.py benchmark --fps-target 20 --cpu-scale 8 # with a pessimistic factor
python run.py live --config config/pi5.json           # the recommended profile
```

### Why halving the resolution is nearly free

This is the part that makes the recommendation cheap rather than a compromise.
`Z_near = f * B / num_disparities`. Halving the resolution halves the focal length
`f`, so the disparity range needed to cover the same depth halves as well — the two
cancel, and **the depth window is unchanged**. You give up angular precision and
field of view; you do not give up the ability to see the obstacle in front of you.

`config/pi5.json` therefore sets `camera.rectify.resize_scale: 0.5` with
`vision.disparity.num_disparities: 64`, plus motion detection every second frame and a
512-sample audio block.

### What slows down does *not* break

Worth separating, because it is the difference between a smoothness problem and a
safety problem. Audio is the only hard deadline in the system, and it runs on its own
thread with its own budget — slow vision cannot cause a dropout.

Measured pointer bearing error against vision update rate, on a deliberately fast
target (120 deg/s):

| Vision rate | Mean lag | 95th percentile |
|---|---:|---:|
| 30 Hz | 5.3 deg | 6.9 deg |
| 20 Hz | 4.3 deg | 6.9 deg |
| 8 Hz | 3.7 deg | 7.0 deg |
| 4 Hz | 9.4 deg | 20.1 deg |
| 2 Hz | 22.1 deg | 40.9 deg |

The pointer is flat from 30 Hz down to 8 Hz, because the constant-velocity prediction
carries it between observations. Degradation is graceful and only becomes significant
below about 5 Hz. **20 fps is not a cliff edge; 5 fps is.** If a Pi 5 turns out to be
slower than expected, the sound gets a little lazier rather than the system failing.

### Memory is not the constraint

Measured peak resident set for the full stack — interpreter, numpy, scipy, OpenCV,
the audio graph and the MIT KEMAR HRTF set:

```
bare interpreter        17 MB
+ numpy                 29 MB
+ scipy.fft             59 MB
+ OpenCV                67 MB
+ AudioGraph           110 MB
+ HRTF loaded          237 MB peak, 152 MB settled
```

237 MB. Even a 1 GB board would fit it comfortably; a 2 GB Pi runs it with over 1.8 GB
to spare. The peak-to-settled gap is the HRTF load transient, released once the set is
built. Measure it yourself:

```bash
python tools/measure_memory.py
```

### Audio on a Pi

This was measured as comfortably inside budget on a desktop (5.9% of a 256-sample
deadline). A Pi 5 is slower, but the work is mostly FFT and biquads, and even a 4x
slowdown leaves about 75% headroom. For reliable low latency, do not rely on the
in-process priority nudge — give the process real-time scheduling:

```bash
sudo apt install python3-opencv libportaudio2        # prefer apt OpenCV: NEON-built
sudo setcap cap_sys_nice+eps $(readlink -f $(which python3))
chrt -f 80 python run.py live --config config/pi5.json --device Headphones
```

`config/pi5.json` raises the block size to 512 for a 10.7 ms deadline rather than
5.3 ms, which is the cheapest possible way to buy margin.

### Cameras on a Pi

V4L2 is the only Linux backend that reliably honours frame timestamps and lets
auto-exposure be disabled — both matter for stereo matching. For true hardware
synchronisation use a stereo module with a shared trigger rather than two independent
USB webcams; see `soundvision/camera/synchronization.py` for why the timestamp
tolerance exists.

Two 640x480 USB cameras at 30 fps consume USB bandwidth that a Pi 5 shares with
everything else. If frames arrive late, the pairer discards them rather than pairing
them with a mismatched partner, so the effective rate drops rather than the depth
becoming wrong.

### Camera layouts: two devices, or one frame with both views

A stereo module on a single board usually does **not** appear as two cameras. It
appears as one device whose frames contain both views, split down the middle. That
is the `side-by-side` layout, and it is selected in the config:

```json
"camera": {
  "layout": "side-by-side",     // or "top-bottom", or "dual" (the default)
  "device_index": 0,            // which device carries the combined frame
  "swap_eyes": false,
  "width": 640, "height": 480   // PER VIEW
}
```

`config/stereo-single.json` is a working profile for this. `"dual"` — two separate
devices at `left_index`/`right_index` — remains the default and is unchanged.

**`width` and `height` stay the per-view size.** For a side-by-side layout the code
asks the driver for twice the width, so 640x480 means a 1280x480 frame. Keeping the
config in per-view terms means calibration, rectification and the depth maths are
identical between the two layouts.

**Two things improve in this layout.** The views come out of one readout, so they are
simultaneous by construction: `dt_s` is exactly zero and the pair is genuinely
hardware-synchronised, rather than two USB cameras matched by timestamp. And there is
no inter-camera trigger skew to correct for.

**Two things need checking, and neither is visible in the image:**

- **`swap_eyes`.** Getting left and right backwards mirrors the whole sound field —
  someone on your right is announced on your left. Decide it by what you *hear*,
  not by which half of the frame looks like "the left camera": the mounting
  orientation decides it, and that is not in the picture.
- **The requested frame size.** A driver that silently falls back to another
  resolution makes the depth quietly wrong, because intrinsics are
  resolution-specific. `check_resolutions()` warns at startup; the warnings are
  worth reading.

**A module that stretches one sensor across a wider frame is not a stereo pair**,
and no setting makes it one. `python tools/probe_camera.py` tells the two cases
apart: it checks that one half is the other half *shifted horizontally*, which is
what makes a pair a pair, rather than just checking for a seam down the middle. On
a module that only stretches, upscaling a narrow capture to the wide size reproduces
the wide capture almost exactly — the probe reports that directly.

**If your sensors have dead pixels between them**, use `inner_margin_px` rather than
moving `split_fraction`. A single cut point cannot exclude a band — it must land
inside one view or the other — and a flat band left in place gets matched against
real texture by the disparity search, which reports a confident, wrong depth along
that edge.

### What is not proven here

The Pi 5 figures are an extrapolation from one desktop measurement with a stated
assumption, not a measurement on the board. Run `python run.py benchmark --fps-target
20` on the Pi itself — it takes about ten seconds and replaces every estimate in this
section with a fact.

## Troubleshooting

**"HRTF spatialization disabled"** — the SOFA file is missing or unreadable. The
system falls back to dual-mono rather than failing, so the rest of the chain still
works. Run `python run.py check-hrtf`.

**Sound is centred and never moves** — you are in dual-mono bypass (no HRTF data),
or `--no-hrtf` was passed.

**Everything sounds distant / the near limit is wrong** — `num_disparities` is too
small for the depth you need. See
[the disparity range](#the-disparity-range-sets-your-usable-depth-window).

**Sound is mirrored (left comes from the right)** — this should be impossible: the
HRTF loader converts directions from the dataset's own declared frame, and
`tools/check_hrtf.py` asserts the mapping against measured interaural differences.
If it happens, run `check-hrtf` and read its output; it will say which convention it
detected.

**Everything is rotated by a constant angle** — the mounting transform is
uncalibrated. Run `python run.py calibrate-mount`.

**Target switches too often** — raise `vision.selection.switch_stability_s`, or
lower `hysteresis_ratio` (further from 1.0 means a bigger required margin). Check
the rejected-switch count in the diagnostics.

**Crackling or dropouts** — check `xrun` in the status line and the `worst block`
figure in the summary. If the worst block approaches the budget, raise
`audio.block_size`. If it is fine but you still hear clicks, check that the volume
is not clipping the limiter.

**Camera opens but delivers no frames** — on Windows several backends report a
device as opened and then never produce a frame. `list_cameras` probes with a real
read for this reason. Try `--set camera.backend=DSHOW`.

**The calibration is rejected** — deliberately. A bad calibration produces depths
that look plausible and are wrong by tens of percent, which is worse than failing.
The error text names the likely cause.

---

## Testing

```bash
python tests/run_tests.py        # no dependencies beyond the project's own
pytest tests/                    # equivalent, if pytest is installed
```

161 tests, about 15 seconds. On success the runner also executes the full HRTF
verification.

The suite focuses on invariants that are hard to notice by ear:

- the noise stream is continuous across thousands of target changes;
- a left source is louder *and* earlier in the left ear, with a plausible ITD;
- the azimuth smoother never takes the long way round;
- no parameter jumps at a block boundary;
- occlusion is continuous and monotonic, never a step;
- a dropout predicts, then fades, but never reaches digital silence;
- no combination of NaN, infinity or absurd input produces non-finite audio;
- two equidistant targets do not cause repeated switching;
- a depth dropout does not create a duplicate track identity;
- the end-to-end render is reproducible;
- the audio callback stays inside its deadline;
- a hand-placed object really does produce that direction and that motion cue, and
  `circle`/`elevate` produce **no** radial motion;
- every control-panel key binding does what the help text says.

---

## Project layout

```
soundvision/
  core/          configuration, target state, seqlocks, timing, diagnostics
  geometry/      coordinate conventions, camera→head transform, mounting calibration
  camera/        capture, synchronisation, calibration, rectification
  vision/        detection, disparity, depth, tracking, occlusion, selection
  audio/         noise, HRTF, distance/motion/occlusion/reverb, mixer, device
  sim/           simulated 3D targets, 10 scripted scenarios, and the
                 hand-controlled target + OpenCV control panel for `explore`
  runtime.py     the live pipeline
  benchmark.py   per-stage CPU and latency measurement
tools/
  check_hrtf.py  HRTF verification (run this before trusting the spatial output)
  measure_memory.py   peak resident set, for sizing against a board's RAM
  install_pi.sh       one-shot Raspberry Pi OS setup (apt, not pip)
tests/
  run_tests.py   dependency-free runner (or use pytest)
  test_core.py       conventions, configuration, seqlocks
  test_audio.py      the pointer's invariants
  test_vision.py     depth, tracking, selection, scenarios
  test_manual.py     the no-hardware spatial audio test bench
  test_integration.py end-to-end, including the frame-rate analysis
config/
  default.json   every tunable
  pi5.json       Raspberry Pi 5 profile
  calibration.json   measured data (generated, not committed)
data/hrtf/       SOFA dataset (download, not committed)
run.py               command-line entry point
requirements.txt     pip dependencies
environment.yml      conda environment (development machines)
```

The dependency arrows point one way: `core` depends on nothing, `geometry` and
`vision` depend on `core`, `audio` depends on `core`, and `runtime` depends on
everything. **Nothing in `audio` imports `vision`** — that is what keeps vision work
out of the audio thread.

---

## Licence and attribution

HRTF data: [MIT KEMAR](https://sofacoustics.org/data/database/mit/) from the
[SOFA database](https://sofacoustics.org/), used unmodified. Check the dataset's own
terms before redistribution.
