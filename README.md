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

## Measured on real hardware

Everything in this section was run on the actual deployment target, not extrapolated.
The numbers above are from the development machine; these are from the Pi.

**Target:** Raspberry Pi 5 Model B Rev 1.1 — 4× Cortex-A76, `aarch64`, Debian
Trixie, Python 3.13.5, 990 MiB RAM reported, booting from a 6.9 GB SD card.
**Reference:** Windows desktop, AMD64, 16 threads, used for the section above.

Reproduce any of it with:

```bash
cd ~/soundvision
sudo chrt -f 80 .venv/bin/python run.py benchmark --config config/stereo-single-pi.json --cpu-scale 1
```

`--cpu-scale 1` says "no scaling — this machine **is** the target". Without it the
benchmark divides by an assumed factor and understates a real measurement by that
factor; on `aarch64` it now detects this automatically and applies no scaling.

### Audio — the only hard deadline in the system

512-sample blocks, 10.667 ms budget:

| run | `audio.render` mean | worst block | deadline | verdict |
|---|---|---|---|---|
| plain | 0.522 ms | **17.140 ms** | 10.667 ms | **dropout** |
| `chrt -f 80` | 0.532 ms | 8.929 ms | 10.667 ms | ok, 16% margin |
| `chrt -f 80`, 1024 blocks | 0.608 ms | 8.463 ms | 21.333 ms | ok, **60% margin** |

Other stages at 512 blocks: `hrtf.render` 0.192 ms, `noise.generate` 0.034 ms.
Total single-stream cost is **5% of the deadline**.

Three things this measurement settled:

- **The Pi handles audio easily.** 0.5 ms of work against a 10.7 ms deadline — the
  callback could be twenty times slower and still make it.
- **The spikes are scheduling, not compute.** A 17 ms block on work that normally
  takes 0.5 ms is a 32× excursion. No amount of arithmetic explains it; the
  scheduler preempting the audio thread does. `chrt -f 80` is the fix, and the
  mean barely moved (0.522 → 0.532 ms) because the mean was never the problem.
- **`chrt` reduced the spikes but did not remove them.** An 11.571 ms excursion
  appeared in `hrtf.render` — whose mean is 0.249 ms — on a later run under
  `chrt`. Hence 1024-sample blocks: 60% margin against 16%, for 10.7 ms of extra
  latency that is invisible next to Bluetooth's ~180 ms.

### Vision — the frame rate

The *stage* benchmark at the captured resolution (640×480, 112 disparities):

| stage | mean | p95 | worst |
|---|---|---|---|
| `vision.disparity` | 73.55 / 74.58 / 66.58 ms | 75.0 / 78.2 / 68.5 ms | 91.3 ms |
| `vision.detect` (motion) | 7.69 / 8.34 / 7.12 ms | 8.13 / 8.54 / 7.60 ms | 9.20 ms |
| `vision.depth` | 0.19 ms | 0.20 ms | 0.25 ms |

Three separate runs; the third was under `chrt -f 80`, which is consistently
faster because the vision thread is not being preempted either.

**These are at 640×480, which is not the configured size.** The config runs at
`rectify.resize_scale: 0.5`, so the pipeline actually processes 320×240. Do not
read 73.55 ms as the running cost.

### Vision — the actual frame rate, measured

`run.py benchmark --fps-target 20 --cpu-scale 1` **on the Pi**:

| configuration | res | disp | **fps** |
|---|---|---|---|
| **as configured (`resize_scale: 0.5`)** | **320×240** | **64** | **82.8** |
| half res, detect every 2nd frame | 320×240 | 64 | 100.4 |
| half res, BM stereo | 320×240 | 64 | 80.6 |
| third resolution | 218×162 | 48 | 242.9 |
| full resolution | 640×480 | 112 | 6.1 |

**82.8 fps against a 20 fps target — four times over.** No resolution compromise is
needed on this board.

Every configuration above keeps the **same 0.23 m near limit**, which is why
`--cpu-scale 1` matters here: the table is comparable across rows, and the depth
window is unchanged. What changes is angular precision and field of view.

### The scaling assumption was pessimistic

The frame-rate table previously estimated Pi performance as "desktop ÷ 5". The
measured ratio for the disparity stage is:

```
desktop  27.6 ms   (640x480, 112 disparities, measured live over 355 frames)
Pi       66.6-74.6 ms
ratio    ~2.4-2.7x
```

So the estimate was roughly **twice as pessimistic** as reality. The ÷5 figure came
from an A76-vs-Zen3 argument and a core-count comparison; the actual gap on
SIMD-heavy stereo work is smaller. This is the case for measuring on the target
rather than reasoning about it — the reasoning was not wrong in kind, only in size,
and it would have driven an unnecessary resolution cut.

### Camera

| | |
|---|---|
| requested | 1280×480 (640×480 per view) |
| delivered | **1280×480, exactly** |
| backend | `auto` → V4L2 on Linux |

After `rectify.resize_scale: 0.5`, `live` reports:

```
stereo      : sgbm d=[0,64] block=5 depth 0.23-14.86 m
```

`f·B` at half resolution is `247.6 × 0.06 = 14.86`, so `Z(64) = 0.23 m` — the same
near limit as full resolution with 128 disparities, as the scaling argument
predicts.

**The Windows calibration transferred unchanged.** The intrinsics are in pixels at
640×480 per view and V4L2 delivers exactly that, so no recalibration was needed. Had
the driver delivered 1280×720, or scaled, or cropped, the calibration would have
been silently invalid.

### Calibration

| | |
|---|---|
| views | 43 |
| stereo RMS | **0.231 px** (first attempt: 0.92 px over 19 views) |
| baseline | **60.00 mm** — matching a 60 mm ruler measurement of the lens centres |
| coverage spread | 0.123 / 0.118 (target > 0.12), 4/4 quadrants |
| left/right distortion `k3` | 0.063 / 0.013 (first attempt: 0.942 / 0.030) |

The first attempt's 30× asymmetry in `k3` between two identical sensors was the
signature of under-constrained coverage, not a hardware fault — it collapsed to 5×
once the board was properly tilted through the frame.

### Memory

237 MB peak, 152 MB settled — measured on the development machine, and small enough
that it is not a consideration on any Pi. Note the board reports 990 MiB despite
the Pi 5 being sold in 2/4/8/16 GB variants; whichever limit that is, it is roughly
4× what the application needs.

---

## Installing on a Raspberry Pi

### Do I have to install anything?

Yes, but only once, and there is a script for it:

```bash
git clone <your repo> ~/SoundVision     # or copy the folder over
cd ~/soundvision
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
and is online automatically. Find it with `ssh braille@raspberrypi.local`, or from
your router's list of connected devices if mDNS does not resolve.

**2. Ethernet straight into your laptop — the Pi has a link but no internet.**
You have to share the laptop's connection. Windows: *Settings → Network → Mobile
hotspot*, or right-click the Wi-Fi adapter → Properties → Sharing → "Allow other
network users to connect through this computer's Internet connection", selecting the
ethernet adapter. macOS: *System Settings → General → Sharing → Internet Sharing*,
from Wi-Fi to Ethernet. Linux: a NAT rule or a bridge.

Windows ICS puts the Pi on `192.168.137.0/24` with the laptop as `192.168.137.1`,
so the Pi is reachable at an address in that range — on this build,
`braille@192.168.137.156`. If the upstream network has a **captive portal**, plain
HTTP through the share resets part-way through every download; see
[A1](#a1-apt-resets-every-download--connection-reset-by-peer). The one-line fix is
to switch apt to HTTPS.

**3. No internet on the Pi at all.** Pre-download the wheels on the PC and copy
them, then install with `--no-index`. This is a supported route, not a workaround —
see [A4](#a4-apt-still-cannot-fetch--install-from-wheels-instead) for the exact
commands. It is how this build was actually set up.

### Headless setup, no monitor

You never need a screen, including for the first boot. In **Raspberry Pi Imager**,
press the settings gear before writing the card and set the hostname, username,
password, Wi-Fi credentials and *Enable SSH* there. On this build that was user
`braille`, host `raspberrypi`, network SSID `STRIX`, which gives:

```bash
ssh braille@raspberrypi.local
```

If mDNS does not resolve (common over ICS), use the address directly:

```bash
ssh braille@192.168.137.156
```

If `.local` does not resolve, use the IP from your router, or `ping raspberrypi.local`
to check. Windows 10 1803 and later resolve mDNS natively; older systems need Bonjour.

Once in:

```bash
cd ~/soundvision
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

### This build's credentials

> **These are real credentials, not examples.** They were used to bring up
> `braille@192.168.137.156`. If this README goes into a public repository, a shared
> drive, or a colleague's hands, **delete this section first** - or replace the
> values with placeholders.
>
> For anything shared, prefer Raspberry Pi Imager's own settings (written to the
> card, not to a document) or a `.env` file excluded from version control.

| | |
|---|---|
| Wi-Fi SSID (Windows Mobile Hotspot) | `STRIX` |
| Wi-Fi password | `75]49Kx2` |
| Country / regulatory domain | `GB` |
| Pi hostname | `raspberrypi` |
| Pi username | `braille` |
| Pi password | `#PASSWORD123` |

The user was created from Raspberry Pi Imager's settings gear, which writes a
`cloud-init` `user-data` onto the boot partition. The same can be done by hand, by
placing `user-data`, `network-config` and `meta-data` there before first boot. Two
things to get right, both of which cost time on this build:

- **Quote the password.** An unquoted `#Password123` in YAML starts a comment and
  the password silently becomes null. `"#PASSWORD123"` in quotes is fine.
- **Bump `instance_id`** after editing `user-data`, or `cloud-init` treats the
  config as already applied and skips it silently. Editing the file alone does
  nothing.

The hotspot password contains `]`, so quote it in any shell command that touches it:

```bash
nmcli device wifi connect STRIX password '75]49Kx2'
```

Connect to the Pi over that hotspot:

```bash
ssh braille@192.168.137.156
```

Windows Mobile Hotspot puts the PC at `192.168.137.1` and the Pi somewhere in
`192.168.137.0/24`. That address is DHCP-assigned and can change between reboots;
`ip route` on the Pi shows the current one, and the PC's
`arp -a | findstr 192.168.137` lists what it has leased.

### Finding the Pi after it boots

The IP is DHCP-assigned over the Windows Mobile Hotspot and **can change between
reboots**. The mDNS name does not, so try that first. Run these on the PC in `cmd`:

| order | command | when it works |
|---|---|---|
| 1 | `ping raspberrypi.local` | mDNS resolves - Windows 10 1803+ does this natively |
| 2 | `ping -4 raspberrypi.local` | resolves but Windows is trying link-local IPv6 first |
| 3 | `ping 192.168.137.156` | the address this build last used; may be stale |
| 4 | `arp -a \| findstr 192.168.137` | lists every address your PC has leased on the hotspot |

Windows Mobile Hotspot also lists connected devices under *Settings → Network →
Mobile hotspot*. That is the authoritative view when the commands above disagree.

Then connect:

```cmd
ssh braille@raspberrypi.local
```

or, with a known address:

```cmd
ssh braille@192.168.137.156
```

Password: `#PASSWORD123`

Three things that look like failures but are not:

- **The first ping times out.** The Pi needs 20-45 s to bring up Wi-Fi and sshd. If
  the reply is `Destination host unreachable`, wait and try again.
- **Ping works, ssh times out.** They use different protocols and different ports:
  ICMP can pass while `sshd` is not running. Check on the Pi (over a monitor or
  serial) with `sudo systemctl status ssh`, and make sure it is enabled:
  `sudo systemctl enable --now ssh`. This is worth doing *before* you depend on
  headless access.
- **`raspberrypi.local` resolves to an IPv6 link-local address.** That is what
  `ping -4` and the explicit IPv4 address are for; `ssh` over a scoped IPv6 address
  (`fe80::...%18`) fails on Windows more often than not.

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

**Short answer: yes — measured at 82.8 fps on a Pi 5, four times the 20 fps
target.** No resolution compromise is needed beyond the one already in
`config/stereo-single-pi.json`.

Everything below was measured on `braille@192.168.137.156` — a Raspberry Pi 5 Model
B Rev 1.1, 4x Cortex-A76, `aarch64`, Debian Trixie, Python 3.13.5. See
[Measured on real hardware](#measured-on-real-hardware) for the full numbers.

> **Correction to an earlier version of this section.** It claimed there is no 1 GB
> Pi 5, and that the board comes only in 2/4/8/16 GB. That is what the published
> lineup says, but this board — `cat /proc/device-tree/model` returns
> `Raspberry Pi 5 Model B Rev 1.1` — reports **990 MiB** from `/proc/meminfo`.
> Whichever is right, memory is not the constraint: the application peaks at 237 MB.
> The earlier text also presented an "Est. Pi 5" column extrapolated by dividing the
> desktop figures by five, and offered that extrapolation as the basis for cutting
> the resolution. It has been replaced with measurements, and it was **about twice
> as pessimistic as reality**.

### What actually limits the frame rate

Stereo matching is `O(pixels x disparities)` and dominates everything else.
Measured **on the Pi**, whole frame (rectify + detect + stereo + depth), all
configurations at the same 0.23 m near limit:

| Configuration | Resolution | Disparities | On the Pi | 20 fps? |
|---|---|---:|---:|---|
| default | 640x480 | 112 | 6.1 fps | no |
| **as configured** (`resize_scale: 0.5`) | **320x240** | **64** | **82.8 fps** | **yes** |
| half res, detect every 2nd | 320x240 | 64 | 100.4 fps | yes |
| half res, BM stereo | 320x240 | 64 | 80.6 fps | yes |
| third resolution | 218x162 | 48 | 242.9 fps | yes |

Reproduce it:

```bash
cd ~/soundvision
sudo chrt -f 80 .venv/bin/python run.py benchmark --config config/stereo-single-pi.json --cpu-scale 1
```

`--cpu-scale 1` means "no scaling — this machine is the target". On `aarch64` the
benchmark now detects that automatically. Without it the table divided every
measurement by five and stamped "below target" on a configuration that clears it
several times over.

**The default really does fail, and the half-resolution setting really does pass.**
That part of the earlier analysis was right: full resolution measured 6.1 fps on the
Pi, below even the estimates for it.

### Why the estimate was twice as pessimistic

Before measuring, this section estimated Pi performance as "desktop / 5". The
measured ratio, stage for stage:

```
disparity    desktop 27.6 ms   ->   Pi 66.6-74.6 ms      ~2.4-2.7x
```

The 5x figure came from an A76-versus-Zen3 argument plus a core-count comparison.
Not wrong in kind, only in size — but it was heading toward a resolution cut that
turned out to be unnecessary, and on a project where the resolution drives the
angular precision, that is a real cost.

The sensitivity table below is kept because it shows the conclusion was robust to
the error: half resolution passes at every factor up to 10x, so being wrong by 2x
did not change the recommendation. Being robust to a wrong number is not the same
as having the right one, though — the right one took ten seconds to measure.

| Assumed slowdown | default 640x480 | half res 320x240 |
|---|---:|---:|
| 3x | 14 fps — fail | 57 fps — pass |
| 5x | 9 fps — fail | 38 fps — pass |
| 8x | 5 fps — fail | 23 fps — pass |
| 10x | 5 fps — fail | 22 fps — pass |
| 15x | 3 fps — fail | 14 fps — fail |

The default fails at **every** factor. Half resolution passes up to a 10x slowdown —
twice the pessimistic end of the realistic range.

```bash
python run.py benchmark --fps-target 20               # measure your own machine
python run.py benchmark --fps-target 20 --cpu-scale 8 # with a pessimistic factor
python run.py live --config config/stereo-single-pi.json   # the recommended profile
```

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

Everything in this section is a real failure that happened while bringing this
project up on `braille@192.168.137.156` (a headless Raspberry Pi 5 running
Raspberry Pi OS Trixie, `aarch64`, Python 3.13.5). The commands are the ones that
were actually run, with this project's names and paths, not placeholders.

Names used throughout:

| | |
|---|---|
| Pi host, over ICS | `braille@192.168.137.156` |
| Pi host, over mDNS | `braille@raspberrypi.local` |
| project directory on the Pi | `~/soundvision` |
| venv interpreter | `~/soundvision/.venv/bin/python` |
| Pi config | `config/stereo-single-pi.json` |
| AirPods MAC | `58:93:E8:16:C1:D1` |
| Wi-Fi network | SSID `STRIX` |

---

### A. Bringing up a new Pi

#### A1. `apt` resets every download — `Connection reset by peer`

```
Error reading from server - read (104: Connection reset by peer)
```

`apt update` fetches the small `InRelease` files fine, then dies part-way through
every package download. Small requests succeed, larger ones fail.

**Cause:** the network was a phone/PC hotspot behind a **captive portal**, which
intercepts port 80 (plain HTTP) to inject its login page. Debian's sources default
to `http://`, so every package fetch goes through the interceptor.

**Diagnosis:** ping works, and a large ping works, so it is not MTU:

```bash
ping -c 3 8.8.8.8
ping -c 2 -M do -s 1400 8.8.8.8
curl -sI --max-time 20 https://deb.debian.org/debian/ | head -1
```

If the last one returns `HTTP/2 200`, HTTPS works and HTTP does not.

**Fix — switch the sources to HTTPS.** This one change fixed everything, and apt
then works normally:

```bash
sudo sed -i 's|http://deb\.debian\.org|https://deb.debian.org|g' /etc/apt/sources.list.d/*.sources
sudo sed -i 's|http://archive\.raspberrypi\.com|https://archive.raspberrypi.com|g' /etc/apt/sources.list.d/*.sources
grep -h URIs /etc/apt/sources.list.d/*.sources
sudo apt update
```

Expect `Fetched 1,067 kB in 4s` and no resets. **Keep this in mind for any fresh
install on that network** — it is a one-line fix that saves an hour.

#### A2. `curl` refuses HTTPS on Windows — `CRYPT_E_REVOCATION_OFFLINE`

Running `curl` from Git Bash on the PC to fetch a `.deb`:

```
curl: (35) schannel: next InitializeSecurityContext failed:
CRYPT_E_REVOCATION_OFFLINE - the revocation function was unable to check
revocation because the revocation server was offline
```

**Cause:** Windows' `curl` uses schannel, which insists on a certificate
revocation check. The captive portal blocks the revocation server, so curl refuses
every HTTPS connection — while `pip` fetched 99 MB happily, because Python uses its
own certificate bundle and does not ask.

**Fix:** use Python, not curl, for downloads on the PC. This worked on the same
URL that curl had just failed on:

```bash
python -c "
import urllib.request, ssl
u = 'https://deb.debian.org/debian/pool/main/p/portaudio19/libportaudio2_19.6.0-1.2%2bb3_arm64.deb'
with urllib.request.urlopen(u, timeout=60, context=ssl.create_default_context()) as r:
    open('libportaudio2.deb','wb').write(r.read())
"
```

#### A3. `pip install` is refused — PEP 668

Debian Trixie marks its system Python as externally managed, so `pip install`
into it is refused. `--break-system-packages` can break OS tooling that shares
that interpreter.

**Fix:** use a venv (`python3 -m venv ~/soundvision/.venv`), which is what this
project uses anyway. See A4 for the offline variant.

#### A4. `apt` still cannot fetch — install from wheels instead

`apt` needs several hundred megabytes for OpenCV and its dependency tree. The
equivalent **aarch64 wheels are about 95 MB**, come from PyPI rather than the
Debian mirror, and `pip` resumes and retries far better than `apt`.

The PC cannot run the Pi's `apt` (different architecture), but `pip` *can* fetch
another platform's wheels:

```cmd
cd "C:\Users\Munya\Sound Vision"
.venv\Scripts\python.exe -m pip download --dest "C:/Users/Munya/pi_wheels" ^
    --platform manylinux2014_aarch64 --python-version 3.13 ^
    --only-binary=:all: --retries 20 --timeout 60 ^
    numpy scipy opencv-python-headless h5py sounddevice
```

Then copy and install on the Pi:

```cmd
scp -r C:\Users\Munya\pi_wheels braille@192.168.137.156:/home/braille/
```

```bash
cd ~/soundvision
python3 tools/install_from_wheels.py --wheels ~/pi_wheels
```

The installer creates the venv and uses `--no-index`, so that step needs **no
network at all**. Run everything afterwards with `.venv/bin/python`.

#### A5. `opencv-python` drags in the entire Mesa/LLVM/Vulkan stack

Installing the *GUI* build of OpenCV on Debian pulls this in, purely because it
links against `libGL.so.1`:

```
libllvm19, libz3-4, libvulkan1, mesa-libgallium, mesa-vulkan-drivers,
libgl1-mesa-dri, libdrm-amdgpu1, libwayland-*, libdisplay-info2, ...
```

Several hundred megabytes, to display a window a headless Pi can never show.

**Fix:** use the **headless** build, which has no `libGL` dependency at all and is
14 MB smaller:

```bash
cd ~/soundvision
.venv/bin/pip uninstall -y opencv-python
.venv/bin/pip install --no-index --find-links ~/pi_wheels opencv-python-headless
.venv/bin/python -c "import cv2; print(cv2.__version__)"
```

Expect `cv2 5.0.0`.

**What you give up:** no `imshow`, so `calibrate` and `explore` cannot open
windows. Everything else works headless — `live --no-show`, `--no-audio`,
`tools/grab_frames.py`, `benchmark`. The commands that need a window now say so in
plain English instead of raising `AttributeError` from inside a render loop.

`tools/install_from_wheels.py --gui` installs the GUI build if you later attach a
monitor.

#### A6. `sounddevice` fails — `PortAudio library not found`

```bash
sudo apt install -y libportaudio2
```

If apt still cannot manage even that, the whole chain is three small packages.
Get the exact URLs from the Pi (instant, no network), then download them on the PC
with **Python, not curl** (see A2):

```bash
sudo apt-get install --print-uris -y libportaudio2 2>/dev/null | grep -oE "http://[^']+"
```

That returned exactly three:

```
libopus0_1.5.2-2_arm64.deb
libjack-jackd2-0_1.9.22~dfsg-4_arm64.deb
libportaudio2_19.6.0-1.2+b3_arm64.deb
```

Then:

```cmd
scp -r C:\Users\Munya\pi_debs braille@192.168.137.156:/home/braille/
```
```bash
sudo dpkg -i ~/pi_debs/*.deb
.venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
```

#### A7. `scp` "Could not resolve hostname c"

```
scp C:\Users\Munya\soundvision.tgz braille@192.168.137.156:~/
ssh: Could not resolve hostname c: Name or service not known
```

**Cause:** the command was typed into an SSH session **on the Pi**, not on the PC.
`scp` on the Pi tried to treat `C:\Users\...` as a remote hostname.

**Tell them apart by the prompt:**

| terminal | prompt |
|---|---|
| PC (Git Bash / cmd) | `C:\Users\Munya>` or `~ via ... ❯` |
| the Pi | `braille@raspberrypi:~ $` |

`scp` and `pip download` run on the **PC**. Everything else runs on the **Pi**.

#### A8. Files drift out of sync between PC and Pi

Copying one changed file at a time eventually leaves the Pi with a mixture — the
symptom is an import that "should" exist:

```
ImportError: cannot import name 'gui_available' from 'soundvision.camera.capture'
```

**Fix — sync the whole tree rather than one file.** Run on the **PC**:

```cmd
cd "C:\Users\Munya\Sound Vision"
scp -r soundvision config tools tests run.py braille@192.168.137.156:/home/braille/soundvision/
```

`.venv` is not included, so the install survives. `cv2`, `config/` and `tools/`
are all merged over the existing copies.

---

### B. Camera and calibration

#### B1. One camera module shows two windows, one of them empty

The module is a single UVC device carrying **both views side by side in one
frame**. The fix is `camera.layout: "side-by-side"` with `device_index`, which
makes the code request `1280x480` and split it into two `640x480` views. See
[Camera layouts](#camera-layouts-two-devices-or-one-frame-with-both-views).

#### B2. `camera.backend` had to be set per platform

On Windows, MSMF opened the module, reported `1280x480` correctly, and then never
delivered a frame. Because being *configured* was the only test, MSMF was accepted
and DSHOW was never tried — so `backend` had to be pinned to `dshow` on Windows and
`v4l2` on Linux.

**Fixed in the code:** `open()` now requires a delivered frame before accepting a
backend, so `camera.backend: "auto"` is correct on every platform and one config
file works on the desktop and the Pi. On the Pi, verify with:

```bash
.venv/bin/python tools/probe_camera.py
```

#### B3. The driver must deliver exactly `1280x480`

The calibration is in pixels at 640×480 per view. If V4L2 delivers anything else,
every depth is wrong by a fixed factor with no error anywhere.

```bash
.venv/bin/python tools/grab_frames.py --config config/stereo-single-pi.json --out ~/frames
```

You want:

```
requested     : 1280x480 (640x480 per view)
delivered     : 1280x480
-> the driver honoured the request exactly
```

It warns if the delivered size differs. Copy the frames back and compare against
the desktop:

```bash
scp -r braille@192.168.137.156:/home/braille/frames ~/frames_pi
```

`left.png` and `right.png` carry an amber thirds grid, a red centre crosshair and
a green line at the split — cropping shows up immediately.

#### B4. The calibration baseline was wrong by a factor of two

Solved baseline `32.49 mm` against a module specified at ~60 mm. **Cause:** the
board's real square size was passed to the solver as the default 25 mm. This is a
pure scale error — focal lengths and distortion are angular and unaffected, only
the translation scales.

**Fix without recapturing** (43 good views are worth keeping):

```bash
python tools/rescale_calibration.py --true-baseline 0.060
```

It rewrites `config/calibration.json` and keeps the previous version as
`calibration.json.bak`. **Measure the lens separation with a ruler** — that is the
ground truth, and it is the number that scales every distance the system reports.

If you prefer to recapture, pass the real size:

```cmd
.venv\Scripts\python.exe run.py calibrate --config config/stereo-single.json ^
    --squares-x 7 --squares-y 5 --square-size 0.045
```

#### B5. Poor coverage produces a plausible but wrong calibration

Symptoms in the `quality` block: `stereo RMS` above ~0.5 px, `coverage spread`
below 0.12, and left/right distortion coefficients that differ wildly (a `k3` of
`0.94` against `0.03` on two identical sensors).

**Cause:** the board stayed near the centre. Fronto-parallel views cannot
determine the focal length or distortion — a real degeneracy of planar targets.

**Fix:** move the board's centre through nine zones (four corners, four edge
midpoints, centre), **tilting at each**, across three distances, for 20–30 views.
Watch `coverage spread` climb above 0.12 with 4/4 quadrants. On the improved run
this gave `stereo RMS 0.231 px` and left/right `k3` of `0.063` / `0.013`.

#### B6. The calibration preview became unusable

Three detector passes per view, run inline with the display. Measured cost on
640×480:

```
board found     2.3 ms
board absent   49.8 ms
```

Twenty times more expensive *exactly when you are aiming* — the board is not in
view. The window appeared frozen.

**Fixed in the code:** the preview uses one cheap pass, detecting every frame while
the board is visible and backing off to every fourth frame while it is not. SPACE
re-runs the full three-pass detection, so accuracy is spent once per capture
rather than thirty times a second.

#### B7. `tools/check_board.py` has no live preview

It captures a single frame and prints. Useless for aiming. Use it with `--live` to
get preview windows, or use `tools/grab_frames.py` to save and compare.

#### B8. Camera indices shift when cameras are unplugged

PortAudio and OpenCV indices are enumeration order, not identity. An index that
pointed at your stereo module today can point at a webcam tomorrow, and the failure
is silent. Prefer names, and re-run `tools/probe_camera.py` after changing what is
plugged in.

---

### C. Audio on the Pi

#### C1. `(no output devices found)`

The Pi 5 has **no 3.5 mm jack**, nothing on HDMI, no USB audio, and nothing
paired — so there is genuinely nothing for PortAudio to find.

```bash
cat /proc/asound/cards
.venv/bin/python run.py devices
```

Use `--no-audio` to work on the vision side in the meantime; it needs no sound
card at all:

```bash
sudo chrt -f 80 .venv/bin/python run.py live --config config/stereo-single-pi.json --no-audio
```

The graph still renders at the real block rate, so the pointer tracks and the
numbers are real — only the samples are discarded.

#### C2. Bluetooth pairs but will not connect — `br-connection-profile-unavailable`

```
Failed to connect: org.bluez.Error.Failed br-connection-profile-unavailable
```

Pairing succeeds; the connection fails. **Cause:** BlueZ has no A2DP endpoint to
offer because **no sound server is running**. The headphones advertise A2DP
correctly (UUID `0000110b`), but nothing on the Pi owns the audio side.

```bash
dpkg -l | grep -E 'pulseaudio|pipewire' | awk '{print $2}'
pactl info 2>&1 | head -4
```

If `pactl` says `Connection refused`, no sound server is running.

#### C3. Pairing the AirPods

They only advertise while in pairing mode — **in the case, lid open, hold the
button on the back until the light flashes white**:

```bash
bluetoothctl --timeout 12 scan on
bluetoothctl devices
```

Look for `Device 58:93:E8:16:C1:D1 Munyaradzi's AirPods`. Then:

```bash
bluetoothctl pair 58:93:E8:16:C1:D1
bluetoothctl trust 58:93:E8:16:C1:D1
bluetoothctl connect 58:93:E8:16:C1:D1
```

`trust` makes them reconnect automatically next time.

#### C4. PulseAudio is installed but "Connection refused"

```
pactl info
Connection failure: Connection refused
pa_context_connect() failed: Connection refused
```

`pulseaudio --start` returns **exit code 0** and does nothing. Run it verbose in
the foreground to see why:

```bash
pgrep -a pulseaudio || echo "not running"
timeout 6 pulseaudio -vvv --exit-idle-time=-1 --daemonize=no 2>&1 | tail -30
```

If it says:

```
E: [pulseaudio] pid.c: Daemon already running.
E: [pulseaudio] main.c: pa_pid_file_create() failed.
```

…then a daemon **is** running but is wedged and not accepting connections — a
stale start from an earlier session. Clear it and start clean:

```bash
pulseaudio --kill 2>/dev/null; sleep 1
pkill -9 pulseaudio 2>/dev/null; sleep 1
rm -f /run/user/1000/pulse/pid
pulseaudio --start --exit-idle-time=-1
pactl info | head -3
```

`--exit-idle-time=-1` stops it quitting when idle, which it otherwise does on a
headless box — and then the audio device silently vanishes mid-session.

Stop any competing backend first; `bluealsa` and PulseAudio will both try to claim
the same A2DP transport:

```bash
sudo systemctl stop bluealsa bluealsa-aplay 2>/dev/null
```

#### C5. The AirPods connect, but the sink is mono

Check the profile — you want **a2dp_sink** (stereo), not `headset-head-unit`
(mono call mode):

```bash
pactl list short sinks
pactl list short cards
```

Expect:

```
1  bluez_sink.58_93_E8_16_C1_D1.a2dp_sink  module-bluez5-device.c  s16le 2ch 44100Hz  SUSPENDED
0  bluez_card.58_93_E8_16_C1_D1             module-bluez5-device.c
```

`SUSPENDED` is correct — it means nothing is playing yet. If the profile is wrong:

```bash
pactl set-card-profile bluez_card.58_93_E8_16_C1_D1 a2dp-sink
pactl set-default-sink bluez_sink.58_93_E8_16_C1_D1.a2dp_sink
```

#### C6. `sudo` makes the audio device invisible

This one is worth memorising, because the error message contradicts itself:

```
error: output device cannot do 2ch 48000.0 Hz float32: Error querying device -1
Available devices:
  (no output devices found)
```

…while `run.py devices` run *without* sudo lists two devices.

**Cause:** `sudo` resets the environment. PulseAudio's ALSA plugin needs
`XDG_RUNTIME_DIR` to find the socket at `/run/user/1000/pulse/native`. Without it
the plugin cannot connect, PortAudio sees no devices, `device=-1`, and every
settings check fails.

Confirm it:

```bash
.venv/bin/python run.py devices
sudo .venv/bin/python run.py devices
sudo -E .venv/bin/python run.py devices
```

**Fix — do not use sudo at all.** Run once, log out and back in, and the rtprio
limits let `chrt` work unprivileged:

```bash
# on the Pi, once
echo "@audio - rtprio 95" | sudo tee /etc/security/limits.d/audio.conf
echo "@audio - nice -19"  | sudo tee -a /etc/security/limits.d/audio.conf
sudo usermod -aG audio braille
exit
```

```bash
# after reconnecting
groups | tr ' ' '\n' | grep -c audio     # want 1
ulimit -r                                 # want 95
chrt -f 80 .venv/bin/python run.py noise  # no sudo, device visible
```

Group membership and `limits.d` are applied **when a login session is created**,
so neither takes effect on a running session — there is no way to refresh in place.
Until you re-login, `sudo -E` bridges it.

#### C7. Block-time spikes cause dropouts — `worst block exceeded the deadline`

The mean is fine and the worst block is not:

```
audio.render   0.538ms mean   0.544ms p95   worst 17.140ms
worst observed block: 17.140 ms of 10.667 ms
WARNING: the worst block exceeded the deadline, which would be an audible dropout.
```

A 32× spike on identical work is **scheduling, not compute**. On a Pi 5:

| run | worst block | deadline | result |
|---|---|---|---|
| no `chrt` | 17.140 ms | 10.667 ms | dropout |
| `chrt -f 80`, 512 | 8.929 ms | 10.667 ms | ok, 16% margin |
| `chrt -f 80`, 1024 | 8.463 ms | 21.333 ms | ok, **60% margin** |

**Fix:** real-time priority, and `audio.block_size: 1024` in
`config/stereo-single-pi.json`. The 10.7 ms of extra latency is invisible next to
the ~180 ms Bluetooth adds. Spikes still occur — the margin absorbs them.

#### C8. `Sound is centred and never moves`

You are in dual-mono bypass — the SOFA file is missing or unreadable — or
`--no-hrtf` was passed. The system falls back to dual-mono rather than failing, so
the rest of the chain still works. Run `.venv/bin/python run.py check-hrtf`.

#### C9. Bluetooth latency is not a bug

AirPods speak AAC over Bluetooth and add roughly **150–250 ms**, against a 10.7 ms
block deadline. This is a real-time navigation aid, so at walking speed that is
around 30 cm of position error, and it breaks the link between what you hear and
what is happening.

**It cannot be fixed in code.** Use it to confirm audio flows, that left and right
are the right way round, and that distance changes the sound. Do **not** use it to
judge whether the spatialisation feels immediate — for that you need a wired USB
headset or DAC (~5–20 ms). The `latency` figure printed at startup tells you which
you are listening to.

---

### D. Symptoms in the live status line

`live` prints one line that updates in place. It leads with the target because
that is the field that moves:

```
target az +18.4 el  -2.1  1.02m | cpu 2.1% | blk 0.51ms | xrun 0 | cam 92.0Hz | det 27.9Hz | stereo 15.7ms | vision 20.2ms
```

| field | meaning |
|---|---|
| `target` | where the sound is being placed — **this is the one that moves** |
| `no target` | nothing detected. With the motion detector, nothing is moving |
| `blk` | current block time; must stay under `block_size / sample_rate` |
| `xrun` | dropouts. **Must stay 0** |
| `cam`, `det` | camera and detector rates |
| `vision` | ms per vision frame |
| `age` | how stale the target is |

**`live` is silent until something moves.** The detector is `motion` (MOG2), so a
stationary scene produces no target and silence is correct, not a fault. Wave a
hand about a metre away, and give MOG2 a few seconds to settle after the scene
changes.

**The status line is missing entirely** — `live` with `--render-to-wav` returns
before the reporter starts, and `noise` uses a different reporter. Use `live`
without `--render-to-wav`.

---

### E. Development notes

#### E1. `--render-to-wav` with `live` produced silence

The render loop ran flat out, finishing six seconds of audio in a fraction of a
second, so the vision thread never published a target and the file was silent by
construction. `--realtime` now paces the loop, and the banner says which mode you
are in. Without `--realtime`, the output is silence and always was.

#### E2. `run.py noise` was silent

The graph is silent while the target slot holds no valid state — correct for
`live`, where silence means "no object". But `cmd_noise` has no vision, so nothing
ever published and stage 1 output silence forever. It now publishes a stationary
target. Expect `pointer=live` in the status line.

#### E3. Editing a repeated string hits the wrong place

`realtime=args.realtime)` appears in three different subcommands in `run.py`. A
plain string replace of the first occurrence landed in `cmd_simulate` instead of
`cmd_live`, so `--no-audio` parsed, did nothing, and broke a command nobody was
using. **Scope edits to the enclosing function** and verify the constructed
command rather than assuming the code says what you meant.

#### E4. The benchmark divided by five while running on the target

`cpu_scale` defaulted to 5.0 — "this machine is five times faster than the
deployment target". On `aarch64` it **is** the target, so a real 82.8 fps was
reported as 16.5 and stamped "below target". It now detects the architecture and
applies no scaling.

It also ignored `camera.rectify.resize_scale`, so the "as configured" row
benchmarked 640×480 for a config that runs at 320×240. Both fixed. Measured on the
Pi 5 with the current config: **82.8 fps** against a 20 fps target.

#### E5. Quality metadata was discarded on load

The writer groups RMS, view count and board geometry under `quality` and `board`
sections; the loader read them from the top level. A loaded calibration therefore
always reported `stereo RMS 0.000 px over 0 views`, which also **disabled the
high-reprojection-error warning**, since that compares `stereo_rms_px` against a
threshold. Fixed to read both spellings.

#### E6. OpenCV 5 API changes

Three, all found the hard way. None are obvious from the error text.

| what | OpenCV 4 | OpenCV 5 | symptom |
|---|---|---|---|
| `findChessboardCorners` corners | `(N,1,2)` | `(N,2)` | `IndexError` at `corners[:, 0, 0]` on a *successful* detection |
| `stereoRectify` translation | `(3,)` accepted | needs `(3,1)` | `gemm` assertion `a_size.width == len`, naming neither the argument nor the shape |
| HOG people detector | present | removed | `AttributeError`; `available_backends()` now probes instead of assuming |

The second is the nastiest: it fails at `Rectifier` construction, so `live`,
`validate-calibration` and the whole runtime fail on a calibration that is
perfectly good.

#### E7. Every camera path must go through the factory

`calibration.py`, `rectification.py` and `mount_calibration.py` each built
`StereoCameraPair` directly at one point, which silently broke single-device
stereo. They now all call `open_stereo_camera()`. If you add a camera path, use
the factory.

---

### F. General

**"HRTF spatialization disabled"** — the SOFA file is missing or unreadable. Run
`python run.py check-hrtf`.

**Sound is mirrored (left comes from the right)** — should be impossible: the HRTF
loader converts directions from the dataset's own declared frame, and
`tools/check_hrtf.py` asserts the mapping against measured interaural differences.
If it happens, run `check-hrtf` and read which convention it detected.

**Everything is rotated by a constant angle** — the mounting transform is
uncalibrated. Run `python run.py calibrate-mount`. On this build it reports all
zeros, which assumes the module sits exactly level with the ears.

**Everything sounds distant / the near limit is wrong** — `num_disparities` is too
small for the depth you need. See
[the disparity range](#the-disparity-range-sets-your-usable-depth-window).

**Target switches too often** — raise `vision.selection.switch_stability_s`, or
lower `hysteresis_ratio`. Check the rejected-switch count in the diagnostics.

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
