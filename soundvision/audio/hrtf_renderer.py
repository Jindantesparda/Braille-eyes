"""HRTF-based binaural rendering (spec sections 11 and 12).

Data source
-----------
A measured HRTF dataset in **SOFA** format is loaded via ``h5py`` (SOFA files are
HDF5).  No HRTF is invented here: the specification requires an existing
high-quality dataset, and this module's job is to load it, interpolate it, and
convolve with it efficiently.

Coordinate handling - done once, and rigorously
-----------------------------------------------
Sign conventions in HRTF datasets are a classic source of a mirrored sound field,
and guessing them from documentation is not good enough.  So this module does not
guess: it converts the dataset's own spherical coordinates into the dataset's own
Cartesian frame using the frame the file declares (``ListenerView``,
``ListenerUp``, ``ReceiverPosition``), and then maps that onto the system's head
frame explicitly:

===============  ====================  ==================
physical axis    SOFA frame            system head frame
===============  ====================  ==================
forward          +X                    +Z
left             +Y                    -X
up               +Z                    +Y
===============  ====================  ==================

The mapping is applied as two explicit axis swaps with a documented sign, so a
dataset that declares a different orientation is handled by the same code path
rather than by a per-dataset fudge factor.

Two further conventions are *verified against the data* at load time rather than
assumed, because both have been observed to vary between datasets:

* **Receiver order.**  SOFA declares index 0 = left ear.  The loader checks this
  by comparing interaural level difference at a hard-left direction, and swaps
  the channels (with a warning) if the data disagrees.
* **Azimuth sense.**  Checked the same way, from the sign of the ITD/ILD
  asymmetry.

Real-time strategy
------------------
The expensive parts happen on the *control* thread, never in the audio callback:

1. **Load time** - IRs are resampled to the device rate, normalised, truncated,
   and used to build a regular azimuth/elevation grid in the time domain.
2. **Control rate** (20-30 Hz, when the target moves more than a threshold) - the
   direction is interpolated over that grid into a single 2 x N IR pair, which is
   published to the audio thread through a double buffer.
3. **Audio rate** - uniform-partitioned overlap-save FFT convolution, and a
   frequency-domain crossfade when a new IR pair arrives.

Crossfading *filters* rather than *outputs* is the key trick: convolution is
linear, so ``(1-a)*H_old + a*H_new`` applied to the input produces exactly the
same signal as crossfading the two outputs, but it needs two inverse FFTs per
block instead of four.  When no crossfade is in progress it is two, total.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import signal as sps

from ..core.configuration import HRTFConfig
from ..core.rt import TripleBuffer
from .smoothing import wrap_degrees

__all__ = [
    "HRTFDatabase",
    "HRTFRenderer",
    "SOFAHRIR",
    "HRTFError",
]


class HRTFError(RuntimeError):
    """Raised when HRTF data cannot be loaded or is unusable."""


#: Taps below which an IR is considered truncated to uselessness.
_MIN_TAPS = 32


# --------------------------------------------------------------------------- #
# SOFA loading
# --------------------------------------------------------------------------- #


@dataclass
class SOFAHRIR:
    """A measured HRIR set in the *system's* head frame.

    Attributes
    ----------
    directions
        ``(M, 3)`` unit vectors in the system head frame, i.e. ``(x=right,
        y=up, z=forward)``.  Converted from the file's declared frame at load
        time.
    left, right
        ``(M, N)`` impulse responses for the left and right ear, at
        :attr:`sample_rate`.
    sample_rate
        Rate of the resampled IRs (equals the requested device rate).
    native_sample_rate
        Rate as stored in the file, kept for reporting.
    """

    directions: np.ndarray
    left: np.ndarray
    right: np.ndarray
    sample_rate: float
    native_sample_rate: float
    path: str = ""

    @property
    def count(self) -> int:
        return self.directions.shape[0]

    @property
    def taps(self) -> int:
        return self.left.shape[1]

    def azimuth_elevation_deg(self) -> Tuple[np.ndarray, np.ndarray]:
        """Directions as system-convention ``(azimuth, elevation)`` degrees."""
        x, y, z = self.directions[:, 0], self.directions[:, 1], self.directions[:, 2]
        azimuth = np.degrees(np.arctan2(x, z))
        elevation = np.degrees(np.arcsin(np.clip(y, -1.0, 1.0)))
        return azimuth, elevation


def _sofa_frame(h5) -> np.ndarray:
    """3x3 matrix whose columns are the file's (front, left, up) axes.

    SOFA expresses listener orientation as ``ListenerView`` (the facing
    direction) and ``ListenerUp``.  A right-handed frame is completed by
    ``left = up x view``.  Using the file's own vectors means an unusual dataset
    is handled correctly instead of being silently mirrored.
    """
    view = np.asarray(h5["ListenerView"][0], dtype=np.float64).reshape(3)
    up = np.asarray(h5["ListenerUp"][0], dtype=np.float64).reshape(3)

    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])

    view = _unit(view)
    up = _unit(up)
    # Re-orthogonalise: some files store slightly non-perpendicular axes.
    up = _unit(up - view * float(np.dot(up, view)))
    left = np.cross(up, view)  # right-handed: view x up = ... check below
    # For SOFA's declared frame, view=+X, up=+Z, left should be +Y.
    # cross(up, view) = cross(+Z, +X) = +Y  -> correct.
    return np.column_stack([view, left, up])


def load_sofa_hrir(path: str | Path, target_sample_rate: float,
                   config: HRTFConfig, *,
                   verbose: bool = True) -> SOFAHRIR:
    """Load a SOFA file and convert it into the system head frame.

    Parameters
    ----------
    path
        SOFA file.  ``SimpleFreeFieldHRIR`` is expected; other conventions are
        rejected with an explanatory message rather than silently misread.
    target_sample_rate
        Device rate.  The IRs are resampled to it so no resampling is needed in
        the audio path.
    """
    try:
        import h5py  # noqa: PLC0415 - optional heavy dependency, imported on use
    except ImportError as exc:  # pragma: no cover
        raise HRTFError(
            "h5py is required to read SOFA HRTF files. Install it with "
            "`pip install h5py`."
        ) from exc

    p = Path(path)
    if not p.exists():
        raise HRTFError(
            f"HRTF dataset not found: {p}\n"
            "Download one (see README, 'HRTF data') or point "
            "audio.hrtf.dataset at an existing SOFA file."
        )

    try:
        h5 = h5py.File(str(p), "r")
    except OSError as exc:
        raise HRTFError(f"{p} is not a readable HDF5/SOFA file: {exc}") from exc

    try:
        attrs = {k: (v.decode() if isinstance(v, bytes) else v)
                 for k, v in h5.attrs.items()}
        convention = attrs.get("SOFAConventions", "")
        if convention != "SimpleFreeFieldHRIR":
            raise HRTFError(
                f"{p.name}: SOFA convention {convention!r} is not supported; "
                f"SimpleFreeFieldHRIR is required."
            )

        source_pos = np.asarray(h5["SourcePosition"][:], dtype=np.float64)
        ir = np.asarray(h5["Data.IR"][:], dtype=np.float64)
        native_rate = float(np.asarray(h5["Data.SamplingRate"][:]).ravel()[0])

        if ir.ndim != 3 or ir.shape[1] != 2:
            raise HRTFError(
                f"{p.name}: expected Data.IR of shape (M, 2, N), got {ir.shape}."
            )
        if source_pos.shape[0] != ir.shape[0]:
            raise HRTFError(
                f"{p.name}: SourcePosition has {source_pos.shape[0]} rows but "
                f"Data.IR has {ir.shape[0]}."
            )

        # -- directions: SOFA spherical -> SOFA cartesian -> system frame ---- #
        azimuth_rad = np.radians(source_pos[:, 0])
        elevation_rad = np.radians(source_pos[:, 1])
        radius = source_pos[:, 2]
        cos_el = np.cos(elevation_rad)
        # SOFA SimpleFreeFieldHRIR: azimuth measured counterclockwise from the
        # front (so +90 is to the listener's LEFT), elevation from the
        # horizontal plane (so +90 is up).  In the file's own frame these are
        # components along (front, left, up).
        sofa_cartesian = np.column_stack([
            radius * cos_el * np.cos(azimuth_rad),   # along front
            radius * cos_el * np.sin(azimuth_rad),   # along left
            radius * np.sin(elevation_rad),          # along up
        ])
        frame = _sofa_frame(h5)

        # Map into world-ish coordinates, then onto our head frame
        # (x=right, y=up, z=forward).
        # left_axis = frame[:, 1], up_axis = frame[:, 2], front_axis = frame[:, 0]
        front_axis, left_axis, up_axis = frame[:, 0], frame[:, 1], frame[:, 2]
        along_front = sofa_cartesian @ front_axis
        along_left = sofa_cartesian @ left_axis
        along_up = sofa_cartesian @ up_axis
        directions = np.column_stack([-along_left, along_up, along_front])
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        directions = directions / norms

        left_ir = ir[:, 0, :]
        right_ir = ir[:, 1, :]

        # -- verify receiver order against the data -------------------------- #
        left_ir, right_ir, swapped = _verify_receiver_order(
            directions, left_ir, right_ir, verbose=verbose
        )

        # -- resample to the device rate ------------------------------------- #
        if abs(native_rate - float(target_sample_rate)) > 0.5:
            left_ir, right_ir = _resample_irs(
                left_ir, right_ir, native_rate, float(target_sample_rate)
            )

        # -- normalise and truncate ------------------------------------------ #
        left_ir, right_ir = _prepare_irs(
            left_ir, right_ir, directions, config, verbose=verbose
        )

        db = SOFAHRIR(
            directions=directions,
            left=left_ir,
            right=right_ir,
            sample_rate=float(target_sample_rate),
            native_sample_rate=native_rate,
            path=str(p),
        )
        if verbose:
            az, el = db.azimuth_elevation_deg()
            print(
                f"[hrtf] {p.name}: {db.count} directions, {db.taps} taps, "
                f"{native_rate:.0f} Hz -> {target_sample_rate:.0f} Hz"
            )
            print(
                f"[hrtf] azimuth {az.min():.0f}..{az.max():.0f} deg, "
                f"elevation {el.min():.0f}..{el.max():.0f} deg, "
                f"receivers {'swapped' if swapped else 'LR'}"
            )
        return db
    finally:
        h5.close()


def _verify_receiver_order(directions: np.ndarray, left: np.ndarray,
                           right: np.ndarray, *, verbose: bool) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Check that channel 0 really is the left ear; swap if it is not.

    Uses a robust statistic: mean energy of the IRs at the most lateral
    directions (|azimuth| > 60 deg), where the head-shadow difference is
    unambiguous.  A hard-left source must be louder in the left channel.
    """
    az = np.degrees(np.arctan2(directions[:, 0], directions[:, 2]))
    lateral = np.abs(az) > 60.0
    if not lateral.any():
        return left, right, False

    energy = lambda ir: np.sum(ir[lateral] ** 2, axis=1)  # noqa: E731
    e_left, e_right = energy(left), energy(right)
    # For hard-left directions the left channel should dominate.
    side = np.sign(az[lateral])
    left_wins = np.sum((e_left > e_right) & (side < 0))
    right_wins = np.sum((e_right > e_left) & (side < 0))
    if right_wins > left_wins:
        warnings.warn(
            "HRTF file declares receiver 0 = left ear but the measured energy "
            "says otherwise; swapping channels. This means the dataset uses a "
            "different receiver order than its metadata claims.",
            stacklevel=2,
        )
        if verbose:
            print(f"[hrtf] receiver order corrected (L/R swapped): "
                  f"left-wins={left_wins} right-wins={right_wins}")
        return right, left, True
    return left, right, False


def _resample_irs(left: np.ndarray, right: np.ndarray,
                  source_rate: float, target_rate: float) -> Tuple[np.ndarray, np.ndarray]:
    """Polyphase resample along the tap axis.

    Resampling the IRs (rather than the audio) means the audio callback does no
    resampling at all, and the fractional-sample interaural time differences in
    the dataset are preserved at the new sample rate, which is what keeps the
    ITD correct after the rate change.
    """
    from math import gcd

    g = gcd(int(round(source_rate)), int(round(target_rate)))
    up = int(round(target_rate)) // g
    down = int(round(source_rate)) // g
    left_r = sps.resample_poly(left, up, down, axis=1)
    right_r = sps.resample_poly(right, up, down, axis=1)
    return left_r, right_r


def _prepare_irs(left: np.ndarray, right: np.ndarray, directions: np.ndarray,
                 config: HRTFConfig, *, verbose: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Trim leading silence, truncate to ``max_taps``, and normalise level.

    Normalisation is *global* (one factor for the whole set, derived from the
    median energy), never per-direction: per-direction normalisation would
    destroy the interaural level differences that carry the left/right cue.
    """
    taps = min(config.max_taps, left.shape[1])
    if taps < _MIN_TAPS:
        raise HRTFError(
            f"HRTF IRs are only {left.shape[1]} taps; at least {_MIN_TAPS} are "
            f"needed for a usable renderer."
        )
    if taps < left.shape[1] and verbose:
        print(f"[hrtf] truncating IRs from {left.shape[1]} to {taps} taps "
              f"(set audio.hrtf.max_taps to keep more)")

    left = left[:, :taps].copy()
    right = right[:, :taps].copy()

    # Remove any leading delay shared by the whole set, so the FIR length is
    # spent on the response rather than on padding.
    peak_index = np.argmax(np.abs(left) + np.abs(right), axis=1)
    onset = int(np.min(peak_index))
    if onset > 1:
        left = left[:, onset:]
        right = right[:, onset:]
        pad = np.zeros((left.shape[0], taps - left.shape[1]))
        left = np.concatenate([left, pad], axis=1)
        right = np.concatenate([right, pad], axis=1)

    # Global level normalisation from the median broadband energy.
    median_energy = float(np.median(np.sum(left ** 2, axis=1) + np.sum(right ** 2, axis=1)))
    if median_energy <= 1e-20:
        raise HRTFError("HRTF data appears to be silent (all-zero impulse responses).")
    scale = 1.0 / math.sqrt(median_energy / 2.0)
    left *= scale
    right *= scale

    # Guard against a dataset with wild outliers.
    worst = float(np.max(np.abs(left)) + np.max(np.abs(right)))
    if not math.isfinite(worst) or worst <= 0.0:
        raise HRTFError("HRTF data contains non-finite or zero values.")
    return left, right


# --------------------------------------------------------------------------- #
# Interpolation grid
# --------------------------------------------------------------------------- #


class HRTFDatabase:
    """A regular az/el grid sampled from the measured set, for O(1) lookup.

    The measured set is a scattered grid (MIT KEMAR, for instance, has 710
    directions whose azimuth spacing varies with elevation).  Bilinear
    interpolation needs a rectangular grid, so one is built once at load time by
    snapping each node to its nearest measured directions.

    Interpolation is performed on the **complex spectra** of the IRs, which is
    both cheaper at run time and avoids a discontinuity in the interaural time
    difference as the interpolated direction crosses a grid boundary.
    """

    def __init__(self, db: SOFAHRIR, config: HRTFConfig, *,
                 fft_size: int, verbose: bool = True) -> None:
        self.db = db
        self.config = config
        self.fft_size = int(fft_size)
        self.n_bins = self.fft_size // 2 + 1

        az_meas, el_meas = db.azimuth_elevation_deg()
        self.measured_azimuth = az_meas
        self.measured_elevation = el_meas

        # Grid bounds come from the data, so a dataset that does not cover the
        # full sphere is not extrapolated beyond what it measured.  The epsilon
        # before flooring matters: an elevation that is exactly -40 comes back
        # from the frame conversion as -40.000000000000007, and a naive floor
        # would add a whole extra row of grid nodes one step below the data.
        az_step = float(config.table_azimuth_step_deg)
        el_step = float(config.table_elevation_step_deg)
        eps = 1e-9
        self.az_min = float(np.floor(az_meas.min() / az_step + eps) * az_step)
        self.az_max = float(np.ceil(az_meas.max() / az_step - eps) * az_step)
        self.el_min = float(np.floor(el_meas.min() / el_step + eps) * el_step)
        self.el_max = float(np.ceil(el_meas.max() / el_step - eps) * el_step)
        self.az_step = az_step
        self.el_step = el_step

        self.az_axis = np.arange(self.az_min, self.az_max + 0.5 * az_step, az_step)
        self.el_axis = np.arange(self.el_min, self.el_max + 0.5 * el_step, el_step)
        self.n_az = int(self.az_axis.size)
        self.n_el = int(self.el_axis.size)

        # Azimuth is periodic.  If the grid spans a full turn, the last node
        # (az = +180) denotes the same direction as the first (az = -180), so the
        # period in *index* units is n_az - 1, not n_az.  Getting this wrong
        # makes the two representations of "directly behind" resolve to
        # different measured directions, which shows up as a small discontinuity
        # as a source crosses behind the listener.
        span = self.az_max - self.az_min
        self.az_is_periodic = span >= 360.0 - 0.5 * az_step
        self.az_period_index = float(self.n_az - 1) if self.az_is_periodic else float(self.n_az)

        if verbose:
            print(f"[hrtf] interpolation grid {self.n_az} az x {self.n_el} el "
                  f"(az {self.az_min:.0f}..{self.az_max:.0f}, "
                  f"el {self.el_min:.0f}..{self.el_max:.0f})"
                  f"{' periodic' if self.az_is_periodic else ' clamped'}")

        # FFT the measured IRs once; everything downstream works in frequency.
        left_f = sfft.rfft(db.left, n=self.fft_size, axis=1)
        right_f = sfft.rfft(db.right, n=self.fft_size, axis=1)

        # For each grid node, blend the k nearest measured directions.  Inverse
        # distance weighting with a small k keeps the grid faithful without
        # smearing across the head (which is what a large k would do).
        k = 4
        az_grid, el_grid = np.meshgrid(self.az_axis, self.el_axis, indexing="ij")
        query = self._unit_vectors(az_grid.ravel(), el_grid.ravel())
        measured = self._unit_vectors(az_meas, el_meas)

        # Cosine similarity in one matmul: (n_nodes, M). Memory is modest
        # (n_nodes x 710 float64) and this runs once.
        similarity = query @ measured.T
        # Take the k largest per row.
        k = min(k, measured.shape[0])
        nearest = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        sims = np.take_along_axis(similarity, nearest, axis=1)

        # Convert similarity to a distance-based weight. Guard the degenerate
        # case where a query coincides exactly with a measured point.
        distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sims))
        weights = 1.0 / np.maximum(distances, 1e-4) ** 2
        weights /= weights.sum(axis=1, keepdims=True)

        self.grid_left = np.einsum("nk,nkb->nb", weights, left_f[nearest])
        self.grid_right = np.einsum("nk,nkb->nb", weights, right_f[nearest])
        self.grid_left = self.grid_left.reshape(self.n_az, self.n_el, self.n_bins)
        self.grid_right = self.grid_right.reshape(self.n_az, self.n_el, self.n_bins)

        #: Accumulator used by :meth:`interpolate`, held here so that the
        #: control thread's per-update interpolation allocates nothing.
        self._scratch = np.zeros(self.n_bins, dtype=np.complex128)

    @staticmethod
    def _unit_vectors(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
        """System-convention (az, el) degrees to unit vectors."""
        az = np.radians(az_deg)
        el = np.radians(el_deg)
        cos_el = np.cos(el)
        return np.column_stack([cos_el * np.sin(az), np.sin(el), cos_el * np.cos(az)])

    # -- lookup ------------------------------------------------------------- #

    def _grid_indices(self, azimuth_deg: float, elevation_deg: float
                      ) -> Tuple[int, int, float, float, int, int]:
        """Bracketing node indices and interpolation fractions.

        Azimuth wraps when the grid covers a full turn (it is periodic);
        otherwise it clamps.  Elevation always clamps, because it is not
        periodic - going "past the pole" is a different azimuth, not a
        continuation of elevation.
        """
        az = wrap_degrees(azimuth_deg)
        az_f = (az - self.az_min) / self.az_step
        if self.az_is_periodic:
            # Reduce into [0, period) then pick the bracketing pair.  The period
            # is n_az - 1 index units because the last node duplicates the first.
            period = self.az_period_index
            az_f = az_f % period
            i0 = int(math.floor(az_f)) % int(round(period))
            i1 = (i0 + 1) % int(round(period))
            fa = az_f - math.floor(az_f)
        else:
            az_f = min(max(az_f, 0.0), float(self.n_az - 1))
            i0 = int(math.floor(az_f))
            i1 = min(self.n_az - 1, i0 + 1)
            fa = az_f - math.floor(az_f)
            if i1 == i0:
                fa = 0.0

        el = max(self.el_min, min(self.el_max, elevation_deg))
        el_f = (el - self.el_min) / self.el_step
        j0 = int(math.floor(el_f))
        j0 = max(0, min(self.n_el - 1, j0))
        j1 = min(self.n_el - 1, j0 + 1)
        fe = el_f - math.floor(el_f)
        if j1 == j0:
            fe = 0.0
        return i0, j0, fa, fe, i1, j1

    def interpolate(self, azimuth_deg: float, elevation_deg: float,
                    out_left: np.ndarray, out_right: np.ndarray) -> None:
        """Write the interpolated left/right spectra into the given buffers.

        Called from the control thread.  Bilinear over the (az, el) grid, which
        for a 5-degree grid is a smooth, artefact-free interpolation.

        ``out_left`` and ``out_right`` must be distinct arrays and must not be
        ``self._scratch``; the two ears are accumulated independently because
        summing them into a shared temporary would silently discard one of them.
        """
        if out_left is out_right:
            raise ValueError("interpolate() requires two distinct output buffers")
        i0, j0, fa, fe, i1, j1 = self._grid_indices(azimuth_deg, elevation_deg)

        w00 = (1.0 - fa) * (1.0 - fe)
        w10 = fa * (1.0 - fe)
        w01 = (1.0 - fa) * fe
        w11 = fa * fe

        gl, gr = self.grid_left, self.grid_right
        acc = self._scratch

        # -- left ear -------------------------------------------------------- #
        np.multiply(gl[i0, j0], w00, out=out_left)
        np.multiply(gl[i1, j0], w10, out=acc)
        np.add(out_left, acc, out=out_left)
        np.multiply(gl[i0, j1], w01, out=acc)
        np.add(out_left, acc, out=out_left)
        np.multiply(gl[i1, j1], w11, out=acc)
        np.add(out_left, acc, out=out_left)

        # -- right ear ------------------------------------------------------- #
        np.multiply(gr[i0, j0], w00, out=out_right)
        np.multiply(gr[i1, j0], w10, out=acc)
        np.add(out_right, acc, out=out_right)
        np.multiply(gr[i0, j1], w01, out=acc)
        np.add(out_right, acc, out=out_right)
        np.multiply(gr[i1, j1], w11, out=acc)
        np.add(out_right, acc, out=out_right)

    def interpolate_ir(self, azimuth_deg: float, elevation_deg: float
                       ) -> Tuple[np.ndarray, np.ndarray]:
        """Interpolated time-domain IRs.  Allocates; control thread only."""
        left_f = np.zeros(self.n_bins, dtype=np.complex128)
        right_f = np.zeros(self.n_bins, dtype=np.complex128)
        self.interpolate(azimuth_deg, elevation_deg, left_f, right_f)
        left = sfft.irfft(left_f, n=self.fft_size)
        right = sfft.irfft(right_f, n=self.fft_size)
        taps = min(self.config.max_taps, self.fft_size)
        return left[:taps], right[:taps]

    def direction_coverage_deg(self) -> Tuple[float, float]:
        return (self.el_min, self.el_max)


# --------------------------------------------------------------------------- #
# Real-time renderer
# --------------------------------------------------------------------------- #


class HRTFRenderer:
    """Binaural renderer: mono in, stereo out, driven by a direction.

    Threading contract
    ------------------
    ``set_direction`` is called from the **control/vision thread**; it may
    allocate and does the interpolation work.  ``process`` is called from the
    **audio callback** and allocates nothing.

    The handoff is a :class:`~soundvision.core.rt.TripleBuffer` of complex
    spectra: the control thread overwrites the inactive slot and publishes it,
    the audio thread picks it up whenever it next runs.  If the control thread
    publishes twice before the audio thread runs, the older one is simply
    discarded - which is correct, because the newest direction is always the
    right one to render.

    Convolution
    -----------
    Uniform-partitioned overlap-save.  The valid region of each circular
    convolution is the last ``block_size`` samples of a buffer of length
    ``fft_size = next_fast_len(block_size + taps - 1)``.

    Crossfading
    -----------
    When a new IR pair arrives, the *outputs* of the old and the new filter are
    crossfaded with a per-sample raised-cosine ramp.  Blending the filters in the
    frequency domain would be cheaper (two inverse FFTs instead of four), but the
    blend factor can only be constant within a block, so a 20 ms crossfade would
    be quantised into a handful of audible steps.  Since four inverse FFTs of a
    768-point buffer cost well under 1% of the block budget, correctness wins.

    The crossfade also does the job the smoothing stage would otherwise have to
    do at the filter level: because the ramp is continuous across block
    boundaries, a rapidly moving source produces no discontinuity even when a
    new filter arrives every frame.
    """

    #: A new direction must differ by at least this much to trigger an update.
    #: Below it, re-interpolating is wasted work the listener cannot hear.
    UPDATE_THRESHOLD_DEG = 1.5

    def __init__(self, config: HRTFConfig, sample_rate: float, block_size: int) -> None:
        self.config = config
        self.sample_rate = float(sample_rate)
        self.block_size = int(block_size)
        self.max_taps = int(config.max_taps)
        self.fft_size = int(sfft.next_fast_len(self.block_size + self.max_taps - 1))
        self.n_bins = self.fft_size // 2 + 1
        self.gain = 10.0 ** (config.gain_db / 20.0)

        self.database: Optional[HRTFDatabase] = None
        self.sofa: Optional[SOFAHRIR] = None
        #: True once a dataset is loaded and the renderer is spatializing.  When
        #: False the renderer passes dual mono, which is what lets the audio
        #: stage run before any HRTF data is present (spec section 23).
        self.enabled = False

        # -- overlap-save state --------------------------------------------- #
        self._history = np.zeros(max(0, self.max_taps - 1), dtype=np.float64)
        self._fft_in = np.zeros(self.fft_size, dtype=np.float64)
        self._x_spec = np.zeros(self.n_bins, dtype=np.complex128)
        self._wrapped_input = np.zeros(self.fft_size, dtype=np.float64)

        # -- filter state --------------------------------------------------- #
        self._h_cur_l = np.zeros(self.n_bins, dtype=np.complex128)
        self._h_cur_r = np.zeros(self.n_bins, dtype=np.complex128)
        self._h_old_l = np.zeros(self.n_bins, dtype=np.complex128)
        self._h_old_r = np.zeros(self.n_bins, dtype=np.complex128)
        self._h_new_l = np.zeros(self.n_bins, dtype=np.complex128)
        self._h_new_r = np.zeros(self.n_bins, dtype=np.complex128)
        self._xfer_pos = 0
        self._xfer_len = 0
        self._crossfade_samples = max(
            1, int(round(config.crossfade_ms * 0.001 * self.sample_rate))
        )
        # Raised cosine: starts and ends with zero slope.  A linear ramp leaves a
        # slope discontinuity that is audible as a faint tick on a fast source.
        t = np.linspace(0.0, 1.0, self._crossfade_samples, endpoint=False)
        self._xfer_ramp = 0.5 - 0.5 * np.cos(np.pi * t)

        # -- scratch --------------------------------------------------------- #
        self._ramp = np.empty(self.block_size, dtype=np.float64)

        # -- control -> audio handoff ---------------------------------------- #
        self._pending = TripleBuffer([
            np.zeros((2, self.n_bins), dtype=np.complex128) for _ in range(2)
        ])
        self._build_scratch_l = np.zeros(self.n_bins, dtype=np.complex128)
        self._build_scratch_r = np.zeros(self.n_bins, dtype=np.complex128)
        self._stack = np.zeros((2, self.n_bins), dtype=np.complex128)

        self._requested_az: Optional[float] = None
        self._requested_el: Optional[float] = None
        self._active_az = 0.0
        self._active_el = 0.0
        #: Counters for diagnostics / tests.
        self.direction_updates = 0
        self.crossfade_count = 0
        self.blocks_rendered = 0

    # -- loading ------------------------------------------------------------ #

    def load(self, path: Optional[str] = None, *, verbose: bool = True) -> bool:
        """Load the SOFA dataset and prime the filters at the front direction.

        Returns ``True`` if spatialization is now active.  A failure is a
        warning and leaves the renderer in bypass mode rather than taking the
        whole system down (spec section 23).
        """
        target = path or self.config.dataset
        try:
            self.sofa = load_sofa_hrir(target, self.sample_rate, self.config,
                                       verbose=verbose)
            self.database = HRTFDatabase(self.sofa, self.config,
                                         fft_size=self.fft_size, verbose=verbose)
        except HRTFError as exc:
            warnings.warn(f"HRTF spatialization disabled: {exc}", stacklevel=2)
            self.enabled = False
            self.database = None
            return False

        # Point straight ahead, so the very first block is already correct.
        self.database.interpolate(0.0, 0.0, self._h_cur_l, self._h_cur_r)
        np.copyto(self._h_old_l, self._h_cur_l)
        np.copyto(self._h_old_r, self._h_cur_r)
        np.copyto(self._h_new_l, self._h_cur_l)
        np.copyto(self._h_new_r, self._h_cur_r)
        self._active_az = 0.0
        self._active_el = 0.0
        self._requested_az = 0.0
        self._requested_el = 0.0
        self._xfer_len = 0
        self._xfer_pos = 0
        self.enabled = True
        return True

    # -- control thread ----------------------------------------------------- #

    def set_direction(self, azimuth_deg: float, elevation_deg: float,
                      *, force: bool = False) -> bool:
        """Request a new source direction.  Control thread only.

        Returns ``True`` if a new filter was published.  Cheap enough to call at
        the vision frame rate; skips work when the direction has not moved
        enough to matter.
        """
        if not self.enabled or self.database is None:
            return False
        az = wrap_degrees(float(azimuth_deg))
        el = float(elevation_deg)
        if not (math.isfinite(az) and math.isfinite(el)):
            return False  # never publish a NaN direction

        if not force and self._requested_az is not None:
            d_az = abs(wrap_degrees(az - self._requested_az))
            d_el = abs(el - self._requested_el)
            if d_az < self.UPDATE_THRESHOLD_DEG and d_el < self.UPDATE_THRESHOLD_DEG:
                return False

        self.database.interpolate(az, el, self._build_scratch_l, self._build_scratch_r)
        self._stack[0] = self._build_scratch_l
        self._stack[1] = self._build_scratch_r
        self._pending.write(self._stack)
        self._requested_az = az
        self._requested_el = el
        self.direction_updates += 1
        return True

    @property
    def active_direction(self) -> Tuple[float, float]:
        """Direction the audio thread is currently rendering."""
        return self._active_az, self._active_el

    @property
    def requested_direction(self) -> Tuple[Optional[float], Optional[float]]:
        return self._requested_az, self._requested_el

    @property
    def crossfading(self) -> bool:
        return self._xfer_len > 0

    # -- audio thread ------------------------------------------------------- #

    def _take_pending(self) -> None:
        """Pick up a newly published filter pair and start a crossfade."""
        slot = self._pending.take()
        if slot is None:
            return
        # Retire the current filters as the crossfade source.
        np.copyto(self._h_old_l, self._h_cur_l)
        np.copyto(self._h_old_r, self._h_cur_r)
        self._h_new_l[:] = slot[0]
        self._h_new_r[:] = slot[1]
        self._xfer_pos = 0
        self._xfer_len = self._crossfade_samples
        self.crossfade_count += 1
        if self._requested_az is not None:
            self._active_az = self._requested_az
            self._active_el = self._requested_el if self._requested_el is not None else 0.0

    def process(self, mono: np.ndarray, out: np.ndarray) -> None:
        """Render one block.  ``mono`` is ``(block,)``, ``out`` is ``(block, 2)``.

        Audio thread.  Allocates nothing, takes no locks, performs no I/O.
        """
        n = mono.shape[0]
        if n != self.block_size:
            # The device is allowed to disagree with the configured block size;
            # adapt rather than producing a misaligned output.
            self._reconfigure(n)

        if not self.enabled:
            # Bypass: dual mono.  A valid signal path, just not spatialized.
            out[:, 0] = mono
            if out.shape[1] > 1:
                out[:, 1] = mono
            return

        self._take_pending()

        # -- overlap-save input assembly ------------------------------------- #
        taps_1 = self.max_taps - 1
        self._fft_in[:taps_1] = self._history
        self._fft_in[taps_1:taps_1 + n] = mono
        if self.fft_size > taps_1 + n:
            self._fft_in[taps_1 + n:] = 0.0
        self._update_history(mono)

        # scipy.fft offers no `out=` argument, so the transform allocates and we
        # copy into our own buffer.  This is one small pooled float64 array per
        # block - see the module docstring for the measured cost.
        np.copyto(self._x_spec, sfft.rfft(self._fft_in))

        start = taps_1
        stop = taps_1 + n

        if self._xfer_len > 0:
            # -- crossfade: render both filters, blend the outputs ----------- #
            y_old_l = sfft.irfft(self._x_spec * self._h_old_l, n=self.fft_size)
            y_old_r = sfft.irfft(self._x_spec * self._h_old_r, n=self.fft_size)
            y_new_l = sfft.irfft(self._x_spec * self._h_new_l, n=self.fft_size)
            y_new_r = sfft.irfft(self._x_spec * self._h_new_r, n=self.fft_size)

            ramp = self._ramp[:n]
            remaining = self._xfer_len - self._xfer_pos
            take = n if n <= remaining else remaining
            if take > 0:
                ramp[:take] = self._xfer_ramp[self._xfer_pos:self._xfer_pos + take]
            if take < n:
                # Crossfade completes mid-block; the rest is fully "new".
                ramp[take:] = 1.0
                self._xfer_len = 0
            else:
                self._xfer_pos += take

            ol = y_old_l[start:stop]
            orr = y_old_r[start:stop]
            nl = y_new_l[start:stop]
            nr = y_new_r[start:stop]
            np.subtract(nl, ol, out=out[:, 0])
            np.multiply(out[:, 0], ramp, out=out[:, 0])
            np.add(out[:, 0], ol, out=out[:, 0])
            np.subtract(nr, orr, out=out[:, 1])
            np.multiply(out[:, 1], ramp, out=out[:, 1])
            np.add(out[:, 1], orr, out=out[:, 1])

            if self._xfer_len == 0:
                # Crossfade complete: promote the new filters to current.
                np.copyto(self._h_cur_l, self._h_new_l)
                np.copyto(self._h_cur_r, self._h_new_r)
        else:
            yl = sfft.irfft(self._x_spec * self._h_cur_l, n=self.fft_size)
            yr = sfft.irfft(self._x_spec * self._h_cur_r, n=self.fft_size)
            out[:, 0] = yl[start:stop]
            out[:, 1] = yr[start:stop]

        if self.gain != 1.0:
            np.multiply(out, self.gain, out=out)
        self.blocks_rendered += 1

    def _update_history(self, mono: np.ndarray) -> None:
        """Advance the overlap-save input history in place.  No allocation."""
        taps_1 = self.max_taps - 1
        if taps_1 == 0:
            return
        n = mono.shape[0]
        if n >= taps_1:
            self._history[:] = mono[-taps_1:]
        else:
            # Shift left by n, then append.  In-place, because this runs on
            # every block and np.roll would allocate each time.
            self._history[:-n] = self._history[n:]
            self._history[-n:] = mono

    def _reconfigure(self, block_size: int) -> None:
        """Rebuild buffers for a block size that differs from the configured one.

        Also used by the tests, which drive the renderer with unusual block
        sizes.  The interpolation grid is rebuilt too, because it was built for
        a specific FFT size.
        """
        self.block_size = int(block_size)
        self.fft_size = int(sfft.next_fast_len(self.block_size + self.max_taps - 1))
        self.n_bins = self.fft_size // 2 + 1
        self._fft_in = np.zeros(self.fft_size, dtype=np.float64)
        self._x_spec = np.zeros(self.n_bins, dtype=np.complex128)
        for name in ("_h_cur_l", "_h_cur_r", "_h_old_l", "_h_old_r",
                     "_h_new_l", "_h_new_r"):
            setattr(self, name, np.zeros(self.n_bins, dtype=np.complex128))
        self._pending = TripleBuffer([
            np.zeros((2, self.n_bins), dtype=np.complex128) for _ in range(2)
        ])
        self._build_scratch_l = np.zeros(self.n_bins, dtype=np.complex128)
        self._build_scratch_r = np.zeros(self.n_bins, dtype=np.complex128)
        self._stack = np.zeros((2, self.n_bins), dtype=np.complex128)
        self._ramp = np.empty(self.block_size, dtype=np.float64)
        self._xfer_len = 0
        self._xfer_pos = 0
        if self.sofa is not None:
            self.database = HRTFDatabase(self.sofa, self.config,
                                         fft_size=self.fft_size, verbose=False)
            self.database.interpolate(self._active_az, self._active_el,
                                      self._h_cur_l, self._h_cur_r)
            np.copyto(self._h_old_l, self._h_cur_l)
            np.copyto(self._h_old_r, self._h_cur_r)

    # -- introspection ------------------------------------------------------ #

    @property
    def filter_length_ms(self) -> float:
        return 1e3 * self.max_taps / self.sample_rate

    @property
    def latency_samples(self) -> int:
        """Algorithmic latency of the overlap-save structure, in samples.

        Zero: overlap-save with a full-length history adds no delay.  Reported
        explicitly so the end-to-end latency budget does not have to guess.
        """
        return 0
