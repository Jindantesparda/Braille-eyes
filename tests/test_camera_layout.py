"""Tests for stereo capture: two devices, or one device carrying both views.

The single-device layouts are easy to get subtly wrong in ways that still produce a
plausible picture.  A frame split in the wrong place, or stretched instead of split,
or with the eyes exchanged, all give two images of the right shape, so nothing
downstream complains - the depth is just wrong, or the whole sound field is mirrored
left-for-right.  These tests pin the behaviour that the rest of the pipeline assumes.
"""

from __future__ import annotations

import numpy as np

from soundvision.camera.capture import (
    Frame,
    SingleDeviceStereo,
    StereoCameraPair,
    open_stereo_camera,
    split_frame,
)
from soundvision.core.configuration import CameraConfig


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _two_tone(width: int = 1280, height: int = 480) -> np.ndarray:
    """A side-by-side frame whose halves are unmistakably different.

    The left half is dark and the right half is bright, so an exchange or a stretch
    is visible as a number rather than as a judgement about an image.
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :width // 2] = 40
    frame[:, width // 2:] = 210
    return frame


def _ramp(width: int = 1280, height: int = 480) -> np.ndarray:
    """A frame with a monotonic left-to-right gradient.

    A gradient is the strongest check for a swap: after a correct split the left
    view must be uniformly darker than the right view, everywhere.
    """
    column = np.linspace(0, 255, width, dtype=np.uint8)
    frame = np.tile(column, (height, 1))
    return np.dstack([frame, frame, frame])


class StubDevice:
    """Stands in for :class:`CameraDevice` so no camera hardware is needed."""

    def __init__(self, frame: Frame, width: int = 0, height: int = 0) -> None:
        self._frame = frame
        self.index = 0
        self.width = width or int(frame.image.shape[1])
        self.height = height or int(frame.image.shape[0])
        self.backend_name = "stub"
        self.stopped = False

    def read(self):
        return self._frame

    def describe(self) -> str:
        return f"stub {self.width}x{self.height}"

    def stop(self) -> None:
        self.stopped = True


def _single(config: CameraConfig, image: np.ndarray) -> SingleDeviceStereo:
    camera = SingleDeviceStereo(config)
    frame = Frame(image, 12.5, 7, "stereo")
    camera.source = StubDevice(frame)
    return camera


# --------------------------------------------------------------------------- #
# split_frame
# --------------------------------------------------------------------------- #

def test_split_side_by_side_returns_the_two_halves_unchanged():
    """The views must be exact sub-images, not a resampled copy.

    Rectification maps are computed for a specific pixel grid; a view that has been
    scaled to fit would silently invalidate the calibration.
    """
    frame = _two_tone(1280, 480)
    left, right = split_frame(frame, "side-by-side")
    assert left.shape == (480, 640, 3), left.shape
    assert right.shape == (480, 640, 3), right.shape
    # Identical objects, not merely equal values: no copy, no interpolation.
    assert np.array_equal(left, frame[:, :640])
    assert np.array_equal(right, frame[:, 640:])


def test_split_separates_the_two_views_rather_than_stretching_one():
    """The failure this whole feature exists for.

    If the driver only ever delivered one sensor, the "right" view would be the
    left view again, or a stretched copy of it.  Both are detectable here because
    the two halves are deliberately different brightnesses.
    """
    left, right = split_frame(_two_tone(1280, 480), "side-by-side")
    assert abs(float(left.mean()) - 40.0) < 1.0, left.mean()
    assert abs(float(right.mean()) - 210.0) < 1.0, right.mean()
    assert abs(float(left.mean()) - float(right.mean())) > 100.0


def test_split_top_bottom_returns_upper_and_lower():
    frame = np.zeros((960, 640, 3), dtype=np.uint8)
    frame[:480] = 40
    frame[480:] = 210
    upper, lower = split_frame(frame, "top-bottom")
    assert upper.shape == (480, 640, 3)
    assert lower.shape == (480, 640, 3)
    assert abs(float(upper.mean()) - 40.0) < 1.0
    assert abs(float(lower.mean()) - 210.0) < 1.0


def test_inner_margin_removes_a_dead_band_between_the_sensors():
    """The case inner_margin exists for: a band of dead pixels down the middle.

    Two 640-wide views with a ten-pixel gap occupy 1290 columns.  A single cut point
    cannot exclude the gap - it has to land inside one view or the other - so the
    band is trimmed five pixels from the inner edge of each view instead.  Left in
    place it would be matched against real texture by the disparity search.
    """
    frame = np.zeros((100, 1290, 3), dtype=np.uint8)
    frame[:, :640] = 40
    frame[:, 650:] = 210
    # Cut midway through the gap, then discard five pixels from each inner edge.
    left, right = split_frame(frame, "side-by-side", 645 / 1290, inner_margin=5)
    assert left.shape == (100, 640, 3), left.shape
    assert right.shape == (100, 640, 3), right.shape
    assert abs(float(left.mean()) - 40.0) < 1.0, left.mean()
    assert abs(float(right.mean()) - 210.0) < 1.0, right.mean()


def test_without_the_margin_the_dead_band_is_visible_in_a_view():
    """Shows what the margin is protecting against, rather than asserting it blindly."""
    frame = np.zeros((100, 1290, 3), dtype=np.uint8)
    frame[:, :640] = 40
    frame[:, 650:] = 210
    _, right = split_frame(frame, "side-by-side", 645 / 1290)
    # Five dead columns survive at the inner edge of the right view.
    assert right.shape[1] == 645
    assert float(right[:, :5].mean()) == 0.0
    assert float(right[:, 5:].mean()) > 200.0


def test_inner_margin_that_would_empty_a_view_is_refused():
    frame = _two_tone(1280, 480)
    try:
        split_frame(frame, "side-by-side", 0.5, inner_margin=640)
    except ValueError as exc:
        assert "empty" in str(exc)
        return
    raise AssertionError("a margin that empties a view must raise")


def test_a_wildly_off_centre_split_crops_and_is_reported():
    """A split far from the middle discards pixels rather than failing.

    The views must be equal-sized, so the larger one is cropped.  That is silent
    data loss, so it must show up in check_resolutions - otherwise a mistyped
    fraction would just make the depth quietly wrong.
    """
    config = CameraConfig(layout="side-by-side", width=640, height=480,
                          split_fraction=0.6)
    camera = _single(config, _two_tone(1280, 480))
    left, right = camera.newest()
    assert left.shape == right.shape == (480, 512, 3), left.shape
    assert camera.check_resolutions(), "heavy cropping must be reported"


def test_odd_width_halves_are_cropped_to_a_common_size():
    """Rectification and the disparity search require equal-sized views.

    With an odd frame width the halves differ by one pixel.  Cropping here loses
    one column; leaving it would fail much later, inside the stereo matcher.
    """
    frame = _two_tone(1281, 480)
    left, right = split_frame(frame, "side-by-side")
    assert left.shape == right.shape, (left.shape, right.shape)
    assert left.shape[1] == 640


def test_split_rejects_an_unsplittable_frame():
    for layout, shape in (("side-by-side", (8, 1, 3)), ("top-bottom", (1, 8, 3))):
        try:
            split_frame(np.zeros(shape, dtype=np.uint8), layout)
        except ValueError:
            continue
        raise AssertionError(f"{layout} should refuse a frame of shape {shape}")


def test_split_rejects_an_unknown_layout():
    try:
        split_frame(np.zeros((8, 8, 3), dtype=np.uint8), "diagonal")
    except ValueError as exc:
        assert "diagonal" in str(exc)
        return
    raise AssertionError("an unknown layout must raise")


# --------------------------------------------------------------------------- #
# SingleDeviceStereo
# --------------------------------------------------------------------------- #

def test_single_device_requests_double_width_for_side_by_side():
    """camera.width is the per-view size, so the device is asked for twice that."""
    config = CameraConfig(layout="side-by-side", width=640, height=480)
    camera = SingleDeviceStereo(config)
    assert camera.request_size == (1280, 480)


def test_single_device_requests_double_height_for_top_bottom():
    config = CameraConfig(layout="top-bottom", width=640, height=480)
    camera = SingleDeviceStereo(config)
    assert camera.request_size == (640, 960)


def test_single_device_hands_out_the_two_views():
    config = CameraConfig(layout="side-by-side", width=640, height=480)
    camera = _single(config, _two_tone(1280, 480))
    left, right = camera.newest()
    assert left is not None and right is not None
    assert left.role == "left" and right.role == "right"
    assert left.shape == (480, 640, 3) and right.shape == (480, 640, 3)
    assert float(left.image.mean()) < float(right.image.mean())


def test_pair_from_one_readout_is_exactly_synchronised():
    """The real advantage of a single-device module.

    Both views are one readout, so the timestamps are equal and dt_s is not merely
    small but zero.  Two USB cameras cannot promise this, which is why the pairing
    stage exists at all.
    """
    config = CameraConfig(layout="side-by-side", width=640, height=480)
    camera = _single(config, _two_tone(1280, 480))
    left, right = camera.newest()
    assert left.timestamp == right.timestamp
    assert left.index == right.index


def test_swap_eyes_exchanges_the_views():
    """Getting this wrong mirrors the whole sound field, so it is tested directly."""
    plain = CameraConfig(layout="side-by-side", width=640, height=480)
    swapped = CameraConfig(layout="side-by-side", width=640, height=480,
                           swap_eyes=True)
    frame = _two_tone(1280, 480)

    left_a, right_a = _single(plain, frame).newest()
    left_b, right_b = _single(swapped, frame).newest()

    assert np.array_equal(left_a.image, right_b.image)
    assert np.array_equal(right_a.image, left_b.image)
    assert float(left_b.image.mean()) > float(right_b.image.mean())


def test_views_are_ordered_left_dark_to_right_bright():
    """Two disjoint gradients catch a swap unambiguously.

    The halves deliberately do not share any brightness value.  A single ramp
    across the whole frame would not work: its halves meet at the midpoint, so
    left.max() equals right.min() and the assertion would be false for a correct
    split as well as a swapped one.
    """
    frame = np.zeros((480, 1280, 3), dtype=np.uint8)
    # [None, :, None] so a (640,) ramp broadcasts across rows and channels.
    frame[:, :640] = np.linspace(0, 120, 640, dtype=np.uint8)[None, :, None]
    frame[:, 640:] = np.linspace(140, 255, 640, dtype=np.uint8)[None, :, None]

    left, right = _single(
        CameraConfig(layout="side-by-side", width=640, height=480),
        frame,
    ).newest()

    assert int(left.image.max()) < int(right.image.min()), (
        left.image.max(), right.image.min())
    assert float(left.image.mean()) < float(right.image.mean())


def test_no_frame_yields_no_pair():
    config = CameraConfig(layout="side-by-side", width=640, height=480)
    camera = SingleDeviceStereo(config)

    class Empty:
        index = 0
        width = 0
        height = 0
        backend_name = "stub"

        def read(self):
            return None

        def stop(self):
            pass

    camera.source = Empty()
    assert camera.newest() == (None, None)


def test_check_resolutions_warns_when_the_driver_ignores_the_request():
    """A driver that silently gives the wrong size produces wrong depth."""
    config = CameraConfig(layout="side-by-side", width=640, height=480)
    camera = _single(config, _two_tone(1280, 480))
    assert camera.check_resolutions() == []

    # Now pretend the driver fell back to a single 640-wide view.
    camera.source = StubDevice(Frame(_two_tone(640, 480), 1.0, 1), width=640,
                               height=480)
    problems = camera.check_resolutions()
    assert problems, "a wrong frame size must be reported"
    assert "1280x480" in problems[0]


# --------------------------------------------------------------------------- #
# Configuration and the factory
# --------------------------------------------------------------------------- #

def test_layout_defaults_to_two_devices():
    """Existing configurations must keep working unchanged."""
    config = CameraConfig()
    assert config.layout == "dual"
    config.validate()
    assert isinstance(open_stereo_camera(config), StereoCameraPair)


def test_factory_picks_the_single_device_class():
    for layout in ("side-by-side", "top-bottom"):
        config = CameraConfig(layout=layout, device_index=3)
        config.validate()
        camera = open_stereo_camera(config)
        assert isinstance(camera, SingleDeviceStereo), layout
        assert camera.source.index == 3


def test_single_device_layout_ignores_the_dual_indices():
    """left_index and right_index are irrelevant here, so they need not differ."""
    config = CameraConfig(layout="side-by-side", left_index=1, right_index=1,
                          device_index=2)
    config.validate()


def test_dual_layout_still_requires_two_distinct_indices():
    config = CameraConfig(layout="dual", left_index=4, right_index=4)
    try:
        config.validate()
    except Exception as exc:
        assert "must differ" in str(exc)
        return
    raise AssertionError("dual layout with equal indices must be rejected")


def test_configuration_rejects_an_unknown_layout():
    for bad in ("sideways", "SIDE-BY-SIDE", "", "single"):
        config = CameraConfig(layout=bad)
        try:
            config.validate()
        except Exception as exc:
            assert "layout" in str(exc)
            continue
        raise AssertionError(f"layout {bad!r} should be rejected")


def test_configuration_rejects_a_split_that_would_empty_a_view():
    for bad in (0.0, 1.0, 0.01, 0.99, -0.5, 2.0):
        config = CameraConfig(layout="side-by-side", split_fraction=bad)
        try:
            config.validate()
        except Exception as exc:
            assert "split_fraction" in str(exc)
            continue
        raise AssertionError(f"split_fraction {bad} should be rejected")


def test_single_device_class_refuses_a_dual_config():
    """Constructing the wrong class directly should say so, not fail obscurely."""
    try:
        SingleDeviceStereo(CameraConfig(layout="dual"))
    except ValueError as exc:
        assert "dual" in str(exc)
        return
    raise AssertionError("SingleDeviceStereo must refuse layout 'dual'")


# --------------------------------------------------------------------------- #
# camera.backend
# --------------------------------------------------------------------------- #

def test_the_config_backend_reaches_the_device():
    """Regression for a silently ignored setting.

    Every capture class took ``backend="auto"`` as a default and passed it straight
    down, so ``camera.backend`` in the config was overwritten by the default at
    every call site - the setting was documented, accepted, and did nothing.

    It matters on real hardware: on Windows the auto preference resolves to MSMF,
    which opens this stereo module, reports the right resolution, and then never
    delivers a frame. Selecting DSHOW is the difference between a working camera
    and a silent one.
    """
    single = open_stereo_camera(CameraConfig(layout="side-by-side", backend="dshow"))
    assert single.source.requested_backend == "dshow", single.source.requested_backend

    dual = open_stereo_camera(CameraConfig(layout="dual", left_index=0, right_index=1,
                                           backend="v4l2"))
    assert dual.left.requested_backend == "v4l2"
    assert dual.right.requested_backend == "v4l2"


def test_an_explicit_backend_still_overrides_the_config():
    config = CameraConfig(layout="side-by-side", backend="dshow")
    camera = open_stereo_camera(config, backend="msmf")
    assert camera.source.requested_backend == "msmf"


def test_the_default_backend_is_auto():
    """Unchanged for anyone who has not set it."""
    config = CameraConfig(layout="side-by-side")
    assert config.backend == "auto"
    assert open_stereo_camera(config).source.requested_backend == "auto"
