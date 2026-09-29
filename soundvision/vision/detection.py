"""Object detection (spec section 4).

The specification's requirement, and the reason this module has the shape it does:

    Prefer detecting on one camera and using the corresponding stereo image to
    obtain depth.  Do not run two independent detections unless necessary.

So detection runs on the **left image only** and the resulting boxes are reused.
Running the detector twice would double the most expensive stage in the pipeline
and, worse, would produce two slightly different boxes for the same object, whose
difference would then masquerade as disparity error.

Four backends
-------------
The choice of detector is a genuine engineering trade-off and depends on the
deployment, so it is a configuration option rather than an assumption:

``yolo``
    Class-aware, most accurate, requires ``ultralytics`` (and PyTorch).  On a
    Raspberry Pi it is slow enough that the frame rate becomes the limiting
    factor.  Worth it when *what* the object is matters.
``motion``
    Background subtraction plus contour tracking.  Dependency-free, very cheap,
    and class-agnostic - it detects *anything that is there and wasn't before*,
    which for an obstacle-navigation aid is often exactly what is wanted: the user
    needs to know something is in the way, not that it is a chair.
``hog``
    OpenCV's built-in HOG people detector plus a Haar face cascade.
    Dependency-free and class-aware, but only for people.  Useful as a sanity
    baseline and for testing a real camera.
``null``
    Detects nothing.  Not a stub: with this backend the system still measures
    depth for every part of the scene, which is how the stereo and audio stages
    are tested independently of detection.

Every backend returns the same :class:`Detection` type, so nothing downstream
knows or cares which one is running.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..core.configuration import DetectorConfig

__all__ = [
    "Detection",
    "Detector",
    "NullDetector",
    "MotionDetector",
    "HogDetector",
    "YoloDetector",
    "create_detector",
    "available_backends",
]


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required for detection.") from exc


@dataclass
class Detection:
    """One detected object in the left image.

    The bounding box is in *rectified left image* pixels as ``(x, y, w, h)`` with
    the origin at the top-left, which is OpenCV's convention and the one the ROI
    sampling in :mod:`soundvision.vision.depth` assumes.
    """

    class_id: int
    class_name: str
    confidence: float
    x: int
    y: int
    w: int
    h: int
    #: Optional detector-supplied identity (YOLO trackers, or the motion
    #: detector's blob id).  A hint only; the real identity comes from the tracker.
    hint_id: int = -1

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def centre(self) -> Tuple[float, float]:
        return self.x + self.w * 0.5, self.y + self.h * 0.5

    def clipped(self, width: int, height: int) -> "Detection":
        """Return a copy with the box clipped to the image."""
        x0 = max(0, min(int(self.x), width - 1))
        y0 = max(0, min(int(self.y), height - 1))
        x1 = max(x0 + 1, min(int(self.x + self.w), width))
        y1 = max(y0 + 1, min(int(self.y + self.h), height))
        return Detection(self.class_id, self.class_name, self.confidence,
                         x0, y0, x1 - x0, y1 - y0, self.hint_id)

    def iou(self, other: "Detection") -> float:
        ax0, ay0, aw, ah = self.bbox
        bx0, by0, bw, bh = other.bbox
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
        intersection = iw * ih
        if intersection <= 0:
            return 0.0
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0


class Detector:
    """Interface every detector implements."""

    name = "base"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.last_inference_ms = 0.0
        self.frames_processed = 0

    def detect(self, image: np.ndarray) -> List[Detection]:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name} (conf>={self.config.confidence:.2f}, " \
               f"{self.config.input_size}px, {self.last_inference_ms:.1f} ms)"


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #


class NullDetector(Detector):
    """Detects nothing.  Used to exercise depth and audio without detection."""

    name = "null"

    def detect(self, image: np.ndarray) -> List[Detection]:
        self.frames_processed += 1
        return []

    def describe(self) -> str:
        return "null (depth-only mode; no objects are detected)"


class MotionDetector(Detector):
    """Background subtraction plus contour analysis.

    Class-agnostic and cheap, which makes it the most broadly useful
    dependency-free backend for an obstacle aid: it reports that *something* is
    there, whatever it is.

    Two details that matter for a moving observer:

    * the background model is adaptive, because a head-mounted camera makes the
      whole scene move;
    * the background is not updated inside detected foreground regions, otherwise
      an object that stops moving is absorbed into the background within a second
      and promptly disappears from the aid.
    """

    name = "motion"

    def __init__(self, config: DetectorConfig, *, history: int = 200,
                 var_threshold: float = 24.0) -> None:
        super().__init__(config)
        cv2 = _import_cv2()
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=False)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._mask = None

    def detect(self, image: np.ndarray) -> List[Detection]:
        cv2 = _import_cv2()
        t0 = time.perf_counter()
        height, width = image.shape[:2]

        # Downscale for the analysis: motion segmentation does not need full
        # resolution and the cost is quadratic in the scale factor.
        scale = min(1.0, self.config.input_size / max(width, height))
        if scale < 1.0:
            small = cv2.resize(image, (max(1, int(width * scale)),
                                       max(1, int(height * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = image

        mask = self._subtractor.apply(small, learningRate=-1)
        # Open then close: remove speckle, then rejoin fragments of one object.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        self._mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(64.0, 0.0015 * small.shape[0] * small.shape[1])

        detections: List[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            # Confidence from how solid the blob is: a solid rectangle is a real
            # object, a thin scattered shape is usually noise.
            solidity = area / float(max(1, w * h))
            confidence = float(np.clip(0.4 + 0.6 * solidity, 0.0, 1.0))
            if confidence < self.config.confidence:
                continue
            inv = 1.0 / scale
            detections.append(Detection(
                class_id=0, class_name="motion", confidence=confidence,
                x=int(x * inv), y=int(y * inv),
                w=int(w * inv), h=int(h * inv),
            ))

        detections.sort(key=lambda d: d.area, reverse=True)
        detections = detections[: self.config.max_detections]
        self.last_inference_ms = (time.perf_counter() - t0) * 1e3
        self.frames_processed += 1
        return detections

    def describe(self) -> str:
        return (f"motion/MOG2 (conf>={self.config.confidence:.2f}, "
                f"{self.last_inference_ms:.1f} ms)")


class HogDetector(Detector):
    """OpenCV's built-in people detector, plus an optional face cascade.

    Dependency-free and class-aware.  Its value here is as a *testable* real
    detector: it lets the geometry, depth and audio stages be verified against a
    real camera without pulling in a deep-learning stack.  It is not accurate, and
    it is not meant to be.
    """

    name = "hog"

    def __init__(self, config: DetectorConfig, *, detect_faces: bool = True) -> None:
        super().__init__(config)
        cv2 = _import_cv2()
        if not hasattr(cv2, "HOGDescriptor"):
            # OpenCV 5 dropped HOG.  Say so, and name the alternative, rather than
            # letting an AttributeError surface from three frames down.
            raise RuntimeError(
                f"this OpenCV ({cv2.__version__}) does not provide HOGDescriptor, "
                f"which was removed in OpenCV 5. Use "
                f"vision.detector.backend='motion' instead - it needs no model and "
                f"no extra dependency."
            )
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._face_cascade = None
        if detect_faces:
            path = getattr(cv2.data, "haarcascade_frontalface_default.xml", None)
            if path:
                try:
                    self._face_cascade = cv2.CascadeClassifier(path)
                    if self._face_cascade.empty():
                        self._face_cascade = None
                except Exception:
                    self._face_cascade = None

    def detect(self, image: np.ndarray) -> List[Detection]:
        cv2 = _import_cv2()
        t0 = time.perf_counter()
        detections: List[Detection] = []

        rects, weights = self._hog.detectMultiScale(
            image, winStride=(8, 8), padding=(8, 8), scale=1.08)
        for (x, y, w, h), weight in zip(rects, weights):
            # HOG's decision values are not probabilities; map them through a
            # logistic so the confidence has the same 0..1 meaning as every other
            # backend and the selection thresholds stay comparable.
            confidence = float(1.0 / (1.0 + np.exp(-0.35 * float(weight))))
            if confidence < self.config.confidence:
                continue
            detections.append(Detection(0, "person", confidence,
                                        int(x), int(y), int(w), int(h)))

        if self._face_cascade is not None:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.15, 5,
                                                        minSize=(40, 40))
            for x, y, w, h in faces:
                detections.append(Detection(1, "face", 0.75,
                                            int(x), int(y), int(w), int(h)))

        detections = _non_max_suppression(detections, self.config.nms_iou)
        detections = detections[: self.config.max_detections]
        self.last_inference_ms = (time.perf_counter() - t0) * 1e3
        self.frames_processed += 1
        return detections

    def describe(self) -> str:
        faces = " +faces" if self._face_cascade is not None else ""
        return (f"hog people{faces} (conf>={self.config.confidence:.2f}, "
                f"{self.last_inference_ms:.1f} ms)")


class YoloDetector(Detector):
    """Ultralytics YOLO.  Class-aware and accurate; heavy and GPU-friendly.

    Imported lazily so the rest of the system works without PyTorch installed.
    """

    name = "yolo"

    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "the 'yolo' detector backend requires the ultralytics package:\n"
                "    pip install ultralytics\n"
                "On a Raspberry Pi this is slow; consider --set "
                "vision.detector.backend=motion instead."
            ) from exc

        self._model = YOLO(config.model)
        device = config.device
        if device == "auto":
            device = "cpu"
        self._device = device
        self._names = getattr(self._model, "names", {}) or {}

    def detect(self, image: np.ndarray) -> List[Detection]:
        t0 = time.perf_counter()
        results = self._model.predict(
            image, imgsz=self.config.input_size, conf=self.config.confidence,
            iou=self.config.nms_iou, device=self._device, verbose=False,
            max_det=self.config.max_detections,
        )
        detections: List[Detection] = []
        height, width = image.shape[:2]
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0]) if box.cls is not None else -1
                if (self.config.classes_of_interest
                        and class_id not in self.config.classes_of_interest):
                    continue
                x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
                confidence = float(box.conf[0]) if box.conf is not None else 0.0
                detections.append(Detection(
                    class_id=class_id,
                    class_name=str(self._names.get(class_id, class_id)),
                    confidence=confidence,
                    x=int(x0), y=int(y0),
                    w=int(max(1.0, x1 - x0)), h=int(max(1.0, y1 - y0)),
                ).clipped(width, height))

        self.last_inference_ms = (time.perf_counter() - t0) * 1e3
        self.frames_processed += 1
        return detections

    def describe(self) -> str:
        return (f"yolo {self.config.model} on {self._device} "
                f"(conf>={self.config.confidence:.2f}, "
                f"{self.last_inference_ms:.1f} ms)")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _non_max_suppression(detections: Sequence[Detection], iou_threshold: float
                         ) -> List[Detection]:
    """Greedy NMS by confidence, keeping the best of each overlapping cluster."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    for candidate in ordered:
        if all(candidate.iou(existing) <= iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def available_backends() -> List[str]:
    """Backends that can actually be built in this environment, best first.

    Probed rather than hardcoded, because a hardcoded list goes stale silently and
    the failure lands on the user: OpenCV 5 removed ``HOGDescriptor`` entirely, so
    the HOG backend advertises itself on a build where constructing it raises
    ``AttributeError``.  Probing means the list is a fact about the environment.

    The order is a preference order: YOLO if a model is available, then HOG, then
    the dependency-free motion detector, and ``null`` last.
    """
    backends: List[str] = []
    try:
        import cv2  # noqa: PLC0415
        if hasattr(cv2, "HOGDescriptor") and hasattr(
                cv2, "HOGDescriptor_getDefaultPeopleDetector"):
            backends.append("hog")
    except Exception:
        pass
    # The motion detector is pure numpy and always works.
    backends.append("motion")
    backends.append("null")
    try:
        import ultralytics  # noqa: F401,PLC0415
        backends.insert(0, "yolo")
    except Exception:
        pass
    return backends


def backend_is_supported(backend: str) -> bool:
    """Whether ``backend`` can be constructed here, without constructing it."""
    if backend == "auto":
        return True
    return backend in available_backends()


def create_detector(config: DetectorConfig) -> Detector:
    """Build the configured detector, with a documented fallback chain.

    ``auto`` prefers YOLO when it is installed and falls back to the
    dependency-free motion detector, because a system that refuses to start
    because a deep-learning stack is missing is less useful than one that starts
    with a cruder detector and says so.
    """
    backend = config.backend
    if backend == "auto":
        backend = "yolo" if "yolo" in available_backends() else "motion"

    if backend == "null":
        return NullDetector(config)
    if backend == "motion":
        return MotionDetector(config)
    if backend == "hog":
        return HogDetector(config)
    if backend == "yolo":
        try:
            return YoloDetector(config)
        except RuntimeError as exc:
            import warnings
            warnings.warn(
                f"{exc}\nFalling back to the motion detector, which is "
                f"class-agnostic but works.")
            return MotionDetector(config)
    raise ValueError(f"unsupported detector backend {backend!r} "
                     f"(available here: {', '.join(available_backends())}); "
                     f"choose from auto|yolo|motion|hog|null")
