"""Camera-only demonstrations for NOVA; this module never sends robot commands.

Pixel position and apparent area are control cues, not measured distances or
proof that a path is clear. Keep the independent safety controller active.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np



# Follow/marker approach: full speed until the target covers this fraction of
# the stop size, then slow linearly; never creep below the motor stiction speed.
SLOWDOWN_START = 0.5
MIN_DRIVE_MM_S = 40.0
FOLLOW_TURN_SPEED = 150.0

# Head tracking: degrees per second per unit of image error (1 = frame edge).
# The camera image lags the neck by a few frames; with the old 90 the neck
# overshot the person and came back. 55 was the fastest setting that kept the
# overshoot within a few degrees in a delay simulation (0.15-0.3 s).
HEAD_GAIN_PAN = 55.0
HEAD_GAIN_TILT = 34.0


def _soft_deadband(error: float, width: float) -> float:
    magnitude = max(0.0, abs(error) - width) / (1.0 - width)
    return math.copysign(magnitude, error)

# Re-associate a renumbered track only if it overlaps the locked person's last box.
REASSOCIATE_S = 1.0
REASSOCIATE_IOU = 0.30
# Starting to follow needs a sure detection; once locked, weaker frames keep the lock.
# (The m model scores real people 0.8-0.9 on QVGA frames, a hanging jacket up to ~0.4.)
LOCK_CONFIDENCE = 0.50
# Follow: a lost person (e.g. the robot ends up facing a wall) is looked for by
# turning on the spot toward the side they were last seen on. Short turns with
# pauses in between give the camera sharp frames. Never drives forward or back.
SEARCH_DELAY_S = 1.2          # first hold still: the person may just flicker
SEARCH_TURN_MM_S = 140.0      # each wheel, opposite directions
SEARCH_PULSE_S = (0.45, 0.55)  # turn, then hold
SEARCH_ACTIVE_S = 20.0        # then rest, then search again
SEARCH_REST_S = 10.0
# Driving forward but the picture is not changing and the person is not
# getting bigger: the wheels are probably slipping against something.
# The person is left out of the comparison (they move even when the robot is
# stuck), and each frame is compared with the start of the still stretch, so
# slow real driving still adds up to a change.
STILL_CHANGE = 3.0            # mean gray change (0-255) of the background, 64x48
STILL_S = 2.0
STILL_MIN_MM_S = 90.0         # judge only while a wheel is told at least this
STILL_GROWTH = 1.08           # the box growing this much means it is moving
# Turning on the spot to search but the picture before and after a turn is the
# same: the wheels are spinning without the body turning (stuck on something).
SPIN_CHANGE = 3.0             # mean gray change (0-255) across one search turn
SPIN_PULSES = 3               # this many turns in a row without change: stuck


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0

@dataclass
class VisionConfig:
    max_speed_mm_s: float = 100.0
    yolo_model: str = "yolo26m.pt"
    device: str | None = None
    target_class: str = "person"
    target_area_ratio: float = 0.45
    marker_id: int = 0
    line_polarity: str = "dark"
    detection_confidence: float = 0.40
    marker_dictionary: str = "DICT_4X4_50"
    line_min_area_ratio: float = 0.006
    line_max_area_ratio: float = 0.40
    image_size: int = 640
    pose_model: str = "yolo26s-pose.pt"
    enable_pose: bool = False

    def __post_init__(self) -> None:
        numeric = (self.max_speed_mm_s, self.target_area_ratio,
                   self.detection_confidence, self.line_min_area_ratio,
                   self.line_max_area_ratio)
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Vision configuration values must be finite")
        if not 0 <= self.max_speed_mm_s <= 1000:
            raise ValueError("max_speed_mm_s must be between 0 and 1000")
        if not 0 < self.target_area_ratio < 0.8:
            raise ValueError("target_area_ratio must be between 0 and 0.8")
        if self.line_polarity not in ("dark", "bright"):
            raise ValueError("line_polarity must be 'dark' or 'bright'")
        if not 0 < self.line_min_area_ratio < self.line_max_area_ratio < 1:
            raise ValueError("Invalid line area limits")
        if not 0 < self.detection_confidence <= 1:
            raise ValueError("detection_confidence must be in (0, 1]")
        if not isinstance(self.marker_id, int) or self.marker_id < 0:
            raise ValueError("marker_id must be a non-negative integer")
        if not isinstance(self.image_size, int) or not 160 <= self.image_size <= 1280:
            raise ValueError("image_size must be an integer between 160 and 1280")


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    track_id: int | None = None


@dataclass
class VisionResult:
    left_mm_s: float = 0.0
    right_mm_s: float = 0.0
    reason: str = ""
    target_visible: bool = False
    pan_deg: float | None = None
    tilt_deg: float | None = None
    annotated: Any = None
    track_id: int | None = None
    area_ratio: float | None = None
    detections: list[Detection] = field(default_factory=list)
    events: tuple[str, ...] = ()
    model_status: str = ""
    warning: str = ""
    blocked: bool = False         # follow: driving or search-turning but the view is frozen


class VisionEngine:
    """One inference-thread-owned engine; call reset on mode/session changes.

    YOLO is loaded on the first recognition/follow/head/presentation request.
    A local weight path is required; runtime inference never downloads weights.
    Once a track is selected, another track is never silently substituted.
    """

    MODES = frozenset(("observe", "line", "marker", "follow", "head", "recognize", "present"))

    def __init__(self, config: VisionConfig):
        self.config = config
        self._model: Any = None
        self._class_id: int | None = None
        self._marker_detector: Any = None
        self._marker_dictionary: Any = None
        self._marker_parameters: Any = None
        self._track_id: int | None = None
        self._track_box: tuple[float, float, float, float] | None = None
        self._track_seen_at = float("-inf")
        self._track_side = 0          # -1/+1: image side the person was last seen on
        self._still_prev = None       # last small gray frame while driving
        self._still_since: float | None = None
        self._still_area = 0.0
        self._spin_ref = None         # small gray frame at the start of a search turn
        self._spin_pulse: tuple[int, int] | None = None
        self._spin_frozen = 0         # search turns in a row that changed nothing
        self._marker_arrived = False
        self._last_mode: str | None = None
        self._pan = 0.0
        self._tilt = 0.0
        self._last_head_time: float | None = None
        self._head_enabled = False
        self._reset_tracker = False
        self._status = "AI idle: choose recognize/present/follow/head"
        self._detections: list[Detection] = []
        self._warning = ""
        self._pose_model: Any = None
        self._pose_failure = ""
        self._person_since: float | None = None
        self._person_frames = 0
        self._person_latched = False
        self._person_absent: float | None = None
        self._hand_since: float | None = None
        self._hand_frames = 0
        self._hand_latched = False
        self._hand_absent: float | None = None
        self._both_since: float | None = None
        self._both_frames = 0
        self._both_latched = False
        self._wave_history = {"left": deque(maxlen=40), "right": deque(maxlen=40)}
        self._pose_center: tuple[float, float] | None = None
        self._event_last: dict[str, float] = {}

    @property
    def status(self) -> str:
        """Short loading/ready/error message; reading a string is thread-safe."""
        return self._status

    def release_target(self) -> None:
        """While disarmed, let the next frame pick the most prominent person.

        The identity lock only matters during a run. Keeping it after a stop
        made a lost (renumbered) ID block every later start in the same mode.
        """
        self._track_id = None
        self._track_box = None
        self._track_seen_at = float("-inf")
        self._track_side = 0
        self._still_prev = None
        self._still_since = None
        self._forget_spin()

    def reset(self) -> None:
        """Forget target identity and approach completion, without downloading."""
        self._track_id = None
        self._track_box = None
        self._track_seen_at = float("-inf")
        self._track_side = 0
        self._still_prev = None
        self._still_since = None
        self._forget_spin()
        self._marker_arrived = False
        self._pan = 0.0
        self._tilt = 0.0
        self._last_head_time = None
        self._head_enabled = False
        self._last_mode = None
        self._reset_tracker = True
        self._person_since = None
        self._person_frames = 0
        self._person_latched = False
        self._person_absent = None
        self._hand_since = None
        self._hand_frames = 0
        self._hand_latched = False
        self._hand_absent = None
        self._both_since = None
        self._both_frames = 0
        self._both_latched = False
        self._pose_center = None
        for history in self._wave_history.values():
            history.clear()

    def set_head_enabled(self, enabled: bool) -> None:
        """Allow head integration only while the independent controller is armed.

        Call from the inference thread immediately before ``process``. Disarmed
        preview still detects the target and preserves its last commanded pose.
        Only reset() assumes that the caller has physically centered the head.
        """
        enabled = bool(enabled)
        if not enabled or enabled != self._head_enabled:
            self._last_head_time = None
        self._head_enabled = enabled

    def process(self, frame: np.ndarray, mode: str) -> VisionResult:
        if mode not in self.MODES:
            raise ValueError(f"Unknown vision mode: {mode}")
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or frame.dtype != np.uint8
                or frame.shape[0] < 32 or frame.shape[1] < 32):
            raise ValueError("Expected a uint8 BGR image of at least 32x32 pixels")
        if self._last_mode is not None and self._last_mode != mode:
            self.reset()
        self._last_mode = mode
        self._detections = []
        self._warning = ""
        canvas = frame.copy()
        try:
            if mode == "observe":
                result = VisionResult(reason="Observe only: AI disabled; body stopped", annotated=canvas)
            elif mode == "line":
                result = self._line(frame, canvas)
            elif mode == "marker":
                result = self._marker(frame, canvas)
            elif mode in ("recognize", "present"):
                result = self._recognize(frame, canvas, presentation=(mode == "present"))
            else:
                result = self._object(frame, canvas, head_only=(mode == "head"))
        except Exception as exc:
            if mode in ("recognize", "present", "follow", "head"):
                self._status = f"AI error: {exc}"
            raise
        result.detections = list(self._detections)
        result.model_status = self.status
        result.warning = self._warning
        self._caption(result.annotated, mode, result.reason)
        return result

    @staticmethod
    def _caption(canvas: np.ndarray, mode: str, reason: str) -> None:
        # ASCII works with OpenCV's built-in font on every supported platform.
        scale = max(0.35, min(0.65, canvas.shape[1] / 900))
        cv2.putText(canvas, f"{mode}: {reason}", (7, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1, cv2.LINE_AA)

    def _search(self, canvas: np.ndarray, reason: str, head_only: bool,
                frame: np.ndarray | None = None) -> VisionResult:
        """Follow lost its person: turn on the spot toward where they were last seen.

        Only proposes a turn; the safety controller lets it through only for a
        started follow run (and only as an on-the-spot turn). A turn that
        changes nothing in the picture several times in a row is marked
        ``blocked`` so the controller backs off (wheels slipping on something).
        """
        if head_only or self._track_box is None:
            return self._stopped(canvas, reason, centered=not head_only)
        searching = time.monotonic() - self._track_seen_at - SEARCH_DELAY_S
        if searching < 0:
            return self._stopped(canvas, reason)
        cycle, searching = divmod(searching, SEARCH_ACTIVE_S + SEARCH_REST_S)
        if searching >= SEARCH_ACTIVE_S:
            return self._stopped(canvas, "Searching: resting; " + reason)
        turn_s, hold_s = SEARCH_PULSE_S
        pulse, phase = divmod(searching, turn_s + hold_s)
        pulse_id = (int(cycle), int(pulse))
        if phase >= turn_s:
            self._spin_check(frame, pulse_id)
            return self._stopped(canvas, "Searching: looking; " + reason)
        if self._spin_pulse != pulse_id:
            self._spin_pulse = pulse_id
            self._spin_ref = None if frame is None else self._small_gray(frame)
        side = self._track_side or -1
        speed = min(SEARCH_TURN_MM_S, self.config.max_speed_mm_s) * side
        result = VisionResult(left_mm_s=speed, right_mm_s=-speed,
                              reason=f"Searching: turning {'right' if side > 0 else 'left'}; {reason}",
                              target_visible=False, pan_deg=0.0, tilt_deg=0.0,
                              annotated=canvas, track_id=self._track_id)
        result.blocked = self._spin_frozen >= SPIN_PULSES
        return result

    def _spin_check(self, frame: np.ndarray | None, pulse_id: tuple[int, int]) -> None:
        """First frame after a search turn: did the picture change at all?"""
        if frame is None or self._spin_ref is None or self._spin_pulse != pulse_id:
            return
        change = float(np.mean(np.abs(self._small_gray(frame) - self._spin_ref)))
        self._spin_ref = None                     # one check per turn
        self._spin_frozen = self._spin_frozen + 1 if change < SPIN_CHANGE else 0

    def _forget_spin(self) -> None:
        self._spin_ref = None
        self._spin_pulse = None
        self._spin_frozen = 0

    @staticmethod
    def _small_gray(frame: np.ndarray) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48),
                          interpolation=cv2.INTER_AREA).astype(np.int16)

    def _stopped(self, canvas: np.ndarray, reason: str, *, visible: bool = False,
                 area: float | None = None, centered: bool = True) -> VisionResult:
        return VisionResult(reason=reason, target_visible=visible,
                            pan_deg=0.0 if centered else None,
                            tilt_deg=0.0 if centered else None,
                            annotated=canvas, track_id=self._track_id,
                            area_ratio=area)

    def _line(self, frame: np.ndarray, canvas: np.ndarray) -> VisionResult:
        height, width = frame.shape[:2]
        top = int(height * 0.62)
        roi = frame[top:height - 2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # A blank floor must not become a valid all-black/all-white track.
        if float(np.percentile(gray, 98) - np.percentile(gray, 2)) < 25:
            return self._stopped(canvas, "Line missing / low contrast")
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        polarity = cv2.THRESH_BINARY_INV if self.config.line_polarity == "dark" else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, polarity | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = found[-2]
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        cv2.rectangle(canvas, (0, top), (width - 1, height - 3), (255, 180, 0), 1)
        if not contours:
            return self._stopped(canvas, "Line missing")
        contour = contours[0]
        area = cv2.contourArea(contour)
        area_ratio = area / mask.size
        if not self.config.line_min_area_ratio <= area_ratio <= self.config.line_max_area_ratio:
            return self._stopped(canvas, "Line mask too small / broad", area=area_ratio)
        if len(contours) > 1 and cv2.contourArea(contours[1]) > area * 0.55:
            return self._stopped(canvas, "Ambiguous multiple lines", area=area_ratio)
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if box_width > width * 0.65 or y + box_height < mask.shape[0] * 0.85:
            return self._stopped(canvas, "Crossing / disconnected line", area=area_ratio)
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            return self._stopped(canvas, "Invalid line geometry")
        center_x = float(moments["m10"] / moments["m00"])
        error = (center_x - width / 2) / (width / 2)
        speed = self.config.max_speed_mm_s
        forward = speed * (1.0 - 0.65 * min(abs(error), 1.0))
        turn = speed * 0.65 * error
        left = float(np.clip(forward + turn, 0, speed))
        right = float(np.clip(forward - turn, 0, speed))
        offset = np.array([[[0, top]]], dtype=contour.dtype)
        cv2.drawContours(canvas, [contour + offset], -1, (0, 255, 0), 2)
        cv2.circle(canvas, (int(center_x), top + int(moments["m01"] / moments["m00"])),
                   4, (0, 0, 255), -1)
        return VisionResult(left, right, "Line pixel steering", True, 0.0, 0.0,
                            canvas, area_ratio=area_ratio)

    def _ensure_markers(self) -> None:
        if self._marker_dictionary is not None:
            return
        aruco = getattr(cv2, "aruco", None)
        if aruco is None:
            raise RuntimeError("Recent OpenCV with cv2.aruco is required; install requirements.txt in a clean venv")
        dictionary_id = getattr(aruco, self.config.marker_dictionary, None)
        if dictionary_id is None:
            raise ValueError(f"Unknown ArUco dictionary: {self.config.marker_dictionary}")
        self._marker_dictionary = aruco.getPredefinedDictionary(dictionary_id)
        if self.config.marker_id >= self._marker_dictionary.bytesList.shape[0]:
            self._marker_dictionary = None
            raise ValueError("marker_id is outside the configured ArUco dictionary")
        self._marker_parameters = aruco.DetectorParameters()
        if hasattr(aruco, "ArucoDetector"):
            self._marker_detector = aruco.ArucoDetector(self._marker_dictionary,
                                                       self._marker_parameters)

    def _marker(self, frame: np.ndarray, canvas: np.ndarray) -> VisionResult:
        self._ensure_markers()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._marker_detector is not None:
            corners, ids, _ = self._marker_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self._marker_dictionary, parameters=self._marker_parameters)
        if ids is None:
            return self._stopped(canvas, f"Marker {self.config.marker_id} missing")
        cv2.aruco.drawDetectedMarkers(canvas, corners, ids)
        matches = [i for i, marker in enumerate(ids.flatten()) if int(marker) == self.config.marker_id]
        if len(matches) != 1:
            return self._stopped(canvas, "Target marker missing / duplicate ID")
        points = np.asarray(corners[matches[0]], dtype=np.float32).reshape(4, 2)
        area_ratio = abs(float(cv2.contourArea(points))) / (frame.shape[0] * frame.shape[1])
        if not math.isfinite(area_ratio) or area_ratio <= 0:
            return self._stopped(canvas, "Invalid marker geometry")
        if area_ratio >= self.config.target_area_ratio:
            self._marker_arrived = True
        if self._marker_arrived:
            return self._stopped(canvas, "Marker area reached; reset to approach again",
                                 visible=True, area=area_ratio)
        center_x = float(np.mean(points[:, 0]))
        left, right = self._approach(center_x, frame.shape[1], area_ratio)
        return VisionResult(left, right, f"Approach marker {self.config.marker_id} (pixels)",
                            True, 0.0, 0.0, canvas, area_ratio=area_ratio)

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        model_path = Path(self.config.yolo_model).expanduser()
        if not model_path.is_file():
            raise RuntimeError(
                f"AI model missing: {model_path.resolve()}. Download models while online "
                "using --prepare-models, then reconnect to NOVA Wi-Fi. Automatic downloads are disabled.")
        self._status = f"AI loading: {model_path.name} ({self.config.device or 'auto'})"
        # ESP32 access-point mode has no Internet. Avoid SDK connectivity probes
        # and pip auto-installs; --prepare-models is the explicit online path.
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("AI modes require ultralytics. Install requirements-ai.txt while online before joining robot Wi-Fi.") from exc
        try:
            model = YOLO(str(model_path))
            names = model.names
            items = names.items() if isinstance(names, dict) else enumerate(names)
            class_id = next((int(key) for key, value in items
                             if str(value) == self.config.target_class), None)
        except Exception as exc:
            raise RuntimeError(f"Cannot load YOLO model {self.config.yolo_model!r}: {exc}") from exc
        self._model = model
        self._class_id = class_id
        self._status = f"AI ready: {model_path.name} ({self.config.device or 'auto'})"

    def _inference_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "verbose": False, "conf": self.config.detection_confidence,
            "imgsz": self.config.image_size,
        }
        if self.config.device:
            options["device"] = self.config.device
        return options

    @staticmethod
    def _tolist(values: Any) -> list:
        if values is None:
            return []
        if hasattr(values, "cpu"):
            values = values.cpu()
        return values.tolist() if hasattr(values, "tolist") else list(values)

    def _read_detections(self, prediction: Any, frame: np.ndarray) -> list[Detection]:
        boxes = getattr(prediction[0], "boxes", None) if prediction else None
        if boxes is None:
            return []
        coordinates = self._tolist(getattr(boxes, "xyxy", None))
        confidences = self._tolist(getattr(boxes, "conf", None))
        classes = self._tolist(getattr(boxes, "cls", None))
        track_ids = self._tolist(getattr(boxes, "id", None))
        height, width = frame.shape[:2]
        names = getattr(self._model, "names", {})
        detections = []
        for index, (coords, confidence, class_id) in enumerate(zip(coordinates, confidences, classes)):
            if (len(coords) != 4 or not all(math.isfinite(float(v)) for v in [*coords, confidence, class_id])
                    or confidence < self.config.detection_confidence):
                continue
            x1, y1, x2, y2 = coords
            x1, x2 = float(np.clip(x1, 0, width)), float(np.clip(x2, 0, width))
            y1, y2 = float(np.clip(y1, 0, height)), float(np.clip(y2, 0, height))
            if x2 <= x1 or y2 <= y1:
                continue
            key = int(class_id)
            if isinstance(names, dict):
                label = str(names.get(key, key))
            else:
                label = str(names[key]) if 0 <= key < len(names) else str(key)
            track_id = None
            if index < len(track_ids) and math.isfinite(float(track_ids[index])):
                track_id = int(track_ids[index])
            detections.append(Detection(label, float(confidence), (x1, y1, x2, y2), track_id))
        return detections

    @staticmethod
    def _draw_detections(canvas: np.ndarray, detections: list[Detection]) -> None:
        for item in detections:
            x1, y1, x2, y2 = item.bbox
            color = (60, 235, 80) if item.label == "person" else (255, 180, 40)
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            suffix = "" if item.track_id is None else f" ID {item.track_id}"
            label = f"{item.label} {item.confidence:.2f}{suffix}"
            cv2.putText(canvas, label, (int(x1), max(30, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)

    def _recognize(self, frame: np.ndarray, canvas: np.ndarray, *, presentation: bool) -> VisionResult:
        self._ensure_model()
        prediction = self._model.predict(frame, **self._inference_options())
        self._detections = self._read_detections(prediction, frame)
        self._draw_detections(canvas, self._detections)
        now = time.monotonic()
        events = list(self._presence_events(any(item.label == "person" for item in self._detections), now))
        if presentation and self.config.enable_pose:
            events.extend(self._pose_events(frame, canvas, now))
        count = len(self._detections)
        self._status = f"AI ready: {Path(self.config.yolo_model).name}; {count} detections"
        return VisionResult(reason=f"{count} detected; body stopped", target_visible=True,
                            annotated=canvas, events=tuple(events))

    def _emit_event(self, name: str, now: float) -> tuple[str, ...]:
        if now - self._event_last.get(name, -math.inf) < 8.0:
            return ()
        self._event_last[name] = now
        return (name,)

    def _presence_events(self, visible: bool, now: float) -> tuple[str, ...]:
        if visible:
            self._person_absent = None
            if self._person_since is None:
                self._person_since, self._person_frames = now, 0
            self._person_frames += 1
            if (not self._person_latched and self._person_frames >= 3
                    and now - self._person_since >= 0.35):
                self._person_latched = True
                return self._emit_event("person_entered", now)
        else:
            if self._person_absent is None:
                self._person_absent = now
            if now - self._person_absent >= 1.0:
                self._person_since = None
                self._person_frames = 0
                self._person_latched = False
        return ()

    def _ensure_pose_model(self) -> bool:
        if self._pose_model is not None:
            return True
        pose_path = Path(self.config.pose_model).expanduser()
        if not pose_path.is_file():
            self._warning = f"Pose model missing: {pose_path.resolve()}; object recognition still works. Use --prepare-models while online."
            return False
        if self._pose_failure:
            self._warning = self._pose_failure
            return False
        self._status = f"AI loading pose: {pose_path.name}"
        try:
            from ultralytics import YOLO
            self._pose_model = YOLO(str(pose_path))
            return True
        except Exception as exc:
            self._pose_failure = f"Pose unavailable: {exc}; object recognition still works"
            self._warning = self._pose_failure
            return False

    def _pose_events(self, frame: np.ndarray, canvas: np.ndarray, now: float) -> tuple[str, ...]:
        if not self._ensure_pose_model():
            return ()
        try:
            prediction = self._pose_model.predict(frame, **self._inference_options())
            keypoints = getattr(prediction[0], "keypoints", None) if prediction else None
            points = np.asarray(self._tolist(getattr(keypoints, "xy", None)), dtype=float)
            confidence = np.asarray(self._tolist(getattr(keypoints, "conf", None)), dtype=float)
            if (points.ndim != 3 or points.shape[1:] != (17, 2)
                    or confidence.shape != points.shape[:2]):
                return self._hand_events(False, {}, now)
            # Select one prominent pose; this is not biometric identity tracking.
            spans = np.ptp(points, axis=1)
            index = int(np.argmax(spans[:, 0] * spans[:, 1]))
            xy, conf = points[index], confidence[index]
            shoulders_ok = all(conf[j] >= 0.45 and np.isfinite(xy[j]).all() for j in (5, 6))
            if not shoulders_ok:
                return self._hand_events(False, {}, now)
            center = tuple(np.mean(xy[[5, 6]], axis=0))
            if (self._pose_center is not None
                    and math.dist(center, self._pose_center) > frame.shape[1] * 0.25):
                for history in self._wave_history.values():
                    history.clear()
                self._hand_since = None
                self._hand_frames = 0
                self._both_since = None
                self._both_frames = 0
                self._both_latched = False
            self._pose_center = center
            shoulder_span = max(abs(float(xy[6, 0] - xy[5, 0])), frame.shape[1] * 0.10)
            raised = {}
            for side, (shoulder, elbow, wrist) in {
                "left": (5, 7, 9), "right": (6, 8, 10),
            }.items():
                reliable = all(conf[j] >= 0.45 and np.isfinite(xy[j]).all()
                               and 0 <= xy[j, 0] < frame.shape[1] and 0 <= xy[j, 1] < frame.shape[0]
                               for j in (shoulder, elbow, wrist))
                if not reliable:
                    continue
                for a, b in ((shoulder, elbow), (elbow, wrist)):
                    cv2.line(canvas, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), (255, 100, 255), 2)
                cv2.circle(canvas, tuple(xy[wrist].astype(int)), 4, (255, 100, 255), -1)
                if (xy[wrist, 1] < xy[shoulder, 1] - frame.shape[0] * 0.04
                        and xy[wrist, 1] < xy[elbow, 1]):
                    raised[side] = float((xy[wrist, 0] - xy[shoulder, 0]) / shoulder_span)
            return self._hand_events(bool(raised), raised, now)
        except Exception as exc:
            # A pose failure never removes valid object detections or starts motion.
            self._warning = f"Pose inference unavailable: {exc}; recognition continues"
            return ()

    def _hand_events(self, raised: bool, positions: dict[str, float], now: float) -> tuple[str, ...]:
        events = []
        both = "left" in positions and "right" in positions
        if both:
            if self._both_since is None:
                self._both_since,self._both_frames=now,0
            self._both_frames+=1
            if not self._both_latched and self._both_frames>=3 and now-self._both_since>=.30:
                self._both_latched=True
                events.extend(self._emit_event("both_hands_up",now))
        else:
            self._both_since=None
            self._both_frames=0
            self._both_latched=False
        if raised:
            self._hand_absent = None
            if self._hand_since is None:
                self._hand_since, self._hand_frames = now, 0
            self._hand_frames += 1
            if (not self._hand_latched and self._hand_frames >= 3
                    and now - self._hand_since >= 0.30):
                self._hand_latched = True
                if not both:
                    events.extend(self._emit_event("hand_up", now))
        else:
            if self._hand_absent is None:
                self._hand_absent = now
            if now - self._hand_absent >= 0.6:
                self._hand_since = None
                self._hand_frames = 0
                self._hand_latched = False
        for side, history in self._wave_history.items():
            if side not in positions:
                history.clear()
                continue
            history.append((now, positions[side]))
            while history and now - history[0][0] > 1.6:
                history.popleft()
            if len(history) < 5 or now - history[0][0] < 0.35:
                continue
            anchor = history[0][1]
            direction, reversals = 0, 0
            for _, position in history:
                delta = position - anchor
                if abs(delta) >= 0.20:
                    next_direction = 1 if delta > 0 else -1
                    if direction and direction != next_direction:
                        reversals += 1
                    direction, anchor = next_direction, position
            if reversals >= 2 and max(v for _, v in history) - min(v for _, v in history) >= 0.50:
                events.extend(self._emit_event("wave", now))
        return tuple(events)

    def _object(self, frame: np.ndarray, canvas: np.ndarray, *, head_only: bool) -> VisionResult:
        self._ensure_model()
        if self._class_id is None:
            raise ValueError(f"Model has no class named {self.config.target_class!r}")
        if self._reset_tracker:
            predictor = getattr(self._model, "predictor", None)
            for tracker in getattr(predictor, "trackers", ()) or ():
                if hasattr(tracker, "reset"):
                    tracker.reset()
            self._reset_tracker = False
        options: dict[str, Any] = self._inference_options() | {
            "persist": True, "tracker": "bytetrack.yaml", "verbose": False,
            "conf": self.config.detection_confidence, "classes": [self._class_id],
        }
        try:
            prediction = self._model.track(frame, **options)
        except Exception as exc:
            raise RuntimeError(f"YOLO tracking failed ({self.config.device or 'automatic device'}): {exc}") from exc
        self._detections = self._read_detections(prediction, frame)
        self._draw_detections(canvas, self._detections)
        self._status = f"AI ready: {len(self._detections)} detections; tracking {self.config.target_class}"
        candidates = []
        height, width = frame.shape[:2]
        for detection in self._detections:
            if detection.label != self.config.target_class or detection.track_id is None:
                continue
            x1, y1, x2, y2 = detection.bbox
            area = (x2 - x1) * (y2 - y1) / (width * height)
            candidates.append((detection.track_id, detection.bbox, detection.confidence, area))
        if not candidates:
            reason = "Detected but no track ID yet; body stopped" if self._detections else "Tracked target missing"
            return self._search(canvas, reason, head_only, frame)
        if self._track_id is None:
            # Pick the most prominent sure target once. Later frames must keep its ID.
            sure = [item for item in candidates if item[2] >= LOCK_CONFIDENCE]
            if not sure:
                return self._stopped(canvas, "Person not sure yet; body stopped", centered=not head_only)
            self._track_id = max(sure, key=lambda item: item[3])[0]
        selected = next((item for item in candidates if item[0] == self._track_id), None)
        now = time.monotonic()
        if selected is None and self._track_box is not None and now - self._track_seen_at <= REASSOCIATE_S:
            # The tracker often renumbers the same person after blur or a fast
            # head turn. Keep following only a box that overlaps where the
            # locked person just was; a different person elsewhere is not taken.
            overlap, nearest = max(((_iou(self._track_box, item[1]), item) for item in candidates),
                                   key=lambda pair: pair[0])
            if overlap >= REASSOCIATE_IOU:
                self._track_id = nearest[0]
                selected = nearest
        if selected is None and now - self._track_seen_at > REASSOCIATE_S:
            # Gone for longer than a renumbering: take whoever is clearly a person
            # now, preferring one where the lost person was. The safety controller
            # decides whether the run is still allowed to move.
            sure = [item for item in candidates if item[2] >= LOCK_CONFIDENCE]
            if sure:
                last = self._track_box
                selected = max(sure, key=lambda item: ((_iou(last, item[1]) if last else 0.0), item[3]))
                self._track_id = selected[0]
        if selected is None:
            return self._search(canvas, f"Locked ID {self._track_id} lost; searching", head_only, frame)
        _, (x1, y1, x2, y2), confidence, area_ratio = selected
        self._track_box = (float(x1), float(y1), float(x2), float(y2))
        self._track_seen_at = now
        self._track_side = 1 if (x1 + x2) / 2 > width / 2 else -1
        self._forget_spin()
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(canvas, f"{self.config.target_class} ID {self._track_id} {confidence:.2f}",
                    (int(x1), max(30, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 0), 1, cv2.LINE_AA)
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        if head_only:
            if not self._head_enabled:
                self._last_head_time = None
                return VisionResult(reason="Head target ready; motion disarmed", target_visible=True,
                                    pan_deg=self._pan, tilt_deg=self._tilt, annotated=canvas,
                                    track_id=self._track_id, area_ratio=area_ratio)
            now = time.monotonic()
            delta = 0.1 if self._last_head_time is None else min(0.2, max(0.0, now - self._last_head_time))
            self._last_head_time = now
            error_x = (center_x - width / 2) / (width / 2)
            error_y = (center_y - height / 2) / (height / 2)
            # A soft dead zone: speed grows from zero at its edge instead of
            # jumping on and off there.
            self._pan = float(np.clip(self._pan - _soft_deadband(error_x, .06) * HEAD_GAIN_PAN * delta, -55, 55))
            self._tilt = float(np.clip(self._tilt + _soft_deadband(error_y, .08) * HEAD_GAIN_TILT * delta, -14, 24))
            return VisionResult(reason="Head tracking; body stopped", target_visible=True,
                                pan_deg=self._pan, tilt_deg=self._tilt, annotated=canvas,
                                track_id=self._track_id, area_ratio=area_ratio)
        if area_ratio >= self.config.target_area_ratio:
            return self._stopped(canvas, "Target appears large: stop (not measured distance)",
                                 visible=True, area=area_ratio)
        left, right = self._approach(center_x, width, area_ratio)
        result = VisionResult(left, right, "Follow locked ID using image cues", True,
                              0.0, 0.0, canvas, self._track_id, area_ratio)
        result.blocked = self._view_still(frame, left, right, area_ratio)
        return result

    def _view_still(self, frame: np.ndarray, left: float, right: float, area: float) -> bool:
        """Wheels told to drive but the background does not move: stuck, slipping."""
        small = self._small_gray(frame)
        now = time.monotonic()
        background = self._background_mask(frame.shape)
        if max(abs(left), abs(right)) < STILL_MIN_MM_S or background is None:
            self._still_prev = None
            self._still_since = None
            return False
        if self._still_prev is None:
            self._still_prev, self._still_since, self._still_area = small, now, area
            return False
        change = float(np.mean(np.abs(small - self._still_prev)[background]))
        if change >= STILL_CHANGE or area > self._still_area * STILL_GROWTH:
            # It moved (or the person got closer): a new still stretch starts here.
            self._still_prev, self._still_since, self._still_area = small, now, area
            return False
        return now - self._still_since >= STILL_S

    def _background_mask(self, shape: tuple[int, ...]) -> np.ndarray | None:
        """64x48 cells outside the followed person (with a margin); None if too few."""
        mask = np.ones((48, 64), bool)
        if self._track_box is not None:
            height, width = shape[:2]
            x1, y1, x2, y2 = self._track_box
            pad_x, pad_y = .1 * (x2 - x1), .1 * (y2 - y1)
            c1, c2 = int(max(0, (x1 - pad_x) / width * 64)), int(min(64, math.ceil((x2 + pad_x) / width * 64)))
            r1, r2 = int(max(0, (y1 - pad_y) / height * 48)), int(min(48, math.ceil((y2 + pad_y) / height * 48)))
            mask[r1:r2, c1:c2] = False
        return mask if mask.mean() >= 0.2 else None

    def _approach(self, center_x: float, width: int, area_ratio: float) -> tuple[float, float]:
        error = float(np.clip((center_x - width / 2) / (width / 2), -1, 1))
        if abs(error) < 0.06:
            error = 0.0
        speed = self.config.max_speed_mm_s
        target = self.config.target_area_ratio
        # Cruise at full speed while the target is small and only slow down
        # over the last stretch (from half the stop size to the stop size).
        # The old linear ramp started at zero size, so a person 2 m away was
        # approached at roughly a quarter of the cruise speed.
        slow_from = target * SLOWDOWN_START
        closeness = float(np.clip((target - area_ratio) / (target - slow_from), 0.0, 1.0))
        # Align first when the visible target is far to one side. No blind search.
        forward = speed * closeness * max(0.0, 1.0 - 1.2 * abs(error))
        if forward > 0:
            # Small DC gear motors stick and jerk below a few cm/s.
            forward = max(forward, min(MIN_DRIVE_MM_S, speed))
        # Turning toward the person uses a fixed gain: the image lags the body,
        # and a cruise-proportional spin at high speed would swing past them.
        turn = min(speed, FOLLOW_TURN_SPEED) * 0.60 * error
        return (float(np.clip(forward + turn, -speed, speed)),
                float(np.clip(forward - turn, -speed, speed)))
