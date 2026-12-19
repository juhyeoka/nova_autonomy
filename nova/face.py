"""Which face NOVA's LCD (and the laptop face) shows; pure rules, no I/O.

The Mega firmware v3 draws the faces (firmware/NOVA_main/face.h). The index
of each name in FACES is the number sent as ``E <n>``; keep both in step.
``L x y`` points the pupils: x + is the robot's left (like ``P``), y + is down,
both -100..100. Older firmware ignores both commands.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math

from . import climate
from .expressions import SHOWCASE_ORDER, _PRESETS

FACES = ("normal", "happy", "surprised", "sad", "angry", "sleepy", "love", "curious",
         "dizzy", "focused", "closed", "squeeze", "excited", "hot", "cold", "thirsty")
FACE_IDS = {name: index for index, name in enumerate(FACES)}
FACE_LABELS = {
    "normal": "보통", "happy": "기쁨", "surprised": "놀람", "sad": "슬픔", "angry": "화남",
    "sleepy": "졸림", "love": "사랑", "curious": "궁금", "dizzy": "어지러움", "focused": "집중",
    "closed": "감음", "squeeze": "찡긋", "excited": "신남",
    "hot": "더움", "cold": "추움", "thirsty": "목마름",
}
# Dashboard buttons, left to right.
MANUAL_FACES = ("happy", "surprised", "sad", "angry", "sleepy", "love", "curious")
GESTURE_FACES = {
    "greet": "happy", "nod": "happy", "shake": "squeeze", "curious": "curious",
    "scan": "focused", "dance": "excited", "surprise": "surprised", "bow": "closed",
    "center": "normal",
}

# Showcase = the gestures in SHOWCASE_ORDER back to back; find the part by time.
_SHOWCASE_ENDS = []
_total = 0.0
for _name in SHOWCASE_ORDER:
    _total += sum(step[2] for step in _PRESETS[_name])
    _SHOWCASE_ENDS.append(_total)


def showcase_part(progress: float) -> str:
    """The gesture playing at ``progress`` (0..1) of the full show."""
    if not math.isfinite(progress):
        return SHOWCASE_ORDER[0]
    at = max(0.0, min(1.0, progress)) * _SHOWCASE_ENDS[-1]
    index = min(bisect_right(_SHOWCASE_ENDS, at), len(SHOWCASE_ORDER) - 1)
    return SHOWCASE_ORDER[index]


@dataclass(frozen=True)
class FaceInputs:
    mode: str = "observe"
    armed: bool = False
    fault: bool = False
    camera_on: bool = True
    gesture: str = ""            # playing gesture in the show, else ""
    gesture_progress: float = 0.0
    target_found: bool = False   # follow/head: the person is in view
    person_seen: bool = False    # any person detected
    pan_deg: float = 0.0
    tilt_deg: float = 0.0
    target_x: float | None = None  # target centre in the image, -1 (left) .. 1 (right)
    target_y: float | None = None  # -1 (top) .. 1 (bottom)
    temp_c: float | None = None    # room sensor on top of the robot
    humidity_pct: float | None = None


def auto_face(inputs: FaceInputs, mood: str = "") -> str:
    """``mood`` (from the room sensor) replaces the plain face while NOVA is idle."""
    if inputs.fault:
        return "dizzy"
    mode = inputs.mode
    idle = mood if mood in FACE_IDS else "normal"
    if mode in ("present", "perform"):
        if inputs.gesture:
            name = showcase_part(inputs.gesture_progress) if inputs.gesture == "showcase" else inputs.gesture
            return GESTURE_FACES.get(name, "normal")
        if not inputs.camera_on and not inputs.armed:
            return "sleepy"
        return "normal" if inputs.armed else idle
    if not inputs.camera_on:
        return "sleepy"
    if mode == "follow":
        if inputs.armed:
            return "focused" if inputs.target_found else "curious"
        return "happy" if inputs.target_found else idle
    if mode == "head":
        if inputs.armed:
            return "normal" if inputs.target_found else "curious"
        return "happy" if inputs.target_found else idle
    if mode in ("observe", "recognize"):
        return "happy" if inputs.person_seen else idle
    return "normal" if inputs.armed else idle


def look(inputs: FaceInputs) -> tuple[int, int]:
    """Pupil direction for ``L``: toward the person, or along the neck in the show."""
    if inputs.mode in ("present", "perform"):
        x, y = inputs.pan_deg / 55, inputs.tilt_deg / 24
    elif inputs.target_x is not None and inputs.target_y is not None and inputs.camera_on:
        # The image is the robot's view: the image's left is the robot's left.
        x, y = -inputs.target_x, inputs.target_y
    else:
        x = y = 0.0
    def scale(value):
        value = value if math.isfinite(value) else 0.0
        return int(round(max(-1.0, min(1.0, value)) * 100))
    return scale(x), scale(y)


class FaceDirector:
    """Automatic faces, plus a face the operator clicks that holds for a while."""

    def __init__(self, hold_s: float = 6.0):
        self.hold_s = float(hold_s)
        self._manual = ""
        self._manual_until = float("-inf")
        self._mood = ""

    def pick(self, name: str, now: float) -> None:
        if name not in FACE_IDS:
            raise ValueError(f"Unknown face: {name}")
        self._manual, self._manual_until = name, now + self.hold_s

    @property
    def manual(self) -> str:
        return self._manual

    def face(self, inputs: FaceInputs, now: float) -> str:
        if inputs.fault:
            return "dizzy"
        if self._manual and now < self._manual_until:
            return self._manual
        self._manual = ""
        self._mood = climate.mood(inputs.temp_c, inputs.humidity_pct, self._mood)
        return auto_face(inputs, self._mood)
