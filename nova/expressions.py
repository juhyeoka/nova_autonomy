"""Finite pan/tilt presentation gestures with no robot or network I/O.

These are scripted neck expressions. NOVA has no roll axis: ``curious`` uses
pan and tilt, and does not claim to lean the head sideways. The caller remains
responsible for arming, fresh perception, command transport, and stopping.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math


# Expression limits stay inside the controller's hardware clip (pan ±60,
# tilt -15..25). The rates suit MG996R neck servos; at 20 Hz a peak-rate
# segment changes the commanded angle by at most 8° (pan) / 6° (tilt).
PAN_LIMIT = 55.0
TILT_MIN = -14.0
TILT_MAX = 24.0
PAN_RATE_LIMIT = 160.0
TILT_RATE_LIMIT = 120.0
SMOOTHSTEP_MAX_DERIVATIVE = 1.875

GESTURE_LABELS = {
    "greet": "반가운 인사",
    "nod": "끄덕끄덕",
    "shake": "도리도리",
    "curious": "갸웃 (궁금해요)",
    "scan": "두리번 둘러보기",
    "dance": "신나는 춤",
    "surprise": "깜짝 놀람",
    "bow": "꾸벅 인사",
    "center": "정면 보기",
    "showcase": "전체 쇼 (정해진 순서)",
}
GESTURE_NAMES = tuple(GESTURE_LABELS)
SHOWCASE_ORDER = ("greet", "nod", "shake", "curious", "scan", "dance", "surprise", "bow")

# Every entry is (logical pan, logical tilt, minimum transition duration).
# Positive pan looks left; positive tilt looks down. The compiler lengthens
# transitions as necessary, including the initial move from the caller's pose.
_PRESETS = {
    "greet": ((0., -12., .3), (-28., -9., .35), (28., -9., .45), (0., 22., .35),
              (0., -10., .35), (0., 0., .3)),
    "nod": ((0., 22., .25), (0., -8., .25), (0., 20., .25), (0., -6., .25),
            (0., 16., .25), (0., 0., .3)),
    "shake": ((-38., 0., .3), (38., 0., .3), (-36., 0., .3), (36., 0., .3),
              (-24., 0., .3), (0., 0., .3)),
    "curious": ((32., -12., .35), (32., -12., .45), (38., -7., .15), (32., -12., .15),
                (-24., 10., .4), (-24., 10., .35), (0., 0., .35)),
    "scan": ((-52., -6., .5), (-52., -6., .3), (52., -6., .5), (52., -6., .3),
             (0., 0., .5)),
    "dance": ((-24., -12., .2), (24., -12., .2), (-24., 8., .2), (24., 8., .2),
              (-24., -12., .2), (24., -12., .2), (0., 20., .2), (0., -12., .2),
              (0., 0., .25)),
    "surprise": ((0., -14., .15), (0., -14., .45), (-10., -12., .12), (10., -12., .15),
                 (0., -14., .12), (0., 0., .4)),
    "bow": ((0., 24., .4), (0., 24., .7), (0., -8., .4), (0., 0., .25)),
    "center": ((0., 0., .3),),
}
_PRESETS["showcase"] = tuple(
    point
    for name in SHOWCASE_ORDER
    for point in _PRESETS[name]
)


def _finite(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _clamp_pose(pan: float, tilt: float) -> tuple[float, float]:
    return (max(-PAN_LIMIT, min(PAN_LIMIT, pan)),
            max(TILT_MIN, min(TILT_MAX, tilt)))


def _smoothstep5(fraction: float) -> float:
    """Quintic easing: zero velocity and acceleration at either endpoint."""
    fraction = max(0.0, min(1.0, fraction))
    value = fraction ** 3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
    return max(0.0, min(1.0, value))


@dataclass(frozen=True)
class GestureSample:
    name: str
    label: str
    pan_deg: float
    tilt_deg: float
    progress: float
    finished: bool


class GesturePlayer:
    """A deterministic player; time comes solely from the caller.

    ``start`` replaces the previous script and starts at the supplied pose
    clipped to this player's limits. The caller should sample the previous
    gesture first and pass that pose when interrupting an active gesture.
    The rate guarantee applies within the player's bounded pose range; an
    out-of-range incoming actuator pose must first be reconciled by the caller.
    Backward clock samples cannot rewind a gesture. The last, centered sample
    is returned once, after which ``sample`` returns ``None``.
    """

    def __init__(self):
        self._active = False
        self._name = ""
        self._started_at = 0.0
        self._last_elapsed = 0.0
        self._times: list[float] = []
        self._poses: list[tuple[float, float]] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def duration_s(self) -> float:
        return self._times[-1] if self._times else 0.0

    def start(self, name: str, now: float, pan: float = 0.,
              tilt: float = 0.) -> bool:
        if name not in _PRESETS:
            raise ValueError(f"Unknown gesture {name!r}; choose {', '.join(GESTURE_NAMES)}")
        now = _finite(now, "now")
        pan = _finite(pan, "pan")
        tilt = _finite(tilt, "tilt")
        initial = _clamp_pose(pan, tilt)
        times = [0.0]
        poses = [initial]
        for next_pan, next_tilt, minimum_seconds in _PRESETS[name]:
            next_pose = _clamp_pose(next_pan, next_tilt)
            previous_pan, previous_tilt = poses[-1]
            seconds = max(minimum_seconds,
                          SMOOTHSTEP_MAX_DERIVATIVE * abs(next_pose[0] - previous_pan) / PAN_RATE_LIMIT,
                          SMOOTHSTEP_MAX_DERIVATIVE * abs(next_pose[1] - previous_tilt) / TILT_RATE_LIMIT)
            times.append(times[-1] + seconds)
            poses.append(next_pose)
        self._name = name
        self._started_at = now
        self._last_elapsed = 0.0
        self._times = times
        self._poses = poses
        self._active = True
        return True

    def sample(self, now: float) -> GestureSample | None:
        now = _finite(now, "now")
        if not self._active:
            return None
        elapsed = max(0.0, self._last_elapsed, now - self._started_at)
        duration = self._times[-1]
        elapsed = min(elapsed, duration)
        self._last_elapsed = elapsed
        finished = elapsed >= duration
        if finished:
            pan, tilt = self._poses[-1]
            self._active = False
        else:
            index = min(bisect_right(self._times, elapsed) - 1,
                        len(self._times) - 2)
            begin, end = self._times[index:index + 2]
            fraction = _smoothstep5((elapsed - begin) / (end - begin))
            first, last = self._poses[index:index + 2]
            pan = first[0] + (last[0] - first[0]) * fraction
            tilt = first[1] + (last[1] - first[1]) * fraction
        pan, tilt = _clamp_pose(pan, tilt)
        return GestureSample(self._name, GESTURE_LABELS[self._name], pan,
                             tilt, elapsed / duration, finished)

    def cancel(self):
        """Drop the script; this does not issue a centering or robot command."""
        self._active = False
        self._times = []
        self._poses = []


class PresentationReactor:
    """Map recognized events to varied expressions with one global cooldown.

    This is an event rule, not gesture/person identity recognition. Only the
    caller decides whether the robot is in presentation mode and armed.
    """

    # Specific gestures take precedence over the generic arrival event.
    _EVENT_GESTURES = (("both_hands_up", "bow"), ("wave", "greet"),
                       ("hand_up", "nod"), ("person_entered", "greet"))

    def __init__(self, cooldown_s: float = 8.0):
        self.cooldown_s = _finite(cooldown_s, "cooldown_s")
        if self.cooldown_s <= 0:
            raise ValueError("cooldown_s must be positive")
        self._last_trigger_at: float | None = None

    def react(self, events: tuple[str, ...], now: float) -> str | None:
        now = _finite(now, "now")
        gesture = next((gesture for event, gesture in self._EVENT_GESTURES
                        if event in events), None)
        if gesture is None:
            return None
        if (self._last_trigger_at is not None
                and now - self._last_trigger_at < self.cooldown_s):
            return None
        self._last_trigger_at = now
        return gesture
