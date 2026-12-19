"""Bounded, scripted wheel-and-neck demonstrations; never robot I/O.

Wheel targets are velocities over time, not measured travel or turn angles.
No encoder integration, obstacle avoidance, or return-to-origin claim is made.
The caller must enforce explicit arming, fresh perception, and fault stops.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .expressions import (
    GESTURE_LABELS, GesturePlayer, SHOWCASE_ORDER, SMOOTHSTEP_MAX_DERIVATIVE,
    _finite, _smoothstep5,
)


WHEEL_SPEED_LIMIT = 150.0
WHEEL_ACCEL_LIMIT = 500.0
MAX_DURATION_S = 70.0

# (left mm/s, right mm/s, minimum transition seconds, visible stage).
# Quintic interpolation smooths velocity targets, not actual displacement.
# Each recipe fits inside its head gesture so the showcase stays in step.
_WHEEL_RECIPES = {
    "greet": ((120., 120., .3, "반갑게 다가가기"), (120., 120., .15, "다가가기"),
              (0., 0., .3, "멈춤"), (-120., -120., .3, "제자리로 물러나기"),
              (-120., -120., .15, "물러나기"), (0., 0., .3, "멈춤")),
    "shake": ((-90., 90., .3, "왼쪽으로 홱"), (90., -90., .3, "오른쪽으로 홱"),
              (-90., 90., .3, "다시 왼쪽"), (0., 0., .3, "멈춤")),
    "curious": ((-80., 80., .3, "궁금한 쪽으로 돌기"), (0., 0., .3, "멈춤"),
                (70., 70., .3, "살짝 다가가기"), (0., 0., .3, "멈춤")),
    "scan": ((-110., 110., .4, "왼쪽 살피기"), (-110., 110., .3, "왼쪽 살피기"),
             (0., 0., .3, "멈춤"), (110., -110., .4, "오른쪽 살피기"),
             (110., -110., .3, "오른쪽 살피기"), (0., 0., .3, "멈춤")),
    "dance": ((-80., 80., .2, "씰룩"), (80., -80., .2, "쌜룩"), (-80., 80., .2, "씰룩"),
              (80., -80., .2, "쌜룩"), (0., 0., .2, "멈춤")),
    "surprise": ((-130., -130., .15, "깜짝 뒤로"), (0., 0., .2, "멈춤")),
    "nod": (), "bow": (), "center": (),
}
_SHOWCASE_ORDER = SHOWCASE_ORDER
# Gestures whose wheels+head version actually drives (for UI labels).
DRIVING_GESTURES = frozenset(name for name, recipe in _WHEEL_RECIPES.items() if recipe) | {"showcase"}


def _wheel_clamp(value: float) -> float:
    return max(-WHEEL_SPEED_LIMIT, min(WHEEL_SPEED_LIMIT, value))


def _slew(previous: float, target: float, seconds: float) -> float:
    change = WHEEL_ACCEL_LIMIT * max(0.0, seconds)
    return _wheel_clamp(previous + max(-change, min(change, target - previous)))


@dataclass(frozen=True)
class PerformanceSample:
    name: str
    label: str
    pan_deg: float
    tilt_deg: float
    progress: float
    finished: bool
    left_mm_s: float
    right_mm_s: float
    stage: str = ""


class PerformancePlayer:
    """Compose bounded head gestures with small, finite wheel recipes.

    Incoming finite poses and speeds are clipped to expression/speed limits.
    To interrupt, the caller samples the old player and supplies that sample's
    pose and wheel speeds to ``start``. Rate guarantees apply within the bounded
    input domain. A sample's elapsed time cannot rewind. A terminal centered,
    zero-wheel sample is emitted once, then ``None``.

    Sample timing is software timing; a transport must separately bound changes
    after blocked network calls and retain its stop watchdog. ``cancel`` drops
    output; it does not send a physical stop or run a deceleration afterward.
    """

    def __init__(self):
        self._active = False
        self._name = ""
        self._started_at = 0.0
        self._duration = 0.0
        self._last_elapsed = 0.0
        self._last_wheels = (0.0, 0.0)
        self._head = GesturePlayer()
        self._head_pose = (0.0, 0.0)
        self._times: list[float] = []
        self._velocities: list[tuple[float, float]] = []
        self._stages: list[str] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def duration_s(self) -> float:
        return self._duration

    def start(self, name: str, now: float, pan: float = 0., tilt: float = 0.,
              left: float = 0., right: float = 0.) -> bool:
        now = _finite(now, "now")
        pan, tilt = _finite(pan, "pan"), _finite(tilt, "tilt")
        left, right = _wheel_clamp(_finite(left, "left")), _wheel_clamp(_finite(right, "right"))
        head = GesturePlayer()
        head.start(name, now, pan, tilt)  # validates name before replacing state
        first_head = head.sample(now)
        times, velocities, stages = [0.0], [(left, right)], ["시연 준비"]

        def append(next_left, next_right, minimum, label):
            next_left, next_right = _wheel_clamp(next_left), _wheel_clamp(next_right)
            previous_left, previous_right = velocities[-1]
            seconds = max(minimum,
                          SMOOTHSTEP_MAX_DERIVATIVE * abs(next_left - previous_left) / WHEEL_ACCEL_LIMIT,
                          SMOOTHSTEP_MAX_DERIVATIVE * abs(next_right - previous_right) / WHEEL_ACCEL_LIMIT)
            times.append(times[-1] + seconds)
            velocities.append((next_left, next_right))
            stages.append(label)

        sequence = _SHOWCASE_ORDER if name == "showcase" else (name,)
        head_offset = 0.0
        for index, gesture in enumerate(sequence):
            stage_head = GesturePlayer()
            stage_head.start(gesture, 0., pan if index == 0 else 0.,
                             tilt if index == 0 else 0.)
            head_offset += stage_head.duration_s
            # Begin every stage from zero wheels, including a smooth stop of
            # any supplied velocity when interrupting an earlier performance.
            append(0., 0., .4 if index == 0 else .05, "바퀴 감속·정지")
            for next_left, next_right, minimum, label in _WHEEL_RECIPES[gesture]:
                append(next_left, next_right, minimum, label)
            if times[-1] < head_offset:
                append(0., 0., head_offset - times[-1], f"{GESTURE_LABELS[gesture]} · 바퀴 정지")
        duration = max(head.duration_s, times[-1])
        if duration > MAX_DURATION_S:
            raise ValueError("Performance would exceed 70 seconds")
        if times[-1] < duration:
            append(0., 0., duration - times[-1], "목동작 마무리 · 바퀴 정지")

        self._name = name
        self._started_at = now
        self._duration = duration
        self._last_elapsed = 0.0
        self._last_wheels = (left, right)
        self._head = head
        self._head_pose = (first_head.pan_deg, first_head.tilt_deg)
        self._times = times
        self._velocities = velocities
        self._stages = stages
        self._active = True
        return True

    def sample(self, now: float) -> PerformanceSample | None:
        now = _finite(now, "now")
        if not self._active:
            return None
        elapsed = min(self._duration, max(0.0, self._last_elapsed, now - self._started_at))
        delta = elapsed - self._last_elapsed
        head_sample = self._head.sample(self._started_at + elapsed)
        if head_sample is not None:
            self._head_pose = (head_sample.pan_deg, head_sample.tilt_deg)
        if elapsed >= self._duration:
            target_left, target_right = 0.0, 0.0
            stage = "시연 종료 · 바퀴 정지"
        else:
            index = min(bisect_right(self._times, elapsed) - 1, len(self._times) - 2)
            begin, end = self._times[index:index + 2]
            fraction = _smoothstep5((elapsed - begin) / (end - begin))
            first, last = self._velocities[index:index + 2]
            target_left = first[0] + (last[0] - first[0]) * fraction
            target_right = first[1] + (last[1] - first[1]) * fraction
            stage = self._stages[index + 1]
        left = _slew(self._last_wheels[0], target_left, delta)
        right = _slew(self._last_wheels[1], target_right, delta)
        finished = elapsed >= self._duration and max(abs(left), abs(right)) < 1e-8
        if finished:
            left = right = 0.0
            self._head_pose = (0.0, 0.0)
            self._active = False
        self._last_wheels = (left, right)
        self._last_elapsed = elapsed
        label = f"정해진 주행 시연 · {stage}"
        return PerformanceSample(self._name, label, *self._head_pose,
                                 elapsed / self._duration, finished, left, right, stage)

    def cancel(self):
        self._active = False
        self._head.cancel()
        self._times = []
        self._velocities = []
        self._stages = []
