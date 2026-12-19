"""Pure control rules; independent of OpenCV, YOLO, and the network."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time

MODES = ("observe", "manual", "line", "follow", "marker", "head", "recognize", "present", "perform")
BODY_MODES = frozenset(("line", "follow", "marker"))
EXPLICIT_PREP_MODES = frozenset(("present", "perform"))
VISION_MODES = BODY_MODES | {"head"} | EXPLICIT_PREP_MODES
# Modes that may run with the camera switched off by the operator. The show is
# scripted and manual driving is watched by the operator; everything that
# steers by the image needs the camera.
CAMERA_FREE_MODES = frozenset(("present", "perform", "manual"))
# Scripted wheels+head shows; matches performance.WHEEL_SPEED_LIMIT.
PERFORM_SPEED_LIMIT = 150.0
# Wheel ramp for line/follow/marker while armed (mm/s per second).
BODY_ACCEL_MM_S2 = 800.0
BODY_DECEL_MM_S2 = 1200.0
# Sanity bound for --max-speed only (rejects typos such as 4000); the real top
# speed is whatever the motors and the Mega firmware deliver.
MAX_SPEED_CEILING = 1000.0
# Neck glide time constant for head tracking (seconds).
HEAD_SMOOTHING_S = 0.08
# Person following/looking (with keep_following): a lost person is waited for with
# the wheels at zero, and short camera/Wi-Fi drop-outs pause instead of stopping.
SEARCH_MODES = frozenset(("follow", "head"))
# Follow only: while the person is lost, an on-the-spot turn up to this wheel
# speed (left = -right) may pass, so the robot can look around for them.
SEARCH_TURN_LIMIT_MM_S = 200.0
# Follow: stuck against something (a wheel told to turn that barely does, or
# vision reports a frozen view while driving) -> back off a short way, then
# carry on. Several in a row means it is wedged: stop for a person.
STALL_COMMAND_MM_S = 60.0
STALL_MEASURED_MM_S = 20.0
STALL_RATIO = 0.3              # turning slower than this share of the command counts as stuck
STALL_S = 1.0                  # stuck time added up over commanded moments (search turns come in pulses)
BACKOFF_MM_S = 120.0
BACKOFF_S = 1.0
BACKOFF_COOLDOWN_S = 2.0
BACKOFF_LIMIT = 3
BACKOFF_WINDOW_S = 30.0


@dataclass(frozen=True)
class Telemetry:
    left_mm_s: float
    right_mm_s: float
    pan_deg: float
    tilt_deg: float
    temperature_c: float | None
    humidity_pct: float | None
    error: int

    @classmethod
    def parse(cls, text: str) -> "Telemetry":
        parts = text.strip().split(",")
        if len(parts) != 8 or parts[0] != "ST":
            raise ValueError("Expected ST,left,right,pan,tilt,temp,humidity,error")
        values = [float(v) for v in parts[1:5]]
        optional = [None if v.lower() == "x" else float(v) for v in parts[5:7]]
        error = int(parts[7])
        if not all(math.isfinite(v) for v in values + [x for x in optional if x is not None]):
            raise ValueError("Telemetry contains non-finite numbers")
        if error not in (0, 1, 2):
            raise ValueError("Unknown encoder error code")
        return cls(*values, *optional, error)


@dataclass(frozen=True)
class MotionIntent:
    epoch: int
    frame_at: float
    decided_at: float
    left_mm_s: float = 0
    right_mm_s: float = 0
    target_visible: bool = True
    reason: str = ""
    pan_deg: float | None = None
    tilt_deg: float | None = None
    blocked: bool = False         # vision: driving but the view is not changing


@dataclass(frozen=True)
class ControlOutput:
    mode: str
    epoch: int
    armed: bool
    left_mm_s: float
    right_mm_s: float
    pan_deg: float | None
    tilt_deg: float | None
    reason: str


class SafetyController:
    """Fresh observations authorize short lived motion. Stops are latched.

    All times use monotonic seconds. A successful HTTP response only proves
    local connectivity; ST has no source timestamp or sequence number.
    """

    def __init__(self, max_speed_mm_s: float = 100, frame_timeout_s: float = .6,
                 decision_timeout_s: float = .35, link_timeout_s: float = .6,
                 target_grace_s: float = .8, drive_accel_mm_s2: float | None = None,
                 drive_decel_mm_s2: float | None = None,
                 head_smoothing_s: float | None = None, head_rate_deg_s: float = 160.,
                 keep_following: bool = False):
        if not math.isfinite(max_speed_mm_s) or not 0 < max_speed_mm_s <= MAX_SPEED_CEILING:
            raise ValueError(f"max_speed_mm_s must be in (0, {MAX_SPEED_CEILING:g}]")
        self.max_speed = float(max_speed_mm_s)
        self.frame_timeout = frame_timeout_s
        self.decision_timeout = decision_timeout_s
        self.link_timeout = link_timeout_s
        # A tracked target may vanish for a frame or two (blur, a turned head,
        # a renumbered track). While armed, wait this long with the wheels at
        # zero before treating it as lost. Never moves on a missing target.
        if not math.isfinite(target_grace_s) or not 0 <= target_grace_s <= 2:
            raise ValueError("target_grace_s must be in [0, 2]")
        self.target_grace = float(target_grace_s)
        self._target_seen_at = float("-inf")
        # Follow/head only, when on: a lost person is waited for without a time
        # limit (wheels zero), and a stale camera/link/perception pauses the run
        # instead of ending it; it continues by itself once everything is fresh
        # again and a person is in view. Operator stop, mode/camera changes and
        # faults still end it. False (the default) keeps the strict behaviour;
        # the app turns it on.
        self.keep_following = bool(keep_following)
        self._resume = False
        # Autonomous driving (line/follow/marker) gets new targets once per
        # camera frame and drops to zero on a missed frame. Ramp the armed
        # wheel output so it does not jerk; disarming still zeroes it at once.
        # None (the default) passes targets straight through; the app turns it on.
        for value in (drive_accel_mm_s2, drive_decel_mm_s2):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("drive ramp limits must be positive")
        self.drive_accel = drive_accel_mm_s2
        self.drive_decel = drive_decel_mm_s2 if drive_decel_mm_s2 is not None else drive_accel_mm_s2
        self._ramp = (0.0, 0.0)
        self._ramp_at: float | None = None
        self._sent = (0.0, 0.0)            # last armed wheel output
        self._stall_since: float | None = None
        self._stall_time = 0.0             # stuck time summed while the wheels are told to turn
        self._stall_at: float | None = None
        self._backoff_until = float("-inf")
        self._backoff_ready_at = float("-inf")
        self._hold_until = float("-inf")
        self._backoffs: list[float] = []
        # Head tracking gets a new neck target once per camera frame; follow
        # it with a short time constant so the servo glides between frames.
        if head_smoothing_s is not None and (not math.isfinite(head_smoothing_s) or not 0 < head_smoothing_s <= 1):
            raise ValueError("head_smoothing_s must be in (0, 1]")
        if not math.isfinite(head_rate_deg_s) or head_rate_deg_s <= 0:
            raise ValueError("head_rate_deg_s must be positive")
        self.head_smoothing = head_smoothing_s
        self.head_rate = float(head_rate_deg_s)
        self._head_out: list[float | None] = [None, None]
        self._head_at: float | None = None
        self._camera_on = True
        self._lock = threading.RLock()
        self._mode = "observe"
        self._epoch = 0
        self._armed = False
        self._arm_pending = False
        self._stop_generation = 0
        self._intent: MotionIntent | None = None
        self._frame_at = float("-inf")
        self._link_at = float("-inf")
        self._telemetry: Telemetry | None = None
        self._pose_ready_at = float("inf")
        self._center_requested = False
        self._manual_until = float("-inf")
        self._reason = "DISARMED: select a mode, then SPACE"

    @property
    def mode(self):
        with self._lock:
            return self._mode

    @property
    def epoch(self):
        with self._lock:
            return self._epoch

    @property
    def telemetry(self):
        with self._lock:
            return self._telemetry

    @property
    def arm_pending(self) -> bool:
        """True only after the operator requested presentation preparation."""
        with self._lock:
            return self._arm_pending

    @property
    def stop_generation(self) -> int:
        """Monotonic stop request count, including repeated explicit stops."""
        with self._lock:
            return self._stop_generation

    def _stop(self, reason: str, *, force: bool = False):
        # A repeated report of the same latched fault is not a new request.
        # Explicit stop() calls, including X while already inactive, always are.
        if (force or self._armed or self._arm_pending or self._center_requested
                or reason != self._reason):
            self._stop_generation += 1
        self._armed = False
        self._arm_pending = False
        self._intent = None
        self._manual_until = float("-inf")
        self._center_requested = False
        self._target_seen_at = float("-inf")
        self._ramp = (0.0, 0.0)
        self._ramp_at = None
        self._sent = (0.0, 0.0)
        self._stall_since = None
        self._stall_time, self._stall_at = 0.0, None
        self._backoff_until = float("-inf")
        self._backoff_ready_at = float("-inf")
        self._hold_until = float("-inf")
        if self._mode in EXPLICIT_PREP_MODES:
            self._pose_ready_at = float("inf")
        self._reason = reason
        self._resume = False

    def _pause_or_stop(self, problem: str, stopped: str):
        """Transient trouble: pause a kept-following run, otherwise stop with ``stopped``."""
        if (self._searches() and self._camera_on and not self._arm_pending
                and (self._armed or self._resume)):
            self._stop(f"PAUSED: {problem}; continues when the person is seen")
            self._resume = True
        else:
            self._stop(stopped)

    @property
    def paused(self) -> bool:
        """A kept-following run waiting to continue by itself."""
        with self._lock:
            return self._resume
    def stop(self, reason: str = "STOPPED: press SPACE to restart"):
        with self._lock:
            self._stop(reason, force=True)

    def set_mode(self, mode: str) -> int:
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        with self._lock:
            self._epoch += 1
            self._mode = mode
            self._pose_ready_at = float("inf")
            # Mode entry re-centers the neck; forget the smoothed pose.
            self._head_out = [None, None]
            self._head_at = None
            self._stop(f"DISARMED: {mode}; wait for readiness, then SPACE")
            # Presentation gestures, including their initial centering, require
            # an explicit operator request. Legacy driving/head modes retain
            # their existing mode-entry centering behavior.
            self._center_requested = mode in VISION_MODES and mode not in EXPLICIT_PREP_MODES
            return self._epoch

    @property
    def camera_on(self) -> bool:
        with self._lock:
            return self._camera_on

    def set_camera(self, on: bool) -> None:
        """Operator camera switch. Turning it off stops camera-steered motion."""
        with self._lock:
            self._camera_on = bool(on)
            if (not self._camera_on and (self._armed or self._arm_pending or self._resume)
                    and self._mode not in CAMERA_FREE_MODES):
                self._stop("STOPPED: camera turned off; turn it on, then SPACE", force=True)

    def note_frame(self, received_at: float):
        with self._lock:
            self._frame_at = max(self._frame_at, received_at)

    def note_link(self, telemetry: Telemetry, received_at: float):
        with self._lock:
            self._telemetry = telemetry
            self._link_at = received_at
            if telemetry.error:
                self._stop(f"FAULT: encoder error {telemetry.error}; inspect firmware before reset")

    def link_ok(self, now: float | None = None) -> bool:
        """Display-only: a fresh, fault-free status reply was received."""
        now = time.monotonic() if now is None else now
        with self._lock:
            return (self._telemetry is not None and not self._telemetry.error
                    and 0 <= now - self._link_at <= self.link_timeout)

    def link_failed(self, reason: str):
        with self._lock:
            self._link_at = float("-inf")
            self._pause_or_stop(f"link/status: {reason}", f"FAULT: link/status: {reason}")

    def pose_ready(self, epoch: int, ready_at: float):
        with self._lock:
            if epoch == self._epoch and self._center_requested:
                self._pose_ready_at = ready_at
                self._center_requested = False

    def can_center(self, epoch: int) -> bool:
        with self._lock:
            return (epoch == self._epoch and self._center_requested
                    and (self._mode not in EXPLICIT_PREP_MODES or self._arm_pending))

    def submit(self, intent: MotionIntent) -> bool:
        with self._lock:
            if intent.epoch != self._epoch:
                return False
            numbers = (intent.left_mm_s, intent.right_mm_s, intent.frame_at, intent.decided_at)
            numbers += tuple(x for x in (intent.pan_deg, intent.tilt_deg) if x is not None)
            if not all(math.isfinite(x) for x in numbers):
                self._stop("FAULT: invalid/non-finite perception output")
                return False
            if intent.decided_at < intent.frame_at:
                self._stop("FAULT: inconsistent perception timestamps")
                return False
            if self._intent and intent.decided_at < self._intent.decided_at:
                return False
            self._intent = intent
            if intent.target_visible:
                self._target_seen_at = max(self._target_seen_at, intent.frame_at)
            if (self._armed and self._mode in VISION_MODES
                    and self._mode not in EXPLICIT_PREP_MODES and not intent.target_visible
                    and not self._holding_for_target(intent)):
                self._stop("STOPPED: target lost; inspect view and press SPACE")
            return True

    def _searches(self) -> bool:
        return self.keep_following and self._mode in SEARCH_MODES

    def _holding_for_target(self, intent: MotionIntent) -> bool:
        """Armed, target missing, within the grace period (no limit when kept following)."""
        wait = math.inf if self._searches() else self.target_grace
        return (self._armed and not intent.target_visible
                and 0 <= intent.frame_at - self._target_seen_at <= wait)

    def searching(self, now: float | None = None) -> float | None:
        """Seconds since a kept-following run lost its person, or None."""
        now = time.monotonic() if now is None else now
        with self._lock:
            i = self._intent
            if (not self._searches() or not self._armed or i is None or i.target_visible
                    or not math.isfinite(self._target_seen_at)):
                return None
            return max(0.0, now - self._target_seen_at)

    def _readiness(self, now: float, *, ignore_pose: bool = False) -> str | None:
        if not self._camera_on:
            # Show intents are then stamped by the app loop itself, so their
            # freshness still proves that the loop is alive.
            if self._mode not in CAMERA_FREE_MODES:
                return "camera turned off"
        elif now < self._frame_at or now - self._frame_at > self.frame_timeout:
            return "camera frame missing or stale"
        if now < self._link_at or now - self._link_at > self.link_timeout:
            return "HTTP link/status missing or stale"
        if self._telemetry is None or self._telemetry.error:
            return "encoder fault or missing status"
        if self._mode in VISION_MODES and not ignore_pose:
            if now < self._pose_ready_at:
                return "camera centering/settling"
        if self._mode in VISION_MODES:
            i = self._intent
            if i is None or i.epoch != self._epoch:
                return "waiting for perception"
            if (not i.target_visible and self._mode not in EXPLICIT_PREP_MODES
                    and not self._holding_for_target(i)):
                return "target not visible"
            if now < i.decided_at or now < i.frame_at:
                return "invalid observation time"
            if now - i.frame_at > self.frame_timeout or now - i.decided_at > self.decision_timeout:
                return "perception missing or stale"
            if not ignore_pose and i.frame_at < self._pose_ready_at:
                return "waiting for a frame after camera centering"
        return None

    def arm(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._mode in ("observe", "recognize"):
                self._reason = "Recognition preview only; choose a motion mode (1..5, 7 or 8)"
                return False
            if self._mode in EXPLICIT_PREP_MODES and self._arm_pending:
                # Repeated requests must not restart the settling interval.
                return False
            problem = self._readiness(now, ignore_pose=self._mode in EXPLICIT_PREP_MODES)
            if problem:
                self._reason = f"NOT READY: {problem}"
                return False
            if self._mode in EXPLICIT_PREP_MODES and not self._armed:
                self._arm_pending = True
                self._center_requested = True
                self._pose_ready_at = float("inf")
                self._reason = f"PREPARING: {self._mode}; centering, then a fresh camera decision"
                return False
            self._armed = True
            self._reason = f"ARMED: {self._mode}"
            return True

    def finish_preparation(self, now: float | None = None) -> bool:
        """Arm once after the requested center/settle and a new observation.

        Called by the app loop; it does not invent a new frame or decision
        timestamp. A fault or stale preflight input cancels the request, so a
        later recovery cannot silently re-arm the robot.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._mode not in EXPLICIT_PREP_MODES or not self._arm_pending:
                return False
            problem = self._readiness(now, ignore_pose=True)
            if problem:
                self._stop(f"STOPPED during preparation: {problem}; SPACE to restart")
                return False
            problem = self._readiness(now)
            if problem:
                self._reason = f"PREPARING: {problem}"
                return False
            self._arm_pending = False
            self._armed = True
            self._reason = f"ARMED: {self._mode}"
            return True

    def toggle(self, now: float | None = None) -> bool:
        with self._lock:
            if self._armed or self._arm_pending or self._resume:
                self._stop("STOPPED by operator; SPACE to restart", force=True)
                return False
            return self.arm(now)

    def manual(self, left: float, right: float, now: float | None = None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._mode != "manual" or not self._armed:
                return False
            if not all(math.isfinite(v) for v in (left, right)):
                self._stop("FAULT: invalid manual command")
                return False
            self._intent = MotionIntent(self._epoch, self._frame_at, now, left, right, reason="manual pulse")
            self._manual_until = now + .25
            return True

    def output(self, now: float | None = None) -> ControlOutput:
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._armed or self._arm_pending:
                problem = self._readiness(now, ignore_pose=self._arm_pending)
                if problem:
                    self._pause_or_stop(problem, f"STOPPED: {problem}; SPACE to restart")
            elif self._resume and self._readiness(now) is None:
                # Fresh camera, link and perception again, and a person in view.
                self._resume = False
                self._armed = True
                self._reason = f"ARMED: {self._mode} (continued by itself)"
            left = right = 0.0
            pan = tilt = None
            if self._armed and self._intent and self._intent.target_visible is False \
                    and self._mode not in EXPLICIT_PREP_MODES:
                # Holding for a missing target: wheels zero, neck still, except
                # a kept-following run may turn on the spot to look for them.
                i = self._intent
                if (self._searches() and self._mode in BODY_MODES
                        and abs(i.left_mm_s + i.right_mm_s) < 1e-6
                        and abs(i.left_mm_s) <= min(SEARCH_TURN_LIMIT_MM_S, self.max_speed)):
                    left, right = i.left_mm_s, i.right_mm_s
            elif self._armed and self._intent:
                i = self._intent
                if (self._mode in BODY_MODES or self._mode == "perform"
                        or (self._mode == "manual" and now <= self._manual_until)):
                    limit = min(self.max_speed, PERFORM_SPEED_LIMIT) if self._mode == "perform" else self.max_speed
                    left = max(-limit, min(limit, i.left_mm_s))
                    right = max(-limit, min(limit, i.right_mm_s))
                if self._mode in ("head", "present", "perform"):
                    pan = None if i.pan_deg is None else max(-60., min(60., i.pan_deg))
                    tilt = None if i.tilt_deg is None else max(-15., min(25., i.tilt_deg))
            if self._armed and self._mode == "follow":
                left, right = self._unstick(left, right, now)
            if self._armed and self._mode in BODY_MODES and self.drive_accel is not None:
                left, right = self._ramped(left, right, now)
            self._sent = (left, right) if self._armed else (0.0, 0.0)
            if self._armed and self._mode == "head" and self.head_smoothing is not None:
                pan, tilt = self._smoothed_head(pan, tilt, now)
            return ControlOutput(self._mode, self._epoch, self._armed, left, right, pan, tilt, self._reason)

    def _unstick(self, left: float, right: float, now: float) -> tuple[float, float]:
        """Follow only: back off a short way when the robot is stuck."""
        telemetry = self._telemetry
        fresh = telemetry is not None and 0 <= now - self._link_at <= self.link_timeout
        measured = (telemetry.left_mm_s, telemetry.right_mm_s) if fresh else None

        def stalled():
            return measured is not None and any(
                abs(sent) >= STALL_COMMAND_MM_S
                and (abs(real) < max(STALL_MEASURED_MM_S, STALL_RATIO * abs(sent)) or real * sent < 0)
                for sent, real in zip(self._sent, measured))

        speed = min(BACKOFF_MM_S, self.max_speed)
        if now < self._backoff_until:
            # Blocked behind as well: give up backing at once.
            if stalled() and self._sent[0] < 0 and self._sent[1] < 0:
                if self._stall_since is None:
                    self._stall_since = now
                elif now - self._stall_since >= STALL_S / 2:
                    # Wedged both ways: hold still for a moment, not ram ahead.
                    self._backoff_until = now
                    self._hold_until = now + BACKOFF_COOLDOWN_S
                    self._backoff_ready_at = self._hold_until
                    self._stall_since = None
                    self._reason = f"ARMED: {self._mode}"
                    return 0.0, 0.0
            else:
                self._stall_since = None
            return -speed, -speed
        if self._reason.startswith("BACKING OFF"):
            self._reason = f"ARMED: {self._mode}"
        if now < self._hold_until:
            return 0.0, 0.0
        if now < self._backoff_ready_at:
            self._stall_since = None
            self._stall_time, self._stall_at = 0.0, None
            return left, right
        if measured is not None and any(abs(sent) >= STALL_COMMAND_MM_S for sent in self._sent):
            # Add up stuck time only while the wheels are told to turn: a search
            # turn is 0.45 s on, 0.55 s off, so a plain timer never reached 1 s.
            dt = 0.0 if self._stall_at is None else min(max(now - self._stall_at, 0.0), .25)
            self._stall_at = now
            self._stall_time = self._stall_time + dt if stalled() else 0.0
        else:
            self._stall_at = None              # holding between turns: pause, keep the sum
        wheels = self._stall_time >= STALL_S - 1e-9
        view = bool(self._intent and self._intent.blocked)
        if not (wheels or view):
            return left, right
        self._stall_since = None
        self._stall_time, self._stall_at = 0.0, None
        self._backoffs = [at for at in self._backoffs if now - at < BACKOFF_WINDOW_S] + [now]
        if len(self._backoffs) >= BACKOFF_LIMIT:
            self._backoffs = []
            self._stop("STOPPED: stuck again and again; move NOVA, then SPACE")
            return 0.0, 0.0
        self._backoff_until = now + BACKOFF_S
        self._backoff_ready_at = self._backoff_until + BACKOFF_COOLDOWN_S
        self._ramp = (0.0, 0.0)            # the wheels are not turning anyway
        self._reason = f"BACKING OFF: {'wheels stuck' if wheels else 'view not changing'}"
        return -speed, -speed

    def _smoothed_head(self, pan, tilt, now: float):
        """First-order glide toward the latest neck target, rate limited.

        A missing target (None) holds that axis and keeps its smoothed state.
        """
        elapsed = 0.0 if self._head_at is None else now - self._head_at
        if elapsed < 0:
            return tuple(self._head_out)  # an older timestamp never advances it
        elapsed = min(.2, elapsed)
        self._head_at = now
        blend = 1 - math.exp(-elapsed / self.head_smoothing)
        result = []
        for axis, target in enumerate((pan, tilt)):
            current = self._head_out[axis]
            if target is None:
                result.append(None)
                continue
            if current is None:
                current = target
            else:
                step = (target - current) * blend
                cap = self.head_rate * elapsed
                current += max(-cap, min(cap, step))
            self._head_out[axis] = current
            result.append(current)
        return tuple(result)

    def _ramped(self, left: float, right: float, now: float) -> tuple[float, float]:
        """Limit armed autonomous wheel changes by elapsed time (any caller)."""
        if self._ramp_at is None:
            # First armed output: start from rest.
            self._ramp_at = now
        elapsed = min(.2, now - self._ramp_at)
        if elapsed < 0:
            return self._ramp  # an older timestamp never advances the ramp
        result = []
        for current, target in zip(self._ramp, (left, right)):
            speeding_up = abs(target) > abs(current) and current * target >= 0
            step = (self.drive_accel if speeding_up else self.drive_decel) * elapsed
            result.append(current + max(-step, min(step, target - current)))
        self._ramp = (result[0], result[1])
        self._ramp_at = now
        return self._ramp
