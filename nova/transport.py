"""NOVA HTTP transport. Construction is inert; explicit start() opens I/O."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from urllib.parse import urlparse

from .core import VISION_MODES, SafetyController, Telemetry


def normalize_robot_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "http" or not parsed.hostname or parsed.path not in ("", "/"):
        raise ValueError("Robot URL must be an HTTP origin, e.g. http://192.168.4.1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Robot URL must not contain credentials/query/fragment")
    return f"http://{parsed.netloc}"


class RobotHTTP:
    def __init__(self, robot: str, timeout: float = .2, session=None):
        self.robot = normalize_robot_url(robot)
        self.timeout = timeout
        if session is None:
            import requests
            session = requests.Session()
            session.trust_env = False  # don't send local robot requests via HTTP proxy
        self.session = session

    def command(self, command: str) -> Telemetry:
        r = self.session.get(self.robot + "/cmd", params={"c": command}, timeout=(self.timeout, self.timeout))
        r.raise_for_status()
        return Telemetry.parse(r.text)

    def status(self) -> Telemetry:
        r = self.session.get(self.robot + "/status", timeout=(self.timeout, self.timeout))
        r.raise_for_status()
        return Telemetry.parse(r.text)

    def close(self):
        self.session.close()


@dataclass(frozen=True)
class FramePacket:
    sequence: int
    received_at: float
    frame: object


class LatestCamera:
    """Only the most recently decoded frame is retained, never a FIFO queue.

    received_at is a laptop timestamp, not the ESP32 exposure time.
    """

    def __init__(self, robot: str, flip: int | None = -1):
        self.robot = normalize_robot_url(robot)
        parsed = urlparse(self.robot)
        self.stream = f"http://{parsed.hostname}:81/stream"
        self.flip = flip
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest: FramePacket | None = None
        self._sequence = 0
        self.error = "waiting for camera"
        self._enabled = threading.Event()
        self._enabled.set()
        self._thread = threading.Thread(target=self._run, name="nova-camera", daemon=True)

    def start(self):
        self._thread.start()

    def latest(self):
        with self._lock:
            return self._latest

    @property
    def enabled(self) -> bool:
        return self._enabled.is_set()

    def set_enabled(self, on: bool) -> None:
        """Off closes the stream (saves Wi-Fi for commands) and drops the last frame."""
        with self._lock:
            if on:
                if not self._enabled.is_set():
                    self.error = "waiting for camera"
                self._enabled.set()
            else:
                self._enabled.clear()
                self._latest = None
                self.error = ""

    def set_flip(self, flip: int | None):
        if flip not in (None, -1, 0, 1):
            raise ValueError("Invalid image orientation")
        with self._lock:
            self.flip = flip

    def _run(self):
        import cv2
        import numpy as np
        import requests
        with requests.Session() as session:
            session.trust_env = False
            while not self._stop.is_set():
                if not self._enabled.is_set():
                    self._stop.wait(.1)
                    continue
                try:
                    with session.get(self.stream, stream=True, timeout=(.5, .35)) as response:
                        response.raise_for_status()
                        buffer = bytearray()
                        for chunk in response.iter_content(chunk_size=1024):
                            if self._stop.is_set():
                                return
                            if not self._enabled.is_set():
                                break
                            buffer.extend(chunk)
                            while True:
                                start = buffer.find(b"\xff\xd8")
                                end = buffer.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                                if start < 0 or end < 0:
                                    break
                                jpeg = bytes(buffer[start:end + 2])
                                del buffer[:end + 2]
                                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                                if frame is None:
                                    continue
                                if self.flip is not None:
                                    frame = cv2.flip(frame, self.flip)
                                self._sequence += 1
                                packet = FramePacket(self._sequence, time.monotonic(), frame)
                                with self._lock:
                                    if not self._enabled.is_set():
                                        break
                                    self._latest = packet
                                self.error = ""
                            if len(buffer) > 2_000_000:
                                raise ValueError("Camera JPEG buffer exceeded 2 MB")
                except Exception as exc:
                    if self._enabled.is_set():
                        self.error = f"{type(exc).__name__}: {exc}"
                    self._stop.wait(.25)

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(2)


class DeliveryCheck:
    """Did the Mega act on the neck commands we sent?

    Commands reach the Mega over one wire (camera board TX -> Mega RX2) and
    its ST report comes back over another. With only the command wire off,
    video, temperature and wheel speeds all look live while nothing moves.
    The Mega reports the neck angle it was told, so a P that changes the
    angle must show up in ST within a moment.
    """

    WINDOW_S = 1.5               # time for the Mega to take the new angle
    TOLERANCE_DEG = 1.0
    PROBE_DEG = 3                # idle probe: nudge the neck this much, then back
    PROBE_OK_EVERY_S = 60.0
    PROBE_FAIL_EVERY_S = 5.0     # keep checking so a fixed wire clears the warning

    def __init__(self):
        self.ok: bool | None = None  # None: not known yet
        self._expect: float | None = None
        self._sent_at = float("-inf")
        self._probe_at = float("-inf")

    @property
    def waiting(self) -> bool:
        return self._expect is not None

    def sent(self, angle: float, now: float, reported: float | None) -> None:
        """A P went out. Only one that changes the reported angle proves anything."""
        if reported is None or abs(reported - angle) <= self.TOLERANCE_DEG:
            return
        self._expect, self._sent_at = float(angle), now

    def seen(self, telemetry: Telemetry | None, now: float) -> None:
        if self._expect is None or telemetry is None:
            return
        if abs(telemetry.pan_deg - self._expect) <= self.TOLERANCE_DEG:
            self.ok, self._expect = True, None
        elif now - self._sent_at >= self.WINDOW_S:
            self.ok, self._expect = False, None

    def forget(self) -> None:
        """Link lost: check again once it is back."""
        self.ok, self._expect = None, None

    def probe_due(self, now: float) -> bool:
        if self._expect is not None:
            return False
        if self.ok is None:
            return True
        return now - self._probe_at >= (self.PROBE_OK_EVERY_S if self.ok else self.PROBE_FAIL_EVERY_S)

    def probe_angle(self, trim: int, reported: float, now: float) -> int:
        self._probe_at = now
        angle = trim + self.PROBE_DEG
        if abs(reported - angle) <= self.TOLERANCE_DEG:
            angle = trim - self.PROBE_DEG
        return max(-60, min(60, angle))


class CommandWorker:
    """Single sender: evaluates current authorization before each motion request."""

    def __init__(self, controller: SafetyController, client: RobotHTTP, hz: float = 20,
                 check_delivery: bool = False):
        if not math.isfinite(hz) or hz <= 0:
            raise ValueError("hz must be finite and positive")
        self.controller = controller
        self.client = client
        self.period = 1 / hz
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nova-command", daemon=True)
        self.error = ""
        self._epoch = -1
        self._last_servo_at = float("-inf")
        self._last_pan = None
        self._last_tilt = None
        self._last_io_at = float("-inf")
        self._last_motion_at = float("-inf")
        self._last_wheels = None
        self._was_armed = False
        self._was_pending = False
        self._last_reason = ""
        self._seen_stop_generation = controller.stop_generation
        # LCD face (firmware v3 "E n" / "L x y"); never affects motion authority.
        self._face_lock = threading.Lock()
        self._face_wanted: tuple[int, int, int] | None = None
        self._face_sent: int | None = None
        self._face_at = float("-inf")
        self._look_sent: tuple[int, int] | None = None
        self._look_at = float("-inf")
        self._sent_in_step = 0           # robot requests made in the current step()
        # Neck straight-ahead correction in degrees (+ = robot's left), added to
        # every P command. Changing it re-sends the centered neck once.
        self._pan_trim = 0
        self._trim_dirty = False
        # Optional: nudge the idle neck now and then to prove commands arrive.
        self.delivery = DeliveryCheck()
        self._check_delivery = bool(check_delivery)
        self._probe_return = False

    @property
    def delivery_ok(self) -> bool | None:
        """True/False once known; None when unchecked or the check is off."""
        return self.delivery.ok if self._check_delivery else None

    def start(self):
        self._thread.start()

    def set_trim(self, pan_deg: float):
        """Correct where the neck's straight ahead is; applied to every P command."""
        with self._face_lock:
            self._pan_trim = int(round(pan_deg))
            self._trim_dirty = True

    def _send_trim(self, out):
        with self._face_lock:
            dirty, trim = self._trim_dirty, self._pan_trim
            self._trim_dirty = False
        if dirty and not (out.armed and out.mode in ("head", "present", "perform")):
            # Otherwise the next P of the running neck motion already carries it.
            self._send(f"P {trim}")
            self._last_pan = trim
            self._last_servo_at = time.monotonic()

    def set_face(self, face: int, look_x: int = 0, look_y: int = 0):
        """Latest wanted LCD face and pupil direction; step() sends changes."""
        with self._face_lock:
            self._face_wanted = (int(face), int(look_x), int(look_y))

    def _send_face(self):
        with self._face_lock:
            wanted = self._face_wanted
        if wanted is None:
            return
        face, x, y = wanted
        now = time.monotonic()
        # Motion goes first: a busy step (M + P + T) leaves the face for the next one.
        busy = self._sent_in_step
        if busy < 3 and now - self._face_at >= .1 and (face != self._face_sent or now - self._face_at >= 5.0):
            # A periodic repeat re-syncs a Mega that restarted.
            self._send(f"E {face}")
            self._face_sent, self._face_at = face, time.monotonic()
        elif busy < 2 and now - self._look_at >= .15 and (
                self._look_sent is None
                or max(abs(x - self._look_sent[0]), abs(y - self._look_sent[1])) >= 8):
            self._send(f"L {x} {y}")
            self._look_sent, self._look_at = (x, y), time.monotonic()

    def _send(self, command: str):
        if command.startswith("P "):
            last = self.controller.telemetry
            self.delivery.sent(float(command[2:]), time.monotonic(), last.pan_deg if last else None)
        telemetry = self.client.command(command)
        self._sent_in_step += 1
        now = time.monotonic()
        self._last_io_at = now
        self.controller.note_link(telemetry, now)
        self.delivery.seen(telemetry, now)
        return telemetry

    def _status(self):
        telemetry = self.client.status()
        now = time.monotonic()
        self._last_io_at = now
        self.controller.note_link(telemetry, now)
        self.delivery.seen(telemetry, now)
        return telemetry

    def _probe_delivery(self):
        """While idle: move the neck a few degrees and back to prove commands arrive."""
        now = time.monotonic()
        if not self.controller.link_ok(now):
            if not self._probe_return:
                self.delivery.forget()
            return
        out = self.controller.output()
        neck_run = out.armed and out.mode in ("head", "present", "perform")
        if self._probe_return:
            if self.delivery.waiting:
                return
            self._probe_return = False
            if not neck_run:          # a running neck motion sends its own angles
                self._send(f"P {self._pan_trim}")
                self._last_pan = self._pan_trim
                self._last_servo_at = time.monotonic()
            return
        last = self.controller.telemetry
        if (out.armed or self.controller.arm_pending or self._sent_in_step >= 2
                or last is None or not self.delivery.probe_due(now)):
            return
        angle = self.delivery.probe_angle(self._pan_trim, last.pan_deg, now)
        self._send(f"P {angle}")
        self._last_pan = angle
        self._last_servo_at = time.monotonic()
        self._probe_return = True

    def step(self):
        """Send current targets without a queue, with independent heartbeats.

        The 20 Hz scheduler allows changed neck targets every 50 ms. Repeated
        wheel targets use a 10 Hz heartbeat; unchanged axes are never replayed.
        All replies are followed by a fresh authorization check, including
        between P and T. A blocked request cannot authorize an old second axis.
        """
        stop_sent = False
        self._sent_in_step = 0

        def stop_now():
            nonlocal stop_sent
            generation = self.controller.stop_generation
            if not stop_sent or generation != self._seen_stop_generation:
                self._send("S")
                # A newer stop arriving while this HTTP request was in flight
                # remains pending; do not consume it merely by reading it here.
                self._seen_stop_generation = generation
                self._last_wheels = (0, 0)
                self._last_motion_at = time.monotonic()
                stop_sent = True

        def current_authorized(epoch):
            state = self.controller.output()
            if not state.armed or state.epoch != epoch:
                stop_now()
                return None
            return state

        out = self.controller.output()
        started_armed = out.armed
        started_pending = self.controller.arm_pending
        fault_changed = (out.reason != self._last_reason
                         and out.reason.startswith(("FAULT:", "PERCEPTION ERROR:")))
        if (out.epoch != self._epoch or (self._was_armed and not out.armed)
                or (self._was_pending and not started_pending and not out.armed)
                or fault_changed
                or self.controller.stop_generation != self._seen_stop_generation):
            stop_now()
        self._epoch = out.epoch

        # A presentation/perform request can arrive after its mode-entry cycle.
        out = self.controller.output()
        epoch = out.epoch
        if out.mode in VISION_MODES and self.controller.can_center(epoch):
            stop_now()
            self.controller.output()
            if self.controller.can_center(epoch):
                self._send(f"P {self._pan_trim}")
                stop_sent = False
                self._last_pan = self._pan_trim
                self._last_servo_at = time.monotonic()
                self.controller.output()
                if self.controller.can_center(epoch):
                    self._send("T 0")
                    stop_sent = False
                    self._last_tilt = 0
                    self._last_servo_at = time.monotonic()
                    self.controller.pose_ready(epoch, time.monotonic() + .8)

        out = self.controller.output()
        if ((started_armed and not out.armed)
                or (started_pending and not self.controller.arm_pending and not out.armed)
                or out.epoch != epoch):
            stop_now()

        if out.armed:
            epoch = out.epoch
            wheels = (round(out.left_mm_s), round(out.right_mm_s))
            # Zero is an ordinary velocity target while armed. In particular,
            # neck-only modes do not inject a global S before every P/T pair.
            if (wheels != self._last_wheels
                    or time.monotonic() - self._last_motion_at >= .1 - 1e-9):
                current = current_authorized(epoch)
                if current is not None:
                    wheels = (round(current.left_mm_s), round(current.right_mm_s))
                    self._send(f"M {wheels[0]} {wheels[1]}")
                    stop_sent = False
                    self._last_wheels = wheels
                    self._last_motion_at = time.monotonic()
                    current_authorized(epoch)

            out = self.controller.output()
            if (out.armed and out.epoch == epoch and out.mode in ("head", "present", "perform")
                    and time.monotonic() - self._last_servo_at >= .05 - 1e-9):
                for prefix in ("P", "T"):
                    current = current_authorized(epoch)
                    if current is None:
                        break
                    value = current.pan_deg if prefix == "P" else current.tilt_deg
                    if value is None:
                        continue
                    angle = round(max(-60, min(60, value + self._pan_trim)) if prefix == "P" else value)
                    previous = self._last_pan if prefix == "P" else self._last_tilt
                    if previous == angle:
                        continue
                    self._send(f"{prefix} {angle}")
                    stop_sent = False
                    if prefix == "P":
                        self._last_pan = angle
                    else:
                        self._last_tilt = angle
                    self._last_servo_at = time.monotonic()
                    if current_authorized(epoch) is None:
                        break

        self._send_face()
        self._send_trim(self.controller.output())
        if self._check_delivery:
            self._probe_delivery()

        # Idle/disarmed cycles still observe link/fault state without flooding
        # the relay with S. Active commands already refresh the same ST report.
        if time.monotonic() - self._last_io_at >= .2 - 1e-9:
            report = self._status()
            if report.error:
                stop_now()
        final = self.controller.output()
        if ((out.armed and not final.armed) or final.epoch != out.epoch
                or self.controller.stop_generation != self._seen_stop_generation):
            stop_now()
            final = self.controller.output()
        self._was_armed = final.armed
        self._was_pending = self.controller.arm_pending
        self._last_reason = final.reason

    def _run(self):
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                try:
                    self.step()
                    self.error = ""
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.controller.link_failed(self.error)
                self._stop.wait(max(0, self.period - (time.monotonic() - started)))
        finally:
            self.controller.stop("SHUTDOWN")
            try:
                self._send("S")
            except Exception:
                pass  # firmware watchdog remains the last line of protection
            self.client.close()

    def close(self):
        self.controller.stop("SHUTDOWN")
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(3)
