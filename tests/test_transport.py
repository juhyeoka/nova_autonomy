"""HTTP command sequencing with fake clients only; no robot connections."""

import unittest
from unittest.mock import patch

from nova.core import MotionIntent, SafetyController, Telemetry
from nova.transport import CommandWorker, LatestCamera, RobotHTTP, normalize_robot_url


GOOD = Telemetry.parse("ST,0,0,0,0,22,50,0")


class FakeClient:
    def __init__(self, callback=None):
        self.commands = []
        self.callback = callback
        self.report = GOOD
        self.closed = False
        self.status_calls = 0

    def command(self, command):
        self.commands.append(command)
        if self.callback:
            self.callback(command)
        return self.report

    def close(self):
        self.closed = True

    def status(self):
        self.status_calls += 1
        return self.report


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, text="ST,0,0,0,0,22,50,0"):
        self.calls = []
        self.text = text

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return FakeResponse(self.text)

    def close(self):
        pass


class RobotHTTPTests(unittest.TestCase):
    def test_constructor_does_not_contact_robot(self):
        session = FakeSession()
        client = RobotHTTP("http://192.168.4.1/", session=session)
        self.assertEqual(session.calls, [])
        self.assertEqual(client.robot, "http://192.168.4.1")
        camera = LatestCamera("http://192.168.4.1")
        self.assertIsNone(camera.latest())
        self.assertFalse(camera._thread.is_alive())

    def test_command_is_encoded_as_a_query_parameter(self):
        session = FakeSession()
        client = RobotHTTP("http://192.168.4.1", session=session)
        self.assertEqual(client.command("M 80 -80"), GOOD)
        url, kwargs = session.calls[0]
        self.assertEqual(url, "http://192.168.4.1/cmd")
        self.assertEqual(kwargs["params"], {"c": "M 80 -80"})
        self.assertEqual(kwargs["timeout"], (.2, .2))

    def test_status_only_uses_read_endpoint(self):
        session = FakeSession()
        client = RobotHTTP("http://192.168.4.1", session=session)
        self.assertEqual(client.status(), GOOD)
        self.assertEqual(session.calls[0][0], "http://192.168.4.1/status")
        self.assertNotIn("params", session.calls[0][1])

    def test_malformed_status_is_not_treated_as_a_healthy_link(self):
        client = RobotHTTP("http://192.168.4.1", session=FakeSession("booting"))
        with self.assertRaises(ValueError):
            client.status()

    def test_reject_non_origin_urls(self):
        for value in ("https://192.168.4.1", "http://u:p@192.168.4.1",
                      "http://192.168.4.1/cmd", "http://192.168.4.1?c=S",
                      "http://192.168.4.1/#fragment", "192.168.4.1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_robot_url(value)


class LatestCameraSwitchTests(unittest.TestCase):
    def test_switching_off_drops_the_last_frame_until_switched_on(self):
        camera = LatestCamera("http://192.168.4.1")
        camera._latest = object()
        self.assertTrue(camera.enabled)
        camera.set_enabled(False)
        self.assertFalse(camera.enabled)
        self.assertIsNone(camera.latest())
        self.assertEqual(camera.error, "")
        camera.set_enabled(True)
        self.assertTrue(camera.enabled)
        self.assertEqual(camera.error, "waiting for camera")


class FakeMega(FakeClient):
    """Reports the neck angle it was told, unless the command wire is off."""

    def __init__(self, wired=True):
        super().__init__()
        self.wired = wired
        self.pan = 0.0

    def command(self, command):
        self.commands.append(command)
        if self.wired and command.startswith("P "):
            self.pan = float(command[2:])
        return self.status()

    def status(self):
        self.status_calls += 1
        return Telemetry.parse(f"ST,0,0,{self.pan:.0f},0,22,50,0")


class DeliveryCheckTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch("nova.transport.time.monotonic", return_value=10.0)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.controller = SafetyController()

    def step_at(self, worker, *times):
        for at in times:
            self.now.return_value = at
            worker.step()

    def test_idle_probe_nudges_the_neck_and_puts_it_back(self):
        mega = FakeMega()
        worker = CommandWorker(self.controller, mega, check_delivery=True)
        worker.set_trim(4)
        self.step_at(worker, 10.0, 10.05, 10.1)
        pans = [c for c in mega.commands if c.startswith("P ")]
        self.assertEqual(pans[:3], ["P 4", "P 7", "P 4"])     # trim, probe +3, back
        self.assertTrue(worker.delivery_ok)
        self.step_at(worker, 30.0)                            # no new probe for a minute
        self.assertEqual(len([c for c in mega.commands if c.startswith("P ")]), 3)

    def test_missing_command_wire_is_reported_and_clears_when_fixed(self):
        mega = FakeMega(wired=False)
        worker = CommandWorker(self.controller, mega, check_delivery=True)
        self.step_at(worker, *[round(10 + .05 * k, 2) for k in range(36)])   # 1.75 s
        self.assertFalse(worker.delivery_ok)
        self.assertIn("P 0", mega.commands)                   # the neck is sent back
        mega.wired = True
        self.step_at(worker, *[round(16 + .05 * k, 2) for k in range(4)])    # next try after 5 s
        self.assertTrue(worker.delivery_ok)

    def test_no_probe_during_a_run_or_when_the_check_is_off(self):
        mega = FakeMega()
        off = CommandWorker(self.controller, mega)
        self.step_at(off, 10.0, 10.05)
        self.assertIsNone(off.delivery_ok)
        self.assertFalse(any(c.startswith("P ") for c in mega.commands))
        controller = SafetyController()
        worker = CommandWorker(controller, mega, check_delivery=True)
        controller.set_mode("line")
        self.step_at(worker, 10.0)                          # centers the neck
        at = 11.0
        self.now.return_value = at
        controller.note_frame(at)
        controller.note_link(GOOD, at)
        controller.submit(MotionIntent(controller.epoch, at, at, 80, 80))
        self.assertTrue(controller.arm(at))
        mega.commands.clear()
        worker.delivery.ok = None                           # an idle worker would probe now
        self.step_at(worker, 11.0, 11.05)
        self.assertIn("M 80 80", mega.commands)
        self.assertFalse(any(c in ("P 3", "P -3") for c in mega.commands))


class CommandWorkerTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch("nova.transport.time.monotonic", return_value=10.0)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.controller = SafetyController()
        self.client = FakeClient()
        self.worker = CommandWorker(self.controller, self.client)

    def seed_ready(self, mode, when=10.0, **kwargs):
        self.controller.set_mode(mode)
        self.worker.step()
        # Vision modes, including head tracking, must settle after centering.
        when = max(when, 11.0) if mode in ("line", "marker", "follow", "head") else when
        self.now.return_value = when
        self.controller.note_frame(when)
        self.controller.note_link(GOOD, when)
        self.controller.submit(MotionIntent(self.controller.epoch, when, when,
                                             **kwargs))
        self.assertTrue(self.controller.arm(when))
        self.client.commands.clear()
        return when

    def test_paused_follow_sends_stop_then_drives_again_when_it_continues(self):
        self.controller = SafetyController(100, keep_following=True)
        self.worker = CommandWorker(self.controller, self.client)
        when = self.seed_ready("follow", left_mm_s=80, right_mm_s=60)
        self.worker.step()
        self.assertIn("M 80 60", self.client.commands)
        self.client.commands.clear()
        self.now.return_value = when + .9                 # camera silent for 0.9 s
        self.worker.step()
        self.assertTrue(self.controller.paused)
        self.assertIn("S", self.client.commands)
        self.assertFalse(any(c.startswith("M") for c in self.client.commands))
        self.client.commands.clear()
        at = when + 1.0                                   # video and the person are back
        self.now.return_value = at
        self.controller.note_frame(at)
        self.controller.note_link(GOOD, at)
        self.controller.submit(MotionIntent(self.controller.epoch, at, at, left_mm_s=80, right_mm_s=60))
        self.worker.step()
        self.assertFalse(self.controller.paused)
        self.assertIn("M 80 60", self.client.commands)

    def test_neck_trim_is_sent_and_added_to_every_neck_angle(self):
        self.worker.set_trim(4)
        self.worker.step()
        self.assertIn("P 4", self.client.commands)
        self.client.commands.clear()
        self.controller.set_mode("head")
        self.worker.step()
        self.assertIn("P 4", self.client.commands)     # centering looks straight ahead

    def test_initial_disarmed_cycle_only_sends_stop(self):
        self.worker.step()
        self.assertTrue(self.client.commands)
        self.assertEqual(set(self.client.commands), {"S"})

    def test_body_mode_change_stops_then_centers_before_motion(self):
        self.controller.set_mode("line")
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "T 0"])
        self.controller.note_frame(10.2)
        self.controller.submit(MotionIntent(self.controller.epoch, 10.2, 10.2, 80, 80))
        self.assertFalse(self.controller.arm(10.2))

    def test_head_mode_entry_stops_then_centers_before_tracking(self):
        self.controller.set_mode("head")
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "T 0"])
        self.controller.note_frame(10.2)
        self.controller.submit(MotionIntent(self.controller.epoch, 10.2, 10.2,
                                             pan_deg=20, tilt_deg=10))
        self.assertFalse(self.controller.arm(10.2))

    def test_valid_authorization_sends_bounded_motion(self):
        self.seed_ready("line", left_mm_s=250, right_mm_s=-250)
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 100 -100"])
        self.assertFalse(any(c.startswith(("W", "R")) for c in self.client.commands))

    def test_expired_perception_sends_stop_and_does_not_auto_resume(self):
        start = self.seed_ready("line", left_mm_s=80, right_mm_s=80)
        self.now.return_value = start + .36
        self.controller.note_frame(start + .36)
        self.controller.note_link(GOOD, start + .36)
        self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        self.controller.submit(MotionIntent(self.controller.epoch, start + .36,
                                             start + .36, 80, 80))
        self.worker.step()
        # Recovery alone neither resumes movement nor repeats the latched stop.
        self.assertEqual(self.client.commands, ["S"])

    def test_expired_manual_pulse_immediately_sets_zero_velocity(self):
        self.seed_ready("manual")
        self.assertTrue(self.controller.manual(80, 80, 10))
        self.worker.step()
        self.now.return_value = 10.251
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 80 80", "M 0 0"])

    def test_head_mode_stops_body_before_limited_servo_commands(self):
        self.seed_ready("head", left_mm_s=100, right_mm_s=100,
                        pan_deg=-100, tilt_deg=100)
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0", "P -60", "T 25"])

    def test_mode_switch_during_centering_discards_old_tilt_command(self):
        self.controller.set_mode("line")

        def switch_mode(command):
            if command == "P 0":
                self.controller.set_mode("manual")

        self.client.callback = switch_mode
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "S"])
        self.assertFalse(self.controller.output(10).armed)

    def test_operator_stop_during_head_command_prevents_next_servo_command(self):
        self.seed_ready("head", pan_deg=20, tilt_deg=10)

        def stop_after_pan(command):
            if command.startswith("P "):
                self.controller.stop("operator stop")

        self.client.callback = stop_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0", "P 20", "S"])
        self.assertFalse(self.controller.output(self.now.return_value).armed)

    def test_operator_stop_during_initial_centering_cancels_remaining_pose(self):
        self.controller.set_mode("head")

        def stop_after_pan(command):
            if command == "P 0":
                self.controller.stop("emergency stop during centering")

        self.client.callback = stop_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "S"])
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, [])
        self.controller.note_frame(11)
        self.controller.note_link(GOOD, 11)
        self.controller.submit(MotionIntent(self.controller.epoch, 11, 11, pan_deg=10))
        self.assertFalse(self.controller.arm(11))

    def test_encoder_fault_response_prevents_further_motion(self):
        self.seed_ready("line", left_mm_s=80, right_mm_s=80)
        self.client.report = Telemetry.parse("ST,0,0,0,0,22,50,1")
        self.worker.step()
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 80 80", "S"])
        self.assertFalse(self.controller.output(11).armed)


if __name__ == "__main__":
    unittest.main()
