"""Presentation authorization and command ordering using fake I/O only."""

import unittest
from unittest.mock import patch

from nova.core import MotionIntent, SafetyController, Telemetry
from nova.transport import CommandWorker


GOOD = Telemetry.parse("ST,0,0,0,0,22,50,0")


class FakeClient:
    def __init__(self):
        self.commands = []
        self.callback = None
        self.report = GOOD
        self.status_calls = 0

    def command(self, command):
        self.commands.append(command)
        if self.callback:
            self.callback(command)
        return self.report

    def close(self):
        pass

    def status(self):
        self.status_calls += 1
        return self.report


class PresentationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch("nova.transport.time.monotonic", return_value=10.0)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.controller = SafetyController()
        self.client = FakeClient()
        self.worker = CommandWorker(self.controller, self.client)
        self.epoch = self.controller.set_mode("present")

    def perception(self, at=10.0, *, visible=False, pan=12, tilt=5):
        self.now.return_value = at
        self.controller.note_frame(at)
        self.controller.note_link(GOOD, at)
        return self.controller.submit(MotionIntent(
            self.controller.epoch, at, at, 300, -300,
            target_visible=visible, pan_deg=pan, tilt_deg=tilt))

    def prepare(self):
        # Consume mode-entry first: the explicit request must still be handled
        # by a later worker cycle, without another epoch change.
        self.worker.step()
        self.client.commands.clear()
        self.perception()
        self.assertFalse(self.controller.arm(10.0))
        self.assertTrue(self.controller.arm_pending)
        self.assertFalse(self.controller.output(10.0).armed)
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "T 0"])

    def finish(self):
        self.prepare()
        # Continuous camera/inference during settling; timestamps are actual
        # observation timestamps, not a gesture-player heartbeat.
        self.perception(10.4)
        self.assertFalse(self.controller.finish_preparation(10.4))
        self.perception(10.81)
        self.assertTrue(self.controller.finish_preparation(10.81))
        self.assertFalse(self.controller.arm_pending)
        self.assertTrue(self.controller.output(10.81).armed)

    def assert_no_motion(self, at=None):
        at = self.now.return_value if at is None else at
        out = self.controller.output(at)
        self.assertFalse(out.armed)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
        self.assertIsNone(out.pan_deg)
        self.assertIsNone(out.tilt_deg)

    def test_mode_entry_never_centers_or_arms_until_explicit_request(self):
        self.worker.step()
        self.perception()
        self.worker.step()
        self.assertEqual(set(self.client.commands), {"S"})
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.controller.can_center(self.epoch))
        self.assertFalse(self.controller.finish_preparation(10.0))
        self.assert_no_motion()

    def test_present_arm_preflight_requires_frame_link_and_perception(self):
        self.assertFalse(self.controller.arm(10.0))
        self.controller.note_frame(10.0)
        self.assertFalse(self.controller.arm(10.0))
        self.controller.note_link(GOOD, 10.0)
        self.assertFalse(self.controller.arm(10.0))
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.controller.can_center(self.epoch))
        self.controller.submit(MotionIntent(self.epoch, 9.0, 9.0))
        self.assertFalse(self.controller.arm(10.0))
        self.assertFalse(self.controller.arm_pending)

    def test_explicit_request_centers_on_same_epoch_then_waits_for_new_frame(self):
        self.prepare()
        self.perception(10.79)
        self.assertFalse(self.controller.finish_preparation(10.79))
        self.assertFalse(self.controller.finish_preparation(10.8))
        self.assertTrue(self.controller.arm_pending)
        self.perception(10.81)
        self.assertTrue(self.controller.finish_preparation(10.81))
        self.assertFalse(self.controller.finish_preparation(10.81))
        self.assertTrue(self.controller.output(10.81).armed)

    def test_operator_stop_during_preparation_suppresses_tilt(self):
        self.perception()
        self.assertFalse(self.controller.arm(10.0))

        def stop_after_pan(command):
            if command == "P 0":
                self.controller.stop("operator X")

        self.client.callback = stop_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "S"])
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.controller.can_center(self.epoch))
        self.perception(10.1)
        self.assertFalse(self.controller.finish_preparation(10.1))
        self.assert_no_motion()

    def test_space_while_preparing_cancels_without_centering(self):
        self.perception()
        self.controller.toggle(10.0)
        self.assertTrue(self.controller.arm_pending)
        self.controller.toggle(10.0)
        self.assertFalse(self.controller.arm_pending)
        self.worker.step()
        self.assertEqual(set(self.client.commands), {"S"})
        self.assert_no_motion()

    def test_preparation_stale_judgment_is_cancelled_despite_live_camera_link(self):
        self.perception()
        self.controller.arm(10.0)
        self.now.return_value = 10.36
        self.controller.note_frame(10.36)
        self.controller.note_link(GOOD, 10.36)
        self.worker.step()
        self.assertEqual(set(self.client.commands), {"S"})
        self.assertFalse(self.controller.arm_pending)
        self.perception(10.37)
        self.assertFalse(self.controller.finish_preparation(10.37))
        self.assert_no_motion()

    def test_link_failure_cancels_preparation_and_recovery_does_not_resume(self):
        self.prepare()
        self.controller.link_failed("simulated disconnection")
        self.perception(10.1)
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.controller.finish_preparation(10.1))
        self.assert_no_motion()
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        # A fresh explicit request is required, and centers again.
        self.assertFalse(self.controller.arm(10.1))
        self.assertTrue(self.controller.arm_pending)
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "S", "P 0", "T 0"])

    def test_fault_reply_during_preparation_prevents_servo_commands(self):
        self.perception()
        self.controller.arm(10.0)
        self.client.report = Telemetry.parse("ST,0,0,0,0,22,50,1")
        self.worker.step()
        self.assertEqual(set(self.client.commands), {"S"})
        self.assertFalse(self.controller.arm_pending)
        self.assert_no_motion()

    def test_present_always_zero_wheels_and_allows_no_visible_target(self):
        self.finish()
        out = self.controller.output(10.81)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
        self.assertEqual((out.pan_deg, out.tilt_deg), (12, 5))
        self.perception(10.82, visible=False)
        self.assertTrue(self.controller.output(10.82).armed)
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0", "P 12", "T 5"])
        self.assertTrue(all(c == "M 0 0" for c in self.client.commands if c.startswith("M ")))

    def test_active_gesture_does_not_survive_stale_judgment(self):
        self.finish()
        self.now.return_value = 11.17
        self.controller.note_frame(11.17)
        self.controller.note_link(GOOD, 11.17)
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        self.assert_no_motion()
        self.perception(11.18)
        self.assertFalse(self.controller.finish_preparation(11.18))
        self.assert_no_motion()

    def test_mode_switch_during_pan_suppresses_old_tilt_and_epoch_result(self):
        self.perception()
        self.controller.arm(10.0)

        def switch_after_pan(command):
            if command == "P 0":
                self.controller.set_mode("recognize")

        self.client.callback = switch_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "S"])
        self.assertFalse(self.controller.arm_pending)
        self.assertFalse(self.controller.submit(MotionIntent(self.epoch, 10, 10,
                                                            pan_deg=20)))
        self.controller.pose_ready(self.epoch, 9.0)
        self.assertFalse(self.controller.finish_preparation(10.0))
        self.assert_no_motion()

    def test_recognize_is_analysis_only(self):
        self.controller.set_mode("recognize")
        self.perception()
        self.assertFalse(self.controller.arm(10.0))
        self.assertFalse(self.controller.arm_pending)
        self.worker.step()
        self.assertEqual(set(self.client.commands), {"S"})
        self.assert_no_motion()

    def test_servo_duplicates_and_fast_updates_are_suppressed(self):
        self.finish()
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0", "P 12", "T 5"])
        self.client.commands.clear()
        self.perception(10.84, pan=20, tilt=9)
        self.worker.step()
        self.assertEqual(self.client.commands, [])
        self.perception(10.87, pan=20, tilt=9)
        self.worker.step()
        self.assertEqual(self.client.commands, ["P 20", "T 9"])
        self.client.commands.clear()
        self.perception(11.14, pan=20, tilt=9)
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0"])


if __name__ == "__main__":
    unittest.main()
