"""Wheel/head scheduling and authorization with deterministic fake I/O."""

import math
import unittest
from unittest.mock import patch

from nova.core import MODES, MotionIntent, PERFORM_SPEED_LIMIT, SafetyController, Telemetry
from nova.transport import CommandWorker


GOOD = Telemetry.parse("ST,0,0,0,0,22,50,0")


class FakeClient:
    def __init__(self):
        self.commands = []
        self.status_calls = 0
        self.callback = None
        self.report = GOOD

    def command(self, command):
        self.commands.append(command)
        if self.callback:
            self.callback(command)
        return self.report

    def status(self):
        self.status_calls += 1
        return self.report

    def close(self):
        pass


class MotionTransportTests(unittest.TestCase):
    def setUp(self):
        self.clock_patch = patch("nova.transport.time.monotonic", return_value=10.)
        self.now = self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.controller = SafetyController()
        self.client = FakeClient()
        self.worker = CommandWorker(self.controller, self.client)

    def observe(self, at, *, left=40, right=30, pan=12, tilt=5, visible=True):
        self.now.return_value = at
        self.controller.note_frame(at)
        self.controller.note_link(GOOD, at)
        self.controller.submit(MotionIntent(self.controller.epoch, at, at,
            left, right, visible, "fake source judgment", pan, tilt))

    def arm(self, mode="perform", **intent):
        self.controller.set_mode(mode)
        self.worker.step()
        if mode in ("present", "perform"):
            self.observe(10., **intent)
            self.assertFalse(self.controller.arm(10.))
            self.assertTrue(self.controller.arm_pending)
            self.worker.step()
            self.observe(10.4, **intent)
        self.observe(11., **intent)
        if mode in ("present", "perform"):
            self.assertTrue(self.controller.finish_preparation(11.))
        else:
            self.assertTrue(self.controller.arm(11.))
        self.client.commands.clear()
        self.client.status_calls = 0
        return 11.

    def test_perform_is_appended_and_entry_never_moves_head_or_wheels(self):
        self.assertEqual(MODES[7:9], ("present", "perform"))
        self.controller.set_mode("perform")
        self.worker.step()
        self.observe(10.05)
        self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        self.assertFalse(self.controller.can_center(self.controller.epoch))
        self.assertFalse(self.controller.arm_pending)

    def test_perform_requires_explicit_request_center_and_new_postcenter_frame(self):
        self.controller.set_mode("perform")
        self.worker.step()
        self.observe(10.)
        self.assertFalse(self.controller.arm(10.))
        self.assertTrue(self.controller.arm_pending)
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "T 0"])
        self.observe(10.79)
        self.assertFalse(self.controller.finish_preparation(10.8))
        self.observe(10.81)
        self.assertTrue(self.controller.finish_preparation(10.81))

    def test_perform_caps_wheels_but_present_always_zero(self):
        self.arm(left=500, right=-500, visible=False)
        out = self.controller.output(11.)
        cap = min(self.controller.max_speed, PERFORM_SPEED_LIMIT)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (cap, -cap))
        self.assertEqual((out.pan_deg, out.tilt_deg), (12, 5))
        self.controller.set_mode("present")
        self.observe(11.01, left=500, right=-500, visible=False)
        self.controller.arm(11.01)
        self.controller.pose_ready(self.controller.epoch, 11.1)
        self.observe(11.11, left=500, right=-500, visible=False)
        self.assertTrue(self.controller.finish_preparation(11.11))
        out = self.controller.output(11.11)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))

    def test_perform_respects_user_limit_below_eighty(self):
        self.controller = SafetyController(max_speed_mm_s=45)
        self.worker = CommandWorker(self.controller, self.client)
        self.arm(left=500, right=-500)
        out = self.controller.output(11.)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (45, -45))

    def test_default_twenty_hz_sends_changed_head_targets_at_fifty_ms(self):
        self.assertAlmostEqual(self.worker.period, .05)
        self.arm(pan=1, tilt=0)
        self.worker.step()
        self.observe(11.05, pan=2, tilt=0)
        self.worker.step()
        self.observe(11.10, pan=3, tilt=0)
        self.worker.step()
        pans = [command for command in self.client.commands if command.startswith("P ")]
        self.assertEqual(pans, ["P 1", "P 2", "P 3"])
        self.assertNotIn("S", self.client.commands)

    def test_fast_updates_do_not_backlog_and_only_latest_angle_is_sent(self):
        self.arm(pan=1, tilt=0)
        self.worker.step()
        self.client.commands.clear()
        self.observe(11.02, pan=2, tilt=0)
        self.worker.step()
        self.observe(11.04, pan=3, tilt=0)
        self.worker.step()
        self.assertEqual(self.client.commands, [])
        self.observe(11.05, pan=4, tilt=0)
        self.worker.step()
        self.assertEqual(self.client.commands, ["P 4"])

    def test_neck_only_modes_hold_zero_with_heartbeat_without_repeated_stop(self):
        self.arm("present", left=90, right=-90)
        for index in range(6):
            self.observe(11. + index * .05, left=90, right=-90)
            self.worker.step()
        self.assertNotIn("S", self.client.commands)
        moves = [command for command in self.client.commands if command.startswith("M ")]
        self.assertEqual(moves, ["M 0 0"] * 3)
        self.assertEqual([c for c in self.client.commands if c.startswith("P ")], ["P 12"])
        self.assertEqual([c for c in self.client.commands if c.startswith("T ")], ["T 5"])
        self.assertEqual(self.client.status_calls, 0)

    def test_head_tracking_also_uses_zero_velocity_instead_of_global_stop(self):
        self.arm("head")
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 0 0", "P 12", "T 5"])

    def test_body_heartbeat_change_and_zero_are_sent_without_waiting(self):
        self.arm("line", pan=None, tilt=None)
        self.worker.step()
        self.observe(11.05, pan=None, tilt=None)
        self.worker.step()
        self.observe(11.1, pan=None, tilt=None)
        self.worker.step()
        self.observe(11.12, left=20, right=10, pan=None, tilt=None)
        self.worker.step()
        self.observe(11.13, left=0, right=0, pan=None, tilt=None)
        self.worker.step()
        self.assertEqual(self.client.commands,
                         ["M 40 30", "M 40 30", "M 20 10", "M 0 0"])

    def test_operator_disarm_sends_immediate_stop_then_idle_reads_status(self):
        self.arm()
        self.worker.step()
        self.client.commands.clear()
        self.controller.stop("operator X")
        self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        for index in range(1, 5):
            self.now.return_value = 11. + index * .05
            self.worker.step()
        self.assertEqual(self.client.commands, ["S"])
        self.assertEqual(self.client.status_calls, 1)

    def test_status_fault_sends_stop_without_silent_recovery(self):
        self.worker.step()
        self.client.commands.clear()
        self.client.report = Telemetry.parse("ST,0,0,0,0,22,50,1")
        self.now.return_value = 10.2
        self.worker.step()
        self.assertEqual(self.client.status_calls, 1)
        self.assertEqual(self.client.commands, ["S"])
        self.client.report = GOOD
        self.now.return_value = 10.4
        self.worker.step()
        self.assertFalse(self.controller.output(10.4).armed)

    def test_stop_between_axes_suppresses_tilt_and_sends_stop_now(self):
        self.arm()

        def stop_after_pan(command):
            if command.startswith("P "):
                self.controller.stop("operator X during request")

        self.client.callback = stop_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 40 30", "P 12", "S"])
        self.assertFalse(self.controller.output(11.).armed)

    def test_slow_pan_response_cannot_authorize_old_tilt_or_auto_resume(self):
        self.arm()

        def delay_pan_response(command):
            if command.startswith("P "):
                self.now.return_value = 11.36
                self.controller.note_frame(11.36)

        self.client.callback = delay_pan_response
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 40 30", "P 12", "S"])
        self.assertFalse(self.controller.output(11.36).armed)
        self.client.callback = None
        self.observe(11.37)
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, [])
        self.assertFalse(self.controller.output(11.37).armed)

    def test_each_axis_uses_latest_authorized_target_not_cycle_snapshot(self):
        self.arm(pan=12, tilt=5)

        def update_tilt_after_pan(command):
            if command.startswith("P "):
                self.observe(11.01, pan=12, tilt=9)

        self.client.callback = update_tilt_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 40 30", "P 12", "T 9"])

    def test_mode_switch_between_axes_stops_and_rejects_old_epoch(self):
        self.arm()
        old_epoch = self.controller.epoch

        def switch_after_pan(command):
            if command.startswith("P "):
                self.controller.set_mode("present")

        self.client.callback = switch_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["M 40 30", "P 12", "S"])
        self.assertFalse(self.controller.submit(MotionIntent(old_epoch, 11., 11., 60, 60)))
        self.assertFalse(self.controller.arm_pending)

    def test_prepare_cancel_after_pan_suppresses_tilt(self):
        self.controller.set_mode("perform")
        self.worker.step()
        self.observe(10.)
        self.controller.arm(10.)
        self.client.commands.clear()

        def cancel_after_pan(command):
            if command == "P 0":
                self.controller.stop("operator X during prepare")

        self.client.callback = cancel_after_pan
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "P 0", "S"])
        self.assertFalse(self.controller.arm_pending)

    def test_invalid_worker_frequency_is_rejected(self):
        for hz in (0, -1, math.inf, math.nan):
            with self.subTest(hz=hz), self.assertRaises(ValueError):
                CommandWorker(self.controller, self.client, hz=hz)

    def test_same_explicit_stop_while_already_inactive_sends_one_new_stop(self):
        self.worker.step()
        self.client.commands.clear()
        previous_generation = self.controller.stop_generation
        for _ in range(2):
            self.controller.stop("operator X")
            self.assertGreater(self.controller.stop_generation, previous_generation)
            previous_generation = self.controller.stop_generation
            self.worker.step()
            self.assertEqual(self.client.commands, ["S"])
            self.client.commands.clear()
            self.worker.step()
            self.assertEqual(self.client.commands, [])

    def test_stop_arriving_during_stop_request_is_not_silently_consumed(self):
        self.worker.step()
        self.client.commands.clear()
        self.controller.stop("operator X")
        repeated = False

        def stop_again_once(command):
            nonlocal repeated
            if command == "S" and not repeated:
                repeated = True
                self.controller.stop("operator X")

        self.client.callback = stop_again_once
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "S"])
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, [])

    def test_failed_stop_does_not_consume_the_pending_generation(self):
        self.worker.step()
        self.client.commands.clear()
        self.controller.stop("operator X")

        def timeout(command):
            raise OSError("fake transport timeout")

        self.client.callback = timeout
        with self.assertRaises(OSError):
            self.worker.step()
        self.client.callback = None
        self.worker.step()
        self.assertEqual(self.client.commands, ["S", "S"])
        self.client.commands.clear()
        self.worker.step()
        self.assertEqual(self.client.commands, [])

    def test_operator_stop_during_idle_status_get_is_sent_in_same_cycle(self):
        self.worker.step()
        self.client.commands.clear()
        self.now.return_value = 10.2

        def report_and_stop():
            self.controller.stop("operator X")
            return GOOD

        with patch.object(self.client, "status", side_effect=report_and_stop):
            self.worker.step()
        self.assertEqual(self.client.commands, ["S"])

    def test_identical_latched_fault_reports_do_not_create_stop_generations(self):
        fault = Telemetry.parse("ST,0,0,0,0,22,50,1")
        self.controller.note_link(fault, 10.)
        generation = self.controller.stop_generation
        self.controller.note_link(fault, 10.1)
        self.assertEqual(self.controller.stop_generation, generation)
        self.controller.stop(self.controller.output(10.1).reason)
        self.assertEqual(self.controller.stop_generation, generation + 1)


if __name__ == "__main__":
    unittest.main()
