"""Control authorization tests. No camera, model, or robot is contacted."""

import math
import unittest

from nova.core import MotionIntent, SafetyController, Telemetry


GOOD = Telemetry.parse("ST,0,0,0,0,22.1,60.4,0")


class TelemetryTests(unittest.TestCase):
    def test_parse_sensor_failure_without_inventing_values(self):
        state = Telemetry.parse("ST,-25,30,4,-2,x,X,0\n")
        self.assertEqual((state.left_mm_s, state.right_mm_s), (-25, 30))
        self.assertIsNone(state.temperature_c)
        self.assertIsNone(state.humidity_pct)

    def test_reject_malformed_nonfinite_and_unknown_error_reports(self):
        reports = (
            "", "ST,0,0,0,0,20,50", "OK,0,0,0,0,20,50,0",
            "ST,0,0,0,0,20,50,0,extra", "ST,nan,0,0,0,20,50,0",
            "ST,0,inf,0,0,20,50,0", "ST,0,0,0,0,nan,50,0",
            "ST,0,0,0,0,20,-inf,0", "ST,0,0,0,0,20,50,3",
            "ST,0,0,0,0,20,50,1.0",
        )
        for report in reports:
            with self.subTest(report=report), self.assertRaises(ValueError):
                Telemetry.parse(report)


class SafetyControllerTests(unittest.TestCase):
    def ready(self, mode="line", now=10.0, left=80, right=60):
        controller = SafetyController(max_speed_mm_s=100)
        epoch = controller.set_mode(mode)
        controller.pose_ready(epoch, now - .1)
        controller.note_frame(now)
        controller.note_link(GOOD, now)
        controller.submit(MotionIntent(epoch, now, now, left, right,
                                       target_visible=True))
        return controller

    def assert_stopped(self, controller, now=10.0):
        output = controller.output(now)
        self.assertFalse(output.armed)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (0, 0))
        self.assertIsNone(output.pan_deg)
        self.assertIsNone(output.tilt_deg)

    def test_default_observe_is_disarmed_and_cannot_arm(self):
        controller = SafetyController()
        self.assert_stopped(controller)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        self.assertFalse(controller.arm(10))

    def test_body_requires_link_pose_and_a_post_center_frame(self):
        controller = SafetyController()
        epoch = controller.set_mode("line")
        self.assertFalse(controller.arm(10))
        controller.note_frame(10)
        self.assertFalse(controller.arm(10))
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 80, 80))
        self.assertFalse(controller.arm(10))
        controller.pose_ready(epoch, 10.1)
        controller.note_frame(10.2)
        controller.note_link(GOOD, 10.2)
        self.assertFalse(controller.arm(10.2))
        controller.submit(MotionIntent(epoch, 10.2, 10.2, 80, 80))
        self.assertTrue(controller.arm(10.2))

    def test_valid_motion_clamps_wheels_and_does_not_move_head(self):
        controller = self.ready(left=900, right=-900)
        controller.submit(MotionIntent(controller.epoch, 10, 10, 900, -900,
                                       pan_deg=25, tilt_deg=10))
        self.assertTrue(controller.arm(10))
        output = controller.output(10)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (100, -100))
        self.assertIsNone(output.pan_deg)
        self.assertIsNone(output.tilt_deg)

    def test_stale_camera_latches_stop_after_other_inputs_recover(self):
        controller = self.ready()
        self.assertTrue(controller.arm(10))
        controller.note_link(GOOD, 10.61)
        self.assert_stopped(controller, 10.61)
        controller.note_frame(10.62)
        controller.submit(MotionIntent(controller.epoch, 10.62, 10.62, 80, 80))
        self.assert_stopped(controller, 10.62)
        self.assertTrue(controller.arm(10.62))

    def test_stale_perception_latches_stop_despite_live_camera_and_link(self):
        controller = self.ready()
        self.assertTrue(controller.arm(10))
        controller.note_frame(10.36)
        controller.note_link(GOOD, 10.36)
        self.assert_stopped(controller, 10.36)
        controller.submit(MotionIntent(controller.epoch, 10.37, 10.37, 80, 80))
        controller.note_frame(10.37)
        self.assert_stopped(controller, 10.37)

    def test_stale_http_link_stops_and_reconnection_does_not_resume(self):
        controller = self.ready()
        self.assertTrue(controller.arm(10))
        controller.note_frame(10.61)
        controller.submit(MotionIntent(controller.epoch, 10.61, 10.61, 80, 80))
        self.assert_stopped(controller, 10.61)
        controller.note_link(GOOD, 10.62)
        self.assert_stopped(controller, 10.62)

    def test_link_failure_immediately_clears_motion(self):
        controller = self.ready()
        self.assertTrue(controller.arm(10))
        controller.link_failed("simulated timeout")
        self.assert_stopped(controller)
        self.assertFalse(controller.arm(10))

    def test_brief_target_loss_holds_still_then_resumes(self):
        for mode in ("line", "marker", "follow", "head"):
            with self.subTest(mode=mode):
                controller = self.ready(mode)
                self.assertTrue(controller.arm(10))
                # A hostile intent: target missing but asking for speed.
                controller.note_frame(10.01)
                controller.submit(MotionIntent(controller.epoch, 10.01, 10.01,
                                               80, 80, pan_deg=30, tilt_deg=10,
                                               target_visible=False))
                held = controller.output(10.01)
                self.assertTrue(held.armed)
                self.assertEqual((held.left_mm_s, held.right_mm_s), (0, 0))
                self.assertIsNone(held.pan_deg)
                controller.note_frame(10.3)
                controller.note_link(GOOD, 10.3)
                controller.submit(MotionIntent(controller.epoch, 10.3, 10.3, 80, 80))
                resumed = controller.output(10.3)
                self.assertTrue(resumed.armed)
                if mode != "head":
                    self.assertEqual((resumed.left_mm_s, resumed.right_mm_s), (80, 80))

    def test_target_loss_past_grace_stops_and_requires_explicit_restart(self):
        for mode in ("line", "marker", "follow", "head"):
            with self.subTest(mode=mode):
                controller = self.ready(mode)
                self.assertTrue(controller.arm(10))
                at = 10.0
                while at < 10.0 + controller.target_grace + .1:
                    at = round(at + .1, 3)
                    controller.note_frame(at)
                    controller.note_link(GOOD, at)
                    controller.submit(MotionIntent(controller.epoch, at, at,
                                                   80, 80, target_visible=False))
                self.assert_stopped(controller, at)
                at += .01
                controller.note_frame(at)
                controller.submit(MotionIntent(controller.epoch, at, at, 80, 80))
                self.assert_stopped(controller, at)

    def test_drive_ramp_smooths_follow_but_disarm_is_instant(self):
        controller = SafetyController(150, drive_accel_mm_s2=400, drive_decel_mm_s2=700)
        epoch = controller.set_mode("follow")
        controller.pose_ready(epoch, 9.9)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 150, 150))
        self.assertTrue(controller.arm(10))
        self.assertEqual(controller.output(10).left_mm_s, 0)
        self.assertAlmostEqual(controller.output(10.1).left_mm_s, 40)
        self.assertAlmostEqual(controller.output(10.2).left_mm_s, 80)
        # Time going backwards never advances the ramp.
        self.assertAlmostEqual(controller.output(10.15).left_mm_s, 80)
        for at in (10.3, 10.4, 10.5):
            controller.note_frame(at)
            controller.note_link(GOOD, at)
            controller.submit(MotionIntent(epoch, at, at, 150, 150))
            controller.output(at)
        self.assertAlmostEqual(controller.output(10.5).left_mm_s, 150)
        # A missed frame slows down over a few hundredths, not in one step.
        controller.note_frame(10.55)
        controller.submit(MotionIntent(epoch, 10.55, 10.55, 150, 150, target_visible=False))
        held = controller.output(10.55)
        self.assertTrue(held.armed)
        self.assertAlmostEqual(held.left_mm_s, 150 - 700 * .05)
        controller.stop()
        out = controller.output(10.56)
        self.assertFalse(out.armed)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))

    def test_head_smoothing_glides_between_camera_frames(self):
        controller = SafetyController(head_smoothing_s=.1, head_rate_deg_s=160)
        epoch = controller.set_mode("head")
        controller.pose_ready(epoch, 9.9)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 0, 0, pan_deg=0, tilt_deg=0))
        self.assertTrue(controller.arm(10))
        self.assertEqual(controller.output(10).pan_deg, 0)
        # The next camera frame asks for a 10 degree jump.
        controller.note_frame(10.05)
        controller.submit(MotionIntent(epoch, 10.05, 10.05, 0, 0, pan_deg=10, tilt_deg=None))
        path = [controller.output(10.05 + k * .05) for k in range(6)]  # the 20 Hz sender
        pans = [out.pan_deg for out in path[:5]]
        self.assertTrue(all(0 < a < b <= 10 for a, b in zip(pans, pans[1:])))
        self.assertLess(pans[0], 6)  # no single servo jump to the target
        self.assertGreater(pans[-1], 9)  # but it arrives within a quarter second
        self.assertTrue(all(out.tilt_deg is None for out in path))  # missing axis holds
        for out in path:
            self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
        # Older timestamps never move it.
        self.assertEqual(controller.output(10.1).pan_deg, path[-1].pan_deg)

    def test_camera_off_lets_the_show_run_on_the_app_clock(self):
        controller = SafetyController()
        epoch = controller.set_mode("present")
        controller.set_camera(False)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, pan_deg=0, tilt_deg=0))
        self.assertFalse(controller.arm(10))  # explicit preparation first
        self.assertTrue(controller.arm_pending)
        controller.pose_ready(epoch, 10.1)
        controller.note_link(GOOD, 10.2)
        controller.submit(MotionIntent(epoch, 10.2, 10.2, pan_deg=5, tilt_deg=0))
        self.assertTrue(controller.finish_preparation(10.2))
        self.assertTrue(controller.output(10.2).armed)
        # A stalled app loop still stops the show without any camera.
        controller.note_link(GOOD, 11.0)
        self.assertFalse(controller.output(11.0).armed)

    def test_camera_off_stops_and_blocks_camera_steered_modes(self):
        controller = SafetyController(150)
        epoch = controller.set_mode("follow")
        controller.pose_ready(epoch, 9.9)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 100, 100))
        self.assertTrue(controller.arm(10))
        controller.set_camera(False)
        out = controller.output(10.01)
        self.assertFalse(out.armed)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
        self.assertIn("camera turned off", out.reason)
        self.assertFalse(controller.arm(10.02))
        self.assertIn("camera turned off", controller.output(10.02).reason)
        controller.set_camera(True)
        self.assertTrue(controller.camera_on)

    def search_ready(self, mode):
        controller = SafetyController(max_speed_mm_s=100, keep_following=True)
        epoch = controller.set_mode(mode)
        controller.pose_ready(epoch, 9.9)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 80, 60))
        self.assertTrue(controller.arm(10))
        return controller

    def feed(self, controller, at, visible, link=True):
        controller.note_frame(at)
        if link:
            controller.note_link(GOOD, at)
        controller.submit(MotionIntent(controller.epoch, at, at, 80, 60, target_visible=visible))

    def test_follow_waits_for_a_lost_person_without_a_time_limit(self):
        for mode in ("follow", "head"):
            with self.subTest(mode=mode):
                controller = self.search_ready(mode)
                at = 10.0
                while at < 130.0:
                    at = round(at + .1, 3)
                    self.feed(controller, at, False)
                    held = controller.output(at)
                    self.assertTrue(held.armed)
                    self.assertEqual((held.left_mm_s, held.right_mm_s), (0, 0))
                    self.assertIsNone(held.pan_deg)
                self.assertAlmostEqual(controller.searching(at), 120.0)
                at += .1
                self.feed(controller, at, True)
                resumed = controller.output(at)
                self.assertTrue(resumed.armed)
                self.assertIsNone(controller.searching(at))
                if mode == "follow":
                    self.assertEqual((resumed.left_mm_s, resumed.right_mm_s), (80, 60))

    def test_camera_drop_pauses_then_continues_by_itself_when_the_person_is_seen(self):
        controller = self.search_ready("follow")
        self.feed(controller, 10.1, True)
        paused = controller.output(11.0)               # no frame for 0.9 s
        self.assertFalse(paused.armed)
        self.assertEqual((paused.left_mm_s, paused.right_mm_s), (0, 0))
        self.assertTrue(controller.paused)
        self.assertTrue(paused.reason.startswith("PAUSED: camera frame"))
        self.feed(controller, 11.1, False)             # video back, nobody there
        self.assertFalse(controller.output(11.1).armed)
        self.assertTrue(controller.paused)
        self.feed(controller, 11.2, True)              # person seen: go, no SPACE
        resumed = controller.output(11.2)
        self.assertTrue(resumed.armed)
        self.assertFalse(controller.paused)
        self.assertEqual((resumed.left_mm_s, resumed.right_mm_s), (80, 60))

    def test_link_error_pauses_and_continues_after_fresh_status(self):
        controller = self.search_ready("follow")
        controller.link_failed("ConnectTimeout")
        self.assertTrue(controller.paused)
        self.assertFalse(controller.output(10.05).armed)
        controller.link_failed("ConnectTimeout")       # still down: still paused
        self.assertTrue(controller.paused)
        self.feed(controller, 10.3, True)
        self.assertTrue(controller.output(10.3).armed)

    def test_operator_stop_fault_and_mode_change_end_a_paused_run(self):
        for end in ("stop", "toggle", "fault", "mode", "camera"):
            with self.subTest(end=end):
                controller = self.search_ready("follow")
                controller.output(11.0)
                self.assertTrue(controller.paused)
                if end == "stop":
                    controller.stop()
                elif end == "toggle":
                    self.assertFalse(controller.toggle(11.0))
                elif end == "fault":
                    controller.note_link(Telemetry.parse("ST,0,0,0,0,22,50,1"), 11.0)
                elif end == "mode":
                    controller.set_mode("follow")
                else:
                    controller.set_camera(False)
                self.assertFalse(controller.paused)
                self.feed(controller, 11.1, True)
                self.assertFalse(controller.output(11.1).armed)

    def test_keep_following_does_not_apply_to_line_marker_or_the_show(self):
        for mode in ("line", "marker"):
            with self.subTest(mode=mode):
                controller = self.search_ready(mode)
                at = 10.0
                while at < 10.0 + controller.target_grace + .1:
                    at = round(at + .1, 3)
                    self.feed(controller, at, False)
                self.assert_stopped(controller, at)
                self.assertFalse(controller.paused)
        controller = self.search_ready("line")
        controller.output(11.0)
        self.assertFalse(controller.paused)
        self.feed(controller, 11.1, True)
        self.assertFalse(controller.output(11.1).armed)

    def test_follow_search_may_only_turn_on_the_spot(self):
        controller = self.search_ready("follow")
        cases = (((90, -90), (90, -90)),      # on-the-spot turn: allowed
                 ((-60, 60), (-60, 60)),
                 ((90, 90), (0, 0)),          # forward without seeing anyone: never
                 ((90, -40), (0, 0)),         # an arc moves the robot: never
                 ((150, -150), (0, 0)))       # faster than the speed limit: never
        at = 10.0
        for (left, right), expected in cases:
            at += .1
            controller.note_frame(at)
            controller.note_link(GOOD, at)
            controller.submit(MotionIntent(controller.epoch, at, at, left, right, target_visible=False))
            out = controller.output(at)
            self.assertTrue(out.armed)
            self.assertEqual((out.left_mm_s, out.right_mm_s), expected)
        for mode in ("line", "head"):
            with self.subTest(mode=mode):
                other = self.search_ready(mode)
                other.note_frame(10.1)
                other.note_link(GOOD, 10.1)
                other.submit(MotionIntent(other.epoch, 10.1, 10.1, 90, -90, target_visible=False))
                out = other.output(10.1)
                self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))

    def drive(self, controller, at, left=100, right=100, wheels=None, blocked=False):
        controller.note_frame(at)
        status = "ST,{:.0f},{:.0f},0,0,22,50,0".format(*(wheels if wheels else (left, right)))
        controller.note_link(Telemetry.parse(status), at)
        controller.submit(MotionIntent(controller.epoch, at, at, left, right, blocked=blocked))
        return controller.output(at)

    def test_stuck_wheels_back_off_then_carry_on(self):
        controller = self.search_ready("follow")
        at = 10.0
        out = self.drive(controller, at)
        self.assertEqual((out.left_mm_s, out.right_mm_s), (100, 100))
        while at < 11.2:                                  # told 100, encoders say 0
            at = round(at + .1, 3)
            out = self.drive(controller, at, wheels=(0, 0))
        self.assertTrue(out.armed)
        self.assertTrue(out.reason.startswith("BACKING OFF: wheels stuck"))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (-100, -100))   # capped by max speed
        while at < 12.3:                                  # backing off really moves
            at = round(at + .1, 3)
            out = self.drive(controller, at, wheels=(-100, -100))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (100, 100))    # following again
        self.assertEqual(out.reason, "ARMED: follow")

    def test_stuck_while_turning_to_search_backs_off(self):
        controller = self.search_ready("follow")
        at = 10.0
        while at < 11.3:                                  # turning on the spot, wheels held
            at = round(at + .1, 3)
            controller.note_frame(at)
            controller.note_link(Telemetry.parse("ST,0,0,0,0,22,50,0"), at)
            controller.submit(MotionIntent(controller.epoch, at, at, 90, -90, target_visible=False))
            out = controller.output(at)
        self.assertTrue(out.armed)
        self.assertTrue(out.reason.startswith("BACKING OFF: wheels stuck"))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (-100, -100))

    def pulsed_search(self, controller, wheels, until):
        """Real search pattern: 0.45 s turning, 0.55 s holding, 20 updates a second."""
        at, outs = 10.0, []
        while at < until:
            at = round(at + .05, 3)
            turning = (at - 10.0) % 1.0 < .45
            command = (90, -90) if turning else (0, 0)
            controller.note_frame(at)
            controller.note_link(Telemetry.parse("ST,{},{},0,0,22,50,0".format(*wheels(command))), at)
            controller.submit(MotionIntent(controller.epoch, at, at, *command, target_visible=False))
            outs.append((at, controller.output(at)))
        return outs

    def test_stuck_during_pulsed_search_turns_backs_off(self):
        controller = self.search_ready("follow")
        outs = self.pulsed_search(controller, lambda command: (0, 0), 14.0)   # wheels held
        backing = [at for at, out in outs if out.reason.startswith("BACKING OFF: wheels stuck")]
        self.assertTrue(backing)
        self.assertLess(backing[0], 13.0)                 # within about three turns

    def test_normal_pulsed_search_turns_do_not_back_off(self):
        controller = self.search_ready("follow")
        outs = self.pulsed_search(controller, lambda command: command, 16.0)  # wheels follow
        self.assertFalse(any(out.reason.startswith("BACKING OFF") for _, out in outs))

    def test_wheels_turning_far_slower_than_told_count_as_stuck(self):
        controller = self.search_ready("follow")
        at = 10.0
        self.drive(controller, at)
        while at < 11.3:                                  # told 100, creeping at 25
            at = round(at + .1, 3)
            out = self.drive(controller, at, wheels=(25, 25))
        self.assertTrue(out.reason.startswith("BACKING OFF: wheels stuck"))

    def test_search_turn_with_frozen_view_backs_off(self):
        controller = self.search_ready("follow")
        at = 10.1                                         # wheels report turning (slipping)
        controller.note_frame(at)
        controller.note_link(Telemetry.parse("ST,90,-90,0,0,22,50,0"), at)
        controller.submit(MotionIntent(controller.epoch, at, at, 90, -90, target_visible=False,
                                       blocked=True))
        out = controller.output(at)
        self.assertTrue(out.armed)
        self.assertTrue(out.reason.startswith("BACKING OFF: view not changing"))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (-100, -100))

    def test_backing_off_stops_early_when_blocked_behind(self):
        controller = self.search_ready("follow")
        at = 10.0
        self.drive(controller, at)
        while at < 11.2:
            at = round(at + .1, 3)
            self.drive(controller, at, wheels=(0, 0))
        while at < 11.9:                                  # reversing does not move either
            at = round(at + .1, 3)
            out = self.drive(controller, at, wheels=(0, 0))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (0, 0))
        self.assertTrue(out.armed)

    def test_frozen_view_backs_off_and_repeated_sticking_stops(self):
        controller = self.search_ready("follow")
        at = 10.0
        for _ in range(3):
            out = self.drive(controller, at, blocked=True)
            if not out.armed:
                break
            self.assertTrue(out.reason.startswith("BACKING OFF: view not changing"))
            at += 3.1                                     # past backing off and its cooldown
        self.assertFalse(out.armed)
        self.assertIn("stuck again and again", out.reason)

    def test_stuck_check_is_for_follow_only(self):
        controller = self.search_ready("line")
        at = 10.0
        while at < 11.5:
            at = round(at + .1, 3)
            out = self.drive(controller, at, wheels=(0, 0))
        self.assertEqual((out.left_mm_s, out.right_mm_s), (100, 100))

    def test_kept_following_still_cannot_start_without_a_person(self):
        controller = SafetyController(max_speed_mm_s=100, keep_following=True)
        epoch = controller.set_mode("follow")
        controller.pose_ready(epoch, 9.9)
        self.feed(controller, 10, False)
        self.assertFalse(controller.arm(10))
        self.assertFalse(controller.paused)

    def test_zero_grace_restores_immediate_stop(self):
        controller = SafetyController(target_grace_s=0)
        epoch = controller.set_mode("follow")
        controller.pose_ready(epoch, 9.9)
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, 50, 50))
        self.assertTrue(controller.arm(10))
        controller.note_frame(10.01)
        controller.submit(MotionIntent(epoch, 10.01, 10.01, 80, 80, target_visible=False))
        self.assert_stopped(controller, 10.01)

    def test_encoder_fault_latches_even_when_good_telemetry_returns(self):
        for code in (1, 2):
            with self.subTest(code=code):
                controller = self.ready()
                self.assertTrue(controller.arm(10))
                controller.note_link(Telemetry.parse(f"ST,0,0,0,0,20,50,{code}"), 10)
                self.assert_stopped(controller)
                self.assertFalse(controller.arm(10))
                controller.note_link(GOOD, 10.01)
                controller.submit(MotionIntent(controller.epoch, 10.01, 10.01,
                                               80, 80))
                self.assert_stopped(controller, 10.01)

    def test_nonfinite_perception_is_rejected_and_stops(self):
        fields = ("left_mm_s", "right_mm_s", "frame_at", "decided_at",
                  "pan_deg", "tilt_deg")
        for field in fields:
            for invalid in (math.nan, math.inf, -math.inf):
                with self.subTest(field=field, invalid=invalid):
                    controller = self.ready()
                    self.assertTrue(controller.arm(10))
                    values = dict(epoch=controller.epoch, frame_at=10,
                                  decided_at=10, left_mm_s=80, right_mm_s=80)
                    values[field] = invalid
                    self.assertFalse(controller.submit(MotionIntent(**values)))
                    self.assert_stopped(controller)

    def test_inconsistent_and_future_observation_times_do_not_authorize(self):
        controller = self.ready()
        self.assertFalse(controller.submit(MotionIntent(controller.epoch, 10.1, 10)))
        self.assertFalse(controller.arm(10))
        controller.submit(MotionIntent(controller.epoch, 10.1, 10.1, 80, 80))
        self.assertFalse(controller.arm(10))

    def test_mode_change_rejects_previous_epoch_and_disarms(self):
        controller = self.ready()
        old_epoch = controller.epoch
        self.assertTrue(controller.arm(10))
        controller.set_mode("follow")
        self.assertFalse(controller.submit(MotionIntent(old_epoch, 10, 10, 90, 90)))
        controller.pose_ready(old_epoch, 9)
        self.assert_stopped(controller)
        self.assertFalse(controller.arm(10))

    def test_older_perception_cannot_replace_newer_command(self):
        controller = self.ready()
        controller.note_frame(10.1)
        controller.note_link(GOOD, 10.1)
        controller.submit(MotionIntent(controller.epoch, 10.1, 10.1, 30, 50))
        self.assertFalse(controller.submit(MotionIntent(controller.epoch, 10.01,
                                                        10.01, 90, 90)))
        self.assertTrue(controller.arm(10.1))
        output = controller.output(10.1)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (30, 50))

    def test_manual_pulse_expires_after_quarter_second(self):
        controller = self.ready("manual")
        self.assertFalse(controller.manual(80, 80, 10))
        self.assertTrue(controller.arm(10))
        self.assertTrue(controller.manual(80, 80, 10))
        self.assertEqual(controller.output(10.24).left_mm_s, 80)
        output = controller.output(10.251)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (0, 0))
        self.assertFalse(controller.manual(math.nan, 80, 10.26))
        self.assert_stopped(controller, 10.26)

    def test_head_mode_never_moves_body_and_clamps_servo_angles(self):
        controller = self.ready("head")
        controller.submit(MotionIntent(controller.epoch, 10, 10, 100, -100,
                                       pan_deg=100, tilt_deg=-100))
        self.assertTrue(controller.arm(10))
        output = controller.output(10)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (0, 0))
        self.assertEqual((output.pan_deg, output.tilt_deg), (60, -15))

    def test_head_mode_requires_centering_and_post_center_frame(self):
        controller = SafetyController()
        epoch = controller.set_mode("head")
        controller.note_frame(10)
        controller.note_link(GOOD, 10)
        controller.submit(MotionIntent(epoch, 10, 10, pan_deg=10, tilt_deg=5))
        self.assertFalse(controller.arm(10))
        controller.pose_ready(epoch, 10.1)
        controller.note_frame(10.2)
        controller.note_link(GOOD, 10.2)
        self.assertFalse(controller.arm(10.2))
        controller.submit(MotionIntent(epoch, 10.2, 10.2, pan_deg=10, tilt_deg=5))
        self.assertTrue(controller.arm(10.2))

    def test_max_speed_validation(self):
        for value in (0, -1, 1001, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SafetyController(max_speed_mm_s=value)


if __name__ == "__main__":
    unittest.main()
