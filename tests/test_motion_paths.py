"""Pure timing/trajectory verification; no camera, model, or actuator I/O."""

import math
import unittest

from nova.expressions import (
    GESTURE_NAMES, GesturePlayer, PAN_LIMIT, PAN_RATE_LIMIT, PresentationReactor,
    SHOWCASE_ORDER, SMOOTHSTEP_MAX_DERIVATIVE, TILT_MAX, TILT_MIN, TILT_RATE_LIMIT,
)
from nova.performance import (
    PerformancePlayer, PerformanceSample, WHEEL_ACCEL_LIMIT, WHEEL_SPEED_LIMIT,
)


class SmoothHeadTests(unittest.TestCase):
    def test_quintic_head_slowly_starts_and_finishes_with_bounded_peak_rate(self):
        player = GesturePlayer()
        player.start("center", 0, pan=PAN_LIMIT, tilt=TILT_MAX)
        duration = player.duration_s
        self.assertGreaterEqual(duration, SMOOTHSTEP_MAX_DERIVATIVE * PAN_LIMIT / PAN_RATE_LIMIT - 1e-9)
        epsilon = .001
        start = player.sample(0)
        near_start = player.sample(epsilon)
        # "Near zero" relative to the peak rate: 1/10000 of it.
        still = PAN_RATE_LIMIT * 1e-4
        self.assertLess(abs(near_start.pan_deg - start.pan_deg) / epsilon, still)
        middle_before = player.sample(duration / 2 - epsilon)
        middle = player.sample(duration / 2)
        self.assertGreater(abs(middle.pan_deg - middle_before.pan_deg) / epsilon, PAN_RATE_LIMIT * .85)
        self.assertLessEqual(abs(middle.pan_deg - middle_before.pan_deg) / epsilon, PAN_RATE_LIMIT + 1e-6)
        near_end = player.sample(duration - epsilon)
        end = player.sample(duration)
        self.assertLess(abs(end.pan_deg - near_end.pan_deg) / epsilon, still)
        self.assertLess(abs(end.tilt_deg - near_end.tilt_deg) / epsilon, still)
        self.assertTrue(end.finished)

    def test_nod_reverses_with_near_zero_velocity_at_internal_endpoint(self):
        # First tilt transition is 22 degrees, retimed for quintic peak rate.
        boundary = max(.25, 22 * SMOOTHSTEP_MAX_DERIVATIVE / TILT_RATE_LIMIT)
        player = GesturePlayer()
        player.start("nod", 0)
        epsilon = .001
        before = player.sample(boundary - epsilon)
        at = player.sample(boundary)
        after = player.sample(boundary + epsilon)
        self.assertAlmostEqual(at.tilt_deg, 22, places=8)
        still = TILT_RATE_LIMIT * 1e-4
        self.assertLess(abs(at.tilt_deg - before.tilt_deg) / epsilon, still)
        self.assertLess(abs(after.tilt_deg - at.tilt_deg) / epsilon, still)

    def test_all_head_presets_retain_old_bounds_and_finish(self):
        for name in GESTURE_NAMES:
            with self.subTest(name=name):
                player = GesturePlayer()
                player.start(name, 0, pan=-PAN_LIMIT, tilt=TILT_MAX)
                self.assertTrue(0 < player.duration_s < 70)
                previous = player.sample(0)
                dt = .011
                for tick in range(1, 7000):
                    sample = player.sample(tick * dt)
                    self.assertLessEqual(abs(sample.pan_deg), PAN_LIMIT)
                    self.assertTrue(TILT_MIN <= sample.tilt_deg <= TILT_MAX)
                    self.assertLessEqual(abs(sample.pan_deg - previous.pan_deg), PAN_RATE_LIMIT * dt + 1e-8)
                    self.assertLessEqual(abs(sample.tilt_deg - previous.tilt_deg), TILT_RATE_LIMIT * dt + 1e-8)
                    if sample.finished:
                        break
                    previous = sample
                else:
                    self.fail("Head trajectory failed to finish")
                self.assertEqual((sample.pan_deg, sample.tilt_deg), (0, 0))


class PerformanceTests(unittest.TestCase):
    def test_idle_cancel_and_finished_sample_are_one_shot(self):
        player = PerformancePlayer()
        self.assertFalse(player.active)
        self.assertIsNone(player.sample(0))
        player.start("greet", 0)
        player.cancel()
        self.assertFalse(player.active)
        self.assertIsNone(player.sample(1))
        player.start("showcase", 1)
        last = player.sample(1000)
        self.assertIsInstance(last, PerformanceSample)
        self.assertTrue(last.finished)
        self.assertEqual((last.left_mm_s, last.right_mm_s), (0, 0))
        self.assertEqual((last.pan_deg, last.tilt_deg), (0, 0))
        self.assertEqual(last.progress, 1)
        self.assertFalse(player.active)
        self.assertIsNone(player.sample(1001))

    def test_all_scripts_obey_velocity_acceleration_head_and_duration_limits(self):
        dt = .013
        for name in GESTURE_NAMES:
            for initial in ((0, 0), (80, -80), (-25, 35)):
                with self.subTest(name=name, wheels=initial):
                    player = PerformancePlayer()
                    self.assertTrue(player.start(name, 0, pan=12, tilt=-4,
                                                 left=initial[0], right=initial[1]))
                    self.assertTrue(0 < player.duration_s <= 70)
                    previous = player.sample(0)
                    self.assertEqual((previous.left_mm_s, previous.right_mm_s), initial)
                    self.assertEqual((previous.pan_deg, previous.tilt_deg), (12, -4))
                    self.assertIn("정해진 주행 시연", previous.label)
                    for tick in range(1, 6000):
                        sample = player.sample(tick * dt)
                        self.assertIsNotNone(sample)
                        self.assertTrue(all(math.isfinite(number) for number in (
                            sample.pan_deg, sample.tilt_deg, sample.left_mm_s,
                            sample.right_mm_s, sample.progress)))
                        self.assertLessEqual(abs(sample.left_mm_s), WHEEL_SPEED_LIMIT)
                        self.assertLessEqual(abs(sample.right_mm_s), WHEEL_SPEED_LIMIT)
                        self.assertLessEqual(abs(sample.left_mm_s - previous.left_mm_s), WHEEL_ACCEL_LIMIT * dt + 1e-8)
                        self.assertLessEqual(abs(sample.right_mm_s - previous.right_mm_s), WHEEL_ACCEL_LIMIT * dt + 1e-8)
                        self.assertLessEqual(abs(sample.pan_deg - previous.pan_deg), PAN_RATE_LIMIT * dt + 1e-8)
                        self.assertLessEqual(abs(sample.tilt_deg - previous.tilt_deg), TILT_RATE_LIMIT * dt + 1e-8)
                        self.assertLessEqual(abs(sample.pan_deg), PAN_LIMIT)
                        self.assertTrue(TILT_MIN <= sample.tilt_deg <= TILT_MAX)
                        self.assertGreaterEqual(sample.progress, previous.progress)
                        if sample.finished:
                            break
                        previous = sample
                    else:
                        self.fail("Performance did not terminate")
                    self.assertEqual((sample.left_mm_s, sample.right_mm_s), (0, 0))
                    self.assertEqual((sample.pan_deg, sample.tilt_deg), (0, 0))

    def test_nod_bow_center_never_drive_except_to_decelerate_initial_motion(self):
        for name in ("nod", "bow", "center"):
            for initial in ((0, 0), (80, -60)):
                with self.subTest(name=name, initial=initial):
                    player = PerformancePlayer()
                    player.start(name, 0, left=initial[0], right=initial[1])
                    previous = player.sample(0)
                    for tick in range(1, 2000):
                        sample = player.sample(tick * .01)
                        self.assertGreaterEqual(sample.left_mm_s, 0)
                        self.assertLessEqual(sample.right_mm_s, 0)
                        self.assertLessEqual(abs(sample.left_mm_s), abs(previous.left_mm_s) + 1e-8)
                        self.assertLessEqual(abs(sample.right_mm_s), abs(previous.right_mm_s) + 1e-8)
                        if sample.finished:
                            break
                        previous = sample
                    self.assertTrue(sample.finished)

    def test_greet_has_both_forward_and_reverse_within_speed_limit(self):
        player = PerformancePlayer()
        player.start("greet", 0)
        velocities = []
        for tick in range(2000):
            sample = player.sample(tick * .01)
            self.assertAlmostEqual(sample.left_mm_s, sample.right_mm_s)
            self.assertLessEqual(abs(sample.left_mm_s), WHEEL_SPEED_LIMIT)
            velocities.append(sample.left_mm_s)
            if sample.finished:
                break
        # Big enough to read from across a room, not a twitch.
        self.assertGreater(max(velocities), 100)
        self.assertLess(min(velocities), -100)

    def test_pivot_recipes_alternate_direction_with_opposed_wheels(self):
        for name in ("shake", "scan", "dance"):
            with self.subTest(name=name):
                player = PerformancePlayer()
                player.start(name, 0)
                lefts = []
                for tick in range(2000):
                    sample = player.sample(tick * .01)
                    self.assertAlmostEqual(sample.left_mm_s, -sample.right_mm_s)
                    self.assertLessEqual(abs(sample.left_mm_s), WHEEL_SPEED_LIMIT)
                    lefts.append(sample.left_mm_s)
                    if sample.finished:
                        break
                self.assertGreater(max(lefts), 20)
                self.assertLess(min(lefts), -20)

    def test_showcase_keeps_wheels_zero_during_nod_and_bow(self):
        player = PerformancePlayer()
        player.start("showcase", 0)
        offset = 0.
        for name in SHOWCASE_ORDER:
            head = GesturePlayer()
            head.start(name, 0)
            if name in ("nod", "bow"):
                for fraction in (.1, .5, .9):
                    sample = player.sample(offset + head.duration_s * fraction)
                    self.assertEqual((sample.left_mm_s, sample.right_mm_s), (0, 0))
            offset += head.duration_s
        self.assertAlmostEqual(player.duration_s, offset)

    def test_interruption_begins_at_last_pose_and_velocities(self):
        player = PerformancePlayer()
        player.start("scan", 0)
        previous = player.sample(1)
        self.assertNotEqual(previous.left_mm_s, 0)
        player.start("greet", 1, previous.pan_deg, previous.tilt_deg,
                     previous.left_mm_s, previous.right_mm_s)
        first = player.sample(1)
        self.assertEqual((first.pan_deg, first.tilt_deg, first.left_mm_s, first.right_mm_s),
                         (previous.pan_deg, previous.tilt_deg, previous.left_mm_s, previous.right_mm_s))
        following = player.sample(1.01)
        self.assertLessEqual(abs(following.left_mm_s - first.left_mm_s), WHEEL_ACCEL_LIMIT * .01 + 1e-8)
        self.assertLessEqual(abs(following.pan_deg - first.pan_deg), PAN_RATE_LIMIT * .01 + 1e-8)

    def test_clock_backwards_cannot_rewind_motion(self):
        player = PerformancePlayer()
        player.start("greet", 10)
        latest = player.sample(11)
        self.assertEqual(player.sample(10.5), latest)

    def test_invalid_values_are_rejected_without_replacing_current_script(self):
        player = PerformancePlayer()
        player.start("greet", 0)
        for field in ("now", "pan", "tilt", "left", "right"):
            for value in (math.nan, math.inf, -math.inf):
                arguments = dict(now=0, pan=0, tilt=0, left=0, right=0)
                arguments[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    player.start("scan", **arguments)
        with self.assertRaises(ValueError):
            player.start("unknown", 1)
        self.assertEqual(player.sample(.1).name, "greet")
        with self.assertRaises(ValueError):
            player.sample(math.nan)


class VariedReactionTests(unittest.TestCase):
    def test_events_map_to_distinct_gestures(self):
        expected = {"wave": "greet", "hand_up": "nod",
                    "person_entered": "greet", "both_hands_up": "bow"}
        for event, gesture in expected.items():
            with self.subTest(event=event):
                self.assertEqual(PresentationReactor().react((event,), 0), gesture)

    def test_specific_gesture_precedes_generic_person_arrival(self):
        self.assertEqual(PresentationReactor().react(("person_entered", "hand_up"), 0), "nod")
        self.assertEqual(PresentationReactor().react(("wave", "both_hands_up"), 0), "bow")

    def test_distinct_gestures_still_share_one_eight_second_cooldown(self):
        reactor = PresentationReactor()
        self.assertEqual(reactor.react(("wave",), 0), "greet")
        self.assertIsNone(reactor.react(("hand_up",), 7.99))
        self.assertEqual(reactor.react(("hand_up",), 8), "nod")
        self.assertIsNone(reactor.react(("both_hands_up",), 15.99))
        self.assertEqual(reactor.react(("both_hands_up",), 16), "bow")


if __name__ == "__main__":
    unittest.main()
