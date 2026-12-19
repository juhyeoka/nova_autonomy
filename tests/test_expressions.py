"""Gesture trajectories and presentation event gating; pure stdlib tests."""

import math
import unittest

from nova.expressions import (
    GESTURE_NAMES, GesturePlayer, GestureSample, PAN_LIMIT, PAN_RATE_LIMIT,
    PresentationReactor, TILT_MAX, TILT_MIN, TILT_RATE_LIMIT,
)


class GesturePlayerTests(unittest.TestCase):
    def test_idle_and_cancel_do_not_produce_actuator_commands(self):
        player = GesturePlayer()
        self.assertFalse(player.active)
        self.assertIsNone(player.sample(0))
        player.start("nod", 0)
        player.cancel()
        self.assertFalse(player.active)
        self.assertIsNone(player.sample(100))
        player.cancel()

    def test_all_presets_start_at_supplied_pose_finish_centered_once(self):
        for name in GESTURE_NAMES:
            with self.subTest(name=name):
                player = GesturePlayer()
                self.assertTrue(player.start(name, 100, pan=17, tilt=-4))
                initial = player.sample(100)
                self.assertIsInstance(initial, GestureSample)
                self.assertEqual((initial.pan_deg, initial.tilt_deg), (17, -4))
                self.assertEqual(initial.progress, 0)
                self.assertFalse(initial.finished)
                self.assertTrue(player.active)
                last = player.sample(1000)
                self.assertEqual((last.pan_deg, last.tilt_deg), (0, 0))
                self.assertEqual(last.progress, 1)
                self.assertTrue(last.finished)
                self.assertFalse(player.active)
                self.assertIsNone(player.sample(1001))
                self.assertFalse(hasattr(last, "left_mm_s"))
                self.assertFalse(hasattr(last, "right_mm_s"))

    def test_every_trajectory_obeys_pose_and_rate_limits(self):
        step = .017
        for name in GESTURE_NAMES:
            for initial in ((0, 0), (-PAN_LIMIT, TILT_MAX), (PAN_LIMIT, TILT_MIN)):
                with self.subTest(name=name, initial=initial):
                    player = GesturePlayer()
                    player.start(name, 0, *initial)
                    previous = player.sample(0)
                    completed = False
                    for tick in range(1, 6000):
                        sample = player.sample(tick * step)
                        self.assertIsNotNone(sample)
                        self.assertTrue(all(math.isfinite(v) for v in (
                            sample.pan_deg, sample.tilt_deg, sample.progress)))
                        self.assertLessEqual(abs(sample.pan_deg), PAN_LIMIT)
                        self.assertGreaterEqual(sample.tilt_deg, TILT_MIN)
                        self.assertLessEqual(sample.tilt_deg, TILT_MAX)
                        self.assertLessEqual(abs(sample.pan_deg - previous.pan_deg),
                                             PAN_RATE_LIMIT * step + 1e-9)
                        self.assertLessEqual(abs(sample.tilt_deg - previous.tilt_deg),
                                             TILT_RATE_LIMIT * step + 1e-9)
                        self.assertGreaterEqual(sample.progress, previous.progress)
                        self.assertLessEqual(sample.progress, 1)
                        if sample.finished:
                            completed = True
                            break
                        previous = sample
                    self.assertTrue(completed, "Every script must finish in finite time")

    def test_nod_shake_and_curious_use_the_expected_available_axes(self):
        collected = {}
        for name in ("nod", "shake", "curious"):
            player = GesturePlayer()
            player.start(name, 0)
            samples = []
            for tick in range(1000):
                sample = player.sample(tick * .02)
                samples.append(sample)
                if sample.finished:
                    break
            collected[name] = samples
        self.assertGreater(max(x.tilt_deg for x in collected["nod"]), 5)
        self.assertLess(min(x.tilt_deg for x in collected["nod"]), -3)
        self.assertGreater(max(x.pan_deg for x in collected["shake"]), 10)
        self.assertLess(min(x.pan_deg for x in collected["shake"]), -10)
        self.assertGreater(max(abs(x.pan_deg) for x in collected["curious"]), 10)
        self.assertGreater(max(abs(x.tilt_deg) for x in collected["curious"]), 5)
        self.assertFalse(hasattr(collected["curious"][0], "roll_deg"))

    def test_showcase_is_labeled_as_a_script(self):
        player = GesturePlayer()
        player.start("showcase", 0)
        self.assertIn("정해진 순서", player.sample(0).label)
        self.assertFalse(player.sample(10).finished)
        self.assertTrue(player.sample(100).finished)

    def test_clock_moving_backward_does_not_rewind(self):
        player = GesturePlayer()
        player.start("scan", 10)
        before_start = player.sample(9)
        self.assertEqual(before_start.progress, 0)
        latest = player.sample(11)
        backward = player.sample(10.5)
        self.assertEqual(backward, latest)
        self.assertGreater(player.sample(11.1).progress, latest.progress)

    def test_caller_can_interrupt_using_the_last_sampled_pose(self):
        player = GesturePlayer()
        player.start("scan", 0)
        before = player.sample(.6)
        player.start("bow", .6, before.pan_deg, before.tilt_deg)
        first = player.sample(.6)
        self.assertEqual((first.pan_deg, first.tilt_deg),
                         (before.pan_deg, before.tilt_deg))
        after = player.sample(.61)
        self.assertLessEqual(abs(after.pan_deg - first.pan_deg), PAN_RATE_LIMIT * .01 + 1e-9)
        self.assertLessEqual(abs(after.tilt_deg - first.tilt_deg), TILT_RATE_LIMIT * .01 + 1e-9)

    def test_incoming_pose_is_clipped_to_expression_limits(self):
        player = GesturePlayer()
        player.start("center", 0, 100, -100)
        first = player.sample(0)
        self.assertEqual((first.pan_deg, first.tilt_deg), (PAN_LIMIT, TILT_MIN))
        self.assertTrue(player.sample(10).finished)

    def test_invalid_name_or_values_do_not_replace_active_script(self):
        player = GesturePlayer()
        player.start("nod", 0)
        with self.assertRaises(ValueError):
            player.start("roll", 1)
        for field in ("now", "pan", "tilt"):
            for value in (math.nan, math.inf, -math.inf, None):
                with self.subTest(field=field, value=value):
                    arguments = {"now": 1, "pan": 0, "tilt": 0}
                    arguments[field] = value
                    with self.assertRaises(ValueError):
                        player.start("greet", **arguments)
        self.assertTrue(player.active)
        self.assertEqual(player.sample(.1).name, "nod")
        with self.assertRaises(ValueError):
            player.sample(math.nan)


class PresentationReactorTests(unittest.TestCase):
    def test_supported_events_trigger_distinct_expressions(self):
        for event, expected in (("wave","greet"),("hand_up","nod"),("person_entered","greet"),("both_hands_up","bow")):
            with self.subTest(event=event):
                reactor = PresentationReactor()
                self.assertEqual(reactor.react((event,), 0), expected)
                self.assertIsNone(reactor.react((event,), 0))

    def test_unknown_events_do_not_consume_cooldown(self):
        reactor = PresentationReactor()
        self.assertIsNone(reactor.react((), 0))
        self.assertIsNone(reactor.react(("object_seen", "roll"), 1))
        self.assertEqual(reactor.react(("unknown", "wave", "hand_up"), 1), "greet")

    def test_cooldown_is_global_across_event_types_and_expires_at_eight_seconds(self):
        reactor = PresentationReactor()
        self.assertEqual(reactor.react(("wave",), 10), "greet")
        self.assertIsNone(reactor.react(("hand_up",), 14))
        self.assertIsNone(reactor.react(("person_entered",), 17.999))
        self.assertEqual(reactor.react(("person_entered",), 18), "greet")
        self.assertIsNone(reactor.react(("wave",), 18.01))

    def test_backward_clock_does_not_bypass_cooldown(self):
        reactor = PresentationReactor()
        self.assertEqual(reactor.react(("wave",), 10), "greet")
        self.assertIsNone(reactor.react(("wave",), 0))
        self.assertIsNone(reactor.react(("wave",), 17))
        self.assertEqual(reactor.react(("wave",), 18), "greet")

    def test_reactor_requires_finite_times_and_a_positive_cooldown(self):
        for cooldown in (0, -1, math.nan, math.inf):
            with self.subTest(cooldown=cooldown), self.assertRaises(ValueError):
                PresentationReactor(cooldown)
        with self.assertRaises(ValueError):
            PresentationReactor().react(("wave",), math.nan)


if __name__ == "__main__":
    unittest.main()
