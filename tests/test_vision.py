"""Synthetic camera behavior tests; no robot, model weights, or network needed."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from nova.vision import VisionConfig, VisionEngine


def line_scene(x=160, *, bright=False):
    frame = np.full((240, 320, 3), 0 if bright else 255, np.uint8)
    color = (255, 255, 255) if bright else (0, 0, 0)
    cv2.line(frame, (x, 239), (x, 140), color, 14)
    return frame


def marker_scene(side=64, marker_id=0, *, x=None):
    frame = np.full((240, 320, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
    top, left = (240 - side) // 2, (320 - side) // 2 if x is None else x
    frame[top:top + side, left:left + side] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return frame


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def detections(rows):
    """Rows contain (track_id, xyxy, confidence, class_id). None means no IDs."""
    if rows is None:
        return [SimpleNamespace(boxes=SimpleNamespace(id=None))]
    return [SimpleNamespace(boxes=SimpleNamespace(
        id=FakeTensor([row[0] for row in rows]),
        xyxy=FakeTensor([row[1] for row in rows]),
        conf=FakeTensor([row[2] for row in rows]),
        cls=FakeTensor([row[3] for row in rows]),
    ))]


class FakeModel:
    names = {0: "person", 1: "bicycle"}

    def __init__(self, frames):
        self.frames = iter(frames)
        self.calls = []

    def track(self, frame, **options):
        self.calls.append(options)
        return detections(next(self.frames))


class LineTests(unittest.TestCase):
    def setUp(self):
        self.engine = VisionEngine(VisionConfig(max_speed_mm_s=80))

    def assert_stopped(self, result):
        self.assertFalse(result.target_visible)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_centered_line_drives_forward_with_balanced_wheels(self):
        result = self.engine.process(line_scene(), "line")
        self.assertTrue(result.target_visible)
        self.assertGreater(result.left_mm_s, 0)
        self.assertAlmostEqual(result.left_mm_s, result.right_mm_s, delta=2)
        self.assertEqual((result.pan_deg, result.tilt_deg), (0, 0))

    def test_steering_direction_follows_visible_line(self):
        right = self.engine.process(line_scene(240), "line")
        left = self.engine.process(line_scene(80), "line")
        self.assertGreater(right.left_mm_s, right.right_mm_s)
        self.assertGreater(left.right_mm_s, left.left_mm_s)
        for result in (right, left):
            self.assertTrue(result.target_visible)
            self.assertTrue(0 <= result.left_mm_s <= 80)
            self.assertTrue(0 <= result.right_mm_s <= 80)

    def test_missing_or_uniform_floor_stops_for_both_polarities(self):
        for brightness in (0, 128, 255):
            for polarity in ("dark", "bright"):
                with self.subTest(brightness=brightness, polarity=polarity):
                    engine = VisionEngine(VisionConfig(line_polarity=polarity))
                    self.assert_stopped(engine.process(
                        np.full((240, 320, 3), brightness, np.uint8), "line"))

    def test_white_line_on_dark_floor(self):
        engine = VisionEngine(VisionConfig(line_polarity="bright"))
        result = engine.process(line_scene(bright=True), "line")
        self.assertTrue(result.target_visible)
        self.assertGreater(result.left_mm_s, 0)

    def test_two_similarly_prominent_lines_are_not_arbitrarily_selected(self):
        frame = line_scene(80)
        cv2.line(frame, (240, 239), (240, 140), (0, 0, 0), 14)
        self.assert_stopped(self.engine.process(frame, "line"))

    def test_crossing_or_line_that_ends_before_robot_stops(self):
        crossing = line_scene()
        cv2.line(crossing, (0, 200), (319, 200), (0, 0, 0), 12)
        disconnected = np.full((240, 320, 3), 255, np.uint8)
        cv2.line(disconnected, (160, 150), (160, 185), (0, 0, 0), 14)
        for frame in (crossing, disconnected):
            self.assert_stopped(self.engine.process(frame, "line"))


@unittest.skipUnless(hasattr(cv2, "aruco"), "Recent OpenCV with cv2.aruco is required")
class MarkerTests(unittest.TestCase):
    def setUp(self):
        self.engine = VisionEngine(VisionConfig(marker_id=0, target_area_ratio=0.18))

    def test_small_visible_target_is_approached(self):
        result = self.engine.process(marker_scene(), "marker")
        self.assertTrue(result.target_visible)
        self.assertGreater(result.left_mm_s, 0)
        self.assertAlmostEqual(result.left_mm_s, result.right_mm_s, delta=2)

    def test_wrong_missing_or_duplicate_marker_stops(self):
        duplicate = marker_scene(58, x=20)
        other = marker_scene(58, x=240)
        duplicate = np.minimum(duplicate, other)
        for frame in (marker_scene(marker_id=1),
                      np.full((240, 320, 3), 255, np.uint8), duplicate):
            with self.subTest():
                result = self.engine.process(frame, "marker")
                self.assertFalse(result.target_visible)
                self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_reaching_target_area_latches_stop_until_reset(self):
        approach = self.engine.process(marker_scene(64), "marker")
        arrived = self.engine.process(marker_scene(150), "marker")
        appears_farther_again = self.engine.process(marker_scene(64), "marker")
        self.assertGreater(approach.left_mm_s, 0)
        for result in (arrived, appears_farther_again):
            self.assertTrue(result.target_visible)
            self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        self.engine.reset()
        restarted = self.engine.process(marker_scene(64), "marker")
        self.assertGreater(restarted.left_mm_s, 0)


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((240, 320, 3), 100, np.uint8)
        self.model_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.model_path = Path(self.model_dir) / "fake-local-model.pt"
        self.model_path.touch()

    def engine_and_model(self, frames, **config):
        config.setdefault("yolo_model",str(self.model_path))
        model = FakeModel(frames)
        module = SimpleNamespace(YOLO=lambda _path: model)
        self.enterContext(patch.dict(sys.modules, {"ultralytics": module}))
        return VisionEngine(VisionConfig(**config)), model

    def test_selected_identity_is_kept_when_another_target_becomes_larger(self):
        initial = [(7, [210, 60, 260, 180], .9, 0), (8, [30, 70, 60, 170], .9, 0)]
        later = [(7, [210, 60, 260, 180], .9, 0), (8, [0, 0, 130, 230], .99, 0)]
        engine, _ = self.engine_and_model([initial, later])
        for _ in range(2):
            result = engine.process(self.frame, "follow")
            self.assertTrue(result.target_visible)
            self.assertEqual(result.track_id, 7)
            self.assertGreater(result.left_mm_s, result.right_mm_s)

    def test_lost_identity_does_not_switch_to_remaining_person(self):
        engine, _ = self.engine_and_model([
            [(7, [210, 60, 260, 180], .9, 0)],
            [(8, [30, 60, 100, 180], .99, 0)], None,
        ])
        self.assertTrue(engine.process(self.frame, "follow").target_visible)
        for _ in range(2):
            result = engine.process(self.frame, "follow")
            self.assertEqual(result.track_id, 7)
            self.assertFalse(result.target_visible)
            self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_follow_starts_only_on_a_sure_person_then_keeps_a_weaker_one(self):
        engine, _ = self.engine_and_model([
            [(7, [210, 60, 260, 180], .42, 0)],
            [(7, [210, 60, 260, 180], .42, 0), (8, [30, 70, 60, 170], .8, 0)],
            [(8, [30, 70, 60, 170], .45, 0)],
        ])
        result = engine.process(self.frame, "follow")
        self.assertFalse(result.target_visible)
        self.assertIn("not sure yet", result.reason)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        self.assertEqual(engine.process(self.frame, "follow").track_id, 8)
        result = engine.process(self.frame, "follow")
        self.assertTrue(result.target_visible)
        self.assertEqual(result.track_id, 8)

    def test_lost_person_is_picked_up_again_after_a_second(self):
        engine, _ = self.engine_and_model([
            [(7, [210, 60, 260, 180], .9, 0)],
            [(9, [30, 60, 100, 180], .45, 0)],
            [(9, [30, 60, 100, 180], .45, 0)],
            [(9, [30, 60, 100, 180], .45, 0), (10, [200, 60, 250, 180], .8, 0)],
        ])
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(engine.process(self.frame, "follow").track_id, 7)
            clock.return_value = 100.5          # gone, within the renumbering window
            result = engine.process(self.frame, "follow")
            self.assertFalse(result.target_visible)
            self.assertIn("searching", result.reason)
            clock.return_value = 102.0          # long gone, but the one in view is unsure
            self.assertFalse(engine.process(self.frame, "follow").target_visible)
            clock.return_value = 102.1          # a sure person: follow again, no START
            result = engine.process(self.frame, "follow")
        self.assertTrue(result.target_visible)
        self.assertEqual(result.track_id, 10)

    def test_lost_person_is_looked_for_by_turning_toward_their_side(self):
        engine, _ = self.engine_and_model([[(7, [210, 60, 260, 180], .9, 0)]] + [[]] * 5)
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(engine.process(self.frame, "follow").track_id, 7)   # seen on the right
            clock.return_value = 100.8                  # just gone: hold still first
            held = engine.process(self.frame, "follow")
            clock.return_value = 101.3                  # then a short turn to the right
            turning = engine.process(self.frame, "follow")
            clock.return_value = 101.8                  # then hold to look
            looking = engine.process(self.frame, "follow")
            clock.return_value = 100 + 1.2 + 20.5       # after a long search: rest
            resting = engine.process(self.frame, "follow")
            clock.return_value = 101.3
            head = engine.process(self.frame, "head")   # the neck-only mode never turns the body
        self.assertEqual((held.left_mm_s, held.right_mm_s), (0, 0))
        self.assertFalse(turning.target_visible)
        self.assertGreater(turning.left_mm_s, 0)
        self.assertEqual(turning.right_mm_s, -turning.left_mm_s)
        self.assertIn("Searching: turning right", turning.reason)
        self.assertEqual((looking.left_mm_s, looking.right_mm_s), (0, 0))
        self.assertEqual((resting.left_mm_s, resting.right_mm_s), (0, 0))
        self.assertEqual((head.left_mm_s, head.right_mm_s), (0, 0))

    def test_frozen_view_while_driving_is_reported_as_blocked(self):
        box = [140, 60, 180, 180]                          # small, centered: drive forward
        engine, _ = self.engine_and_model([[(7, box, .9, 0)]] * 4)
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            results = []
            for at in (100.0, 100.5, 101.0, 102.6):
                clock.return_value = at
                results.append(engine.process(self.frame, "follow"))
        self.assertGreater(results[0].left_mm_s, 60)
        self.assertEqual([r.blocked for r in results], [False, False, False, True])

    def search_turns(self, frames):
        """Lose the person, then one turn and one look per second: (turn, look) results."""
        engine, _ = self.engine_and_model([[(7, [210, 60, 260, 180], .9, 0)]] + [[]] * 12)
        out = []
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            engine.process(frames(), "follow")
            for k in range(5):
                clock.return_value = 101.3 + k          # turning
                turn = engine.process(frames(), "follow")
                clock.return_value = 101.8 + k          # looking
                look = engine.process(frames(), "follow")
                out.append((turn, look))
        return out

    def test_search_turns_that_change_nothing_are_reported_as_blocked(self):
        results = self.search_turns(lambda: self.frame)       # same picture every time
        self.assertTrue(all("Searching: turning" in turn.reason for turn, _ in results))
        self.assertEqual([turn.blocked for turn, _ in results], [False, False, False, True, True])
        self.assertFalse(any(look.blocked for _, look in results))

    def test_search_turns_that_change_the_view_are_not_blocked(self):
        rng = np.random.default_rng(2)
        results = self.search_turns(lambda: rng.integers(0, 255, self.frame.shape, dtype=np.uint8))
        self.assertFalse(any(turn.blocked for turn, _ in results))

    def test_stuck_while_steering_with_the_person_moving_is_blocked(self):
        box = [260, 60, 300, 180]                          # far right: steer hard toward them
        engine, _ = self.engine_and_model([[(7, box, .9, 0)]] * 4, max_speed_mm_s=400)
        rng = np.random.default_rng(3)
        results = []
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            for at in (100.0, 100.5, 101.0, 102.6):
                clock.return_value = at
                frame = self.frame.copy()                  # background never changes
                frame[60:180, 260:300] = rng.integers(0, 255, (120, 40, 3), dtype=np.uint8)  # person moves
                results.append(engine.process(frame, "follow"))
        self.assertLess(results[0].right_mm_s, 60)         # one wheel slow: the old check skipped this
        self.assertEqual([r.blocked for r in results], [False, False, False, True])

    def test_changing_view_is_not_blocked(self):
        box = [140, 60, 180, 180]
        engine, _ = self.engine_and_model([[(7, box, .9, 0)]] * 4)
        rng = np.random.default_rng(1)
        with patch("nova.vision.time.monotonic", return_value=100.0) as clock:
            for at in (100.0, 100.5, 101.0, 102.6):
                clock.return_value = at
                frame = rng.integers(0, 255, self.frame.shape, dtype=np.uint8)
                result = engine.process(frame, "follow")
        self.assertFalse(result.blocked)

    def test_renumbered_track_at_same_place_is_kept(self):
        engine, _ = self.engine_and_model([
            [(7, [200, 60, 250, 180], .9, 0)],
            [(12, [205, 62, 256, 182], .9, 0), (13, [20, 60, 70, 180], .9, 0)],
        ])
        self.assertEqual(engine.process(self.frame, "follow").track_id, 7)
        result = engine.process(self.frame, "follow")
        self.assertTrue(result.target_visible)
        self.assertEqual(result.track_id, 12)
        self.assertGreater(result.left_mm_s, result.right_mm_s)

    def test_release_target_lets_a_stopped_run_pick_again(self):
        engine, _ = self.engine_and_model([
            [(7, [210, 60, 260, 180], .9, 0)],
            [(8, [30, 60, 100, 180], .99, 0)],
            [(8, [30, 60, 100, 180], .99, 0)],
        ])
        self.assertEqual(engine.process(self.frame, "follow").track_id, 7)
        self.assertFalse(engine.process(self.frame, "follow").target_visible)
        engine.release_target()
        result = engine.process(self.frame, "follow")
        self.assertTrue(result.target_visible)
        self.assertEqual(result.track_id, 8)

    def test_large_target_stops_body_without_claiming_measured_distance(self):
        engine, _ = self.engine_and_model([[(1, [40, 10, 280, 230], .9, 0)]])
        result = engine.process(self.frame, "follow")
        self.assertTrue(result.target_visible)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_head_preview_does_not_accumulate_future_servo_jump(self):
        detection = [(1, [220, 80, 260, 200], .9, 0)]
        engine, _ = self.engine_and_model([detection] * 24)
        for _ in range(20):
            result = engine.process(self.frame, "head")
            self.assertTrue(result.target_visible)
            self.assertEqual((result.pan_deg, result.tilt_deg), (0, 0))
        engine.set_head_enabled(True)
        result = engine.process(self.frame, "head")
        # One tick only: 90 deg/s gain * 0.1 s * 0.5 horizontal error = 4.5 deg.
        self.assertTrue(-5 < result.pan_deg < 0)
        self.assertGreater(result.tilt_deg, 0)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        last_pose = result.pan_deg, result.tilt_deg
        engine.set_head_enabled(False)
        result = engine.process(self.frame, "head")
        self.assertEqual((result.pan_deg, result.tilt_deg), last_pose)
        engine.set_head_enabled(True)
        restarted = engine.process(self.frame, "head")
        self.assertTrue(-5 < restarted.pan_deg - last_pose[0] < 0)
        self.assertTrue(0 < restarted.tilt_deg - last_pose[1] < 2)
        self.assertEqual((restarted.left_mm_s, restarted.right_mm_s), (0, 0))

    def test_requested_accelerator_is_forwarded_to_model(self):
        engine, model = self.engine_and_model([[(1, [100, 60, 140, 180], .9, 0)]], device="mps")
        engine.process(self.frame, "follow")
        self.assertEqual(model.calls[0]["device"], "mps")

    def test_observe_does_not_initialize_yolo(self):
        def reject(_path):
            raise AssertionError("YOLO must stay unloaded in observe mode")
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=reject)}):
            result = VisionEngine(VisionConfig()).process(self.frame, "observe")
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))


if __name__ == "__main__":
    unittest.main()
