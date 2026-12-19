"""Recognition regression tests: no network, model downloads, or actuators."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nova.vision import VisionConfig, VisionEngine


class Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


def object_result(rows, ids=None):
    boxes = SimpleNamespace(
        xyxy=Tensor([row[:4] for row in rows]),
        conf=Tensor([row[4] for row in rows]),
        cls=Tensor([row[5] for row in rows]),
        id=None if ids is None else Tensor(ids),
    )
    return [SimpleNamespace(boxes=boxes)]


def pose_result(wrist_x=160, wrist_up=True, confidence=.95):
    xy = np.zeros((1, 17, 2), dtype=float)
    xy[0, 5], xy[0, 6] = (120, 120), (200, 120)
    xy[0, 7], xy[0, 8] = (120, 90), (210, 160)
    xy[0, 9], xy[0, 10] = (wrist_x, 60 if wrist_up else 180), (220, 200)
    return [SimpleNamespace(keypoints=SimpleNamespace(
        xy=Tensor(xy.tolist()), conf=Tensor(np.full((1, 17), confidence).tolist())))]


class FakeModel:
    names = {0: "person", 1: "cup", 2: "chair"}

    def __init__(self, prediction):
        self.prediction = prediction
        self.calls = []

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        return self.prediction

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        return self.prediction


class PresentationVisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.model_path = Path(self.temp) / "detect.pt"
        self.pose_path = Path(self.temp) / "pose.pt"
        self.model_path.touch()
        self.pose_path.touch()
        self.frame = np.full((240, 320, 3), 70, np.uint8)
        self.detector = FakeModel(object_result([
            [80, 40, 140, 200, .80, 0],
            [200, 100, 240, 160, .42, 1],
            [250, 120, 310, 230, .50, 2],
        ]))
        self.pose = FakeModel(pose_result())
        self.loads = []

        def make_model(path):
            self.loads.append(path)
            return self.pose if Path(path).name == "pose.pt" else self.detector

        self.enterContext(patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=make_model)}))

    def engine(self, **kwargs):
        return VisionEngine(VisionConfig(yolo_model=str(self.model_path),
                                         pose_model=str(self.pose_path), **kwargs))

    def test_general_recognition_draws_all_classes_without_track_ids(self):
        engine = self.engine()
        result = engine.process(self.frame, "recognize")
        self.assertEqual([d.label for d in result.detections], ["person", "cup", "chair"])
        self.assertTrue(all(d.track_id is None for d in result.detections))
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        self.assertTrue(result.target_visible)
        self.assertIsNone(result.pan_deg)
        self.assertIsNone(result.tilt_deg)
        self.assertFalse(np.array_equal(result.annotated, self.frame))
        # The box edge changes, independently of the top status caption.
        self.assertFalse(np.array_equal(result.annotated[100, 200], self.frame[100, 200]))
        self.assertIn("3 detections", result.model_status)
        self.assertEqual(result.model_status, engine.status)
        options = self.detector.calls[0]
        self.assertEqual(options["conf"], .40)
        self.assertEqual(options["imgsz"], 640)
        self.assertNotIn("classes", options)

    def test_follow_can_show_idless_boxes_but_cannot_drive(self):
        result = self.engine().process(self.frame, "follow")
        self.assertEqual(len(result.detections), 3)
        self.assertFalse(result.target_visible)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        self.assertIn("no track ID", result.reason)

    def test_missing_model_is_reported_before_constructor_can_download(self):
        missing = Path(self.temp) / "not-downloaded.pt"
        engine = VisionEngine(VisionConfig(yolo_model=str(missing)))
        with self.assertRaisesRegex(RuntimeError, "AI model missing.*not-downloaded.pt"):
            engine.process(self.frame, "recognize")
        self.assertEqual(self.loads, [])
        self.assertIn("error", engine.status)
        self.assertIn("--prepare-models", engine.status)

    def test_missing_pose_does_not_disable_detection(self):
        self.pose_path.unlink()
        result = self.engine(enable_pose=True).process(self.frame, "present")
        self.assertEqual(len(result.detections), 3)
        self.assertIn("Pose model missing", result.warning)
        self.assertEqual(len(self.loads), 1)
        self.assertIsNone(result.pan_deg)
        self.assertIsNone(result.tilt_deg)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_person_entered_is_stable_debounced_and_absence_resets_presence(self):
        engine = self.engine()
        events = []
        for now in (0., .2, .4, .7, 1.0):
            with patch("nova.vision.time.monotonic", return_value=now):
                events.extend(engine.process(self.frame, "present").events)
        self.assertEqual(events, ["person_entered"])
        self.detector.prediction = object_result([])
        for now in (1.1, 2.2):
            with patch("nova.vision.time.monotonic", return_value=now):
                self.assertEqual(engine.process(self.frame, "present").events, ())
        self.detector.prediction = object_result([[80, 40, 140, 200, .80, 0]])
        for now in (9., 9.2, 9.4):
            with patch("nova.vision.time.monotonic", return_value=now):
                events.extend(engine.process(self.frame, "present").events)
        self.assertEqual(events, ["person_entered", "person_entered"])

    def test_hand_up_requires_reliable_pose_and_is_not_continuous(self):
        engine = self.engine(enable_pose=True)
        events = []
        for now in (0., .2, .4, .6, .8):
            with patch("nova.vision.time.monotonic", return_value=now):
                events.extend(engine.process(self.frame, "present").events)
        self.assertEqual(events.count("hand_up"), 1)
        self.assertNotIn("wave", events)
        self.pose.prediction = pose_result(confidence=.20)
        another = self.engine(enable_pose=True)
        weak_events = []
        for now in (0., .2, .4, .6):
            with patch("nova.vision.time.monotonic", return_value=now):
                weak_events.extend(another.process(self.frame, "present").events)
        self.assertNotIn("hand_up", weak_events)
        self.assertNotIn("wave", weak_events)

    def test_wave_needs_temporal_reversals_not_one_raised_hand(self):
        engine = self.engine(enable_pose=True)
        events = []
        for index, wrist_x in enumerate((80, 120, 160, 120, 80, 120, 160, 120)):
            self.pose.prediction = pose_result(wrist_x=wrist_x)
            with patch("nova.vision.time.monotonic", return_value=index * .12):
                result = engine.process(self.frame, "present")
                events.extend(result.events)
                self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))
        self.assertEqual(events.count("wave"), 1)

    def test_pose_failure_keeps_recognition_results(self):
        def broken_predict(*args, **kwargs):
            raise RuntimeError("pose backend unavailable")
        self.pose.predict = broken_predict
        result = self.engine(enable_pose=True).process(self.frame, "present")
        self.assertEqual(len(result.detections), 3)
        self.assertIn("pose backend unavailable", result.warning)
        self.assertEqual((result.left_mm_s, result.right_mm_s), (0, 0))

    def test_config_threshold_and_input_size_are_forwarded(self):
        result = self.engine(detection_confidence=.45, image_size=416, device="mps").process(self.frame, "recognize")
        self.assertEqual([d.label for d in result.detections], ["person", "chair"])
        self.assertEqual(self.detector.calls[0]["conf"], .45)
        self.assertEqual(self.detector.calls[0]["imgsz"], 416)
        self.assertEqual(self.detector.calls[0]["device"], "mps")


if __name__ == "__main__":
    unittest.main()
