"""Threaded runtime recognition regressions without SDKs, sockets, or robots."""

import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from nova.core import MotionIntent, SafetyController, Telemetry
from nova.runtime import PerceptionWorker, PresentationCoordinator
from nova.transport import FramePacket
from nova.vision import Detection, VisionConfig, VisionResult


class StaticCamera:
    def __init__(self, received_at=None):
        self.packet = FramePacket(17, time.monotonic() if received_at is None else received_at,
                                  np.zeros((64, 96, 3), np.uint8))

    def latest(self):
        return self.packet


class FakeVisionEngine:
    instances = []
    failure = None

    def __init__(self, config):
        self.config = config
        self.calls = []
        self.reset_count = 0
        self.head_enabled = False
        self.status = "Fake AI ready"
        self.processed = threading.Event()
        self.__class__.instances.append(self)

    def reset(self):
        self.reset_count += 1

    def set_head_enabled(self, enabled):
        self.head_enabled = enabled

    def release_target(self):
        self.release_count = getattr(self, "release_count", 0) + 1

    def process(self, frame, mode):
        self.calls.append(mode)
        if self.failure:
            self.status = "AI error: " + self.failure
            self.processed.set()
            raise RuntimeError(self.failure)
        annotation = frame.copy()
        annotation[0, 0] = 255
        result = VisionResult(reason=f"processed {mode}", target_visible=mode != "observe",
                              annotated=annotation,
                              detections=[] if mode == "observe" else [
                                  Detection("person", .82, (10, 10, 40, 60))],
                              events=("person_entered",) if mode == "present" else ())
        self.processed.set()
        return result


class PerceptionWorkerTests(unittest.TestCase):
    def setUp(self):
        FakeVisionEngine.instances = []
        FakeVisionEngine.failure = None
        self.enterContext(patch("nova.vision.VisionEngine", FakeVisionEngine))

    def worker(self, mode, *, no_ai=False, ai_preview=True, camera=None, controller=None):
        controller = controller or SafetyController(frame_timeout_s=2, decision_timeout_s=2,
                                                    link_timeout_s=2)
        if controller.mode != mode:
            controller.set_mode(mode)
        camera = camera or StaticCamera()
        worker = PerceptionWorker(controller, camera, VisionConfig(),
                                  ai_preview=ai_preview, no_ai=no_ai)
        self.addCleanup(worker.close)
        worker.start()
        return worker, controller, camera

    def wait_until(self, predicate, *, timeout=2):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            threading.Event().wait(.005)
        self.fail("Perception thread did not reach the expected state")

    def test_live_observe_and_manual_call_recognition_and_return_boxes(self):
        worker, controller, camera = self.worker("observe", ai_preview=True)
        self.wait_until(lambda: worker.latest() is not None)
        first = worker.latest()
        engine = FakeVisionEngine.instances[0]
        self.assertEqual(engine.calls, ["recognize"])
        self.assertEqual(first.result.detections[0].label, "person")
        self.assertEqual(worker.status, "Fake AI ready")
        self.assertFalse(controller.output().armed)

        # An epoch change must reprocess even when the camera packet is the same.
        controller.set_mode("manual")
        self.wait_until(lambda: worker.latest().epoch == controller.epoch)
        second = worker.latest()
        self.assertEqual(engine.calls, ["recognize", "recognize"])
        self.assertEqual(len(second.result.detections), 1)
        self.assertEqual(second.sequence, camera.packet.sequence)
        self.assertFalse(controller.output().armed)

    def test_no_ai_follow_and_head_use_offline_observe_and_cannot_arm(self):
        for mode in ("follow", "head"):
            with self.subTest(mode=mode):
                worker, controller, _ = self.worker(mode, no_ai=True)
                self.wait_until(lambda: worker.latest() is not None)
                engine = FakeVisionEngine.instances[-1]
                self.assertEqual(engine.calls, ["observe"])
                self.assertEqual(worker.latest().result.detections, [])
                self.assertEqual(worker.status, "AI OFF")
                self.assertFalse(controller.arm())
                self.assertFalse(controller.output().armed)
                worker.close()

    def test_present_preserves_source_image_times_and_only_coordinator_submits(self):
        received_at = time.monotonic() - .05
        camera = StaticCamera(received_at)
        controller = SafetyController(frame_timeout_s=2, decision_timeout_s=2,
                                      link_timeout_s=2)
        controller.set_mode("present")
        with patch.object(controller, "submit", wraps=controller.submit) as submit:
            worker, _, _ = self.worker("present", camera=camera, controller=controller)
            self.wait_until(lambda: worker.latest() is not None)
            packet = worker.latest()
            worker.close()
            self.assertEqual(submit.call_count, 0)
            self.assertEqual(packet.frame_at, received_at)
            self.assertEqual(packet.sequence, 17)
            self.assertGreaterEqual(packet.completed_at, received_at)
            self.assertTrue(np.array_equal(packet.source_frame, camera.packet.frame))
            self.assertFalse(np.shares_memory(packet.source_frame, camera.packet.frame))
            self.assertFalse(np.array_equal(packet.source_frame, packet.result.annotated))

            coordinator = PresentationCoordinator(controller)
            coordinator.update(packet, time.monotonic())
            self.assertGreaterEqual(submit.call_count, 1)
            for call in submit.call_args_list:
                intent = call.args[0]
                self.assertEqual(intent.frame_at, received_at)
                self.assertEqual(intent.decided_at, packet.completed_at)
                self.assertEqual((intent.left_mm_s, intent.right_mm_s), (0, 0))
            # Repeated UI ticks must not stamp old observations as fresh.
            coordinator.update(packet, time.monotonic() + .02)
            self.assertEqual(submit.call_args.args[0].frame_at, received_at)
            self.assertEqual(submit.call_args.args[0].decided_at, packet.completed_at)

    def test_model_error_surfaces_for_ui_and_latches_an_armed_motion_stop(self):
        now = time.monotonic()
        controller = SafetyController(frame_timeout_s=2, decision_timeout_s=2,
                                      link_timeout_s=2)
        epoch = controller.set_mode("follow")
        controller.pose_ready(epoch, now - .1)
        controller.note_frame(now)
        controller.note_link(Telemetry(0, 0, 0, 0, None, None, 0), now)
        controller.submit(MotionIntent(epoch, now, now, 50, 50, True, "test ready"))
        self.assertTrue(controller.arm(now))
        self.assertTrue(controller.output(now).armed)
        FakeVisionEngine.failure = "AI model missing: expected-local-model.pt"
        worker, _, _ = self.worker("follow", controller=controller, camera=StaticCamera(now))
        self.wait_until(lambda: bool(worker.error))
        self.assertIn("expected-local-model.pt", worker.error)
        self.assertIn("error", worker.status)
        output = controller.output()
        self.assertFalse(output.armed)
        self.assertEqual((output.left_mm_s, output.right_mm_s), (0, 0))
        self.assertIn("PERCEPTION ERROR", output.reason)
        self.assertFalse(controller.arm())
        self.assertIsNone(worker.latest())


if __name__ == "__main__":
    unittest.main()
