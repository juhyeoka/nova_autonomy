"""LCD face rules, the firmware's face numbering and E/L sending; no robot I/O."""

from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np

from nova.core import SafetyController, Telemetry
from nova.dashboard import Dashboard
from nova.expressions import SHOWCASE_ORDER
from nova.face import (FACE_IDS, FACES, GESTURE_FACES, MANUAL_FACES, FaceDirector, FaceInputs,
                       auto_face, look, showcase_part)
from nova.transport import CommandWorker

FACE_H = Path(__file__).resolve().parents[1] / "firmware" / "NOVA_main" / "face.h"
GOOD = Telemetry.parse("ST,0,0,0,0,22,50,0")


class FaceRuleTests(unittest.TestCase):
    def test_face_numbers_match_the_firmware_enum(self):
        text = FACE_H.read_text(encoding="utf-8")
        body = text[text.index("enum Face : uint8_t {"):text.index("F_COUNT")]
        names = re.findall(r"F_([A-Z]+),", body)
        self.assertEqual([name.lower() for name in names], list(FACES))

    def test_fault_always_shows_dizzy_even_over_a_clicked_face(self):
        director = FaceDirector()
        director.pick("love", 10.0)
        self.assertEqual(director.face(FaceInputs(mode="follow", fault=True), 11.0), "dizzy")

    def test_clicked_face_holds_then_returns_to_automatic(self):
        director = FaceDirector(hold_s=6.0)
        director.pick("sad", 10.0)
        self.assertEqual(director.face(FaceInputs(), 15.9), "sad")
        self.assertEqual(director.manual, "sad")
        self.assertEqual(director.face(FaceInputs(), 16.1), "normal")
        self.assertEqual(director.manual, "")
        with self.assertRaises(ValueError):
            director.pick("bored", 10.0)

    def test_follow_faces(self):
        self.assertEqual(auto_face(FaceInputs(mode="follow", armed=True, target_found=True)), "focused")
        self.assertEqual(auto_face(FaceInputs(mode="follow", armed=True)), "curious")
        self.assertEqual(auto_face(FaceInputs(mode="follow", target_found=True)), "happy")
        self.assertEqual(auto_face(FaceInputs(mode="follow", camera_on=False)), "sleepy")

    def test_show_gestures_pick_matching_faces(self):
        for gesture, face in GESTURE_FACES.items():
            inputs = FaceInputs(mode="present", armed=True, gesture=gesture, gesture_progress=.5)
            self.assertEqual(auto_face(inputs), face)
        self.assertEqual(auto_face(FaceInputs(mode="present", camera_on=False)), "sleepy")
        self.assertEqual(auto_face(FaceInputs(mode="recognize", person_seen=True)), "happy")

    def test_showcase_changes_face_with_each_part(self):
        self.assertEqual(showcase_part(0.0), SHOWCASE_ORDER[0])
        self.assertEqual(showcase_part(1.0), SHOWCASE_ORDER[-1])
        self.assertEqual(showcase_part(float("nan")), SHOWCASE_ORDER[0])
        parts = [showcase_part(i / 200) for i in range(201)]
        self.assertEqual([p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1]],
                         list(SHOWCASE_ORDER))

    def test_look_points_at_the_person_and_follows_the_neck_in_the_show(self):
        # Person on the image's left = the robot's left = L x +, like P.
        self.assertEqual(look(FaceInputs(mode="follow", target_x=-.5, target_y=.2)), (50, 20))
        self.assertEqual(look(FaceInputs(mode="follow", target_x=3, target_y=-3)), (-100, -100))
        self.assertEqual(look(FaceInputs(mode="follow", target_x=None)), (0, 0))
        self.assertEqual(look(FaceInputs(mode="present", pan_deg=55, tilt_deg=-12)), (100, -50))
        self.assertEqual(look(FaceInputs(mode="present", pan_deg=float("nan"))), (0, 0))


class FaceSendingTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch("nova.transport.time.monotonic", return_value=10.0)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.controller = SafetyController()
        self.client = _Client()
        self.worker = CommandWorker(self.controller, self.client)

    def faces_sent(self):
        return [c for c in self.client.commands if c[0] in "EL"]

    def test_nothing_is_sent_until_a_face_is_set(self):
        self.worker.step()
        self.assertEqual(self.faces_sent(), [])

    def test_face_then_look_and_only_changes(self):
        self.worker.set_face(FACE_IDS["happy"], 40, -10)
        self.worker.step()
        self.now.return_value = 10.2
        self.worker.step()
        self.assertEqual(self.faces_sent(), ["E 1", "L 40 -10"])
        self.client.commands.clear()
        self.worker.set_face(FACE_IDS["happy"], 44, -10)   # under the look threshold
        self.now.return_value = 10.5
        self.worker.step()
        self.assertEqual(self.faces_sent(), [])
        self.worker.set_face(FACE_IDS["sad"], 44, -10)
        self.now.return_value = 10.6
        self.worker.step()
        self.assertEqual(self.faces_sent(), ["E 3"])

    def test_a_busy_motion_step_leaves_the_face_for_later(self):
        self.worker.set_face(FACE_IDS["happy"], 40, 0)
        self.worker._sent_in_step = 3
        self.worker._send_face()
        self.assertEqual(self.faces_sent(), [])
        self.worker._sent_in_step = 2
        self.worker._send_face()
        self.now.return_value = 10.2
        self.worker._send_face()
        self.assertEqual(self.faces_sent(), ["E 1"])
        self.worker._sent_in_step = 1
        self.worker._send_face()
        self.assertEqual(self.faces_sent(), ["E 1", "L 40 0"])

    def test_face_is_repeated_now_and_then_for_a_restarted_mega(self):
        self.worker.set_face(FACE_IDS["love"], 0, 0)
        self.worker.step()
        self.now.return_value = 10.2
        self.worker.step()
        self.client.commands.clear()
        self.now.return_value = 15.1
        self.worker.step()
        self.assertEqual(self.faces_sent(), ["E 6"])


class _Client:
    def __init__(self):
        self.commands = []

    def command(self, command):
        self.commands.append(command)
        return GOOD

    def status(self):
        return GOOD

    def close(self):
        pass


class FaceDashboardTests(unittest.TestCase):
    def test_face_buttons_are_hit_and_every_face_renders(self):
        dashboard = Dashboard()
        frame = np.zeros((240, 320, 3), np.uint8)
        dashboard.render(frame, {"mode": "present"})
        for box, name in dashboard._face_chips():
            x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            self.assertEqual(dashboard.hit(x, y), ("face", name))
        self.assertEqual([name for _, name in dashboard._face_chips()], list(MANUAL_FACES))
        for mode in ("present", "follow"):
            for face in FACES:
                state = {"mode": mode, "face": face, "face_manual": face, "pan_deg": 20, "tilt_deg": 8}
                self.assertEqual(dashboard.render(frame, state).shape, (800, 1200, 3))


if __name__ == "__main__":
    unittest.main()



class ClimateFaceTests(unittest.TestCase):
    def test_room_mood_shows_only_while_idle(self):
        from nova.face import FaceDirector, FaceInputs
        director = FaceDirector()
        cold = dict(temp_c=13.6, humidity_pct=46)
        self.assertEqual(director.face(FaceInputs(mode="observe", **cold), 0), "cold")
        self.assertEqual(director.face(FaceInputs(mode="observe", person_seen=True, **cold), 0), "happy")
        self.assertEqual(director.face(FaceInputs(mode="follow", armed=True, target_found=True, **cold), 0), "focused")
        self.assertEqual(director.face(FaceInputs(mode="follow", camera_on=False, **cold), 0), "sleepy")
        self.assertEqual(director.face(FaceInputs(mode="observe", fault=True, **cold), 0), "dizzy")
        self.assertEqual(director.face(FaceInputs(mode="observe", temp_c=22, humidity_pct=45), 0), "normal")
        self.assertEqual(director.face(FaceInputs(mode="observe"), 0), "normal")   # no sensor

    def test_new_faces_keep_the_firmware_numbers(self):
        from nova.face import FACE_IDS
        self.assertEqual((FACE_IDS["hot"], FACE_IDS["cold"], FACE_IDS["thirsty"]), (13, 14, 15))
