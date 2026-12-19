"""Synthetic rendering and hit testing; no camera/model/actuator I/O."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from nova.dashboard import Dashboard
from nova.expressions import GESTURE_NAMES


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((240, 320, 3), np.uint8)
        self.frame[:, :, 0] = np.arange(320, dtype=np.uint16)[None, :] % 256
        self.frame[:, :, 1] = 80
        self.frame[:, :, 2] = 130

    def test_empty_state_renders_bgr_uint8_without_mutating_input(self):
        dashboard = Dashboard()
        previous = self.frame.copy()
        rendered = dashboard.render(self.frame, {})
        self.assertEqual(rendered.shape, (800, 1200, 3))
        self.assertEqual(rendered.dtype, np.uint8)
        self.assertTrue(rendered.flags.c_contiguous)
        np.testing.assert_array_equal(self.frame, previous)
        self.assertFalse(np.shares_memory(rendered, self.frame))
        self.assertGreater(np.unique(rendered.reshape(-1, 3), axis=0).shape[0], 50)

    def test_four_big_tabs_map_to_show_and_vision_modes(self):
        dashboard = Dashboard()
        actions = (("show", ""), ("mode", "follow"), ("mode", "head"), ("mode", "recognize"))
        for index, action in enumerate(actions):
            with self.subTest(action=action):
                self.assertEqual(dashboard.hit(24 + index * 222 + 105, 544), action)

    def test_every_gesture_has_exactly_one_card(self):
        dashboard = Dashboard()
        found = []
        for row in range(2):
            for column in range(5):
                found.append(dashboard.hit(24 + column * 177 + 83, 578 + row * 74 + 33))
        self.assertEqual([action for action in found if action[0] == "gesture"], found)
        self.assertEqual(sorted(name for _, name in found), sorted(GESTURE_NAMES))

    def test_start_stop_wheels_voice_and_blank_areas(self):
        dashboard = Dashboard()
        self.assertEqual(dashboard.hit(1046, 625), ("arm", ""))
        self.assertEqual(dashboard.hit(1046, 699), ("stop", ""))
        self.assertEqual(dashboard.hit(1046, 544), ("wheels", ""))
        self.assertEqual(dashboard.hit(921, 46), ("speech", ""))
        self.assertEqual(dashboard.hit(634, 110), ("camera", ""))
        self.assertEqual(dashboard.hit(864, 757), ("announce", ""))
        self.assertEqual(dashboard.hit(984, 757), ("snapshot", ""))
        self.assertEqual(dashboard.hit(1104, 757), ("quit", ""))
        for point in ((0, 0), (400, 300), (1200, 800), (-1, 40), (20, 530), (240, 544),
                      (905, 600), (math.nan, 20), (20, math.inf), (None, 1)):
            with self.subTest(point=point):
                self.assertIsNone(dashboard.hit(*point))

    def test_follow_tab_shows_speed_buttons_instead_of_gesture_cards(self):
        dashboard = Dashboard()
        dashboard.render(self.frame, {"mode": "follow", "speed_level": "normal",
                                      "speed_levels": {"slow": 300, "normal": 550, "fast": 800}})
        self.assertEqual(dashboard.hit(670, 660), ("speed", "slow"))
        self.assertEqual(dashboard.hit(758, 660), ("speed", "normal"))
        self.assertEqual(dashboard.hit(846, 660), ("speed", "fast"))
        self.assertIsNone(dashboard.hit(107, 611))  # no gesture card here
        self.assertIsNone(dashboard.hit(1046, 544))  # no wheels switch here
        dashboard.render(self.frame, {"mode": "recognize"})
        self.assertEqual(dashboard.hit(800, 620), ("announce", ""))
        self.assertEqual(dashboard.hit(800, 680), ("snapshot", ""))
        dashboard.render(self.frame, {"mode": "present"})
        self.assertEqual(dashboard.hit(107, 611), ("gesture", "greet"))

    def test_camera_off_offers_turning_it_back_on(self):
        dashboard = Dashboard()
        dashboard.render(self.frame, {"mode": "present", "camera_on": False})
        self.assertEqual(dashboard.hit(374, 380), ("camera", "on"))
        self.assertEqual(dashboard.hit(107, 611), ("gesture", "greet"))  # the show still works
        dashboard.render(self.frame, {"mode": "follow", "camera_on": False})
        self.assertEqual(dashboard.hit(760, 650), ("camera", "on"))
        self.assertEqual(dashboard.hit(634, 110), ("camera", ""))
        if dashboard._cjk:
            _, title, _ = dashboard._status({"mode": "follow", "camera_on": False})
            self.assertIn("카메라", title)
            _, title, _ = dashboard._status({"mode": "follow", "target_visible": True})
            self.assertIn("찾았어요", title)
            _, title, _ = dashboard._status({"mode": "follow"})
            self.assertIn("2~3m", title)

    def test_every_mode_and_arming_state_renders(self):
        dashboard = Dashboard()
        modes = ("observe", "manual", "line", "follow", "marker", "head", "recognize", "present", "perform")
        for mode in modes:
            for armed, pending, gesture in ((False, False, None), (False, True, "dance"),
                                            (True, False, "dance"), (True, False, "surprise")):
                with self.subTest(mode=mode, armed=armed, pending=pending):
                    state = {"mode": mode, "armed": armed, "arm_pending": pending,
                             "selected_gesture": gesture, "gesture": gesture if armed else None,
                             "gesture_progress": .4, "wheels_pref": mode == "perform",
                             "left_mm_s": 120 if armed and mode == "perform" else 0,
                             "right_mm_s": -120 if armed and mode == "perform" else 0,
                             "reason": "STOPPED by operator; SPACE to restart" if not armed else "ARMED",
                             "live": True, "camera_ok": False, "link_ok": False}
                    for camera_on in (True, False):
                        rendered = dashboard.render(self.frame, dict(state, camera_on=camera_on))
                        self.assertEqual(rendered.shape, (800, 1200, 3))

    def test_status_line_tells_the_operator_what_to_do_next(self):
        dashboard = Dashboard()
        if not dashboard._cjk:
            self.skipTest("Korean font not installed")
        _, title, _ = dashboard._status({"mode": "present", "selected_gesture": "dance"})
        self.assertIn("시작", title)
        _, title, _ = dashboard._status({"mode": "present"})
        self.assertIn("골라", title)
        _, _, detail = dashboard._status({"mode": "perform", "reason": "FAULT: HTTP link/status missing or stale"})
        self.assertIn("Wi-Fi", detail)

    def test_full_presentation_state_and_long_errors_render(self):
        state = {
            "mode": "present", "armed": True, "reason": "발표 모드 · 바퀴는 정지 중입니다",
            "model_status": "ready YOLO26n", "device": "mps", "confidence": .30,
            "detections": [{"label": "person", "confidence": .92, "bbox": (25, 20, 130, 230)},
                           {"label": "book", "confidence": .81, "bbox": (170, 130, 285, 200)}],
            "inference_ms": 48.7, "camera_age": .08, "display_age": .15,
            "gesture": "curious", "label": "호기심 표현 · 좌우와 끄덕임",
            "phrase": "안녕하세요! 사람과 책이 보여요.", "pan_deg": 18, "tilt_deg": -8,
            "telemetry": {"temperature_c": 23.4}, "speech": True, "recording": True,
            "model_error": "RuntimeError: " + "model configuration could not be loaded " * 80,
            "warning": "모델 준비 상태를 확인하세요", "fps": 23.5,
        }
        rendered = Dashboard().render(self.frame, state)
        self.assertEqual(rendered.shape, (800, 1200, 3))
        self.assertGreater(rendered.sum(), 0)

    def test_loading_and_malformed_optional_values_do_not_break_layout(self):
        state = {"model_status": "loading local model", "confidence": math.nan,
                 "inference_ms": math.inf, "camera_age": None, "pan_deg": "?",
                 "detections": [{"label": "cup", "bbox": (math.nan, 2, 10, 20)},
                                {"label": "book", "bbox": (20, 20, 10, 10)},
                                {"label": "cell phone", "bbox": "bad"}, None]}
        self.assertEqual(Dashboard().render(self.frame, state).shape, (800, 1200, 3))

    def test_searching_shows_a_countdown_instead_of_a_stop(self):
        dashboard = Dashboard()
        color, title, detail = dashboard._status({"mode": "follow", "armed": True, "search_for": 23.6})
        self.assertIn("다시 찾는 중", title)
        self.assertIn("24초째", title)
        self.assertIn("버튼 없이", detail)
        _, title, _ = dashboard._status({"mode": "follow", "armed": True, "search_for": None,
                                         "motion_reason": "Follow locked ID 3"})
        self.assertNotIn("다시 찾는", title)

    def test_neck_trim_buttons_and_room_climate(self):
        dashboard = Dashboard()
        frame = np.zeros((240, 320, 3), np.uint8)
        for telemetry in (None, {"temperature_c": 22.0, "humidity_pct": 24.0, "error": 0},
                          {"temperature_c": None, "humidity_pct": None, "error": 0}):
            image = dashboard.render(frame, {"mode": "follow", "pan_trim": -3, "telemetry": telemetry})
            self.assertEqual(image.shape, (800, 1200, 3))
        for box, value in ((dashboard.TRIM_LEFT_BOX, "left"), (dashboard.TRIM_RESET_BOX, "reset"),
                           (dashboard.TRIM_RIGHT_BOX, "right")):
            self.assertEqual(dashboard.hit((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), ("trim", value))

    def test_commands_not_reaching_the_mega_is_the_headline(self):
        dashboard = Dashboard()
        color, title, detail = dashboard._status({"mode": "follow", "live": True, "delivery": False,
                                                  "link_ok": True})
        self.assertEqual(color, dashboard.RED)
        self.assertIn("명령이 로봇 몸에 안 들어가요", title)
        self.assertIn("17번", detail)
        _, title, _ = dashboard._status({"mode": "follow", "live": True, "delivery": True, "link_ok": True})
        self.assertNotIn("안 들어가요", title)

    def test_paused_run_explains_why_and_keeps_the_stop_button(self):
        dashboard = Dashboard()
        state = {"mode": "follow", "armed": False, "paused": True,
                 "reason": "PAUSED: camera frame missing or stale; continues when the person is seen"}
        _, title, detail = dashboard._status(state)
        self.assertIn("바로 다시 출발", title)
        self.assertIn("카메라 영상이 잠깐 끊겼어요", detail)
        frame = np.zeros((240, 320, 3), np.uint8)
        self.assertEqual(dashboard.render(frame, state).shape, (800, 1200, 3))
        x = (dashboard.START_BOX[0] + dashboard.START_BOX[2]) // 2
        y = (dashboard.START_BOX[1] + dashboard.START_BOX[3]) // 2
        self.assertEqual(dashboard.hit(x, y), ("arm", ""))   # toggle: stops a paused run

    def test_missing_cjk_font_has_an_english_fallback(self):
        with patch("nova.dashboard._FONT_CANDIDATES", ()):
            dashboard = Dashboard()
        self.assertFalse(dashboard._cjk)
        self.assertEqual(dashboard._class_name("person"), "person")
        rendered = dashboard.render(self.frame, {"mode": "present", "phrase": "안녕하세요"})
        self.assertEqual(rendered.shape, (800, 1200, 3))

    def test_invalid_frame_contract_is_rejected(self):
        for bad in (None, np.zeros((20, 20), np.uint8), np.zeros((20, 20, 4), np.uint8),
                    np.zeros((20, 20, 3), np.float32), np.zeros((0, 20, 3), np.uint8)):
            with self.subTest(shape=getattr(bad, "shape", None)), self.assertRaises(ValueError):
                Dashboard().render(bad, {})


if __name__ == "__main__":
    unittest.main()
