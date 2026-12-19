"""Offline integration checks: importing/running the demo cannot move a robot."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HAS_CV = importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(HAS_CV, "OpenCV runtime is required for integration checks")
class OfflineAppTests(unittest.TestCase):
    def test_headless_line_demo_really_arms_and_never_opens_socket(self):
        from nova.app import main
        output = io.StringIO()
        with patch("socket.socket", side_effect=AssertionError("offline demo attempted network")):
            with contextlib.redirect_stdout(output):
                code = main(["--demo", "--headless", "--mode", "line", "--seconds", "1.1"])
        self.assertEqual(code, 0)
        records = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
        self.assertTrue(any(r["armed"] and r["left_mm_s"] > 0 for r in records), output.getvalue())
        # Default cruise speed for autonomous driving equals --max-speed (800 mm/s).
        self.assertTrue(all(abs(r["left_mm_s"]) <= 800 and abs(r["right_mm_s"]) <= 800 for r in records))

    def test_observe_demo_records_video_and_accurate_state_without_network(self):
        import cv2
        from nova.app import main
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "recording"
            with patch("socket.socket", side_effect=AssertionError("offline recorder attempted network")):
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(["--demo", "--headless", "--seconds", ".4", "--record", str(target)])
            self.assertEqual(code, 0)
            records = [json.loads(line) for line in (target / "state.jsonl").read_text().splitlines()]
            self.assertGreater(len(records), 1)
            self.assertTrue(all(not r["control"]["armed"] for r in records))
            self.assertTrue(all(r["display_frame_age_s"] >= 0 for r in records))
            video = cv2.VideoCapture(str(target / "video.avi"))
            ok, frame = video.read()
            video.release()
            self.assertTrue(ok)
            self.assertEqual(frame.shape[:2], (240, 320))

    def test_live_headless_rejected_before_network(self):
        from nova.app import main
        with patch("socket.socket", side_effect=AssertionError("invalid CLI opened network")):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main(["--connect", "--headless"])
        self.assertEqual(raised.exception.code, 2)

    def test_connection_check_only_reads_status_and_capture(self):
        import cv2
        import numpy as np
        from unittest.mock import MagicMock
        from nova.app import check_connection
        from nova.core import Telemetry
        ok, jpeg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))
        self.assertTrue(ok)
        client = MagicMock()
        client.robot = "http://192.168.4.1"
        client.status.return_value = Telemetry(0, 0, 0, 0, None, None, 0)
        client.session.get.return_value.content = jpeg.tobytes()
        with patch("nova.app.RobotHTTP", return_value=client):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(check_connection(client.robot), 0)
        client.status.assert_called_once_with()
        client.command.assert_not_called()
        self.assertEqual(client.session.get.call_args.args[0], client.robot + "/capture")
        client.close.assert_called_once_with()

    def test_printable_marker_roundtrip(self):
        import cv2
        from nova.app import main
        from nova.vision import VisionConfig, VisionEngine
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "marker.png"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--make-marker", "0", "--marker-output", str(target)]), 0)
            image = cv2.imread(str(target))
            result = VisionEngine(VisionConfig(marker_id=0)).process(image, "marker")
            self.assertTrue(result.target_visible)
            self.assertEqual(result.left_mm_s, 0)
            self.assertEqual(result.right_mm_s, 0)
