"""Speech queue and subprocess behavior with all OS execution mocked."""

import queue
import unittest
from unittest.mock import Mock, patch

from nova.speech import SpeechWorker


class SpeechWorkerTests(unittest.TestCase):
    def setUp(self):
        self.thread_patch = patch("nova.speech.threading.Thread")
        self.thread = self.thread_patch.start()
        self.addCleanup(self.thread_patch.stop)
        self.executable_patch = patch("nova.speech.shutil.which", return_value="/usr/bin/say")
        self.executable_patch.start()
        self.addCleanup(self.executable_patch.stop)
        self.process_patch = patch("nova.speech.subprocess.Popen")
        self.popen = self.process_patch.start()
        self.addCleanup(self.process_patch.stop)
        self.clock_patch = patch("nova.speech.time.monotonic", return_value=10.0)
        self.now = self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.worker = SpeechWorker(enabled=True)
        self.addCleanup(self.worker.close)

    def test_disabled_or_missing_executable_never_queues_or_launches(self):
        self.worker.enabled = False
        self.assertFalse(self.worker.say("안녕하세요"))
        self.assertTrue(self.worker._queue.empty())
        with patch("nova.speech.shutil.which", return_value=None):
            other = SpeechWorker(enabled=True)
            try:
                self.assertFalse(other.enabled)
                self.assertFalse(other.toggle())
                self.assertFalse(other.say("안녕하세요"))
            finally:
                other.close()
        self.popen.assert_not_called()

    def test_queue_is_bounded_and_full_queue_does_not_accumulate(self):
        self.assertTrue(self.worker.say("첫 문장"))
        self.now.return_value = 13.0
        for index in range(20):
            self.assertFalse(self.worker.say(f"추가 문장 {index}"))
        self.assertEqual(self.worker._queue.qsize(), 1)
        self.assertEqual(self.worker._queue.maxsize, 1)
        self.popen.assert_not_called()

    def test_cooldown_blocks_repeated_announcements(self):
        self.assertTrue(self.worker.say("첫 문장"))
        self.worker._queue.get_nowait()
        self.now.return_value = 11.99
        self.assertFalse(self.worker.say("너무 빠른 문장"))
        self.now.return_value = 12.01
        self.assertTrue(self.worker.say("다음 문장"))

    def test_text_is_bounded_and_empty_or_option_like_input_is_rejected(self):
        for text in ("", "   ", "-v malicious", "  --output=file"):
            with self.subTest(text=text):
                self.assertFalse(self.worker.say(text))
        self.assertTrue(self.worker.say("  " + "가" * 300 + "  "))
        self.popen.return_value.wait.side_effect = lambda timeout: self.worker._stop.set()
        self.worker._run()
        self.assertEqual(self.popen.call_args.args[0][-1], "가" * 160)

    def test_subprocess_receives_argument_array_without_shell(self):
        literal = "안녕 $(touch /tmp/should-never-exist); `echo nope`"
        self.assertTrue(self.worker.say(literal))
        process = self.popen.return_value
        process.wait.side_effect = lambda timeout: self.worker._stop.set()
        self.worker._run()
        self.popen.assert_called_once()
        args, kwargs = self.popen.call_args
        self.assertEqual(args[0], ["/usr/bin/say", "-v", "Yuna", literal])
        self.assertFalse(kwargs.get("shell", False))
        process.wait.assert_called_once_with(timeout=20)

    def test_cancel_drops_pending_text_and_terminates_active_process(self):
        self.assertTrue(self.worker.say("대기 중인 문장"))
        process = Mock()
        process.poll.return_value = None
        self.worker._process = process
        self.worker.cancel()
        self.assertTrue(self.worker._queue.empty())
        process.terminate.assert_called_once()
        self.popen.assert_not_called()

    def test_toggle_off_cancels_queue_and_process(self):
        self.worker.say("대기 중인 문장")
        process = Mock()
        process.poll.return_value = None
        self.worker._process = process
        self.assertFalse(self.worker.toggle())
        self.assertTrue(self.worker._queue.empty())
        process.terminate.assert_called_once()
        self.assertFalse(self.worker.say("꺼진 뒤 문장"))

    def test_cancel_after_dequeue_prevents_late_process_launch(self):
        # Deterministically model a cancel racing between queue.get and Popen.
        # No thread is started and Popen is always mocked.
        self.assertTrue(self.worker.say("취소된 이전 문장"))
        original_get = self.worker._queue.get
        delivered = False

        def dequeue_then_cancel(*args, **kwargs):
            nonlocal delivered
            if kwargs.get("block") is False:
                return original_get(*args, **kwargs)
            if not delivered:
                delivered = True
                item = original_get(block=False)
                self.worker.cancel()
                return item
            self.worker._stop.set()  # bound the loop when cancellation wins
            raise queue.Empty

        self.popen.return_value.wait.side_effect = lambda timeout: self.worker._stop.set()
        with patch.object(self.worker._queue, "get", side_effect=dequeue_then_cancel):
            self.worker._run()
        self.popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
