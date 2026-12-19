"""Optional local Mac speech. Never invokes a shell or a cloud service."""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time

PHRASES = {
    "greet": "안녕하세요! 저는 노바예요. 만나서 반가워요!",
    "nod": "네, 좋아요! 알겠어요.",
    "shake": "아니요, 그건 아닌 것 같아요.",
    "curious": "어? 저게 뭐지? 궁금해요.",
    "scan": "어디 보자, 주변을 둘러볼게요.",
    "dance": "신난다! 노바 춤 시간이에요!",
    "surprise": "앗, 깜짝이야!",
    "bow": "들어 주셔서 감사합니다.",
    "center": "정면을 볼게요.",
    "showcase": "노바의 모든 동작을 보여 드릴게요!",
}


class SpeechWorker:
    def __init__(self, enabled=False):
        self.executable = shutil.which("say")
        self.enabled = bool(enabled and self.executable)
        self._queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._process = None
        self._generation = 0
        self._last_at = float("-inf")
        self._thread = threading.Thread(target=self._run, name="nova-speech", daemon=True)
        self._thread.start()

    def say(self, text: str) -> bool:
        if not self.enabled or not self.executable or time.monotonic() - self._last_at < 2:
            return False
        # Fixed app phrases, a bounded length, argument-array execution.
        text = str(text).strip()[:160]
        if not text or text.startswith("-"):
            return False
        with self._lock:
            if not self.enabled or self._stop.is_set():
                return False
            try:
                self._queue.put_nowait((self._generation,text))
                self._last_at = time.monotonic()
                return True
            except queue.Full:
                return False

    def toggle(self):
        self.enabled = bool(self.executable and not self.enabled)
        if not self.enabled:
            self.cancel()
        return self.enabled

    def cancel(self):
        with self._lock:
            self._generation += 1
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()

    def _run(self):
        while not self._stop.is_set():
            try:
                generation,text = self._queue.get(timeout=.1)
            except queue.Empty:
                continue
            if not self.enabled or self._stop.is_set():
                continue
            try:
                with self._lock:
                    if generation!=self._generation or self._stop.is_set() or not self.enabled:
                        continue
                    self._process = subprocess.Popen([self.executable, "-v", "Yuna", text],
                                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    process = self._process
                process.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                self.cancel()
            finally:
                with self._lock:
                    self._process = None

    def close(self):
        self.enabled = False
        self._stop.set()
        self.cancel()
        self._thread.join(2)
