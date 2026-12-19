"""Laptop-only operator dashboard. Rendering never controls the robot.

Layout (1200 x 800): a plain-language status line on top, the camera (with
its on/off switch) and NOVA's face in the middle, then four large tabs. Under
the tabs, each tab shows only what it needs: gesture cards for the show, a
find-person / distance / speed checklist for following, and so on. One big
start/stop button and an emergency stop sit on the right; clickable tools on
the bottom. ``hit`` maps clicks to actions for the last rendered layout; the
runtime decides what each action may do.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import climate
from .face import FACE_IDS, FACE_LABELS, GESTURE_FACES, MANUAL_FACES
from .performance import DRIVING_GESTURES


_FONT_CANDIDATES = (
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
)
_BOLD_INDEX = {"AppleSDGothicNeo.ttc": 6}

_CLASS_LABELS = {
    "person": "사람", "book": "책", "cup": "컵", "bottle": "병",
    "cell phone": "휴대폰", "chair": "의자", "laptop": "노트북",
    "keyboard": "키보드", "mouse": "마우스", "tv": "화면",
    "remote": "리모컨", "clock": "시계", "backpack": "배낭",
    "handbag": "가방", "umbrella": "우산", "scissors": "가위",
    "potted plant": "화분", "dining table": "테이블", "couch": "소파",
    "dog": "강아지", "cat": "고양이", "bird": "새", "car": "자동차",
    "bus": "버스", "bicycle": "자전거", "motorcycle": "오토바이",
    "banana": "바나나", "apple": "사과", "orange": "오렌지",
    "bowl": "그릇", "spoon": "숟가락", "fork": "포크", "knife": "칼",
    "teddy bear": "곰 인형", "sports ball": "공", "suitcase": "여행 가방",
    "stop sign": "정지 표지", "traffic light": "신호등",
}

SHOW_MODES = ("present", "perform")
# (tab id, action, Korean, Korean hint, English)
_TABS = (
    ("show", ("show", ""), "표현 쇼", "목·바퀴로 표현해요", "Show"),
    ("follow", ("mode", "follow"), "사람 따라가기", "바퀴로 따라가요", "Follow"),
    ("head", ("mode", "head"), "눈으로 따라보기", "목만 따라 움직여요", "Head track"),
    ("recognize", ("mode", "recognize"), "인식만 보기", "움직이지 않아요", "Recognize"),
)
# (gesture, key, Korean, English)
_GESTURE_CARDS = (
    ("greet", "G", "인사", "Greet"), ("nod", "N", "끄덕끄덕", "Nod"),
    ("shake", "Y", "도리도리", "Shake"), ("curious", "C", "갸웃", "Curious"),
    ("scan", "L", "두리번", "Look around"), ("dance", "E", "신남", "Dance"),
    ("surprise", "U", "깜짝", "Surprise"), ("bow", "B", "꾸벅", "Bow"),
    ("center", "H", "정면", "Center"), ("showcase", "9", "전체 쇼", "Full show"),
)
_SPEEDS = (("slow", "느림", "Slow"), ("normal", "보통", "Normal"), ("fast", "빠름", "Fast"))
# (action, Korean, English, key) on the bottom bar, left to right.
_TOOLS = ((("announce", ""), "읽어주기", "Read aloud", "O"),
          (("snapshot", ""), "사진 저장", "Save image", "P"),
          (("quit", ""), "종료", "Quit", "Q"))
_PAUSE_WHY = (
    ("camera frame", "카메라 영상이 잠깐 끊겼어요", "camera video dropped"),
    ("link", "로봇 Wi-Fi 연결이 잠깐 끊겼어요", "robot Wi-Fi dropped"),
    ("perception", "AI 판단이 잠깐 늦어졌어요", "AI result was late"),
    ("target", "사람이 안 보여요", "no person in view"),
)
_FACE_COLORS = {"sad": "#5a96ff", "angry": "#ff4858", "love": "#ff6ea0", "excited": "#ffd166",
                "surprised": "#edfffa", "dizzy": "#edfffa", "hot": "#ff8a50", "cold": "#5a96ff"}
_MODE_NAMES = {
    "observe": ("관찰", "Observe"), "manual": ("수동 조종", "Manual"),
    "line": ("선 따라가기", "Line"), "follow": ("사람 따라가기", "Follow"),
    "marker": ("표식 접근", "Marker"), "head": ("눈으로 따라보기", "Head track"),
    "recognize": ("인식만 보기", "Recognize"), "present": ("표현 쇼 · 목만", "Show / head"),
    "perform": ("표현 쇼 · 바퀴+목", "Show / wheels+head"),
}
# Substring of a controller/vision reason -> (Korean, English) explanation.
_FRIENDLY = (
    ("BACKING OFF", "뭔가에 막혀서 살짝 뒤로 물러나는 중이에요", "Stuck - backing off a little"),
    ("stuck again and again", "계속 막혀서 멈췄어요 · 로봇을 옮기고 ▶ 시작", "Stuck repeatedly - move NOVA, then START"),
    ("Searching: turning", "사람을 찾으려고 제자리에서 도는 중이에요", "Turning on the spot to find the person"),
    ("Searching: looking", "사람을 찾으려고 둘러보는 중이에요", "Looking around for the person"),
    ("Searching: resting", "한 바퀴 둘러봤어요 · 잠깐 쉬었다 다시 찾아요", "Looked around - resting, then again"),
    ("camera turned off", "카메라가 꺼져 있어요 · 카메라를 켠 뒤 다시 ▶ 시작", "Camera is off. Turn it on, then START."),
    ("Camera off", "카메라 없이 표현 쇼를 하는 중", "Show without the camera"),
    ("camera frame missing or stale", "카메라 영상이 안 들어와요 · NOVA-ROBOT Wi-Fi를 확인하세요", "No camera video. Check the NOVA-ROBOT Wi-Fi."),
    ("HTTP link/status missing or stale", "로봇 응답이 없어요 · NOVA-ROBOT Wi-Fi를 확인하세요", "Robot is not answering. Check the Wi-Fi."),
    ("link/status", "로봇과 통신이 끊겼어요 · 연결을 확인한 뒤 다시 ▶ 시작", "Robot link lost. Check it, then start again."),
    ("encoder", "바퀴 센서(엔코더) 오류예요 · 로봇 상태를 확인하세요", "Wheel encoder fault. Inspect the robot."),
    ("waiting for a frame after camera centering", "고개를 맞춘 뒤 새 영상을 기다리는 중", "Waiting for a fresh frame after centering"),
    ("camera centering", "고개를 정면으로 맞추는 중", "Centering the head"),
    ("waiting for perception", "AI가 화면을 분석하는 중이에요", "AI is analysing the view"),
    ("perception missing or stale", "AI 판단이 늦어지고 있어요", "AI result is late"),
    ("target lost", "따라갈 사람을 놓쳤어요 · 화면을 확인하고 다시 ▶ 시작", "Lost the target. Check the view, then start again."),
    ("target not visible", "따라갈 사람이 화면에 안 보여요", "No target in view"),
    ("STOPPED by operator", "멈췄어요 · 다시 하려면 동작을 고르고 ▶ 시작", "Stopped. Pick a gesture and start again."),
    ("Recognition preview only", "인식만 보기에서는 움직이지 않아요 · 동작 카드를 먼저 누르세요", "Recognition only. Pick a gesture card first."),
    ("PERCEPTION ERROR", "AI 처리 중 오류가 났어요", "AI processing error"),
    ("invalid", "잘못된 값이 들어와 멈췄어요", "Invalid value; stopped"),
    ("inconsistent", "시간 값이 어긋나 멈췄어요", "Inconsistent timing; stopped"),
    ("SHUTDOWN", "종료하는 중", "Shutting down"),
    ("Target appears large", "사람이 충분히 가까워서 멈춰 있어요", "Target looks close; holding"),
    ("no track ID", "사람을 찾았어요 · 추적 번호를 기다리는 중", "Person found; waiting for a track ID"),
    ("Follow locked ID", "사람을 따라가는 중", "Following the person"),
    ("Head tracking", "목으로 사람을 따라보는 중", "Tracking with the head"),
    ("Head target ready", "사람을 찾았어요 · ▶ 시작하면 목으로 따라봐요", "Person found - START to track with the head"),
    ("AI disabled", "AI를 끈 상태예요 · 영상만 보여 줘요", "AI is off - video only"),
    ("not sure yet", "사람 같지만 아직 확실하지 않아요 · 카메라에 더 잘 보이게 서 주세요",
     "Maybe a person - not sure yet"),
    ("detected; body stopped", "물체를 알아보는 중 · 로봇은 가만히 있어요", "Recognising objects - robot stays still"),
    ("Waiting for a camera frame", "카메라 영상을 기다리는 중이에요", "Waiting for camera video"),
    ("Tracked target missing", "사람이 안 보여요 · 다시 보이면 이어서 따라가요", "No person in view - will continue when seen"),
    ("searching", "사람을 다시 찾는 중이에요 · 보이면 이어서 따라가요", "Searching - will continue when seen"),
    ("no person for", "오래 안 보여서 멈췄어요 · ▶ 시작을 다시 눌러 주세요", "No person for a while - press START"),
    ("AI error", "AI 처리 중 오류가 났어요", "AI processing error"),
    ("Line pixel steering", "선을 따라가는 중", "Following the line"),
    ("Line", "선이 잘 안 보여요 · 바닥의 검은 선을 확인하세요", "Line not clear"),
    ("Marker area reached", "표식에 도착했어요", "Reached the marker"),
    ("Approach marker", "표식으로 다가가는 중", "Approaching the marker"),
    ("arker", "표식이 안 보여요", "Marker not visible"),
)


def _number(value, default=None):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


class Dashboard:
    WIDTH = 1200
    HEIGHT = 800
    BACKGROUND = "#0b1220"
    CARD = "#111c2e"
    CARD_HI = "#17263d"
    BORDER = "#243650"
    TEAL = "#35dec0"
    TEAL_DARK = "#123c3a"
    ORANGE = "#ffae5c"
    ORANGE_DARK = "#4a2f17"
    RED = "#ff5d73"
    RED_DARK = "#4a1a26"
    YELLOW = "#ffd166"
    WHITE = "#edf6ff"
    MUTED = "#8fa6bf"
    DIM = "#5d7290"

    # Fixed regions; tests and the mouse callback rely on them.
    SPEECH_BOX = (842, 16, 1000, 76)
    CAMERA_BOX = (560, 95, 708, 125)          # camera on/off in the camera card
    TRIM_LEFT_FAST_BOX = (318, 97, 346, 123)  # neck straight-ahead correction: 5 deg
    TRIM_LEFT_BOX = (350, 97, 378, 123)       # 1 deg
    TRIM_RESET_BOX = (380, 97, 470, 123)      # back to 0
    TRIM_RIGHT_BOX = (472, 97, 500, 123)
    TRIM_RIGHT_FAST_BOX = (504, 97, 532, 123)
    CLIMATE_BOX = (1012, 100, 1160, 130)      # room temperature/humidity
    CAMERA_ON_BIG = (284, 356, 464, 404)      # inside the dark video area when off
    WHEELS_BOX = (916, 520, 1176, 568)        # show tab: wheels switch
    START_BOX = (916, 578, 1176, 672)
    STOP_BOX = (916, 680, 1176, 718)
    PANEL = (24, 578, 900, 718)
    CAMERA_PANEL_BOX = (640, 604, 884, 692)   # camera-needing tab while off
    READ_BOX = (716, 590, 888, 648)           # recognize tab
    FACE_CHIP_TOP, FACE_CHIP_BOTTOM = 454, 494  # face buttons in the face card
    SAVE_BOX = (716, 656, 888, 706)

    def __init__(self):
        self._font_path = next((p for p in _FONT_CANDIDATES if Path(p).is_file()), None)
        self._cjk = self._font_path is not None
        self._fonts = {}
        # Until the first render, clicks use the show layout.
        self._buttons = self._layout({"mode": "present"})

    # ------------------------------------------------------------------ text
    def _t(self, korean, english):
        return korean if self._cjk else english

    def _font(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            if self._font_path:
                index = _BOLD_INDEX.get(Path(self._font_path).name, 0) if bold else 0
                try:
                    self._fonts[key] = ImageFont.truetype(self._font_path, size, index=index)
                except OSError:
                    try:
                        self._fonts[key] = ImageFont.truetype(self._font_path, size)
                    except OSError:
                        self._font_path = None
                        self._cjk = False
            if key not in self._fonts:
                try:
                    self._fonts[key] = ImageFont.load_default(size=size)
                except TypeError:
                    self._fonts[key] = ImageFont.load_default()
        return self._fonts[key]

    def _safe(self, text):
        text = str(text).replace("\n", " ").replace("\r", " ")[:4000]
        if not self._cjk:
            text = "".join(char if ord(char) < 128 else " " for char in text)
            text = " ".join(text.split())
        return text

    def _text(self, draw, xy, text, size=16, fill=None, bold=False):
        draw.text(xy, self._safe(text), font=self._font(size, bold), fill=fill or self.WHITE)

    def _text_width(self, draw, text, size, bold=False):
        return draw.textlength(self._safe(text), font=self._font(size, bold))

    def _center_text(self, draw, box, text, size=16, fill=None, bold=False):
        font = self._font(size, bold)
        text = self._safe(text)
        bounds = draw.textbbox((0, 0), text, font=font)
        x = (box[0] + box[2] - (bounds[2] - bounds[0])) / 2 - bounds[0]
        y = (box[1] + box[3] - (bounds[3] - bounds[1])) / 2 - bounds[1]
        draw.text((x, y), text, font=font, fill=fill or self.WHITE)

    def _fit(self, draw, text, width, size, bold=False, minimum=11):
        while size > minimum and self._text_width(draw, text, size, bold) > width:
            size -= 1
        return size

    def _wrap(self, draw, text, width, size=14, max_lines=2, bold=False):
        text = self._safe(text)
        font = self._font(size, bold)
        lines, line = [], ""
        for char in text:
            candidate = line + char
            if line and draw.textlength(candidate, font=font) > width:
                lines.append(line.rstrip())
                line = char.lstrip()
                if len(lines) == max_lines:
                    break
            else:
                line = candidate
        else:
            if line:
                lines.append(line.rstrip())
            return lines
        if lines:
            last = lines[-1]
            while last and draw.textlength(last + "...", font=font) > width:
                last = last[:-1]
            lines[-1] = last.rstrip() + "..."
        return lines

    def _paragraph(self, draw, xy, text, width, size=14, max_lines=2, fill=None, bold=False):
        for index, line in enumerate(self._wrap(draw, text, width, size, max_lines, bold)):
            self._text(draw, (xy[0], xy[1] + index * (size + 6)), line, size, fill, bold)

    # ------------------------------------------------------------------ input
    def hit(self, x, y) -> tuple[str, str] | None:
        x, y = _number(x), _number(y)
        if x is None or y is None:
            return None
        for (left, top, right, bottom), action in self._buttons:
            if left <= x < right and top <= y < bottom:
                return action
        return None

    @staticmethod
    def _tab_of(mode):
        if mode in SHOW_MODES:
            return "show"
        if mode in ("follow", "head"):
            return mode
        if mode in ("observe", "recognize"):
            return "recognize"
        return "advanced"

    @staticmethod
    def _camera_on(state):
        return state.get("camera_on", True) is not False

    def _camera_blocked(self, state):
        """The camera is off but the chosen tab works from the image."""
        mode = str(state.get("mode", "observe"))
        return not self._camera_on(state) and mode not in SHOW_MODES and mode != "manual"

    @staticmethod
    def _speed_boxes():
        return [((630 + i * 88, 628, 710 + i * 88, 702), ("speed", name))
                for i, (name, _, _) in enumerate(_SPEEDS)]

    @staticmethod
    def _tool_boxes():
        return [((808 + i * 120, 739, 920 + i * 120, 775), action, korean, english, key)
                for i, (action, korean, english, key) in enumerate(_TOOLS)]

    def _layout(self, state):
        mode = str(state.get("mode", "observe"))
        tab = self._tab_of(mode)
        buttons = [(self.SPEECH_BOX, ("speech", "")), (self.CAMERA_BOX, ("camera", "")),
                   (self.TRIM_LEFT_FAST_BOX, ("trim", "left5")), (self.TRIM_LEFT_BOX, ("trim", "left")),
                   (self.TRIM_RESET_BOX, ("trim", "reset")), (self.TRIM_RIGHT_BOX, ("trim", "right")),
                   (self.TRIM_RIGHT_FAST_BOX, ("trim", "right5"))]
        if not self._camera_on(state):
            buttons.append((self.CAMERA_ON_BIG, ("camera", "on")))
        for index, (_, action, _, _, _) in enumerate(_TABS):
            left = 24 + index * 222
            buttons.append(((left, 520, left + 210, 568), action))
        if tab == "show":
            for index, (gesture, _, _, _) in enumerate(_GESTURE_CARDS):
                row, column = divmod(index, 5)
                left, top = 24 + column * 177, 578 + row * 74
                buttons.append(((left, top, left + 167, top + 66), ("gesture", gesture)))
            buttons.append((self.WHEELS_BOX, ("wheels", "")))
        elif self._camera_blocked(state):
            buttons.append((self.CAMERA_PANEL_BOX, ("camera", "on")))
        elif tab == "follow":
            buttons += self._speed_boxes()
        elif tab == "recognize":
            buttons += [(self.READ_BOX, ("announce", "")), (self.SAVE_BOX, ("snapshot", ""))]
        buttons += [(self.START_BOX, ("arm", "")), (self.STOP_BOX, ("stop", ""))]
        buttons += [(box, action) for box, action, _, _, _ in self._tool_boxes()]
        buttons += [(box, ("face", name)) for box, name in self._face_chips()]
        return buttons

    def _face_chips(self):
        return [((760 + i * 57, self.FACE_CHIP_TOP, 812 + i * 57, self.FACE_CHIP_BOTTOM), name)
                for i, name in enumerate(MANUAL_FACES)]

    # ------------------------------------------------------------------ words
    def _class_name(self, label):
        label = str(label)
        return _CLASS_LABELS.get(label, label) if self._cjk else label

    def _gesture_name(self, value):
        for name, _, korean, english in _GESTURE_CARDS:
            if value == name:
                return self._t(korean, english)
        return ""

    def _friendly(self, reason):
        reason = str(reason or "")
        for needle, korean, english in _FRIENDLY:
            if needle in reason:
                return self._t(korean, english)
        return reason

    def _status(self, state):
        """(color, headline, detail) in plain words for the top line."""
        mode = str(state.get("mode", "observe"))
        armed = bool(state.get("armed", False))
        pending = bool(state.get("arm_pending", False))
        reason = str(state.get("reason") or "")
        selected = self._gesture_name(state.get("selected_gesture"))
        if reason.startswith(("FAULT", "PERCEPTION ERROR")):
            return self.RED, self._t("문제가 생겨 멈췄어요", "Stopped by a fault"), self._friendly(reason)
        if state.get("live") and state.get("delivery") is False:
            return (self.RED, self._t("명령이 로봇 몸에 안 들어가요", "Commands are not reaching the Mega"),
                    self._t("카메라 보드 U0T → 메가 17번(RX2) 선을 다시 꽂아 주세요 · 영상·온도는 다른 선이라 정상으로 보여요",
                            "Re-seat the wire from camera board U0T to Mega pin 17 (RX2). "
                            "Video and temperature use the other wire."))
        if state.get("paused") and mode in ("follow", "head"):
            why = reason.replace("PAUSED:", "").split(";")[0].strip()
            for needle, korean, english in _PAUSE_WHY:
                if needle in why:
                    why = self._t(korean, english)
                    break
            return (self.YELLOW, self._t("잠깐 멈췄어요 · 사람이 보이면 바로 다시 출발해요",
                                         "Paused - continues when the person is seen"),
                    self._t(f"{why} · 끝내려면 ■ 멈춤", f"{why} - STOP to end"))
        if armed and reason.startswith("BACKING OFF"):
            return (self.YELLOW, self._t("막혀서 뒤로 조금 물러나요", "Stuck - backing off"),
                    self._t("물러난 뒤 다시 따라가요 · 끝내려면 ■ 멈춤", "Then it carries on - STOP to end"))
        if armed:
            wheels = mode in ("perform", "follow", "line", "marker", "manual")
            search_for = _number(state.get("search_for"))
            if mode in ("follow", "head") and search_for is not None:
                return (self.YELLOW, self._t(f"사람을 다시 찾는 중 · {search_for:.0f}초째", f"Searching · {search_for:.0f}s"),
                        self._t("다시 보이면 버튼 없이 이어서 따라가요 · 끝내려면 ■ 멈춤",
                                "Continues by itself when seen - STOP to end"))
            if mode in ("follow", "head"):
                detail = self._friendly(state.get("motion_reason") or "")
            else:
                detail = self._t("다른 카드를 누르면 바로 바뀌어요 · X 또는 ■ 멈춤으로 세워요",
                                 "Click another card to switch. X or STOP halts.")
            title = self._t("움직이는 중 · 바퀴 사용" if wheels else "움직이는 중 · 목만",
                            "Moving (wheels)" if wheels else "Moving (head only)")
            return (self.ORANGE if wheels else self.TEAL), title, detail
        if pending:
            return self.YELLOW, self._t("준비 중…", "Preparing..."), self._friendly(reason.replace("PREPARING:", ""))
        if self._camera_blocked(state):
            return (self.YELLOW, self._t("카메라가 꺼져 있어요", "The camera is off"),
                    self._t("이 기능은 카메라가 필요해요 · '카메라 켜기'를 누르세요",
                            "This needs the camera - press 'Camera on'"))
        if reason.startswith("NOT READY"):
            return self.YELLOW, self._t("아직 시작할 수 없어요", "Not ready to start"), self._friendly(reason)
        if reason.startswith("STOPPED"):
            return self.YELLOW, self._t("멈춰 있어요", "Stopped"), self._friendly(reason)
        if mode in SHOW_MODES:
            if selected:
                return (self.TEAL, self._t(f"'{selected}' 준비됨 · ▶ 시작을 누르세요", f"'{selected}' ready - press START"),
                        self._t("시작하면 고개를 정면으로 맞춘 뒤 바로 움직여요", "The head centers first, then the gesture plays."))
            return (self.MUTED, self._t("동작을 골라 주세요", "Pick a gesture"),
                    self._t("아래 카드 중 하나를 누르고 ▶ 시작", "Click a card below, then START"))
        if mode in ("follow", "head"):
            found = self._target_found(state)
            if mode == "follow" and found:
                return (self.TEAL, self._t("사람을 찾았어요 · ▶ 따라가기 시작을 누르세요", "Person found - press START FOLLOW"),
                        self._t("시작하면 바퀴로 다가가서 약 1m 앞에서 멈춰요",
                                "It drives toward the person and stops about 1 m away"))
            if found:
                return (self.TEAL, self._t("사람을 찾았어요 · ▶ 쳐다보기 시작을 누르세요", "Person found - press START TRACK"),
                        self._t("목만 움직이고 바퀴는 가만히 있어요", "Only the neck moves; the wheels stay still"))
            return (self.MUTED, self._t("로봇 앞 2~3m에 서 주세요", "Stand 2-3 m in front of the robot"),
                    self._t("사람이 보이면 ▶ 시작을 누를 수 있어요", "START works once a person is in view"))
        if mode in ("observe", "recognize"):
            return (self.MUTED, self._t("인식만 하는 중 · 로봇은 가만히 있어요", "Recognition only - robot stays still"),
                    self._t("움직이려면 위의 '표현 쇼'나 '사람 따라가기' 탭을 누르세요", "Pick the Show or Follow tab to move"))
        name = self._t(*_MODE_NAMES.get(mode, (mode, mode)))
        return (self.MUTED, self._t(f"고급 모드: {name}", f"Advanced: {name}"),
                self._t("1 수동은 W A S D · 6을 누르면 인식만 보기로 돌아가요", "Manual uses WASD. Press 6 to return."))

    def _target_found(self, state):
        if not self._camera_on(state):
            return False
        if state.get("target_visible") is True:
            return True
        reason = str(state.get("motion_reason") or "")
        return any(key in reason for key in ("Follow locked", "Head target ready", "Head tracking",
                                              "Target appears large"))

    @staticmethod
    def _target_confidence(state, detections):
        track = state.get("track_id")
        best = None
        for item in detections:
            confidence = _number(item.get("confidence"))
            if confidence is None:
                continue
            if track is not None and item.get("track_id") == track:
                return confidence
            if str(item.get("label")) == "person":
                best = confidence if best is None else max(best, confidence)
        return best

    # ------------------------------------------------------------------ parts
    def _header(self, draw, state):
        self._text(draw, (28, 18), "NOVA", 40, bold=True)
        color, title, detail = self._status(state)
        box = (158, 16, 826, 76)
        draw.rounded_rectangle(box, radius=16, fill=self.CARD, outline=color, width=2)
        pulse = 1 + .25 * math.sin(time.monotonic() * 5) if state.get("armed") else 1
        radius = 8 * pulse
        draw.ellipse((178 - radius, 46 - radius, 178 + radius, 46 + radius), fill=color)
        self._text(draw, (198, 21), title, self._fit(draw, title, 610, 20, True), color, bold=True)
        self._paragraph(draw, (198, 51), detail, 610, 13, 1, self.MUTED)

        speech = bool(state.get("speech", False))
        self._pill_button(draw, self.SPEECH_BOX, self._t("음성 켜짐" if speech else "음성 꺼짐", "Voice ON" if speech else "Voice OFF"),
                          self._t("T 키", "T key"), active=speech)

        live = bool(state.get("live", False))
        ai = str(state.get("model_status", "")).lower()
        ai_ok = None if "off" in ai else ("ready" in ai and not state.get("model_error"))
        lights = (
            (self._t("영상", "Video"), state.get("camera_ok") if self._camera_on(state) else None),
            (self._t("로봇", "Robot") if live else self._t("데모", "Demo"),
             (bool(state.get("link_ok")) and state.get("delivery") is not False) if live else None),
            ("AI", ai_ok),
        )
        for index, (label, ok) in enumerate(lights):
            left = 1012 + index * 56
            color = self.DIM if ok is None else (self.TEAL if ok else self.RED)
            draw.rounded_rectangle((left, 16, left + 50, 76), radius=12, fill=self.CARD, outline=self.BORDER)
            draw.ellipse((left + 19, 26, left + 31, 38), fill=color)
            self._center_text(draw, (left, 44, left + 50, 68), label, 12, self.MUTED)

    def _pill_button(self, draw, box, label, hint, active=False):
        draw.rounded_rectangle(box, radius=14, fill=self.TEAL_DARK if active else self.CARD,
                               outline=self.TEAL if active else self.BORDER, width=2 if active else 1)
        self._center_text(draw, (box[0], box[1] + 6, box[2], box[1] + 36), label, 15,
                          self.TEAL if active else self.WHITE, bold=True)
        self._center_text(draw, (box[0], box[1] + 36, box[2], box[3] - 6), hint, 11, self.MUTED)

    def _video(self, canvas, draw, frame, state, detections):
        draw.rounded_rectangle((24, 88, 724, 508), radius=22, fill="#080e19", outline=self.BORDER)
        self._text(draw, (42, 100), self._t("카메라", "Camera"), 16, bold=True)
        camera_on = self._camera_on(state)
        if camera_on:
            fps = _number(state.get("fps"))
            self._text(draw, (112, 102), f"{'--' if fps is None else f'{fps:.0f}'} FPS", 13, self.MUTED)
        if state.get("recording"):
            draw.ellipse((182, 107, 192, 117), fill=self.RED)
            self._text(draw, (198, 102), "REC", 13, "#f9b4bd")
        # Neck straight-ahead: nudge it when the head looks a little to one side.
        self._text(draw, (264, 102), self._t("목 정면", "Neck"), 13, self.MUTED)
        trim = int(_number(state.get("pan_trim"), 0) or 0)
        for trim_box, arrow, size in ((self.TRIM_LEFT_FAST_BOX, "◀◀", 9), (self.TRIM_LEFT_BOX, "◀", 12),
                                      (self.TRIM_RIGHT_BOX, "▶", 12), (self.TRIM_RIGHT_FAST_BOX, "▶▶", 9)):
            draw.rounded_rectangle(trim_box, radius=10, fill=self.CARD_HI, outline=self.BORDER)
            self._center_text(draw, trim_box, arrow, size, self.WHITE, bold=True)
        label = (self._t("가운데", "center") if trim == 0
                 else self._t(f"{'왼' if trim > 0 else '오른'}쪽 {abs(trim)}°", f"{'L' if trim > 0 else 'R'} {abs(trim)}°"))
        self._center_text(draw, self.TRIM_RESET_BOX, label, 13, self.WHITE if trim else self.MUTED, bold=True)
        box = self.CAMERA_BOX
        if camera_on:
            draw.rounded_rectangle(box, radius=15, fill=self.CARD, outline=self.BORDER)
            self._center_text(draw, box, self._t("카메라 끄기  K", "Camera off  K"), 14, self.WHITE, bold=True)
        else:
            draw.rounded_rectangle(box, radius=15, fill=self.TEAL)
            self._center_text(draw, box, self._t("카메라 켜기  K", "Camera on  K"), 14, "#06231f", bold=True)

        area = (40, 134, 708, 470)
        if not camera_on:
            self._camera_off(draw, area, state)
        else:
            rgb = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]), "RGB")
            fitted = ImageOps.contain(rgb, (area[2] - area[0], area[3] - area[1]), method=Image.Resampling.BILINEAR)
            x = area[0] + (area[2] - area[0] - fitted.width) // 2
            y = area[1] + (area[3] - area[1] - fitted.height) // 2
            canvas.paste(fitted, (x, y))
            if bool(state.get("live")) and state.get("camera_ok") is False:
                self._center_text(draw, (x, y, x + fitted.width, y + fitted.height),
                                  self._t("카메라 영상을 기다리는 중…", "Waiting for camera video..."), 20, self.MUTED, bold=True)
            scale_x, scale_y = fitted.width / frame.shape[1], fitted.height / frame.shape[0]
            track = state.get("track_id")
            for item in detections[:40]:
                bbox = item.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    continue
                numbers = [_number(value) for value in bbox]
                if any(value is None for value in numbers):
                    continue
                x1, y1, x2, y2 = numbers
                x1, x2 = max(0, min(frame.shape[1], x1)), max(0, min(frame.shape[1], x2))
                y1, y2 = max(0, min(frame.shape[0], y1)), max(0, min(frame.shape[0], y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                target = track is not None and item.get("track_id") == track
                color = self.ORANGE if target else self.TEAL
                box = (x + x1 * scale_x, y + y1 * scale_y, x + x2 * scale_x, y + y2 * scale_y)
                draw.rounded_rectangle(box, radius=6, outline=color, width=4 if target else 3)
                confidence = _number(item.get("confidence"))
                label = self._class_name(item.get("label", "?"))
                if target:
                    label = self._t("따라갈 사람", "Target")
                if confidence is not None:
                    label += f" {confidence:.0%}"
                label = self._safe(label)
                label_width = min(300, self._text_width(draw, label, 15, True) + 16)
                text_left = max(x, min(box[0], x + fitted.width - label_width))
                text_top = max(y, box[1] - 27)
                draw.rounded_rectangle((text_left, text_top, text_left + label_width, text_top + 25),
                                       radius=6, fill=color)
                self._text(draw, (text_left + 8, text_top + 3), label, 15, "#06231f", bold=True)

        if camera_on:
            labels = Counter(str(item.get("label", "?")) for item in detections)
            if labels:
                seen = "  ·  ".join(f"{self._class_name(label)} {count}" for label, count in labels.most_common(6))
                seen = self._t("보이는 것: ", "Seeing: ") + seen
            else:
                seen = self._t("보이는 것: 아직 없어요", "Seeing: nothing yet")
        else:
            seen = self._t("보이는 것: 카메라 꺼짐", "Seeing: camera off")
        self._paragraph(draw, (42, 478), seen, 330, 15, 1, self.WHITE, bold=True)

        left = _number(state.get("left_mm_s"), 0)
        right = _number(state.get("right_mm_s"), 0)
        moving = abs(left) > .5 or abs(right) > .5
        wheels = self._t(f"바퀴 명령 {left:+.0f} / {right:+.0f}", f"Wheels {left:+.0f} / {right:+.0f}")
        telemetry = state.get("telemetry") if isinstance(state.get("telemetry"), dict) else {}
        real_left, real_right = _number(telemetry.get("left_mm_s")), _number(telemetry.get("right_mm_s"))
        if real_left is not None and real_right is not None:
            wheels += self._t(f" · 실제 {real_left:+.0f} / {real_right:+.0f}", f" / real {real_left:+.0f} / {real_right:+.0f}")
        wheels += " mm/s"
        width = self._text_width(draw, wheels, 13)
        self._text(draw, (708 - width, 482), wheels, 13, self.ORANGE if moving else self.DIM)
        issue = str(state.get("model_error") or state.get("warning") or "") if camera_on else ""
        if issue:
            self._paragraph(draw, (42, 448), issue, 650, 12, 1, self.ORANGE)

    def _camera_off(self, draw, area, state):
        draw.rounded_rectangle(area, radius=16, fill="#0d1728")
        cx, cy = (area[0] + area[2]) // 2, 236
        draw.rounded_rectangle((cx - 46, cy - 28, cx + 46, cy + 32), radius=12, outline=self.DIM, width=5)
        draw.rounded_rectangle((cx - 18, cy - 40, cx + 18, cy - 26), radius=5, fill=self.DIM)
        draw.ellipse((cx - 17, cy - 14, cx + 17, cy + 20), outline=self.DIM, width=5)
        draw.line((cx - 54, cy + 44, cx + 54, cy - 48), fill=self.RED, width=7)
        self._center_text(draw, (area[0], cy + 54, area[2], cy + 84), self._t("카메라가 꺼져 있어요", "The camera is off"),
                          22, self.WHITE, bold=True)
        if str(state.get("mode", "observe")) in SHOW_MODES:
            sub = self._t("표현 쇼는 카메라 없이도 할 수 있어요", "The show works without the camera")
        else:
            sub = self._t("이 기능은 카메라가 있어야 해요", "This needs the camera")
        self._center_text(draw, (area[0], cy + 88, area[2], cy + 110), sub, 14, self.MUTED)
        box = self.CAMERA_ON_BIG
        draw.rounded_rectangle(box, radius=18, fill=self.TEAL)
        self._center_text(draw, box, self._t("카메라 켜기", "Turn camera on"), 18, "#06231f", bold=True)

    def _expression(self, state):
        gesture = str(state.get("gesture") or "")
        progress = _number(state.get("gesture_progress"))
        playing = (bool(state.get("armed")) and gesture and progress is not None and progress < 1
                   and str(state.get("mode")) in SHOW_MODES)
        return gesture if playing else ""

    def _face_name(self, state):
        face = str(state.get("face") or "")
        if face in FACE_IDS:
            return face
        gesture = self._expression(state)
        return GESTURE_FACES.get(gesture, "excited" if gesture == "showcase" else "normal") if gesture else "normal"

    def _climate(self, draw, state):
        """Room temperature/humidity from the sensor on top of the robot."""
        telemetry = state.get("telemetry") if isinstance(state.get("telemetry"), dict) else {}
        temp, humid = telemetry.get("temperature_c"), telemetry.get("humidity_pct")
        room = climate.comfort(temp, humid)
        color = {"ok": self.TEAL, "warm": self.YELLOW, "hot": self.RED, "cold": "#7cb7ff",
                 "dry": self.YELLOW, "humid": "#7cb7ff"}.get(room.level if room else "", self.MUTED)
        box = self.CLIMATE_BOX
        draw.rounded_rectangle(box, radius=14, fill=self.CARD_HI, outline=color if room and room.level != "ok" else None)
        text = climate.reading(temp, humid)
        if room:
            text = f"{text} {self._t(room.word, room.english)}"
        else:
            text = self._t("온습도 --", "Room --")
        self._center_text(draw, box, text, self._fit(draw, text, box[2] - box[0] - 14, 13, True), color, bold=True)
        if room and room.tip:
            tip = self._t(room.tip, "")
            if tip:
                self._text(draw, (box[2] - self._text_width(draw, tip, 11), box[3] + 3), tip, 11, color)

    def _face(self, draw, state):
        box = (740, 88, 1176, 508)
        draw.rounded_rectangle(box, radius=22, fill=self.CARD, outline=self.BORDER)
        mode = str(state.get("mode", "observe"))
        left = _number(state.get("left_mm_s"), 0)
        right = _number(state.get("right_mm_s"), 0)
        driving = abs(left) > .5 or abs(right) > .5
        chip = self._t(*_MODE_NAMES.get(mode, (mode, mode)))
        if driving:
            chip = self._t("바퀴가 움직이는 중", "Wheels moving")
        chip_color = self.ORANGE if driving or mode == "perform" else self.TEAL
        draw.rounded_rectangle((756, 100, 1004, 130), radius=14, fill=self.CARD_HI)
        self._center_text(draw, (756, 100, 1004, 130), chip, 14, chip_color, bold=True)
        self._climate(draw, state)

        now = time.monotonic()
        face = self._face_name(state)
        color = _FACE_COLORS.get(face, self.TEAL)
        pan = max(-55, min(55, _number(state.get("pan_deg"), 0)))
        tilt = max(-14, min(24, _number(state.get("tilt_deg"), 0)))
        look_x, look_y = -pan / 55 * 24, tilt / 24 * 14
        bob = math.sin(now * 2.2) * 2
        if face == "excited":
            bob = math.sin(now * 12) * 7
        elif face == "closed":
            bob += tilt * .5
        elif face == "surprised":
            bob -= 6
        blink = face in ("normal", "focused", "curious", "sad", "angry") and now % 4.8 < .14
        center_y = 200 + bob
        for index, center_x in enumerate((866, 1050)):
            self._eye(draw, center_x, center_y, face, color, look_x, look_y, blink, index)
        self._mouth(draw, 958, 274 + bob, face, color)
        if face == "curious":
            self._text(draw, (1118, 136), "?", 44, self.YELLOW, bold=True)
        elif face == "surprised":
            self._text(draw, (1124, 136), "!", 46, self.YELLOW, bold=True)
        elif face == "love":
            self._text(draw, (1116, 140), "♥" if self._cjk else "<3", 30, "#ff6ea0", bold=True)
        elif face == "excited":
            for sx, sy, phase in ((778, 146, 0), (1128, 166, 1.7), (790, 262, 3.1), (1118, 262, 4.4)):
                if math.sin(now * 6 + phase) > -.2:
                    self._text(draw, (sx, sy), "★" if self._cjk else "*", 22, self.YELLOW)

        expression = self._expression(state)
        gesture = str(state.get("gesture") or "")
        selected = str(state.get("selected_gesture") or "")
        progress = _number(state.get("gesture_progress"))
        show = mode in SHOW_MODES
        if expression:
            caption, name = self._t("지금 하는 동작", "Now playing"), self._gesture_name(gesture)
        elif show and selected:
            caption, name = self._t("고른 동작", "Selected"), self._gesture_name(selected)
        elif show:
            caption, name = self._t("고른 동작", "Selected"), self._t("아직 없음", "None yet")
        else:
            caption, name = self._t("지금 상태", "Status"), self._t(*_MODE_NAMES.get(mode, (mode, mode)))
        self._text(draw, (760, 310), caption, 13, self.MUTED)
        self._text(draw, (760, 326), name, self._fit(draw, name, 230, 26, True), self.WHITE, bold=True)
        mood = self._t(f"표정: {FACE_LABELS.get(face, face)}", f"Face: {face}")
        self._text(draw, (1156 - self._text_width(draw, mood, 13), 312), mood, 13, color)
        stage = str(state.get("stage") or "") if expression else ""
        if stage:
            self._paragraph(draw, (1000, 336), stage, 156, 12, 1, self.ORANGE if mode == "perform" else self.MUTED)
        draw.rounded_rectangle((760, 364, 1156, 370), radius=3, fill="#24354e")
        if expression and progress is not None:
            filled = max(0, min(1, progress))
            draw.rounded_rectangle((760, 364, 760 + 396 * filled, 370), radius=3,
                                   fill=self.ORANGE if mode == "perform" else self.TEAL)
        phrase = str(state.get("phrase") or "")
        if show and phrase:
            bubble = (760, 382, 1156, 442)
            draw.rounded_rectangle(bubble, radius=16, fill=self.CARD_HI, outline=self.BORDER)
            self._paragraph(draw, (776, 392), phrase, 364, 14, 2, self.WHITE)
        elif not show:
            if state.get("armed"):
                hint = self._friendly(state.get("motion_reason") or "")
            elif mode == "follow":
                hint = self._t("사람을 찾으면 같이 다녀요", "I follow the person I find")
            elif mode == "head":
                hint = self._t("눈과 목으로 사람을 바라봐요", "I look at the person with my neck")
            else:
                hint = self._t("화면을 같이 보고 있어요", "Watching with you")
            self._paragraph(draw, (760, 386), hint or "", 396, 14, 2, self.MUTED)

        manual = str(state.get("face_manual") or "")
        for chip_box, name in self._face_chips():
            active = name == manual
            chip_color = _FACE_COLORS.get(name, self.TEAL)
            draw.rounded_rectangle(chip_box, radius=12, fill=self.CARD_HI if not active else "#1d3a45",
                                   outline=chip_color if active else self.BORDER, width=2 if active else 1)
            self._center_text(draw, chip_box, self._t(FACE_LABELS[name], name[:5]), 14,
                              chip_color if active else self.WHITE, bold=True)

    def _eye(self, draw, cx, cy, face, color, look_x, look_y, blink, index):
        dark, back = "#0f2a33", self.CARD
        outer = -1 if index == 0 else 1          # x direction of the face's outer edge
        if face in ("happy", "excited"):
            draw.arc((cx - 50, cy - 34, cx + 50, cy + 46), 200, 340, fill=color, width=12)
            return
        if face == "closed":
            draw.arc((cx - 48, cy - 40, cx + 48, cy + 20), 20, 160, fill=color, width=10)
            return
        if face == "squeeze":
            tip = cx + 30 * -outer
            draw.line(((cx + 30 * outer, cy - 34), (tip, cy), (cx + 30 * outer, cy + 34)), fill=color, width=12, joint="curve")
            return
        if face == "dizzy":
            draw.line((cx - 38, cy - 38, cx + 38, cy + 38), fill=color, width=12)
            draw.line((cx - 38, cy + 38, cx + 38, cy - 38), fill=color, width=12)
            return
        if face == "love":
            draw.ellipse((cx - 50, cy - 42, cx + 2, cy + 8), fill=color)
            draw.ellipse((cx - 2, cy - 42, cx + 50, cy + 8), fill=color)
            draw.polygon(((cx - 48, cy - 6), (cx + 48, cy - 6), (cx, cy + 48)), fill=color)
            draw.ellipse((cx - 34, cy - 30, cx - 22, cy - 18), fill="#ffe3ee")
            return
        if blink:
            draw.rounded_rectangle((cx - 52, cy - 5, cx + 52, cy + 5), radius=5, fill=color)
            return
        if face == "surprised":
            draw.ellipse((cx - 56, cy - 56, cx + 56, cy + 56), fill="#1a494b", outline=self.TEAL, width=4)
            draw.ellipse((cx - 44, cy - 44, cx + 44, cy + 44), fill=color)
            draw.ellipse((cx - 11 + look_x * .4, cy - 11 + look_y * .4,
                          cx + 11 + look_x * .4, cy + 11 + look_y * .4), fill=dark)
            return
        height = 104
        if face == "curious":
            height = 64 if index == 0 else 112
        elif face in ("focused", "cold"):
            height = 60 if face == "focused" else 48
            if face == "cold":                     # shivering: the eyes jitter sideways
                cx += 4 if int(time.monotonic() * 4) % 2 else -4
        draw.rounded_rectangle((cx - 60, cy - height / 2, cx + 60, cy + height / 2),
                               radius=min(34, height / 2), fill="#1a494b" if color == self.TEAL else back,
                               outline="#247578" if color == self.TEAL else color, width=2)
        draw.rounded_rectangle((cx - 50, cy - height / 2 + 9, cx + 50, cy + height / 2 - 9),
                               radius=min(28, height / 2 - 9), fill=color)
        pupil_h = min(26, height / 2 - 14)
        if face == "hot":
            draw.rectangle((cx - 62, cy - height / 2 - 2, cx + 62, cy - 10), fill=back)
            draw.ellipse((cx - 15 + look_x, cy + 2, cx + 15 + look_x, cy + 36), fill=dark)
            if index == 1:                         # a sweat drop at the outer top
                draw.polygon(((cx + 62, cy - 50), (cx + 53, cy - 34), (cx + 71, cy - 34)), fill="#5a96ff")
                draw.ellipse((cx + 53, cy - 42, cx + 71, cy - 24), fill="#5a96ff")
            return
        if face == "sleepy":
            draw.rectangle((cx - 62, cy - height / 2 - 2, cx + 62, cy + 4), fill=back)
            draw.line((cx - 52, cy + 4, cx + 52, cy + 4), fill=color, width=4)
            draw.ellipse((cx - 15 + look_x, cy + 8, cx + 15 + look_x, cy + 38), fill=dark)
            return
        draw.ellipse((cx - 15 + look_x, cy - pupil_h + look_y, cx + 15 + look_x, cy + pupil_h + look_y), fill=dark)
        draw.ellipse((cx - 4 + look_x, cy - pupil_h + 6 + look_y, cx + 5 + look_x, cy - pupil_h + 15 + look_y), fill="#edfffa")
        if face in ("sad", "angry"):
            # Cut the top: sad droops toward the outer corner, angry toward the nose.
            high, low = cy - height / 2 - 4, cy - 6
            side = outer if face == "sad" else -outer
            raised, lowered = cx - 64 * side, cx + 64 * side
            draw.polygon(((raised, high), (lowered, high), (lowered, low)), fill=back)

    def _mouth(self, draw, cx, cy, face, color):
        if face in ("happy", "excited"):
            draw.chord((cx - 40, cy - 30, cx + 40, cy + 22), 0, 180, fill=color)
            draw.chord((cx - 22, cy - 2, cx + 22, cy + 20), 0, 180, fill="#ff8fa3")
        elif face == "surprised":
            draw.ellipse((cx - 16, cy - 16, cx + 16, cy + 20), outline=color, width=5)
        elif face in ("sad", "angry"):
            width = 30 if face == "sad" else 24
            draw.arc((cx - width, cy - 6, cx + width, cy + 26), 200, 340, fill=color, width=5)
        elif face in ("focused", "squeeze"):
            draw.line((cx - 26, cy, cx + 26, cy), fill=color, width=5)
        elif face == "sleepy":
            draw.line((cx - 10, cy, cx + 10, cy), fill=color, width=5)
        elif face == "hot":                        # panting, tongue out
            draw.chord((cx - 26, cy - 18, cx + 26, cy + 20), 0, 180, fill=color)
            draw.chord((cx - 12, cy, cx + 12, cy + 22), 0, 180, fill="#ff8fa3")
        elif face == "cold":                       # chattering teeth
            points = [(cx - 30 + i * 10, cy + (6 if i % 2 else -6)) for i in range(7)]
            draw.line(points, fill=color, width=4, joint="curve")
        elif face == "thirsty":                    # tongue out
            draw.line((cx - 26, cy - 4, cx + 26, cy - 4), fill=color, width=5)
            draw.rounded_rectangle((cx - 10, cy - 2, cx + 10, cy + 22), radius=9, fill="#ff8fa3")
        elif face == "curious":
            draw.line((cx + 2, cy, cx + 28, cy - 4), fill=color, width=5)
        elif face == "dizzy":
            points = [(cx - 32 + i * 8, cy + (4 if i % 2 else -4)) for i in range(9)]
            draw.line(points, fill=color, width=4)
        elif face == "closed":
            draw.arc((cx - 16, cy - 12, cx + 16, cy + 8), 10, 170, fill=color, width=5)
        else:
            draw.arc((cx - 30, cy - 18, cx + 30, cy + 12), 10, 170, fill=color, width=5)

    def _controls(self, draw, state, detections):
        mode = str(state.get("mode", "observe"))
        armed = bool(state.get("armed", False))
        pending = bool(state.get("arm_pending", False))
        tab = self._tab_of(mode)
        for index, (tab_id, _, korean, hint, english) in enumerate(_TABS):
            left = 24 + index * 222
            box = (left, 520, left + 210, 568)
            selected = tab_id == tab
            draw.rounded_rectangle(box, radius=14, fill=self.TEAL_DARK if selected else self.CARD,
                                   outline=self.TEAL if selected else self.BORDER, width=2 if selected else 1)
            self._center_text(draw, (box[0], box[1] + 4, box[2], box[1] + 30), self._t(korean, english), 17,
                              self.TEAL if selected else self.WHITE, bold=True)
            self._center_text(draw, (box[0], box[1] + 29, box[2], box[3] - 4), self._t(hint, ""), 11, self.MUTED)

        if tab == "show":
            self._panel_show(draw, state)
            self._wheels_switch(draw, state)
        else:
            self._info_chip(draw, state, tab)
            if self._camera_blocked(state):
                self._panel_camera(draw)
            elif tab == "follow":
                self._panel_follow(draw, state, detections)
            elif tab == "head":
                self._panel_head(draw, state, detections)
            elif tab == "recognize":
                self._panel_recognize(draw, detections)
            else:
                self._panel_advanced(draw, mode)

        # A paused run is still on: the big button stops it for good.
        self._start_button(draw, state, mode, armed or bool(state.get("paused")), pending, tab, detections)
        box = self.STOP_BOX
        draw.rounded_rectangle(box, radius=14, fill=self.RED_DARK, outline=self.RED, width=2)
        self._center_text(draw, box, self._t("긴급 정지  (X)", "EMERGENCY STOP (X)"), 16, self.RED, bold=True)

    def _panel_show(self, draw, state):
        mode = str(state.get("mode", "observe"))
        wheels_pref = bool(state.get("wheels_pref", mode == "perform"))
        chosen = str(state.get("selected_gesture") or "")
        playing = self._expression(state)
        progress = _number(state.get("gesture_progress"), 0)
        for index, (gesture, key, korean, english) in enumerate(_GESTURE_CARDS):
            row, column = divmod(index, 5)
            left, top = 24 + column * 177, 578 + row * 74
            box = (left, top, left + 167, top + 66)
            is_playing = playing == gesture
            is_chosen = chosen == gesture
            fill = self.TEAL if is_playing else (self.TEAL_DARK if is_chosen else self.CARD)
            outline = self.TEAL if (is_playing or is_chosen) else self.BORDER
            draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=2 if is_chosen else 1)
            text_color = "#06231f" if is_playing else (self.TEAL if is_chosen else self.WHITE)
            label = self._t(korean, english)
            self._text(draw, (box[0] + 14, box[1] + 10), label, self._fit(draw, label, 120, 21, True), text_color, bold=True)
            badge = (box[2] - 34, box[1] + 9, box[2] - 10, box[1] + 31)
            draw.rounded_rectangle(badge, radius=6, fill="#0b1626" if not is_playing else "#0e4a42")
            self._center_text(draw, badge, key, 12, self.MUTED if not is_playing else self.WHITE, bold=True)
            drives = wheels_pref and gesture in DRIVING_GESTURES
            tag = self._t("바퀴+목" if drives else "목", "wheels+head" if drives else "head")
            tag_color = ("#06231f" if is_playing else (self.ORANGE if drives else self.DIM))
            self._text(draw, (box[0] + 14, box[1] + 42), tag, 12, tag_color)
            if is_playing:
                width = (box[2] - box[0] - 28) * max(0, min(1, progress))
                draw.rounded_rectangle((box[0] + 14, box[3] - 8, box[0] + 14 + width, box[3] - 5),
                                       radius=2, fill="#06231f")

    def _wheels_switch(self, draw, state):
        wheels_pref = bool(state.get("wheels_pref", str(state.get("mode")) == "perform"))
        box = self.WHEELS_BOX
        draw.rounded_rectangle(box, radius=14, fill=self.ORANGE_DARK if wheels_pref else self.CARD,
                               outline=self.ORANGE if wheels_pref else self.BORDER, width=2 if wheels_pref else 1)
        self._text(draw, (box[0] + 16, box[1] + 7), self._t("바퀴도 같이", "Use wheels"), 16,
                   self.ORANGE if wheels_pref else self.WHITE, bold=True)
        self._text(draw, (box[0] + 16, box[1] + 28), self._t("표현 쇼에서 바퀴 사용", "in the show"), 11, self.MUTED)
        switch = (box[2] - 74, box[1] + 12, box[2] - 16, box[1] + 38)
        draw.rounded_rectangle(switch, radius=13, fill=self.ORANGE if wheels_pref else "#2a3a52")
        knob_x = switch[2] - 13 if wheels_pref else switch[0] + 13
        draw.ellipse((knob_x - 10, switch[1] + 3, knob_x + 10, switch[3] - 3), fill=self.WHITE)

    def _info_chip(self, draw, state, tab):
        drive = _number(state.get("drive_speed"))
        if tab == "follow":
            title, sub, color = self._t("바퀴로 따라가요", "Drives after you"), (
                self._t(f"최고 {drive:.0f}mm/s · 약 1m 앞에서 멈춤", f"up to {drive:.0f} mm/s") if drive
                else self._t("약 1m 앞에서 멈춰요", "stops about 1 m away")), self.ORANGE
        elif tab == "head":
            title, sub, color = self._t("목만 움직여요", "Neck only"), self._t("바퀴는 가만히 있어요", "wheels stay still"), self.TEAL
        elif tab == "recognize":
            title, sub, color = self._t("움직이지 않아요", "No motion"), self._t("보고 알려 주기만 해요", "just looks and tells"), self.MUTED
        else:
            mode = str(state.get("mode", ""))
            title, sub, color = self._t(*_MODE_NAMES.get(mode, (mode, mode))), self._t("고급 모드", "advanced mode"), self.YELLOW
        box = self.WHEELS_BOX
        draw.rounded_rectangle(box, radius=14, fill=self.CARD, outline=self.BORDER)
        self._text(draw, (box[0] + 16, box[1] + 7), title, 16, color, bold=True)
        self._text(draw, (box[0] + 16, box[1] + 28), sub, self._fit(draw, sub, 228, 11), self.MUTED)

    def _step_card(self, draw, index, title, done):
        left = (24, 320, 616)[index]
        box = (left, 578, left + 284, 718)
        draw.rounded_rectangle(box, radius=16, fill=self.CARD, outline=self.TEAL if done else self.BORDER,
                               width=2 if done else 1)
        badge = (left + 14, 590, left + 40, 616)
        draw.ellipse(badge, fill=self.TEAL if done else self.CARD_HI)
        self._center_text(draw, badge, "✓" if done and self._cjk else str(index + 1), 14,
                          "#06231f" if done else self.MUTED, bold=True)
        self._text(draw, (left + 50, 591), title, 16, self.WHITE, bold=True)
        return left

    def _find_card(self, draw, state, detections):
        found = self._target_found(state)
        left = self._step_card(draw, 0, self._t("사람 찾기", "Find a person"), found)
        if found:
            confidence = self._target_confidence(state, detections)
            self._text(draw, (left + 18, 628), self._t("찾았어요", "Found"), 26, self.TEAL, bold=True)
            sub = self._t("주황색 상자의 사람을 따라가요", "Tracking the orange box")
            if confidence is not None:
                sub = self._t(f"확신도 {confidence:.0%} · 주황색 상자가 그 사람", f"{confidence:.0%} sure - the orange box")
        else:
            self._text(draw, (left + 18, 628), self._t("안 보여요", "Not in view"), 26, self.YELLOW, bold=True)
            sub = self._t("로봇 앞 2~3m에 몸 전체가 보이게", "Stand 2-3 m away, whole body in view")
        self._paragraph(draw, (left + 18, 670), sub, 250, 13, 2, self.MUTED)

    def _panel_follow(self, draw, state, detections):
        self._find_card(draw, state, detections)
        found = self._target_found(state)
        area = _number(state.get("area_ratio"))
        target = _number(state.get("target_area"), .45) or .45
        close = found and area is not None and area >= target
        left = self._step_card(draw, 1, self._t("거리", "Distance"), close)
        if not found or area is None:
            word, sub, color = "—", self._t("사람이 보이면 알려 줘요", "shown once a person is in view"), self.DIM
        elif area >= target:
            word, sub, color = self._t("딱 좋아요", "Just right"), self._t("여기서 멈춰 있어요", "holding here"), self.TEAL
        elif area >= target * .5:
            word, sub, color = self._t("가까워지는 중", "Getting close"), self._t("천천히 다가가요", "slowing down"), self.YELLOW
        else:
            word, sub, color = self._t("멀어요", "Far"), self._t("빠르게 다가가요", "driving at full speed"), self.ORANGE
        self._text(draw, (left + 18, 626), word, 22, color, bold=True)
        self._text(draw, (left + 18, 652), sub, 13, self.MUTED)
        bar = (left + 18, 676, left + 266, 688)
        draw.rounded_rectangle(bar, radius=6, fill="#24354e")
        half = bar[0] + (bar[2] - bar[0]) * .5
        draw.line((half, bar[1] - 3, half, bar[3] + 3), fill=self.DIM, width=2)
        if found and area is not None:
            filled = max(0., min(1., area / target))
            draw.rounded_rectangle((bar[0], bar[1], bar[0] + (bar[2] - bar[0]) * filled, bar[3]), radius=6, fill=color)
        self._text(draw, (bar[0], 694), self._t("멀다", "far"), 11, self.DIM)
        stop_label = self._t("멈춤", "stop")
        self._text(draw, (bar[2] - self._text_width(draw, stop_label, 11), 694), stop_label, 11, self.DIM)

        left = self._step_card(draw, 2, self._t("속도", "Speed"), False)
        levels = state.get("speed_levels") if isinstance(state.get("speed_levels"), dict) else {}
        chosen = str(state.get("speed_level") or "")
        for (box, (_, name)), (_, korean, english) in zip(self._speed_boxes(), _SPEEDS):
            selected = name == chosen
            draw.rounded_rectangle(box, radius=12, fill=self.ORANGE_DARK if selected else self.CARD_HI,
                                   outline=self.ORANGE if selected else self.BORDER, width=2 if selected else 1)
            self._center_text(draw, (box[0], box[1] + 8, box[2], box[1] + 40), self._t(korean, english), 18,
                              self.ORANGE if selected else self.WHITE, bold=True)
            value = _number(levels.get(name))
            if value is not None:
                self._center_text(draw, (box[0], box[1] + 42, box[2], box[3] - 6), f"{value:.0f}mm/s", 11, self.MUTED)

    def _panel_head(self, draw, state, detections):
        self._find_card(draw, state, detections)
        left = self._step_card(draw, 1, self._t("목 방향", "Neck"), bool(state.get("armed")))
        pan = max(-55., min(55., _number(state.get("pan_deg"), 0)))
        tilt = max(-14., min(24., _number(state.get("tilt_deg"), 0)))
        view = (left + 18, 626, left + 138, 706)
        draw.rounded_rectangle(view, radius=10, fill=self.CARD_HI)
        cx, cy = (view[0] + view[2]) / 2, (view[1] + view[3]) / 2
        draw.line((view[0] + 6, cy, view[2] - 6, cy), fill=self.BORDER, width=1)
        draw.line((cx, view[1] + 6, cx, view[3] - 6), fill=self.BORDER, width=1)
        dot_x, dot_y = cx - pan / 55 * 52, cy + tilt / 24 * 32
        draw.ellipse((dot_x - 8, dot_y - 8, dot_x + 8, dot_y + 8), fill=self.TEAL)
        side = self._t("왼쪽", "left") if pan > 2 else (self._t("오른쪽", "right") if pan < -2 else self._t("가운데", "center"))
        self._text(draw, (left + 152, 630), side, 20, self.WHITE, bold=True)
        self._text(draw, (left + 152, 660), self._t(f"좌우 {pan:+.0f}°", f"pan {pan:+.0f}°"), 13, self.MUTED)
        self._text(draw, (left + 152, 680), self._t(f"위아래 {tilt:+.0f}°", f"tilt {tilt:+.0f}°"), 13, self.MUTED)

        left = self._step_card(draw, 2, self._t("움직임", "Motion"), False)
        self._text(draw, (left + 18, 628), self._t("목만 움직여요", "Neck only"), 22, self.TEAL, bold=True)
        self._paragraph(draw, (left + 18, 662), self._t("바퀴는 가만히 있어요 · X를 누르면 바로 멈춰요",
                                                        "Wheels stay still. X stops at once."), 250, 13, 2, self.MUTED)

    def _panel_recognize(self, draw, detections):
        draw.rounded_rectangle(self.PANEL, radius=16, fill=self.CARD, outline=self.BORDER)
        self._text(draw, (42, 590), self._t("지금 보이는 것", "What I see now"), 16, self.WHITE, bold=True)
        labels = Counter(str(item.get("label", "?")) for item in detections)
        if not labels:
            self._text(draw, (42, 630), self._t("아직 아무것도 못 찾았어요", "Nothing found yet"), 20, self.DIM, bold=True)
            self._text(draw, (42, 664), self._t("카메라 앞에 사람이나 물건을 보여 주세요", "Show me a person or an object"), 13, self.MUTED)
        x, y = 42, 622
        for label, count in labels.most_common(10):
            text = f"{self._class_name(label)} {count}"
            width = self._text_width(draw, text, 18, True) + 28
            if x + width > 696:
                x, y = 42, y + 46
                if y > 676:
                    break
            draw.rounded_rectangle((x, y, x + width, y + 38), radius=19, fill=self.TEAL_DARK, outline=self.TEAL)
            self._center_text(draw, (x, y, x + width, y + 38), text, 18, self.TEAL, bold=True)
            x += width + 10
        for box, label in ((self.READ_BOX, self._t("읽어주기  O", "Read aloud  O")),
                           (self.SAVE_BOX, self._t("사진 저장  P", "Save image  P"))):
            draw.rounded_rectangle(box, radius=14, fill=self.CARD_HI, outline=self.BORDER)
            self._center_text(draw, box, label, 16, self.WHITE, bold=True)

    def _panel_camera(self, draw):
        draw.rounded_rectangle(self.PANEL, radius=16, fill=self.CARD, outline=self.YELLOW)
        self._text(draw, (42, 604), self._t("카메라가 꺼져 있어요", "The camera is off"), 24, self.YELLOW, bold=True)
        self._paragraph(draw, (42, 644), self._t("사람 따라가기 · 눈으로 따라보기 · 인식만 보기는 카메라가 있어야 해요. "
                                                 "표현 쇼는 카메라 없이도 돼요.",
                                                 "Following, head tracking and recognition need the camera. "
                                                 "The show works without it."), 570, 14, 3, self.MUTED)
        box = self.CAMERA_PANEL_BOX
        draw.rounded_rectangle(box, radius=18, fill=self.TEAL)
        self._center_text(draw, box, self._t("카메라 켜기", "Turn camera on"), 22, "#06231f", bold=True)

    def _panel_advanced(self, draw, mode):
        draw.rounded_rectangle(self.PANEL, radius=16, fill=self.CARD, outline=self.BORDER)
        name = self._t(*_MODE_NAMES.get(mode, (mode, mode)))
        self._text(draw, (42, 596), self._t(f"고급 모드 · {name}", f"Advanced · {name}"), 22, self.YELLOW, bold=True)
        hints = {
            "manual": self._t("▶ 시작 뒤 W 앞 · S 뒤 · A 왼쪽 · D 오른쪽 (누르는 동안만 움직여요)",
                              "After START: W forward, S back, A left, D right (only while held)"),
            "line": self._t("바닥의 검은 선을 따라가요", "Follows a dark line on the floor"),
            "marker": self._t("ArUco 표식으로 다가가요", "Drives toward an ArUco marker"),
        }
        self._paragraph(draw, (42, 638), hints.get(mode, self._t("보기만 해요", "Watching only")), 820, 15, 2, self.WHITE)
        self._text(draw, (42, 686), self._t("위의 탭을 누르면 언제든 돌아가요", "Click a tab above to go back"), 13, self.MUTED)

    def _start_button(self, draw, state, mode, armed, pending, tab, detections):
        box = self.START_BOX
        sub = "SPACE"
        if armed:
            fill, outline, color, label = self.RED, self.RED, self.WHITE, self._t("■ 멈춤", "STOP")
        elif pending:
            fill, outline, color, label = self.YELLOW, self.YELLOW, "#2a2105", self._t("준비 중…", "Preparing...")
            sub = self._t("누르면 취소", "press to cancel")
        else:
            if mode == "follow":
                label = self._t("▶ 따라가기 시작", "START FOLLOW")
            elif mode == "head":
                label = self._t("▶ 쳐다보기 시작", "START TRACK")
            else:
                label = self._t("▶ 시작", "START")
            if tab == "recognize":
                ready, sub = False, self._t("이 탭은 움직이지 않아요", "this tab never moves")
            elif self._camera_blocked(state):
                ready, sub = False, self._t("카메라를 먼저 켜 주세요", "turn the camera on first")
            elif tab == "show":
                ready = bool(state.get("selected_gesture"))
                if not ready:
                    sub = self._t("먼저 동작 카드를 고르세요", "pick a gesture first")
            elif mode in ("follow", "head"):
                ready = self._target_found(state)
                if not ready:
                    sub = self._t("사람이 보이면 누를 수 있어요", "works once a person is in view")
            else:
                ready = True
            if ready:
                glow = .5 + .5 * math.sin(time.monotonic() * 4)
                fill = self.TEAL
                outline = "#b8fff0" if glow > .5 else self.TEAL
                color = "#06231f"
            else:
                fill, outline, color = self.CARD, self.BORDER, self.DIM
        draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=3)
        self._center_text(draw, (box[0], box[1] + 10, box[2], box[1] + 62), label,
                          self._fit(draw, label, 230, 30, True), color, bold=True)
        self._center_text(draw, (box[0], box[1] + 60, box[2], box[3] - 8), sub, 12, color)

    def _guide(self, draw, state, detections):
        draw.rounded_rectangle((24, 730, 1176, 784), radius=14, fill="#0f1a2b", outline=self.BORDER)
        mode = str(state.get("mode", "observe"))
        tab = self._tab_of(mode)
        armed = bool(state.get("armed", False)) or bool(state.get("arm_pending", False))
        if self._camera_blocked(state):
            steps = (self._t("① 카메라 켜기", "1 Camera on"), self._t("② 다시 ▶ 시작", "2 START again"))
            current = 0
        elif tab == "show":
            steps = (self._t("① 동작 카드 고르기", "1 Pick a card"), self._t("② ▶ 시작", "2 START"),
                     self._t("③ 다른 카드로 바로 바꾸기", "3 Switch cards anytime"))
            current = 2 if armed else (1 if state.get("selected_gesture") else 0)
        elif tab in ("follow", "head"):
            steps = (self._t("① 2~3m 앞에 서기", "1 Stand 2-3 m away"),
                     self._t("② ▶ 따라가기 시작" if tab == "follow" else "② ▶ 쳐다보기 시작", "2 START"),
                     self._t("③ X로 멈춤", "3 X stops"))
            current = 2 if armed else (1 if self._target_found(state) else 0)
        elif tab == "recognize":
            steps = (self._t("① 카메라에 보여 주기", "1 Show something"), self._t("② 읽어주기", "2 Read aloud"),
                     self._t("③ 움직이려면 다른 탭", "3 Other tabs move"))
            current = 1 if detections else 0
        else:
            steps = (self._t("고급 모드", "Advanced"), self._t("탭을 누르면 돌아가요", "Click a tab to go back"))
            current = 0
        size = 15
        while size > 11:
            total = sum(self._text_width(draw, step, size, True) + 28 for step in steps) + 28 * (len(steps) - 1)
            if total <= 750:
                break
            size -= 1
        x = 40
        for index, step in enumerate(steps):
            active = index == current
            width = self._text_width(draw, step, size, True) + 28
            draw.rounded_rectangle((x, 742, x + width, 772), radius=15, fill=self.TEAL if active else self.CARD_HI)
            self._center_text(draw, (x, 742, x + width, 772), step, size, "#06231f" if active else self.MUTED, bold=True)
            x += width
            if index < len(steps) - 1:
                self._center_text(draw, (x, 742, x + 28, 772), "→" if self._cjk else ">", 16, self.DIM)
                x += 28
        for box, action, korean, english, key in self._tool_boxes():
            danger = action[0] == "quit"
            draw.rounded_rectangle(box, radius=12, fill=self.CARD_HI, outline=self.RED if danger else self.BORDER)
            self._center_text(draw, box, self._t(f"{korean}  {key}", f"{english}  {key}"), 14,
                              "#f9b4bd" if danger else self.WHITE, bold=True)

    # ------------------------------------------------------------------ main
    def render(self, frame, state: dict):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] < 1 or frame.shape[1] < 1):
            raise ValueError("Dashboard expects a nonempty uint8 BGR frame")
        if not isinstance(state, dict):
            raise ValueError("Dashboard state must be a dict")
        canvas = Image.new("RGB", (self.WIDTH, self.HEIGHT), self.BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        detections = [item for item in state.get("detections", []) if isinstance(item, dict)][:200]
        self._buttons = self._layout(state)
        self._header(draw, state)
        self._video(canvas, draw, frame, state, detections)
        self._face(draw, state)
        self._controls(draw, state, detections)
        self._guide(draw, state, detections)
        # A copy preserves the caller's BGR frame and avoids negative strides.
        return np.ascontiguousarray(np.asarray(canvas)[:, :, ::-1])
