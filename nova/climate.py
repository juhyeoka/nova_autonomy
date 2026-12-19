"""Room comfort from the temperature/humidity sensor on top of the robot.

Rough indoor guide: about 18-26 C and 40-60 % feels comfortable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Comfort:
    level: str          # "ok", "warm", "hot", "cold", "dry", "humid"
    word: str           # short Korean label
    tip: str            # what to do, in Korean ("" when fine)
    english: str


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def discomfort_index(temp_c: float, humidity_pct: float) -> float:
    """Korean weather-service discomfort index (75+: about half feel uncomfortable)."""
    return 0.81 * temp_c + 0.01 * humidity_pct * (0.99 * temp_c - 14.3) + 46.3


def comfort(temp_c, humidity_pct) -> Comfort | None:
    temp, humid = _number(temp_c), _number(humidity_pct)
    if temp is None and humid is None:
        return None
    if temp is not None and temp >= 28:
        return Comfort("hot", "더워요", "창문을 열거나 선풍기를 켜요", "hot")
    if temp is not None and humid is not None and discomfort_index(temp, humid) >= 75:
        return Comfort("hot", "후덥지근해요", "환기하면 좋아요", "muggy")
    if temp is not None and temp <= 17:
        return Comfort("cold", "추워요", "따뜻하게 입어요", "cold")
    if humid is not None and humid < 30:
        return Comfort("dry", "건조해요", "물 한 잔 · 가습기를 켜요", "dry")
    if humid is not None and humid > 70:
        return Comfort("humid", "습해요", "환기하거나 제습해요", "humid")
    if temp is not None and temp >= 26:
        return Comfort("warm", "조금 더워요", "", "warm")
    if humid is not None and humid < 40:
        return Comfort("dry", "조금 건조해요", "물 한 잔 마셔요", "a bit dry")
    if humid is not None and humid > 60:
        return Comfort("humid", "조금 습해요", "", "a bit humid")
    return Comfort("ok", "쾌적해요", "", "comfortable")


def mood(temp_c, humidity_pct, current: str = "") -> str:
    """Idle face for the room: "hot", "cold", "thirsty", "sleepy" (humid) or "".

    Same rule as the Mega firmware (climateFace). Leaving the current mood
    needs 0.5 C / 2 % more, so the face does not flicker at a limit.
    """
    temp, humid = _number(temp_c), _number(humidity_pct)
    if temp is None or humid is None:
        return ""
    def edge(name, entering, leaving):
        return leaving if current == name else entering
    if temp >= edge("hot", 28.0, 27.5) or discomfort_index(temp, humid) >= edge("hot", 75.0, 74.5):
        return "hot"
    if temp <= edge("cold", 17.0, 17.5):
        return "cold"
    if humid < edge("thirsty", 30.0, 32.0):
        return "thirsty"
    if humid > edge("sleepy", 70.0, 68.0):
        return "sleepy"
    return ""


def reading(temp_c, humidity_pct) -> str:
    temp, humid = _number(temp_c), _number(humidity_pct)
    parts = []
    if temp is not None:
        parts.append(f"{temp:.1f}°C")
    if humid is not None:
        parts.append(f"{humid:.0f}%")
    return " · ".join(parts) if parts else "--"


def phrase(temp_c, humidity_pct) -> str:
    """One sentence for read-aloud; "" when the sensor gave nothing."""
    temp, humid = _number(temp_c), _number(humidity_pct)
    state = comfort(temp, humid)
    if state is None:
        return ""
    parts = []
    if temp is not None:
        parts.append(f"{temp:.0f}도")
    if humid is not None:
        parts.append(f"습도 {humid:.0f}퍼센트")
    sentence = f"지금 방은 {', '.join(parts)}로 {state.word}."
    return f"{sentence} {state.tip.replace(' · ', ', ')}." if state.tip else sentence
