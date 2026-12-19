"""Mega USB로 LCD 표정 16가지와 눈동자 방향을 차례로 보여 준다 (바퀴·목은 안 움직임).

    .venv/bin/python firmware/face_test.py              (포트 자동 찾기)
    .venv/bin/python firmware/face_test.py /dev/cu.usbserial-130
"""
import glob
import subprocess
import sys
import time

CLI = "/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"
NAMES = "보통 기쁨 놀람 슬픔 화남 졸림 사랑 궁금 어지러움 집중 감음 찡긋 신남 더움 추움 목마름".split()
LOOKS = ((100, 0, "로봇 왼쪽 (정면에서 보면 화면 오른쪽)"), (-100, 0, "로봇 오른쪽 (화면 왼쪽)"),
         (0, -100, "위"), (0, 100, "아래"), (0, 0, "가운데"))

ports = sys.argv[1:] or sorted(glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/cu.usbmodem*")
                               + glob.glob("/dev/cu.wchusbserial*"))
if not ports:
    sys.exit("Mega USB 포트를 못 찾았어요. Mega의 USB 케이블을 Mac에 꽂아 주세요.")
monitor = subprocess.Popen([CLI, "monitor", "-p", ports[0], "--config", "baudrate=115200", "--quiet"],
                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def send(command, label, wait):
    monitor.stdin.write((command + "\n").encode())
    monitor.stdin.flush()
    print(f"{command:<10} {label}", flush=True)
    time.sleep(wait)


try:
    print("Mega가 다시 시작하고 화면을 지우는 중 (5초)...", flush=True)
    time.sleep(5)
    for number, name in enumerate(NAMES):
        send(f"E {number}", name, 2.5)
    send("E 0", "보통", 1.5)
    for x, y, label in LOOKS:
        send(f"L {x} {y}", label, 2.5)
finally:
    monitor.terminate()
