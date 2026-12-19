"""NOVA command-line entry points. Hardware access always requires --connect."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from .core import MODES
from .expressions import GESTURE_NAMES
from .transport import RobotHTTP, normalize_robot_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parser():
    p = argparse.ArgumentParser(description="NOVA interactive robot presentation controller")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true", help="offline image/demo, no robot I/O")
    source.add_argument("--connect", action="store_true", help="use ESP32-CAM video and robot HTTP")
    source.add_argument("--check", action="store_true", help="read status + photograph only")
    source.add_argument("--diagnose", action="store_true", help="save one ESP photograph + recognition report; no /cmd")
    source.add_argument("--prepare-models", action="store_true", help="explicitly download recognition/pose weights online")
    p.add_argument("--robot", default="http://192.168.4.1")
    p.add_argument("--mode", choices=MODES, default=None)
    p.add_argument("--presentation", action="store_true", help="select presentation mode (starts disarmed)")
    p.add_argument("--gesture", choices=GESTURE_NAMES, help="preselect a gesture; live mode still requires SPACE")
    # Mega firmware v2 accepts up to 1000 mm/s (v1 clipped at 400). 800 leaves
    # the wheel speed controller some headroom to keep both wheels matched.
    p.add_argument("--max-speed", type=float, default=800,
                   help="overall wheel speed cap, mm/s (up to 1000; Mega firmware v1 clips at 400)")
    p.add_argument("--drive-speed", type=float, default=None,
                   help="cruise speed for follow/line/marker/manual, mm/s (default: --max-speed)")
    p.add_argument("--model", default=str(PROJECT_ROOT / "models/yolo26m.pt"))
    p.add_argument("--pose-model", default=str(PROJECT_ROOT / "models/yolo26s-pose.pt"))
    p.add_argument("--device", default="auto", help="auto (MPS when available), mps, or cpu")
    p.add_argument("--conf", type=float, default=.40, help="minimum recognition confidence")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--target-class", default="person")
    p.add_argument("--marker-id", type=int, default=0)
    p.add_argument("--target-area", type=float, default=.45,
                   help="follow stops when the person box covers this share of the image (bigger = gets closer)")
    p.add_argument("--line-polarity", choices=("dark", "bright"), default="dark")
    # 0 (vertical only) checked on this robot 2026-12-12: upright, and a raised
    # right hand appears on the screen's left. -1 had mirrored the view, so
    # follow/head tracking turned away from the person.
    p.add_argument("--flip", type=int, choices=(-1,0,1,2), default=0, help="2 none, -1 rotate 180, 0 vertical, 1 horizontal")
    p.add_argument("--no-ai", action="store_true", help="show video without loading AI")
    p.add_argument("--no-gestures", action="store_false", dest="gestures", default=True)
    p.add_argument("--speech", action="store_true", help="enable speech from the Mac speaker")
    p.add_argument("--image", type=Path, help="offline photograph for --demo; never a webcam")
    p.add_argument("--headless", action="store_true", help="offline demo only")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--record", type=Path)
    p.add_argument("--screenshot", type=Path, help="save the dashboard on exit")
    p.add_argument("--diagnostic-output", type=Path, default=None)
    p.add_argument("--diagnose-delay", type=float, default=5,
                   help="seconds to wait before --diagnose takes its photo")
    p.add_argument("--make-marker", type=int, metavar="ID")
    p.add_argument("--marker-output", type=Path, default=Path("marker.png"))
    return p


class Recorder:
    def __init__(self, directory: Path | None):
        self.directory = directory
        self.writer = None
        self.log = None
        self.last_write = 0.
        if directory:
            # Refuse overwrites: a new run gets a new directory.
            directory.mkdir(parents=True, exist_ok=False)
            self.log = (directory / "state.jsonl").open("w", encoding="utf-8")

    def write(self, frame, output, telemetry, elapsed, camera_age, reason,
              perception_age=None, display_age=None):
        if self.log is None or time.monotonic() - self.last_write < .1:
            return
        import cv2
        self.last_write = time.monotonic()
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.directory / "video.avi"),
                                          cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError("Cannot open MJPG recording writer")
        self.writer.write(frame)
        self.log.write(json.dumps({"elapsed_s": elapsed, "control": asdict(output),
                                   "telemetry": asdict(telemetry) if telemetry else None,
                                   "camera_receive_age_s": camera_age,
                                   "perception_frame_age_s": perception_age,
                                   "display_frame_age_s": display_age,
                                   "perception": reason}, ensure_ascii=False) + "\n")
        self.log.flush()

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.log is not None:
            self.log.close()


def check_connection(robot: str) -> int:
    import cv2
    import numpy as np
    import requests
    client = RobotHTTP(robot, timeout=.8)
    try:
        print("Read-only check: no /cmd requests will be made.")
        print("Status:", asdict(client.status()))
        r = client.session.get(client.robot + "/capture", timeout=(.8, 1))
        r.raise_for_status()
        frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("/capture did not return a decodable JPEG")
        print(f"Capture: {frame.shape[1]} x {frame.shape[0]}")
        print("This checks HTTP connectivity; cached ST does not prove Mega liveness.")
        return 0
    except (requests.RequestException, ValueError) as exc:
        print(f"Check failed: {exc}")
        return 2
    finally:
        client.close()


def make_marker(marker_id: int, output: Path) -> int:
    import cv2
    import numpy as np
    if not 0 <= marker_id < 50:
        raise ValueError("DICT_4X4_50 ID must be 0..49")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tile = cv2.aruco.generateImageMarker(dictionary, marker_id, 600)
    sheet = np.full((800, 800), 255, np.uint8)
    sheet[100:700, 100:700] = tile
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError("Cannot save marker PNG")
    print(f"Saved DICT_4X4_50 marker {marker_id}: {output}")
    return 0



def resolve_device(device):
    if device != "auto":
        return device
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except ImportError:
        return "cpu"


def prepare_models(args):
    import os
    os.environ["YOLO_OFFLINE"] = "false"
    from ultralytics import YOLO
    for target in (Path(args.model), Path(args.pose_model)):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            YOLO(str(target))
            print("Ready:", target)
            continue
        import os
        previous = Path.cwd()
        try:
            os.chdir(target.parent)
            YOLO(target.name)
        finally:
            os.chdir(previous)
        print("Ready:", target)
    return 0


def _pose_person_confidence(frames, pose_model, device):
    """Best person confidence of the pose model per flip, or None.

    The pose model is trained on upright people and loses much of its
    confidence on an upside-down view, unlike the plain detector. Never
    downloads a model.
    """
    from pathlib import Path as _Path
    if not _Path(pose_model).is_file():
        return None
    try:
        from ultralytics import YOLO
        model = YOLO(pose_model)
        scores = {}
        for flip, view in frames.items():
            result = model.predict(view, device=device, verbose=False, conf=.1)[0]
            boxes = result.boxes
            scores[flip] = float(boxes.conf.max()) if boxes is not None and len(boxes) else 0.0
        return scores
    except Exception:
        return None


def diagnose(args):
    import cv2
    import numpy as np
    from .vision import VisionConfig, VisionEngine
    target = args.diagnostic_output or Path("diagnostics") / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=False)
    client = RobotHTTP(args.robot, timeout=2)
    report = {"robot":args.robot, "actuator_commands_sent":False, "device":args.device,
              "confidence":args.conf, "flip":args.flip}
    try:
        try:
            report["status"] = asdict(client.status())
        except Exception as exc:
            report["status_error"] = str(exc)
        # The operator usually starts this at the laptop, then walks in front
        # of the robot: give them time before the single still is taken.
        for left in range(max(0, int(args.diagnose_delay)), 0, -1):
            print(f"{left}초 뒤에 사진을 찍어요. 카메라 정면 1.5~3m에 서 주세요...", flush=True)
            time.sleep(1)
        response = client.session.get(client.robot+"/capture", timeout=(2,3))
        response.raise_for_status()
        raw = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError("ESP32 /capture is not a JPEG image")
        frame = raw if args.flip == 2 else cv2.flip(raw,args.flip)
        cv2.imwrite(str(target/"camera.jpg"),frame)
        engine = VisionEngine(VisionConfig(yolo_model=args.model, device=args.device,
                              detection_confidence=min(args.conf,.15), image_size=args.imgsz))
        # A camera mounted another way round hides people from the model.
        # Try every --flip value on the same still and report the best one.
        names = {2:"그대로", -1:"180도 회전", 0:"상하 반전", 1:"좌우 반전"}
        orientations = {}
        for flip in (2,-1,0,1):
            view = raw if flip == 2 else cv2.flip(raw,flip)
            result = engine.process(view,"recognize")
            people = [d for d in result.detections if d.label == "person"]
            best = max((d.confidence for d in people), default=0.)
            biggest = max(people, key=lambda d: (d.bbox[2]-d.bbox[0])*(d.bbox[3]-d.bbox[1]), default=None)
            orientations[flip] = {"people":len(people), "best_person_confidence":round(best,3),
                                  "biggest_person_bbox":None if biggest is None else [round(v,1) for v in biggest.bbox],
                                  "labels":[(d.label,round(d.confidence,2)) for d in result.detections]}
            cv2.imwrite(str(target/f"recognition_flip{flip}.jpg"), result.annotated)
            mark = "  <- 지금 설정" if flip == args.flip else ""
            print(f"--flip {flip:>2} ({names[flip]}): 사람 {len(people)}명, 최고 확신도 {best:.0%}{mark}")
        print("(위 확신도는 참고용이에요. 뒤집힌 사진에서도 높게 나올 수 있어서, 방향은 아래 판정을 보세요.)")
        report["camera_shape"] = list(frame.shape)
        report["orientations"] = {str(k):v for k,v in orientations.items()}
        report["detections"] = orientations[args.flip]["labels"]
        report["model_status"] = engine.status
        # YOLO's detector still finds many upside-down people, so compare the
        # pose model's confidence between the current and the turned view.
        views = {flip: raw if flip == 2 else cv2.flip(raw, flip) for flip in (2, -1, 0, 1)}
        pose = _pose_person_confidence(views, args.pose_model, args.device)
        report["pose_person_confidence"] = None if pose is None else {str(k): round(v, 3) for k, v in pose.items()}
        turned = {2: -1, -1: 2, 0: 1, 1: 0}
        mirror = {2: 1, 1: 2, -1: 0, 0: -1}
        seen = max(v["best_person_confidence"] for v in orientations.values())
        if seen < args.conf:
            # Weak hits on walls or edges are not people; judging the mounting
            # from them flipped a correct setting once.
            print(f"사진에 사람이 보이지 않아요(가장 높은 후보도 {seen:.0%}). 방향은 판단하지 않았어요.")
            print(f"카메라가 어디를 보는지 {target/'camera.jpg'} 를 열어 확인하고, 카메라 정면에 서서 다시 해 보세요.")
        elif pose is None:
            print("자세 모델이 없어 위아래 방향은 판단하지 못했어요. 저장된 사진에서 직접 확인해 주세요.")
        else:
            same = max(pose[args.flip], pose[mirror[args.flip]])
            other = max(pose[turned[args.flip]], pose[mirror[turned[args.flip]]])
            print(f"자세 모델 확신도: 지금 방향 {same:.0%} / 뒤집은 방향 {other:.0%}")
            if other >= .5 and other > same + .2:
                print(f"화면이 거꾸로인 것 같아요. 실행할 때 --flip {turned[args.flip]} 를 붙이거나 화면에서 V를 눌러 바로 세워 보세요.")
            elif same >= .5:
                print("위아래 방향은 지금 설정(--flip %d)이 맞는 것 같아요." % args.flip)
            else:
                print("확신도가 낮아 위아래 방향을 판단하지 못했어요. 저장된 사진에서 직접 확인해 주세요.")
        current = orientations[args.flip]
        if current["biggest_person_bbox"]:
            x1, y1, x2, y2 = current["biggest_person_bbox"]
            height, width = frame.shape[:2]
            share = (x2 - x1) * (y2 - y1) / (width * height)
            report["biggest_person_area_ratio"] = round(share, 3)
            cut = sum((x1 <= 2, y1 <= 2, x2 >= width - 2, y2 >= height - 2))
            print(f"가장 큰 사람이 화면의 {share:.0%}를 차지해요 (따라가기는 {args.target_area:.0%}가 넘으면 '가까워서 정지').")
            if share >= args.target_area or cut >= 3:
                print("너무 가까워요. 몸 일부만 보이면 AI 확신도가 떨어지고 따라가기도 멈춰 있어요. 1.5~3m 떨어져서 상체 전체가 보이게 서 보세요.")
        if current["best_person_confidence"] and current["best_person_confidence"] < .5:
            print(f"지금 방향의 사람 확신도가 {current['best_person_confidence']:.0%}로 낮아요(기준 {args.conf:.0%}). 더 밝은 곳에서, 카메라 정면에 서면 올라가요.")
        print("좌우 반전은 사진으로 알 수 없어요. 로봇과 마주 보고 오른손을 들었을 때 화면 왼쪽에 보이면 정상, 오른쪽이면 좌우가 바뀐 것입니다.")
        print("Saved read-only diagnostic:",target)
        return 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print("Diagnostic failed:",report["error"])
        return 2
    finally:
        (target/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        client.close()


def run(args):
    from .runtime import run as run_controller
    return run_controller(args)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        import math
        normalize_robot_url(args.robot)
        if not 0.05 <= args.conf <= .9 or not math.isfinite(args.conf):
            p.error("--conf must be between 0.05 and 0.90")
        if not 160 <= args.imgsz <= 1280 or args.imgsz % 32:
            p.error("--imgsz must be a multiple of 32, between 160 and 1280")
        if args.make_marker is not None:
            return make_marker(args.make_marker,args.marker_output)
        if args.check:
            return check_connection(args.robot)
        args.device = resolve_device(args.device)
        if args.prepare_models:
            return prepare_models(args)
        if args.diagnose:
            return diagnose(args)
        if not (args.demo or args.connect):
            p.error("Choose --demo or --connect")
        if args.headless and args.connect:
            p.error("--headless is demo only; live motion requires the operator window")
        if args.image and not args.demo:
            p.error("--image is only available with --demo")
        if args.seconds < 0 or not math.isfinite(args.seconds):
            p.error("--seconds must be finite and non-negative")
        args.mode = args.mode or ("present" if args.presentation else ("recognize" if args.connect else "observe"))
        if args.gesture and args.mode not in ("present","perform"):
            p.error("--gesture requires --mode present or --mode perform")
        if args.headless and args.seconds == 0:
            args.seconds = 3
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError,RuntimeError,ImportError,OSError) as exc:
        print(f"NOVA: {exc}")
        return 2
