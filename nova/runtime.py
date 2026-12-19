"""Interactive ESP32-CAM runtime; all actuator I/O stays in CommandWorker."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time

from .app import PROJECT_ROOT, Recorder
from .core import (BODY_ACCEL_MM_S2, BODY_DECEL_MM_S2, HEAD_SMOOTHING_S, MODES, VISION_MODES,
                   MotionIntent, SafetyController, Telemetry)
from .expressions import GesturePlayer, PresentationReactor
from . import climate
from .face import FACE_IDS, FaceDirector, FaceInputs, look as face_look
from .speech import PHRASES, SpeechWorker
from .transport import CommandWorker, FramePacket, LatestCamera, RobotHTTP

GESTURE_KEYS = {"g":"greet", "n":"nod", "y":"shake", "c":"curious",
                "l":"scan", "e":"dance", "u":"surprise", "b":"bow",
                "h":"center", "9":"showcase"}
SHOW_MODES = ("present", "perform")
# Picking one of these turns the camera back on: they work from the image.
CAMERA_MODES = ("follow", "head", "recognize", "line", "marker")
# Follow/line/marker/manual cruise speed buttons (mm/s), capped by --max-speed.
SPEED_LEVELS = (("slow", 300.), ("normal", 550.), ("fast", None))


class DemoCamera:
    def __init__(self, image=None):
        self._start = time.monotonic()
        self._sequence = 0
        self._last = None
        self._lock = threading.Lock()
        self.error = ""
        self.enabled = True
        self._image = None
        if image:
            import cv2
            self._image = cv2.imread(str(image))
            if self._image is None:
                raise ValueError(f"Cannot read image: {image}")
            self._image = cv2.resize(self._image,(320,240))

    def start(self):
        pass

    def set_enabled(self, on):
        with self._lock:
            self.enabled = bool(on)
            self._last = None

    def latest(self):
        import cv2
        import numpy as np
        import math
        with self._lock:
            if not self.enabled:
                return None
            now = time.monotonic()
            if self._last is not None and now-self._last.received_at < 1/30:
                return self._last
            if self._image is not None:
                frame = self._image.copy()
            else:
                frame = np.full((240,320,3),235,np.uint8)
                center = round(160+45*math.sin((now-self._start)*.6))
                cv2.line(frame,(center,238),(160,120),(10,10,10),13)
                dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
                marker = cv2.aruco.generateImageMarker(dictionary,0,60)
                frame[25:85,130:190] = cv2.cvtColor(marker,cv2.COLOR_GRAY2BGR)
            self._sequence += 1
            self._last = FramePacket(self._sequence,now,frame)
            return self._last

    def close(self):
        pass


@dataclass(frozen=True)
class PerceptionPacket:
    epoch: int
    sequence: int
    frame_at: float
    completed_at: float
    result: object
    elapsed_ms: float
    source_frame: object = None


class PerceptionWorker:
    def __init__(self, controller, camera, config, ai_preview=True, no_ai=False):
        self.controller, self.camera, self.config = controller,camera,config
        self.ai_preview, self.no_ai = ai_preview,no_ai
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._engine = None
        self.error = ""
        self._thread = threading.Thread(target=self._run,name="nova-perception",daemon=True)

    @property
    def status(self):
        if self.no_ai:
            return "AI OFF"
        return self._engine.status if self._engine else "Starting perception"

    def start(self):
        self._thread.start()

    def latest(self):
        with self._lock:
            return self._latest

    def _run(self):
        from .vision import VisionEngine
        engine = self._engine = VisionEngine(self.config)
        last_sequence,last_epoch = -1,-1
        while not self._stop.is_set():
            packet = self.camera.latest()
            epoch = self.controller.epoch
            if packet is None or (packet.sequence==last_sequence and epoch==last_epoch):
                self._stop.wait(.008)
                continue
            if epoch!=last_epoch:
                engine.reset()
            last_sequence,last_epoch = packet.sequence,epoch
            mode = self.controller.mode
            if time.monotonic()-packet.received_at > self.controller.frame_timeout:
                self._stop.wait(.01)
                continue
            try:
                state = self.controller.output()
                engine.set_head_enabled(state.armed and mode=="head")
                if mode in ("follow","head") and not state.armed and not self.controller.arm_pending:
                    engine.release_target()
                visual_mode = mode
                if mode=="perform":
                    visual_mode="present"
                if mode in ("observe","manual"):
                    visual_mode = "recognize" if self.ai_preview else "observe"
                if self.no_ai and visual_mode in ("recognize","present","follow","head"):
                    visual_mode = "observe"
                started = time.monotonic()
                result = engine.process(packet.frame,visual_mode)
                completed = time.monotonic()
                # Presentation is composed by the main loop using THESE source
                # timestamps. Gesture playback must never renew observation age.
                if mode in VISION_MODES and mode not in ("present","perform"):
                    self.controller.submit(MotionIntent(epoch,packet.received_at,completed,
                        result.left_mm_s,result.right_mm_s,result.target_visible,result.reason,
                        result.pan_deg,result.tilt_deg,result.blocked))
                processed = PerceptionPacket(epoch,packet.sequence,packet.received_at,completed,
                                             result,(completed-started)*1000,packet.frame.copy())
                with self._lock:
                    self._latest = processed
                self.error = ""
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                if epoch==self.controller.epoch:
                    self.controller.stop("PERCEPTION ERROR: "+self.error)
                self._stop.wait(.3)

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(2)


class PresentationCoordinator:
    """Explicitly selected expressions, with opt-in bounded wheel scripts."""
    def __init__(self,controller,speech=None):
        self.controller,self.speech=controller,speech
        self.player,self.reactor=GesturePlayer(),PresentationReactor()
        self.pan,self.tilt=0.,0.
        self.left,self.right=0.,0.
        self.label,self.gesture="동작을 선택해 주세요",""
        self.phrase="아래에서 동작을 고르고 ▶ 시작을 눌러 주세요."
        self.selected_gesture=None
        self.gesture_progress=0.
        self.stage="대기"
        self._epoch=-1
        self._last_sequence=-1
        self._was_armed=False
        self._manual_until=0.
        self.event_text=""
        self._event_until=0.
        self._event_sequence=-1

    def cancel(self,clear_selection=True):
        self.player.cancel()
        self.left=self.right=0.
        self.label,self.gesture="동작 정지",""
        self.gesture_progress=0.
        self.stage="정지"
        if clear_selection:
            self.selected_gesture=None
        if self.speech:
            self.speech.cancel()

    def _start(self,name,now,drive=False,manual=False):
        previous=self.player.sample(now) if self.player.active else None
        if previous is not None:
            self.pan,self.tilt=previous.pan_deg,previous.tilt_deg
            self.left=getattr(previous,"left_mm_s",0.)
            self.right=getattr(previous,"right_mm_s",0.)
        if drive:
            from .performance import PerformancePlayer
            player=PerformancePlayer()
            player.start(name,now,pan=self.pan,tilt=self.tilt,left=self.left,right=self.right)
        else:
            player=GesturePlayer()
            player.start(name,now,pan=self.pan,tilt=self.tilt)
            self.left=self.right=0.
        self.player=player
        self.gesture=self.selected_gesture=name
        self.gesture_progress=0.
        self.stage="바퀴+목 시연" if drive else "목 표현"
        self.phrase=PHRASES[name]
        if manual:
            self._manual_until=now+12
        if self.speech:
            self.speech.cancel()
            self.speech.say(self.phrase)

    def request(self,name,now=None):
        from .expressions import GESTURE_NAMES,GESTURE_LABELS
        if name not in GESTURE_NAMES:
            raise ValueError(f"Unknown gesture: {name}")
        now=time.monotonic() if now is None else now
        if self._epoch!=self.controller.epoch:
            self.update(None,now)
        state=self.controller.output(now)
        if state.mode not in ("present","perform"):
            self.phrase="표현 쇼에서 동작을 고를 수 있어요."
            return False
        self.selected_gesture=name
        if not state.armed:
            self.label="선택: "+GESTURE_LABELS[name]
            self.phrase="▶ 시작(SPACE)을 누르면 바로 움직여요."
            self.stage="선택 완료 · ▶ 시작 대기"
            return False
        self._start(name,now,drive=state.mode=="perform",manual=True)
        return True

    def update(self,packet,now=None):
        now=time.monotonic() if now is None else now
        epoch=self.controller.epoch
        if epoch!=self._epoch:
            self.cancel()
            self._epoch,self._last_sequence=epoch,-1
            self.pan=self.tilt=0.
            self._was_armed=False
            self.event_text=""
            self._event_until=0.
            self._event_sequence=-1
        mode=self.controller.mode
        if mode not in ("present","perform"):
            self._was_armed=False
            return
        if packet is None or packet.epoch!=epoch:
            state=self.controller.output(now)
            if not state.armed and self._was_armed:
                self.cancel()
                self._was_armed=False
            return
        source=packet.result
        if packet.sequence!=self._event_sequence:
            self._event_sequence=packet.sequence
            labels={"hand_up":"손들기 → 끄덕임", "wave":"손 흔들기 → 인사", "person_entered":"사람 등장", "both_hands_up":"양손 들기 → 꾸벅"}
            found=[labels[event] for event in source.events if event in labels]
            if found:
                self.event_text=" · ".join(found)
                self._event_until=now+3
        if now>self._event_until:
            self.event_text=""
        # Preserve actual source observation times even during a wheel script.
        self.controller.submit(MotionIntent(epoch,packet.frame_at,packet.completed_at,
                         self.left if mode=="perform" else 0,
                         self.right if mode=="perform" else 0,
                         True,source.reason,self.pan,self.tilt))
        self.controller.finish_preparation(now)
        state=self.controller.output(now)
        if not state.armed:
            if self._was_armed or self.player.active:
                self.cancel()
            self._was_armed=False
            return
        if not self._was_armed:
            self.pan=self.tilt=self.left=self.right=0.
            # An activation is not a greeting request. Keep the user's choice.
            if self.selected_gesture:
                self._start(self.selected_gesture,now,drive=mode=="perform",manual=True)
            else:
                self.label="준비 완료 · 동작 버튼을 눌러 주세요"
                self.stage="활성 · 선택 대기"
                self._manual_until=now+1
        self._was_armed=True
        if packet.sequence!=self._last_sequence:
            self._last_sequence=packet.sequence
            if not self.player.active and now>=self._manual_until:
                name=self.reactor.react(tuple(source.events),now)
                if name:
                    # Camera events can move the neck, never start wheel motion.
                    self._start(name,now,drive=False)
        sample=self.player.sample(now)
        if sample is not None:
            self.pan,self.tilt=sample.pan_deg,sample.tilt_deg
            self.left=getattr(sample,"left_mm_s",0.) if mode=="perform" else 0.
            self.right=getattr(sample,"right_mm_s",0.) if mode=="perform" else 0.
            self.label,self.gesture=sample.label,sample.name
            self.gesture_progress=sample.progress
            self.stage=getattr(sample,"stage",self.stage)
            if sample.finished:
                self.left=self.right=0.
                self.label+=" · 완료"
                self.stage="완료 · 다음 동작 선택"
        self.controller.submit(MotionIntent(epoch,packet.frame_at,packet.completed_at,
                             self.left,self.right,True,source.reason,self.pan,self.tilt))


class ControlActions:
    """Operator actions from keys and dashboard clicks.

    Every mode change disarms through SafetyController.set_mode. A gesture
    click may switch into the show mode and select the gesture, but motion
    still needs an explicit start (SPACE / ▶) while disarmed.
    """

    def __init__(self, controller, presentation, *, live, wheels=False, camera=None):
        self.controller, self.presentation = controller, presentation
        self.live = live
        self.wheels = bool(wheels)
        self.camera = camera
        self.faces = FaceDirector()

    @property
    def camera_on(self):
        return self.camera is None or bool(getattr(self.camera, "enabled", True))

    def _set_camera(self, on):
        if self.camera is None or on == self.camera_on:
            return
        self.camera.set_enabled(on)
        self.controller.set_camera(on)
        if on:
            self.presentation.phrase = "카메라를 켰어요."
        elif self.controller.mode in SHOW_MODES:
            self.presentation.phrase = "카메라를 껐어요. 표현 쇼는 그대로 할 수 있어요."
        else:
            self.presentation.phrase = "카메라를 껐어요. 따라가기와 인식은 카메라를 켜야 해요." 

    @property
    def show_mode(self):
        return "perform" if self.wheels else "present"

    def _set_mode(self, mode, now, keep=None):
        self.presentation.cancel()
        epoch = self.controller.set_mode(mode)
        if not self.live:
            # The offline demo has no neck to center.
            self.controller.pose_ready(epoch, now)
        if keep and mode in SHOW_MODES:
            self.presentation.request(keep, now)
        return epoch

    def handle(self, kind, value="", now=None):
        now = time.monotonic() if now is None else now
        if kind == "stop":
            self.controller.stop("STOPPED by operator; SPACE to restart")
            self.presentation.cancel()
        elif kind == "arm":
            self.controller.toggle(now)
            if not self.controller.output(now).armed and not self.controller.arm_pending:
                # A refused start keeps the chosen gesture for the next try.
                self.presentation.cancel(clear_selection=False)
        elif kind == "camera":
            self._set_camera({"on": True, "off": False}.get(value, not self.camera_on))
        elif kind == "mode":
            if value in SHOW_MODES:
                self.wheels = value == "perform"
            if value in CAMERA_MODES:
                self._set_camera(True)
            self._set_mode(value, now)
        elif kind == "show":
            if self.controller.mode not in SHOW_MODES:
                self._set_mode(self.show_mode, now)
        elif kind == "wheels":
            self.wheels = not self.wheels
            if self.controller.mode in SHOW_MODES:
                was_active = self.controller.output(now).armed or self.controller.arm_pending
                self._set_mode(self.show_mode, now, keep=self.presentation.selected_gesture)
                if was_active:
                    self.presentation.phrase = "바퀴 설정이 바뀌어 멈췄어요. ▶ 시작을 다시 눌러 주세요."
        elif kind == "gesture":
            if self.controller.mode not in SHOW_MODES:
                self._set_mode(self.show_mode, now)
            self.presentation.request(value, now)
        elif kind == "face":
            if value not in FACE_IDS:
                return False
            # Only the face changes: no motion, no mode change.
            self.faces.pick(value, now)
        else:
            return False
        return True


CALIBRATION_FILE = PROJECT_ROOT / "calibration.json"
PAN_TRIM_LIMIT = 45


def load_pan_trim(path=CALIBRATION_FILE) -> int:
    """Saved neck straight-ahead correction (degrees, + = robot's left); 0 if none."""
    try:
        value = int(json.loads(Path(path).read_text(encoding="utf-8")).get("pan_trim_deg", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0
    return max(-PAN_TRIM_LIMIT, min(PAN_TRIM_LIMIT, value))


def save_pan_trim(value: int, path=CALIBRATION_FILE) -> None:
    Path(path).write_text(json.dumps({"pan_trim_deg": int(value)}, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def _target_center(result, packet):
    """The followed person's centre as -1..1 image coordinates, if known."""
    if result is None or not result.target_visible or packet is None:
        return None
    image = packet.source_frame if packet.source_frame is not None else result.annotated
    if image is None:
        return None
    height, width = image.shape[:2]
    people = [d for d in result.detections if d.label == "person"]
    target = next((d for d in people if result.track_id is not None and d.track_id == result.track_id), None)
    if target is None and len(people) == 1:
        target = people[0]
    if target is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = target.bbox
    # Aim at the upper body (face height), not the box centre.
    return (x1 + x2) / width - 1, (y1 + (y2 - y1) * .3) / height * 2 - 1


def _face_inputs(out, presentation, controls, telemetry, result, packet, pan_deg, tilt_deg):
    playing = (out.armed and out.mode in SHOW_MODES and presentation.gesture
               and presentation.gesture_progress is not None and presentation.gesture_progress < 1)
    center = _target_center(result, packet)
    return FaceInputs(
        mode=out.mode, armed=out.armed or controls.controller.paused, fault=bool(telemetry and telemetry.error),
        camera_on=controls.camera_on,
        gesture=presentation.gesture if playing else "",
        gesture_progress=presentation.gesture_progress or 0.0,
        target_found=bool(result and result.target_visible),
        person_seen=bool(result and any(d.label == "person" for d in result.detections)),
        pan_deg=float(pan_deg or 0), tilt_deg=float(tilt_deg or 0),
        target_x=center[0] if center else None, target_y=center[1] if center else None,
        temp_c=telemetry.temperature_c if telemetry else None,
        humidity_pct=telemetry.humidity_pct if telemetry else None)


def _detection_phrase(detections):
    names={"person":"사람","cup":"컵","bottle":"병","book":"책","cell phone":"휴대폰",
           "chair":"의자","laptop":"노트북","dog":"강아지","cat":"고양이"}
    counts={}
    for detection in detections:
        label=names.get(detection.label,detection.label)
        unit="명" if detection.label=="person" else ("마리" if detection.label in ("dog","cat","bird") else "개")
        counts[(label,unit)]=counts.get((label,unit),0)+1
    if not counts:
        return "지금 화면에서 인식한 물체가 없습니다."
    return "인식한 대상은 "+", ".join(f"{label} {count}{unit}" for (label,unit),count in list(counts.items())[:4])+"입니다."


def run(args):
    import cv2
    import numpy as np
    from .dashboard import Dashboard
    from .vision import VisionConfig

    controller = SafetyController(args.max_speed,drive_accel_mm_s2=BODY_ACCEL_MM_S2,
                                  drive_decel_mm_s2=BODY_DECEL_MM_S2,head_smoothing_s=HEAD_SMOOTHING_S,
                                  keep_following=True)
    drive_speed = getattr(args,"drive_speed",None)
    drive_speed = args.max_speed if drive_speed is None else min(drive_speed,args.max_speed)
    config = VisionConfig(max_speed_mm_s=drive_speed,yolo_model=args.model,device=args.device,
                target_class=args.target_class,target_area_ratio=args.target_area,marker_id=args.marker_id,
                line_polarity=args.line_polarity,detection_confidence=args.conf,image_size=args.imgsz,
                pose_model=args.pose_model,enable_pose=args.gestures)
    camera = LatestCamera(args.robot,None if args.flip==2 else args.flip) if args.connect else DemoCamera(args.image)
    sender = CommandWorker(controller,RobotHTTP(args.robot),check_delivery=True) if args.connect else None
    pan_trim = load_pan_trim()
    if sender:
        sender.set_trim(pan_trim)
    inference = PerceptionWorker(controller,camera,config,ai_preview=bool(args.connect or args.image),no_ai=args.no_ai)
    recorder = Recorder(args.record)
    speech = SpeechWorker(args.speech)
    presentation = PresentationCoordinator(controller,speech)
    controls = ControlActions(controller,presentation,live=args.connect,wheels=args.mode=="perform",camera=camera)
    top_speed = drive_speed
    speed_levels = {name:(top_speed if value is None else min(value,top_speed)) for name,value in SPEED_LEVELS}
    speed_level = "fast"
    camera_off_result = None
    camera_off_sequence = 0
    dashboard = Dashboard()
    actions = deque(maxlen=64)
    initial_epoch = controller.set_mode(args.mode)
    presentation.update(None,time.monotonic())
    if args.gesture:
        presentation.request(args.gesture)
    if not args.connect:
        controller.pose_ready(initial_epoch,time.monotonic())
    window = "NOVA · ESP32-CAM"
    start=time.monotonic()
    demo_armed_once=False
    last_print=0.
    last_render=None
    orientation=args.flip
    stop=False
    seen_epoch=-1
    seen_camera_sequence=-1
    previous_camera_time=None
    observed_fps=0.
    print("LIVE ESP32-CAM / DISARMED" if args.connect else "DEMO / NO ROBOT NETWORK")
    print("Click a gesture card, then the big START button (or SPACE). X stops, Q quits.")
    print("Keys: G greet N nod Y shake C curious L scan E dance U surprise B bow H center 9 show")
    print("Modes: 7 neck show | 8 wheels+neck show | 3 follow | 5 head track | 6 recognize | 0-2,4 advanced")
    print("K camera on/off (the show works without it)")
    try:
        if not args.headless:
            cv2.namedWindow(window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window,1200,800)
            def mouse(event,x,y,flags,unused):
                if event==cv2.EVENT_LBUTTONUP:
                    action=dashboard.hit(x,y)
                    if action:
                        actions.append(action)
            cv2.setMouseCallback(window,mouse)
        camera.start()
        inference.start()
        if sender:
            sender.start()
        while not stop:
            packet=camera.latest()
            now=time.monotonic()
            if packet:
                controller.note_frame(packet.received_at)
                if packet.sequence!=seen_camera_sequence:
                    if previous_camera_time is not None and packet.received_at>previous_camera_time:
                        instant=1/(packet.received_at-previous_camera_time)
                        observed_fps=instant if not observed_fps else .8*observed_fps+.2*instant
                    previous_camera_time=packet.received_at
                    seen_camera_sequence=packet.sequence
            if not args.connect:
                controller.note_link(Telemetry(0,0,presentation.pan,presentation.tilt,None,None,0),now)
                if controller.can_center(controller.epoch):
                    controller.pose_ready(controller.epoch,now)
            processed=inference.latest()
            current=processed if processed and processed.epoch==controller.epoch else None
            if not controls.camera_on:
                current=None
                if controller.mode in SHOW_MODES:
                    # No camera: the show is driven by this loop's own clock.
                    if camera_off_result is None:
                        from .vision import VisionResult
                        camera_off_result=VisionResult(reason="Camera off")
                    camera_off_sequence+=1
                    current=PerceptionPacket(controller.epoch,-camera_off_sequence,now,now,camera_off_result,0.)
            presentation.update(current,now)
            if args.headless and not demo_armed_once and args.mode in VISION_MODES:
                if args.mode in ("present","perform"):
                    if not controller.arm_pending:
                        controller.arm(now)
                    demo_armed_once=controller.output(now).armed
                else:
                    demo_armed_once=controller.arm(now)
            controller.finish_preparation(now)
            out=controller.output(now)
            if out.epoch!=seen_epoch:
                seen_epoch=out.epoch
                print("Mode:",out.mode,"(starts disarmed)")
            result=current.result if current else None
            reason=result.reason if result else "Waiting for a camera frame / inference"
            frame=packet.frame.copy() if packet else np.zeros((240,320,3),np.uint8)
            camera_age=now-packet.received_at if packet else None
            perception_age=now-current.frame_at if current else None
            display_age=camera_age
            using_processed=False
            # 200ms was too short for first MPS inference: show the actual
            # processed image with its age up to 800ms, then fall back to live.
            if current and result.annotated is not None and 0<=perception_age<=.8:
                frame=(current.source_frame if current.source_frame is not None else result.annotated).copy()
                display_age=perception_age
                using_processed=True
            detections=list(result.detections) if result else []
            telemetry=controller.telemetry
            state={"mode":out.mode,"armed":out.armed,"reason":out.reason,
                "model_status":inference.status,"model_error":inference.error,
                "warning":(result.warning if result else "") or camera.error or (sender.error if sender else ""),
                "device":args.device,"confidence":config.detection_confidence,
                "detections":[asdict(d) for d in detections] if using_processed else [],
                "inference_ms":current.elapsed_ms if current else None,
                "camera_age":camera_age,"display_age":display_age,
                "gesture":presentation.gesture,"label":presentation.label,"phrase":presentation.phrase,
                "selected_gesture":presentation.selected_gesture,
                "gesture_progress":presentation.gesture_progress,"stage":presentation.stage,
                "motion_reason":reason,"track_id":result.track_id if result else None,
                "area_ratio":result.area_ratio if result else None,
                "event":presentation.event_text,
                "pan_deg":presentation.pan if out.mode in ("present","perform") else (out.pan_deg or 0),
                "tilt_deg":presentation.tilt if out.mode in ("present","perform") else (out.tilt_deg or 0),
                "telemetry":asdict(telemetry) if telemetry else None,"speech":speech.enabled,
                "recording":args.record is not None,"fps":observed_fps,
                "live":args.connect,"arm_pending":controller.arm_pending,
                "left_mm_s":out.left_mm_s,"right_mm_s":out.right_mm_s,
                "wheels_pref":controls.wheels,"camera_on":controls.camera_on,
                "target_visible":result.target_visible if result else False,
                "target_area":config.target_area_ratio,
                "speed_level":speed_level,"speed_levels":speed_levels,"drive_speed":drive_speed,
                "camera_ok":camera_age is not None and 0<=camera_age<=controller.frame_timeout,
                "link_ok":controller.link_ok(now),"search_for":controller.searching(now),"pan_trim":pan_trim,
                "paused":controller.paused,
                "delivery":sender.delivery_ok if sender else None}
            face_inputs=_face_inputs(out,presentation,controls,telemetry,result,current,
                                     state["pan_deg"],state["tilt_deg"])
            state["face"]=controls.faces.face(face_inputs,now)
            state["face_manual"]=controls.faces.manual
            if sender:
                sender.set_face(FACE_IDS[state["face"]],*face_look(face_inputs))
            recording_frame=(result.annotated if current and using_processed
                             and result.annotated is not None else frame)
            recorder.write(recording_frame,out,telemetry,now-start,camera_age,reason,perception_age,display_age)
            if args.headless:
                if now-last_print>.5:
                    print(json.dumps({"mode":out.mode,"armed":out.armed,"left_mm_s":out.left_mm_s,
                        "right_mm_s":out.right_mm_s,"reason":out.reason,"vision":reason,
                        "detections":len(detections),"model_status":inference.status},ensure_ascii=False))
                    last_print=now
                if args.screenshot:
                    last_render=dashboard.render(frame,state)
                time.sleep(.02)
            else:
                last_render=dashboard.render(frame,state)
                cv2.imshow(window,last_render)
                key=cv2.waitKey(1)&0xff
                if ord("A")<=key<=ord("Z"):
                    key+=32
                if key in (27,ord("q")):
                    stop=True
                elif key==ord(" "):
                    actions.append(("arm",""))
                elif key==ord("x"):
                    actions.append(("stop",""))
                elif ord("0")<=key<=ord("8"):
                    actions.append(("mode",MODES[key-ord("0")]))
                elif chr(key) in GESTURE_KEYS:
                    actions.append(("gesture",GESTURE_KEYS[chr(key)]))
                elif key==ord("t"):
                    actions.append(("speech",""))
                elif key==ord("k"):
                    actions.append(("camera",""))
                elif key==ord("v"):
                    actions.append(("flip",""))
                elif key==ord("o"):
                    actions.append(("announce",""))
                elif key in (ord("["),ord("]")):
                    actions.append(("conf","down" if key==ord("[") else "up"))
                elif key==ord("p"):
                    actions.append(("snapshot",""))
                elif key in (ord("w"),ord("a"),ord("s"),ord("d")):
                    v=drive_speed
                    left,right={ord("w"):(v,v),ord("a"):(-v*.5,v*.5),ord("s"):(-v,-v),ord("d"):(v*.5,-v*.5)}[key]
                    controller.manual(left,right)
            while actions:
                kind,value=actions.popleft()
                if kind in ("stop","arm","mode","show","wheels","gesture","camera","face"):
                    controls.handle(kind,value)
                elif kind=="speed" and value in speed_levels:
                    speed_level=value
                    drive_speed=speed_levels[value]
                    config.max_speed_mm_s=drive_speed
                    presentation.phrase=f"속도를 {drive_speed:.0f}mm/s로 바꿨어요."
                elif kind=="quit":
                    stop=True
                elif kind=="trim" and value in ("left","right","left5","right5","reset"):
                    # + = robot's left = the image's left, so the left button moves the view left.
                    step=(5 if value.endswith("5") else 1)*(1 if value.startswith("left") else -1)
                    pan_trim=0 if value=="reset" else max(-PAN_TRIM_LIMIT,min(PAN_TRIM_LIMIT,pan_trim+step))
                    try:
                        save_pan_trim(pan_trim)
                    except OSError as exc:
                        presentation.phrase=f"목 정면 저장 실패: {exc}"
                    else:
                        side="가운데" if pan_trim==0 else f"{'왼쪽' if pan_trim>0 else '오른쪽'}으로 {abs(pan_trim)}°"
                        presentation.phrase=f"목 정면을 맞췄어요: {side}"
                    if sender:
                        sender.set_trim(pan_trim)
                elif kind=="speech":
                    speech.toggle()
                elif kind=="flip" and args.connect:
                    orientation={-1:2,2:0,0:1,1:-1}[orientation]
                    presentation.cancel()
                    controller.set_mode(controller.mode)
                    camera.set_flip(None if orientation==2 else orientation)
                    presentation.phrase=f"영상 방향 변경: --flip {orientation}"
                elif kind=="announce":
                    presentation.phrase=_detection_phrase(detections)
                    room=climate.phrase(telemetry.temperature_c,telemetry.humidity_pct) if telemetry else ""
                    if room:
                        presentation.phrase=f"{presentation.phrase} {room}"
                    speech.say(presentation.phrase)
                elif kind=="conf":
                    config.detection_confidence=round(max(.1,min(.8,config.detection_confidence+(-.05 if value=="down" else .05))),2)
                elif kind=="snapshot":
                    destination=Path("captures")/time.strftime("NOVA-%Y%m%d-%H%M%S.png")
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    cv2.imwrite(str(destination),last_render if last_render is not None else frame)
                    presentation.phrase=f"화면 저장: {destination}"
            if args.seconds>0 and time.monotonic()-start>=args.seconds:
                break
        return 0
    finally:
        controller.stop("SHUTDOWN")
        presentation.cancel()
        if sender:
            sender.close()
        inference.close()
        camera.close()
        speech.close()
        recorder.close()
        if args.screenshot and last_render is not None:
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(args.screenshot),last_render)
        if not args.headless:
            cv2.destroyAllWindows()
