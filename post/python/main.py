# ============================================================
# Posture Monitor - Arduino UNO Q / App Lab (Linux side)
#
# Every analysed frame (about 1 per second on UNO Q):
#   webcam frame -> YOLOv8n-pose (OpenCV DNN) -> 17 keypoints
#   + VL53L0X distance from the MCU (Bridge "get_distance")
#   -> posture.py: calibration (first CONFIG.calibration_duration s), rules,
#      hysteresis, 5 s alert
#   -> traffic-light LEDs on the MCU (Bridge "set_led_level")
#   -> one CSV row (and, if SAVE_ANNOTATED_IMAGE, a marked-up JPG)
#   -> visitor_screen.py: the same state on phones/laptops (WebUI brick, optional)
#
# This file only talks to hardware and files. All judgment lives in
# posture.py, which is tested on a PC by tests/test_posture.py.
#
# Required model file: /app/data/yolov8n-pose.onnx, exported in Colab with
#   YOLO('yolov8n-pose.pt').export(format='onnx', imgsz=416,
#                                  opset=12, dynamic=False, simplify=False)
# Expected raw output: [1, 56, N] or [1, N, 56]
#   = 4 box values + 1 person confidence + 17 keypoints x (x, y, confidence)
# ============================================================

from __future__ import annotations

import atexit
import csv
import shutil
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from arduino.app_utils import App, Bridge

import posture as P

try:
    from camera_motion import CameraMotion
except ImportError as _error:              # camera_motion.py not copied to the board
    print("[CAMERA MOVE] camera_motion.py가 없어 카메라 움직임 보정을 끕니다:", _error)
    CameraMotion = None

try:
    from laser_tracker import LaserGeometry, LaserTracker
except ImportError as _error:              # laser_tracker.py not copied to the board
    print("[LASER] laser_tracker.py가 없어 레이저를 고정형(정면)으로 씁니다:", _error)
    LaserGeometry = LaserTracker = None

try:
    from visitor_screen import VisitorScreen
except ImportError as _error:              # visitor_screen.py not copied to the board
    print("[SCREEN] visitor_screen.py가 없어 관람객 화면을 끕니다:", _error)
    VisitorScreen = None

# main.py and posture.py must be replaced together. Stop with a clear message
# instead of a TypeError deep in the settings when only one of them was copied.
EXPECTED_RULES_VERSION = "2026-11-29k"
if getattr(P, "RULES_VERSION", None) != EXPECTED_RULES_VERSION:
    raise SystemExit(
        f"[VERSION] posture.py 버전이 맞지 않습니다: {getattr(P, 'RULES_VERSION', '?')} "
        f"(필요: {EXPECTED_RULES_VERSION}). main.py와 posture.py를 같은 때 받은 파일로 함께 바꿔 주세요.")


# ============================================================
# 1. Settings
# ============================================================

# Judgment limits. Defaults and reasons: posture.Config and README.
CONFIG = P.Config(
    alert_enabled=True,          # False on the "alert off" baseline days
    bad_posture_hold_sec=5.0,
    use_distance=True,
    hysteresis_relax=0.75,       # 1.0 turns hysteresis off
    tolerance=1.12,              # how forgiving: 1.0 strict, 1.12 team choice for the 11-29 measurements (was 1.15), 1.4 max tested
    distance_invariant=True,     # chair nearer/farther is not a posture; False = old rules (decision A)
    calibration_duration=5.0,    # upright baseline 5 s (team, 11-29; 5 s measured as accurate as 10 s)
    min_calibration_samples=5,   # 5 s at ~1.2 frames/s is about 6 frames
    recalibrate_after_absent_sec=6.0,  # seat empty 6 s -> next person gets a fresh calibration
)

CAMERA_INDEX: Optional[int] = None   # force a /dev/videoN number; None = search
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_REQUEST_FPS = 30

MODEL_INPUT_SIZE = 416               # must match the exported ONNX
MODEL_PATH = Path("/app/data/yolov8n-pose.onnx")
PERSON_CONF_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.45
CPU_THREADS = 2

MIN_FRAME_INTERVAL = 0.5             # do not analyse faster than this (s)
DISTANCE_MIN_MM = 30                 # VL53L0X readings outside are ignored
DISTANCE_MAX_MM = 2000

# Undo a camera that was bumped/rotated after calibration (background match).
COMPENSATE_CAMERA_MOTION = True
CAMERA_MOTION_MIN_ROLL_DEG = 0.5     # smaller rotations are left alone (noise)
CAMERA_MOTION_MIN_SHIFT_PX = 4.0
CAMERA_MOTION_WARN_ROLL_DEG = 8.0    # beyond this, ask for a fresh calibration
# Guided test: after calibration the console tells the person which posture
# to hold, and the CSV gets the answer in `guide_label`. tools/evaluate.py
# then scores the recording with no hand-written trial sheet.
GUIDED_TEST = False
GUIDED_SET = "basic"           # "basic" = ① 기본 17단계, "edge" = ② 경계·이상 시험
# (expected, seconds, what to do). expected "" = moving between steps, not scored.
GUIDED_SEQUENCES = {}
GUIDED_SEQUENCES["basic"] = [
    ("GOOD", 10, "바르게 앉기"),
    ("TURTLE", 12, "거북목: 등은 그대로, 목만 앞으로 내밀기"),
    ("GOOD", 10, "바르게 앉기"),
    ("TURTLE", 12, "고개 숙이기: 화면 아래쪽 보기"),
    ("GOOD", 10, "바르게 앉기"),
    ("FORWARD", 12, "상체 전체를 앞으로 숙이기"),
    ("GOOD", 10, "바르게 앉기"),
    ("SIDE", 12, "몸을 한쪽으로 기울이기"),
    ("GOOD", 10, "바르게 앉기"),
    ("SIDE", 12, "얼굴은 화면을 그대로 보고(옆으로 돌리지 말고) 귀만 한쪽 어깨 쪽으로 기울이기"),
    ("GOOD", 10, "바르게 앉기"),
    ("GOOD", 10, "고개만 옆으로 돌려 옆 사람 보기 (경고가 없어야 정상)"),
    ("GOOD", 10, "바르게 앉기"),
    ("GOOD", 10, "두 팔을 머리 위로 쭉 펴기 (기지개, 경고가 없어야 정상)"),
    ("GOOD", 10, "한 팔만 높이 들기 (손들기, 경고가 없어야 정상)"),
    ("GOOD", 10, "한 손으로 얼굴을 가리기 (경고가 없어야 정상)"),
    ("GOOD", 10, "바르게 앉기"),
]
GUIDED_SEQUENCES["edge"] = [   # needs a second person for the passer-by, camera and light steps
    ("GOOD", 10, "바르게 앉기"),
    ("", 8, "의자를 한 뼘(약 20cm) 앞으로 당기기"),
    ("GOOD", 15, "당긴 자리에서 바르게 앉기 (경고가 없어야 정상)"),
    ("", 8, "의자를 원래 자리보다 한 뼘 뒤로 밀기"),
    ("GOOD", 15, "민 자리에서 바르게 앉기 (경고가 없어야 정상)"),
    ("", 8, "의자를 원래 자리로"),
    ("GOOD", 15, "바르게 앉기 - 다른 사람이 뒤로 천천히 지나가기 (경고가 없어야 정상)"),
    ("", 8, "안경 쓰기 (평소 안경을 쓰면 벗기)"),
    ("GOOD", 12, "안경 상태로 바르게 앉기 (경고가 없어야 정상)"),
    ("TURTLE", 12, "안경 상태로 거북목: 등은 그대로, 목만 앞으로 내밀기"),
    ("", 8, "안경을 원래대로 하고 바르게 앉기"),
    ("GOOD", 15, "바르게 앉기 - 다른 사람이 웹캠을 손가락으로 살짝 건드리기 (경고가 없어야 정상)"),
    ("", 8, "다른 사람이 방 불을 끄거나 어둡게 하기"),
    ("GOOD", 12, "어두운 상태로 바르게 앉기 (경고가 없어야 정상)"),
    ("TURTLE", 12, "어두운 상태로 거북목: 등은 그대로, 목만 앞으로 내밀기"),
    ("", 8, "불 다시 켜기"),
    ("GOOD", 10, "바르게 앉기"),
]
GUIDED_SEQUENCE = GUIDED_SEQUENCES[GUIDED_SET]
GUIDED_SETTLE_SEC = 2.0        # first seconds of each step are not scored (still moving)
GUIDED_WARN_AHEAD_SEC = 3.0    # announce the next posture this many seconds early

# Tracking laser: VL53L0X on a pan servo at the side of the monitor (sketch v6).
# These numbers are only the starting guess and the 3D drawing: the aim is
# learned from where the laser actually finds the head (laser_tracker.py).
# "side" is seen by the person sitting in the chair.
LASER_TRACKING = True                # False = old fixed sensor next to the camera
LASER = None if LaserGeometry is None else LaserGeometry(
    side="right",                    # monitor side the sensor is on: "right" or "left" (seated view)
    offset_mm=300.0,                 # camera -> sensor, sideways
    forward_mm=0.0,                  # sensor in front (+) / behind (-) the camera
    mount_inward_deg=45.0,           # servo at 90 deg points this far toward the chair (12-03: head at ~70 deg)
    servo_direction=1,               # flip to -1 if the beam turns the wrong way (see README)
    camera_hfov_deg=70.0,            # webcam horizontal field of view (spec sheet)
)

VISITOR_SCREEN = True                # phones/laptops on the same Wi-Fi: http://<board IP>:7000 (needs the WebUI brick + assets/)
BRIDGE_TIMEOUT_SEC = 2.0             # one MCU call may take this long at most (the library default is 10 s)

SAVE_ANNOTATED_IMAGE = False         # True = save a marked-up frame (posture_yolo_latest.jpg) every second for checking
IMAGE_SAVE_INTERVAL = 1.0
LOG_INTERVAL = 2.0
HEALTH_INTERVAL = 60.0               # one summary line for long runs (also to a file)
MAX_CAMERA_FAILURES = 3

# The board clock runs in UTC. Everything people compare by eye (CSV times,
# file names, health log) is written in Korean time so it matches a phone.
KST = timezone(timedelta(hours=9), "KST")


def now_kst() -> datetime:
    return datetime.now(KST)


CAMERA_RETRY_SEC = 3.0          # webcam not available: try again this often (never quit)
DATA_DIR = Path("/app/data")
RUN_STARTED = now_kst().strftime("%Y%m%d_%H%M%S")
CSV_PATH = DATA_DIR / f"posture_yolo_2d_{RUN_STARTED}.csv"   # new file per run
IMAGE_PATH = DATA_DIR / "posture_yolo_latest.jpg"
HEALTH_PATH = DATA_DIR / f"health_{RUN_STARTED}.log"

# Failure policy (exhibition rules): never stop, never hide.
#  * every failure is counted, printed, and written to the CSV
#    (status CAMERA_ERROR / ANALYSIS_ERROR, distance_status, led_sent);
#  * no retry inside a frame - a Bridge timeout can take seconds, so the next
#    frame (about 1 s later) is the retry;
#  * no silent "except: pass".
failures = {"camera": 0, "analysis": 0, "distance": 0, "led": 0, "csv": 0, "screen": 0, "loop": 0}


def report_failure(kind: str, where: str, error: BaseException) -> None:
    """Count a failure; print the first one with its traceback, then every 20th."""
    failures[kind] += 1
    n = failures[kind]
    if n == 1 or n % 20 == 0:
        print(f"[{where}] ({n}회)", type(error).__name__, str(error)[:160])
        if n == 1 and kind in ("loop", "screen", "analysis"):
            traceback.print_exc()

NUM_KEYPOINTS = 17
EXPECTED_OUTPUT_CHANNELS = 5 + NUM_KEYPOINTS * 3  # 56


# ============================================================
# 2. Model
# ============================================================

DATA_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
    raise FileNotFoundError(
        f"YOLOv8 pose ONNX 모델을 찾을 수 없습니다: {MODEL_PATH}\n"
        "Google Colab에서 yolov8n-pose.onnx를 export한 뒤 /app/data/ 폴더에 넣어주세요."
    )

print("[MODEL] ONNX 로드:", MODEL_PATH)
net: Any = cv2.dnn.readNetFromONNX(str(MODEL_PATH))
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
try:
    cv2.setNumThreads(CPU_THREADS)
except Exception as error:
    print("[MODEL] 스레드 수 설정 실패(기본값 사용):", type(error).__name__, error)
print("[MODEL] YOLOv8n-Pose ONNX 로드 성공")


def letterbox(image: np.ndarray, new_size: int = MODEL_INPUT_SIZE,
              color: tuple[int, int, int] = (114, 114, 114)) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio; return image, scale, left pad, top pad."""
    height, width = image.shape[:2]
    scale = min(new_size / width, new_size / height)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = (new_size - new_w) // 2, (new_size - new_h) // 2
    padded = cv2.copyMakeBorder(resized, top, new_size - new_h - top, left,
                                new_size - new_w - left, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def normalize_output(raw_output: Any) -> np.ndarray:
    """YOLOv8 pose output -> [N, 56]."""
    if isinstance(raw_output, (tuple, list)):
        if not raw_output:
            raise RuntimeError("ONNX 모델 출력이 비어 있습니다.")
        raw_output = raw_output[0]
    prediction = np.squeeze(np.asarray(raw_output))
    if prediction.ndim != 2:
        raise RuntimeError(f"예상하지 못한 ONNX 출력 차원: {prediction.shape}")
    if prediction.shape[0] == EXPECTED_OUTPUT_CHANNELS:
        prediction = prediction.T
    elif prediction.shape[1] != EXPECTED_OUTPUT_CHANNELS:
        raise RuntimeError(
            f"YOLOv8-pose ONNX 출력 채널이 56이 아닙니다 (shape={prediction.shape}). "
            "nms=False, COCO-17 pose 모델로 다시 export했는지 확인하세요."
        )
    return prediction.astype(np.float32, copy=False)


def infer_pose(frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]], float]:
    """The person at the desk (posture.choose_person): 17x3 keypoints in frame
    pixels, box, score."""
    padded, scale, pad_left, pad_top = letterbox(frame)
    blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0,
                                 size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                                 mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    predictions = normalize_output(net.forward())

    frame_h, frame_w = frame.shape[:2]
    # ~3,500 candidate rows per frame at 416 px; look only at the confident ones
    # (same result as checking every row, a few times faster on the board's CPU).
    person_scores = predictions[:, 4]
    confident = np.flatnonzero(np.isfinite(person_scores) & (person_scores >= PERSON_CONF_THRESHOLD))
    boxes: list[list[int]] = []
    corner_boxes: list[tuple[int, int, int, int]] = []
    scores: list[float] = []
    candidates: list[np.ndarray] = []
    for row in predictions[confident]:
        score = float(row[4])
        if not np.isfinite(score) or score < PERSON_CONF_THRESHOLD:
            continue
        cx, cy, bw, bh = (float(v) for v in row[:4])     # centre-x, centre-y, w, h
        if not all(np.isfinite(v) for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            continue
        x1 = int(np.clip(round((cx - bw / 2 - pad_left) / scale), 0, frame_w - 1))
        y1 = int(np.clip(round((cy - bh / 2 - pad_top) / scale), 0, frame_h - 1))
        x2 = int(np.clip(round((cx + bw / 2 - pad_left) / scale), 0, frame_w - 1))
        y2 = int(np.clip(round((cy + bh / 2 - pad_top) / scale), 0, frame_h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        keypoints = row[5:].reshape(NUM_KEYPOINTS, 3).copy()
        keypoints[:, 0] = (keypoints[:, 0] - pad_left) / scale
        keypoints[:, 1] = (keypoints[:, 1] - pad_top) / scale
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        corner_boxes.append((x1, y1, x2, y2))
        scores.append(score)
        candidates.append(keypoints)

    if not boxes:
        return None, None, 0.0
    kept = cv2.dnn.NMSBoxes(boxes, scores, PERSON_CONF_THRESHOLD, NMS_IOU_THRESHOLD)
    kept_indices = np.asarray(kept).reshape(-1).tolist() if len(kept) else []
    if not kept_indices:
        return None, None, 0.0
    global last_person_box
    kept_indices = [int(i) for i in kept_indices]
    choice = P.choose_person([corner_boxes[i] for i in kept_indices], last_person_box)
    best = kept_indices[choice]
    last_person_box = corner_boxes[best]
    keypoints = candidates[best]
    # Out-of-frame points stay out of range so posture.valid_point drops them.
    keypoints[:, 0] = np.clip(keypoints[:, 0], -1, frame_w)
    keypoints[:, 1] = np.clip(keypoints[:, 1], -1, frame_h)
    return keypoints, corner_boxes[best], scores[best]


# ============================================================
# 3. Camera
# ============================================================

def _camera_candidates() -> list[tuple[int, str]]:
    """/dev/videoN numbers to try, in order.

    Opened by number: some OpenCV builds refuse a path with V4L2 ("can't be
    used to capture by name"). A USB reconnect can change N, so the stable
    /dev/v4l/by-id name is tried first.
    """
    order: list[tuple[int, str]] = []

    def add(index: int, label: str) -> None:
        if index not in [i for i, _ in order]:
            order.append((index, label))

    by_id = Path("/dev/v4l/by-id")
    if by_id.exists():
        for link in sorted(by_id.glob("*video-index0")):
            try:
                add(int(link.resolve().name.replace("video", "")), link.name[:40])
            except (OSError, ValueError) as error:
                print("[CAMERA] by-id 이름 해석 실패:", link.name, error)
    if CAMERA_INDEX is not None:
        add(int(CAMERA_INDEX), "CAMERA_INDEX")
    for node in sorted(Path("/dev").glob("video*")):
        digits = node.name.replace("video", "")
        if digits.isdigit():
            add(int(digits), "scan")
    return order


def open_camera() -> Optional[Any]:
    devices = sorted(str(p) for p in Path("/dev").glob("video*"))
    print("[CAMERA] 보이는 장치:", devices if devices else "없음")
    for index, label in _camera_candidates():
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if cap.isOpened() and cap.read()[0]:
            print(f"[CAMERA] 열림: index {index}, V4L2 ({label})")
            break
        cap.release()
    else:
        print("[CAMERA] 연결 실패: 모든 장치 시도")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("[CAMERA] 설정:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cap


def camera_hint() -> str:
    """Why the webcam did not open. The board itself always shows two
    /dev/video nodes that are not cameras; a USB webcam adds a
    /dev/v4l/by-id entry (11-25..11-28 logs: four nodes, 'usb-Innomaker...')."""
    by_id = Path("/dev/v4l/by-id")
    if not by_id.exists() or not any(by_id.glob("*video-index0")):
        return ("USB 웹캠이 인식되지 않았습니다(/dev/v4l/by-id 없음). 웹캠 USB를 뽑았다 다시 꽂거나 "
                "허브의 다른 포트에 꽂으세요. 다시 꽂으면 자동으로 이어집니다.")
    return ("웹캠은 인식됐지만 열리지 않습니다. 다른 앱(기본 앱으로 이미 실행 중인 것 포함)이 "
            "웹캠을 쓰고 있을 수 있습니다. App Lab에서 실행 중인 앱을 모두 정지하세요.")


camera = open_camera()
if camera is None:
    # Do not quit: as the startup (default) app the webcam may still be
    # waking up, or another copy of the app may hold it. loop() retries.
    print(f"[CAMERA] 웹캠을 열 수 없습니다. {CAMERA_RETRY_SEC:.0f}초마다 다시 시도합니다. " + camera_hint())
last_camera_try = time.monotonic()
camera_open_failures = 0


# ============================================================
# 4. MCU (Bridge): distance in, LEDs out
# ============================================================

last_led_sent: Optional[int] = None
_bridge_timeout_ok = True


def bridge_call(name: str, *args: Any) -> Any:
    """Bridge.call with a short timeout: a stuck MCU then costs 2 s per frame,
    not 10. Older App Lab versions without the timeout argument get the plain call."""
    global _bridge_timeout_ok
    if _bridge_timeout_ok:
        try:
            return Bridge.call(name, *args, timeout=BRIDGE_TIMEOUT_SEC)
        except TypeError as error:
            if "timeout" not in str(error):
                raise
            _bridge_timeout_ok = False
            print("[BRIDGE] 이 App Lab 버전은 timeout 인자가 없어 기본 대기 시간을 씁니다.")
    return Bridge.call(name, *args)


def read_distance() -> tuple[Optional[float], str]:
    """Latest VL53L0X distance in mm and why it may be missing:
    'ok', 'out_of_range' (sensor sees nothing / too close), 'no_reply' (Bridge failed)."""
    try:
        value = float(bridge_call("get_distance"))
    except Exception as error:
        failures["distance"] += 1
        if failures["distance"] == 1 or failures["distance"] % 20 == 0:
            print(f"[BRIDGE ERROR] get_distance ({failures['distance']}회):",
                  type(error).__name__, str(error)[:120])
        return None, "no_reply"
    if not np.isfinite(value) or not DISTANCE_MIN_MM <= value <= DISTANCE_MAX_MM:
        return None, "out_of_range"
    return value, "ok"


laser = LaserTracker(LASER, DISTANCE_MIN_MM, DISTANCE_MAX_MM) if (LASER_TRACKING and LASER is not None) else None
_tracking_supported = True


def read_tracking() -> Optional[int]:
    """The MCU's packed (mode, servo angle, reading) at this moment, or None.
    An old sketch without get_tracking: fall back to the fixed sensor."""
    global _tracking_supported, laser
    if laser is None:
        return None
    try:
        return int(bridge_call("get_tracking"))
    except Exception as error:
        failures["distance"] += 1
        text = str(error)
        if _tracking_supported and ("get_tracking" in text or "not found" in text.lower()):
            _tracking_supported = False
            laser = None
            print("[LASER] 보드 스케치에 get_tracking이 없습니다 (sketch v6 이전). 고정형 거리센서로 계속합니다.")
        elif failures["distance"] == 1 or failures["distance"] % 20 == 0:
            print(f"[BRIDGE ERROR] get_tracking ({failures['distance']}회):", type(error).__name__, text[:120])
        return None


fixed_sent = 0


def send_servo_target(metrics: Optional[P.Metrics], frame_w: int) -> None:
    """Camera set point for the servo; the MCU parks it 2.5 s after the last one."""
    if laser is None:
        return
    global fixed_sent
    try:
        fixed = laser.fixed_packed()
        if fixed != fixed_sent:                     # fixed objects to skip, only when it changes
            try:
                bridge_call("set_servo_fixed", fixed)
                fixed_sent = fixed
            except Exception:
                fixed_sent = fixed                  # older sketch without it: the rescans still work
        bridge_call("set_servo_target", LaserTracker.pack_set_point(laser.set_point(metrics, frame_w)))
    except Exception as error:
        failures["distance"] += 1
        if failures["distance"] == 1 or failures["distance"] % 20 == 0:
            print(f"[BRIDGE ERROR] set_servo_target ({failures['distance']}회):",
                  type(error).__name__, str(error)[:120])


def send_led_level(level: int) -> bool:
    """Sent every frame; the MCU switches the LEDs off by itself after 3 s of
    silence (e.g. this app stopped). Returns False if the MCU did not answer."""
    global last_led_sent
    try:
        bridge_call("set_led_level", int(level))
    except Exception as error:
        failures["led"] += 1
        if failures["led"] == 1 or failures["led"] % 20 == 0:
            print(f"[LED ERROR] ({failures['led']}회)", type(error).__name__, str(error)[:120])
        return False
    if last_led_sent != level:
        print(f"[LED] {P.LED_NAMES.get(level, level)}")
    last_led_sent = level
    return True


# ============================================================
# 5. CSV and marked-up image
# ============================================================

# Point/metric columns: (CSV name, key in posture.extract_metrics()).
METRIC_COLUMNS = [
    ("nose_x", "nose_x"), ("nose_y", "nose_y"),
    ("ear_center_x", "ear_x"), ("ear_center_y", "ear_y"),
    ("shoulder_center_x", "shoulder_x"), ("shoulder_center_y", "shoulder_y"),
    ("nose_ear_y_diff", "nose_ear_y_diff"), ("face_width", "face_width"),
    ("shoulder_width", "shoulder_width"), ("ear_shoulder_x_diff", "ear_shoulder_x_diff"),
    ("shoulder_tilt_deg", "shoulder_tilt_deg"), ("head_tilt_deg", "head_tilt_deg"),
    ("head_offset_ratio", "head_offset_ratio"), ("eye_dist", "eye_dist"), ("pitch", "pitch"),
    ("left_eye_x", "left_eye_x"), ("left_eye_y", "left_eye_y"),
    ("right_eye_x", "right_eye_x"), ("right_eye_y", "right_eye_y"),
    ("left_ear_x", "left_ear_x"), ("left_ear_y", "left_ear_y"),
    ("right_ear_x", "right_ear_x"), ("right_ear_y", "right_ear_y"),
    ("left_shoulder_x", "left_shoulder_x"), ("left_shoulder_y", "left_shoulder_y"),
    ("right_shoulder_x", "right_shoulder_x"), ("right_shoulder_y", "right_shoulder_y"),
    ("nose_confidence", "nose_conf"),
    ("left_eye_confidence", "left_eye_conf"), ("right_eye_confidence", "right_eye_conf"),
    ("left_ear_confidence", "left_ear_conf"), ("right_ear_confidence", "right_ear_conf"),
    ("left_shoulder_confidence", "left_shoulder_conf"),
    ("right_shoulder_confidence", "right_shoulder_conf"),
    ("left_elbow_x", "left_elbow_x"), ("left_elbow_y", "left_elbow_y"),
    ("right_elbow_x", "right_elbow_x"), ("right_elbow_y", "right_elbow_y"),
    ("left_wrist_x", "left_wrist_x"), ("left_wrist_y", "left_wrist_y"),
    ("right_wrist_x", "right_wrist_x"), ("right_wrist_y", "right_wrist_y"),
    ("left_elbow_confidence", "left_elbow_conf"), ("right_elbow_confidence", "right_elbow_conf"),
    ("left_wrist_confidence", "left_wrist_conf"), ("right_wrist_confidence", "right_wrist_conf"),
    ("hand_near_face", "hand_near_face"), ("arm_raised", "arm_raised"),
]
CSV_FIELDS = (
    ["timestamp", "elapsed_sec", "status", "person_confidence", "distance_mm", "distance_status"]
    + [name for name, _ in METRIC_COLUMNS]
    + [f"baseline_{key}" for key in P.BASELINE_KEYS]
    + ["calibration_y_samples", "calibration_face_samples", "calibration_shoulder_samples",
       "alert_enabled", "bad_posture_sec", "alert_on", "led_level", "led_sent",
       "camera_roll_deg", "camera_dx", "camera_dy", "camera_inliers",
       "guide_label", "guide_step", "rules_version",
       "laser_mode", "servo_deg", "servo_target_deg", "laser_raw_mm", "head_depth_mm", "head_x_mm",
       "laser_head_deg", "camera_head_deg"]
)

csv_file = open(CSV_PATH, "w", newline="", encoding="utf-8")
csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
csv_writer.writeheader()
csv_file.flush()


def fmt(value: Optional[float], digits: int = 3) -> Any:
    return "" if value is None else round(float(value), digits)


def save_csv(timestamp: str, elapsed: float, status: str, person_confidence: Optional[float],
             metrics: Optional[P.Metrics], distance_mm: Optional[float], distance_status: str,
             bad_posture_sec: float, alert_on: bool, led_level: Optional[int],
             led_sent: Optional[bool]) -> None:
    """One CSV row. A write error (e.g. disk full) is counted, never fatal."""
    try:
        _write_row(timestamp, elapsed, status, person_confidence, metrics, distance_mm,
                   distance_status, bad_posture_sec, alert_on, led_level, led_sent)
    except Exception as error:
        failures["csv"] += 1
        if failures["csv"] == 1 or failures["csv"] % 20 == 0:
            print(f"[CSV ERROR] ({failures['csv']}회)", type(error).__name__, str(error)[:120])


def _write_row(timestamp, elapsed, status, person_confidence, metrics, distance_mm,
               distance_status, bad_posture_sec, alert_on, led_level, led_sent) -> None:
    calibrator = monitor.calibrator
    row: dict[str, Any] = {field: "" for field in CSV_FIELDS}
    row.update({
        "timestamp": timestamp,
        "elapsed_sec": round(elapsed, 3),
        "status": status,
        "person_confidence": fmt(person_confidence),
        "distance_mm": fmt(distance_mm, 0),
        "distance_status": distance_status,
        "calibration_y_samples": calibrator.count("nose_ear_y_diff"),
        "calibration_face_samples": calibrator.count("face_width"),
        "calibration_shoulder_samples": calibrator.count("shoulder_width"),
        "alert_enabled": int(CONFIG.alert_enabled),
        "bad_posture_sec": round(bad_posture_sec, 2),
        "alert_on": int(alert_on),
        "led_level": "" if led_level is None else int(led_level),
        "led_sent": "" if led_sent is None else int(led_sent),
        "rules_version": P.RULES_VERSION,
    })
    row["guide_label"], row["guide_step"] = guide_now
    if camera_correction is not None:
        row.update({"camera_roll_deg": round(camera_correction.roll_deg, 2),
                    "camera_dx": round(camera_correction.dx, 1),
                    "camera_dy": round(camera_correction.dy, 1),
                    "camera_inliers": camera_correction.inliers})
    for key in P.BASELINE_KEYS:
        row[f"baseline_{key}"] = fmt(calibrator.baseline[key], 4)
    if metrics is not None:
        for name, key in METRIC_COLUMNS:
            row[name] = fmt(metrics.get(key))
    if laser is not None:
        rd = laser.last
        row.update({"laser_mode": rd.mode, "servo_deg": fmt(rd.servo_deg, 1),
                    "servo_target_deg": fmt(rd.target_servo_deg, 1), "laser_raw_mm": fmt(rd.raw_mm, 0),
                    "head_depth_mm": fmt(rd.depth_mm, 0), "head_x_mm": fmt(rd.head_x_mm, 0),
                    "laser_head_deg": fmt(rd.laser_deg, 2), "camera_head_deg": fmt(rd.camera_deg, 2)})
    csv_writer.writerow(row)
    csv_file.flush()


DRAWN_POINTS = [(P.NOSE, "NOSE", (0, 0, 255)),
                (P.LEFT_EYE, "L_EYE", (0, 255, 255)), (P.RIGHT_EYE, "R_EYE", (0, 200, 255)),
                (P.LEFT_EAR, "L_EAR", (0, 255, 0)), (P.RIGHT_EAR, "R_EAR", (0, 200, 0)),
                (P.LEFT_SHOULDER, "L_SHOULDER", (255, 0, 0)),
                (P.RIGHT_SHOULDER, "R_SHOULDER", (255, 100, 0)),
                (P.LEFT_ELBOW, "L_ELBOW", (180, 180, 180)), (P.RIGHT_ELBOW, "R_ELBOW", (180, 180, 180)),
                (P.LEFT_WRIST, "L_WRIST", (230, 230, 230)), (P.RIGHT_WRIST, "R_WRIST", (230, 230, 230))]
STATUS_COLORS = {P.GOOD: (0, 255, 0), P.TURTLE_NECK: (0, 0, 255), P.BODY_FORWARD: (0, 128, 255),
                 P.HEAD_SIDE_SHIFT: (255, 0, 255), P.BODY_SIDE_LEAN: (255, 0, 255),
                 P.OCCLUDED: (160, 160, 160)}


def annotate(frame: np.ndarray, keypoints: Optional[np.ndarray], box: Optional[tuple[int, int, int, int]],
             status: str, metrics: Optional[P.Metrics], distance_mm: Optional[float],
             bad_sec: float, led_level: int) -> np.ndarray:
    image = frame.copy()
    h, w = image.shape[:2]
    if box is not None:
        cv2.rectangle(image, box[:2], box[2:], (255, 255, 0), 2)
    if keypoints is not None:
        for index, label, color in DRAWN_POINTS:
            point = P.valid_point(keypoints, index, w, h, CONFIG.keypoint_conf)
            if point is not None:
                x, y = int(round(point[0])), int(round(point[1]))
                cv2.circle(image, (x, y), 6, color, -1)
                cv2.putText(image, label, (x + 7, max(18, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.42, color, 1, cv2.LINE_AA)
    color = STATUS_COLORS.get(status, (0, 255, 255) if status.startswith("CALIBRATING")
                              or status == P.BASELINE_READY else (255, 255, 0))
    lines = [f"Status: {status}"]
    if metrics is not None:
        g = lambda k: -1.0 if metrics.get(k) is None else metrics[k]  # noqa: E731
        lines.append(f"FaceW={g('face_width'):.0f}px ShoulderW={g('shoulder_width'):.0f}px "
                     f"ShTilt={g('shoulder_tilt_deg'):.1f} HeadTilt={g('head_tilt_deg'):.1f}")
    lines.append(("Distance=--" if distance_mm is None else f"Distance={distance_mm:.0f}mm")
                 + f"  Bad={bad_sec:.0f}s  LED={P.LED_NAMES.get(led_level, led_level)}")
    for i, text in enumerate(lines):
        cv2.putText(image, text, (12, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58 if i == 0 else 0.42, color if i == 0 else (255, 255, 255),
                    2 if i == 0 else 1, cv2.LINE_AA)
    return image


# ============================================================
# 6. Main loop
# ============================================================

monitor = P.Monitor(CONFIG)
screen = (VisitorScreen.create(CONFIG, VISITOR_SCREEN, frame_size=(FRAME_WIDTH, FRAME_HEIGHT))
          if VisitorScreen is not None else None)
last_notice = ""
last_person_box: Optional[tuple[int, int, int, int]] = None
camera_motion = CameraMotion() if CameraMotion is not None else None
camera_correction = None            # last trusted camera_motion.Motion, held between estimates
guide_started: Optional[float] = None
guide_now: tuple[str, str] = ("", "")   # (label for the CSV, step number) of the current frame
guide_announced = -1
guide_pre_announced = -1
camera_warned = False

start_time = time.monotonic()
last_process_time = 0.0
last_image_save_time = 0.0
last_log_time = 0.0
last_health_time = 0.0
processed_frames = 0
camera_failure_count = 0
CAMERA_ERROR = "CAMERA_ERROR"


def print_baseline() -> None:
    calibrator = monitor.calibrator
    print("========================================")
    print("[CALIBRATION] 정상 자세 기준값 설정 완료")
    for key, value in calibrator.baseline.items():
        print(f"[CALIBRATION] {key}: {value} (samples {calibrator.count(key)})")
    print("========================================")


def update_camera_correction(frame: np.ndarray, box) -> None:
    """Estimate how far the camera turned since calibration; keep the last
    trusted estimate when this frame cannot tell (plain wall, people passing)."""
    global camera_correction, camera_warned
    if not COMPENSATE_CAMERA_MOTION or camera_motion is None or not camera_motion.has_reference:
        return
    try:
        motion = camera_motion.estimate(frame, box)
    except Exception as error:
        print("[CAMERA MOVE] 추정 실패:", type(error).__name__, str(error)[:120])
        return
    if motion is None:
        return
    moved = (abs(motion.roll_deg) >= CAMERA_MOTION_MIN_ROLL_DEG
             or float(np.hypot(motion.dx, motion.dy)) >= CAMERA_MOTION_MIN_SHIFT_PX)
    if moved and camera_correction is None:
        print(f"[CAMERA MOVE] 보정 이후 카메라가 {motion.roll_deg:+.1f}° 돌아가고 "
              f"({motion.dx:+.0f}, {motion.dy:+.0f})px 움직였습니다. 되돌려서 판정합니다.")
    camera_correction = motion if moved else None
    if moved and abs(motion.roll_deg) >= CAMERA_MOTION_WARN_ROLL_DEG and not camera_warned:
        camera_warned = True
        print("[CAMERA MOVE] 카메라가 많이 움직였습니다. 카메라를 바로 놓고, "
              f"{CONFIG.recalibrate_after_absent_sec:.0f}초 이상 자리를 비웠다가 앉으면 다시 보정합니다.")


def analyse(frame: np.ndarray):
    """Frame -> (metrics or None, keypoints, box, person score)."""
    global last_person_box
    keypoints, box, score = infer_pose(frame)
    if keypoints is None:
        last_person_box = None
        return None, None, None, None
    judged = keypoints
    if monitor.calibrator.done:
        update_camera_correction(frame, box)
        if camera_correction is not None:
            judged = P.apply_affine(keypoints, camera_correction.matrix)
    h, w = frame.shape[:2]
    # metrics (and the CSV) use the corrected points; the picture keeps the raw ones
    return P.extract_metrics(judged, w, h, CONFIG.keypoint_conf), keypoints, box, score


def _pre_announce(index: int) -> None:
    global guide_pre_announced
    guide_pre_announced = index
    print(f"[GUIDE] {GUIDED_WARN_AHEAD_SEC:.0f}초 뒤 다음 자세 → {index + 1}/{len(GUIDED_SEQUENCE)} "
          f"{GUIDED_SEQUENCE[index][2]}")


def update_guide(now: float) -> None:
    """Which guided step is running; print the instruction when it changes.
    tools/evaluate.py skips the first GUIDED_SETTLE_SEC of every step."""
    global guide_now, guide_announced
    guide_now = ("", "")
    if not GUIDED_TEST or guide_started is None:
        return
    t = now - guide_started
    if t < 0:                                   # first posture announced, not started yet
        return
    for index, (label, seconds, text) in enumerate(GUIDED_SEQUENCE):
        if t < seconds:
            if index != guide_announced:
                guide_announced = index
                print(f"[GUIDE] ▶ {index + 1}/{len(GUIDED_SEQUENCE)} 지금! {seconds}초 동안: {text}")
            nxt = index + 1
            if (seconds - t <= GUIDED_WARN_AHEAD_SEC and nxt < len(GUIDED_SEQUENCE)
                    and guide_pre_announced != nxt):
                _pre_announce(nxt)
            guide_now = (label, str(index + 1))
            return
        t -= seconds
    if guide_announced != len(GUIDED_SEQUENCE):
        guide_announced = len(GUIDED_SEQUENCE)
        print("[GUIDE] 안내 시험 끝. python tools/evaluate.py 로 이 CSV를 채점할 수 있습니다.")


def on_new_baseline(frame: np.ndarray, box) -> None:
    """The background at the end of calibration is the camera reference."""
    global camera_correction, camera_warned, guide_started, guide_announced
    camera_correction, camera_warned = None, False
    if GUIDED_TEST:
        guide_started, guide_announced = time.monotonic() + GUIDED_WARN_AHEAD_SEC, -1
        _pre_announce(0)
    if (COMPENSATE_CAMERA_MOTION and camera_motion is not None
            and not camera_motion.set_reference(frame, box)):
        print("[CAMERA MOVE] 배경 무늬가 적어 카메라 움직임 보정은 쓰지 않습니다 (판정은 그대로).")


def report_event(event: str) -> None:
    if event == "BASELINE_READY":
        print_baseline()
    elif event == "CALIBRATION_RESTARTED":
        print("[CALIBRATION] 샘플이 부족합니다. 얼굴과 양쪽 어깨가 보이게 앉아 주세요. 다시 측정합니다.")
    elif event == "NEW_PERSON":
        print(f"[CALIBRATION] {CONFIG.recalibrate_after_absent_sec:.0f}초 넘게 자리가 비었습니다. "
              f"새로 앉은 사람 기준으로 다시 측정합니다. {CONFIG.calibration_duration:.0f}초 동안 바르게 앉아 주세요.")
    elif event == "CALIBRATION_INTERRUPTED":
        print("[CALIBRATION] 기준 자세를 재는 중에 자리가 비었습니다. 지금 앉은 사람 기준으로 처음부터 다시 잽니다.")


def write_health(now: float) -> None:
    """One line per minute: proves the app kept running and shows failures.
    Same line on the console and in health_<run>.log."""
    try:
        free_mb = shutil.disk_usage(DATA_DIR).free / 1e6
    except Exception as error:
        free_mb = float("nan")
        print("[HEALTH] 디스크 확인 실패:", error)
    uptime = now - start_time
    line = (f"{now_kst().isoformat(timespec='seconds')} uptime={uptime / 60:.1f}min "
            f"frames={processed_frames} fps={processed_frames / max(uptime, 1.0):.2f} "
            + " ".join(f"{k}_fail={v}" for k, v in failures.items())
            + f" disk_free={free_mb:.0f}MB")
    print("[HEALTH]", line)
    try:
        with open(HEALTH_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as error:
        print("[HEALTH] 파일 기록 실패:", type(error).__name__, error)


def loop() -> None:
    """One App Lab loop turn. App.run() ends the whole app on an uncaught
    exception, so anything unexpected is counted, printed and survived:
    the next turn (about 1 s later) simply tries again."""
    try:
        _loop_once()
    except Exception as error:
        report_failure("loop", "LOOP ERROR", error)
        time.sleep(0.2)


def publish(call: str, *args: Any) -> Any:
    """Visitor screen update that can never disturb judging or the LEDs."""
    if screen is None:
        return None
    try:
        return getattr(screen, call)(*args)
    except Exception as error:
        report_failure("screen", "SCREEN ERROR", error)
        return None


def _loop_once() -> None:
    global camera, last_process_time, last_image_save_time, last_log_time, last_health_time
    global processed_frames, camera_failure_count, last_camera_try, camera_open_failures, last_notice

    now = time.monotonic()
    if now - last_process_time < MIN_FRAME_INTERVAL:
        time.sleep(0.005)
        return
    last_process_time = now

    if camera is None or not camera.isOpened():
        if now - last_camera_try < CAMERA_RETRY_SEC:
            time.sleep(0.05)
            return
        last_camera_try = now
        print("[CAMERA] 재연결 시도")
        camera = open_camera()
        if camera is None:
            camera_open_failures += 1
            failures["camera"] += 1
            if camera_open_failures % 10 == 1:
                print("[CAMERA]", camera_hint())
            publish("update_without_camera", now - start_time, camera_hint())
            send_led_level(P.LED_OFF)
            return
        camera_open_failures = 0

    try:
        ok, frame = camera.read()
    except Exception as error:
        print("[CAMERA ERROR]", type(error).__name__, str(error)[:120])
        ok, frame = False, None
    if not ok or frame is None:
        camera_failure_count += 1
        failures["camera"] += 1
        print(f"[CAMERA ERROR] 프레임 수신 실패 {camera_failure_count}/{MAX_CAMERA_FAILURES}")
        save_csv(now_kst().isoformat(timespec="milliseconds"), now - start_time,
                 CAMERA_ERROR, None, None, None, "", 0.0, False, None, None)
        if camera_failure_count >= MAX_CAMERA_FAILURES:
            camera.release()
            camera = None
            camera_failure_count = 0
        return
    camera_failure_count = 0
    processed_frames += 1
    # The same clock the rules use (calibration, alert timer), so a replay of
    # the CSV reproduces every decision exactly.
    elapsed = now - start_time
    timestamp = now_kst().isoformat(timespec="milliseconds")
    tracking = read_tracking()                       # same moment as the frame
    if laser is None:
        distance_mm, distance_status = read_distance()

    if screen is not None and screen.take_recalibrate_request():
        monitor.recalibrate()
        print("[CALIBRATION] 관람객 화면에서 '기준 자세 다시 잡기'를 눌렀습니다. "
              f"{CONFIG.calibration_duration:.0f}초 동안 바르게 앉아 주세요.")

    no_person = P.SEARCHING
    try:
        metrics, keypoints, box, score = analyse(frame)
    except Exception as error:
        failures["analysis"] += 1
        print(f"[ANALYSIS ERROR] ({failures['analysis']}회)", type(error).__name__, str(error)[:180])
        metrics, keypoints, box, score = None, None, None, None
        no_person = P.ANALYSIS_ERROR

    # The rules get exactly the elapsed time written to the CSV, so a replay
    # of the CSV reproduces every status, calibration text included.
    if laser is not None:
        # beam angle + reading -> camera-to-face distance; dropped if the laser's
        # head is not where the camera sees the head
        rd = laser.measure(tracking, metrics, frame.shape[1])
        distance_mm, distance_status = rd.distance_mm, rd.status
        send_servo_target(metrics, frame.shape[1])       # set point for the next second

    if laser is not None:
        for ev in laser.events:
            print({"learned": f"[LASER] 조준을 학습했습니다: 서보 = {laser.aim.a:.1f} + {laser.aim.b:.2f} x 카메라 방향",
                   "static": "[LASER] 움직이지 않는 물체를 잡고 있었습니다. 그 각도를 빼고 다시 찾습니다.",
                   "forgot": "[LASER] 학습한 조준과 계속 어긋나서 잊고 다시 학습합니다."}.get(ev, ev))
        if (laser.anchored_now and monitor.calibrator.done
                and monitor.calibrator.baseline.get("distance_mm") is None):
            # the laser became usable after calibration: give the rules its reference now
            monitor.calibrator.baseline["distance_mm"] = laser.ref_distance

    step = monitor.step(metrics, distance_mm, round(elapsed, 3), no_person)
    if laser is not None:
        if step.event in ("NEW_PERSON", "CALIBRATION_INTERRUPTED"):
            laser.forget_person()
        elif step.event == "BASELINE_READY":
            laser.set_reference(monitor.calibrator.baseline)
    report_event(step.event)
    if step.event == "BASELINE_READY":
        on_new_baseline(frame, box)
    update_guide(now)
    status, bad_sec, alert_on, led_level = step.status, step.bad_sec, step.alert_on, step.led_level
    led_sent = send_led_level(led_level)
    save_csv(timestamp, elapsed, status, score, metrics, distance_mm, distance_status,
             bad_sec, alert_on, led_level, led_sent)
    state = publish("update", round(elapsed, 3), step, metrics, monitor.calibrator, distance_mm,
                    processed_frames / max(elapsed, 1.0), frame.shape[1::-1],
                    None if laser is None else laser.last.as_dict(laser.geo))
    notice = (state or {}).get("notice", "")
    if notice and notice != last_notice:
        print("[HINT]", notice)
    last_notice = notice

    if now - last_log_time >= LOG_INTERVAL:
        line = f"[POSTURE] {status} | distance={distance_mm} mm | bad={bad_sec:.1f}s"
        if laser is not None:
            rd = laser.last
            line += (f" | laser={rd.mode}/{rd.status} servo={fmt(rd.servo_deg, 1)}°"
                     f" target={fmt(rd.target_servo_deg, 1)}° raw={fmt(rd.raw_mm, 0)}mm"
                     f" aim={'learned' if rd.aim_trusted else f'learning {len(laser.aim.pairs)}/2'}")
        if status == P.OCCLUDED:
            line += " | 팔·손에 가려 판정 보류 (LED·타이머 유지)"
        if metrics is not None:
            line += (f" | FaceW={fmt(metrics['face_width'], 1)} ShoulderW={fmt(metrics['shoulder_width'], 1)}"
                     f" ShTilt={fmt(metrics['shoulder_tilt_deg'], 1)} HeadTilt={fmt(metrics['head_tilt_deg'], 1)}"
                     f" HeadOff={fmt(metrics['head_offset_ratio'], 3)}")
        print(line)
        print(f"[STATUS] frames={processed_frames} | {processed_frames / max(elapsed, 1.0):.2f} FPS")
        last_log_time = now

    if now - last_health_time >= HEALTH_INTERVAL:
        write_health(now)
        last_health_time = now

    if SAVE_ANNOTATED_IMAGE and now - last_image_save_time >= IMAGE_SAVE_INTERVAL:
        image = annotate(frame, keypoints, box, status, metrics, distance_mm, bad_sec, led_level)
        if cv2.imwrite(str(IMAGE_PATH), image):
            last_image_save_time = now

    time.sleep(0.005)


def cleanup() -> None:
    print("[APP] 리소스 정리")
    write_health(time.monotonic())
    for name, action in (("LED 끄기", lambda: bridge_call("set_led_level", P.LED_OFF)),
                         ("서보 쉬기", lambda: laser is not None and bridge_call("set_servo_target", -1)),
                         ("카메라 닫기", lambda: camera is not None and camera.release()),
                         ("CSV 닫기", csv_file.close)):
        try:
            action()
        except Exception as error:
            print(f"[APP] 정리 중 {name} 실패:", type(error).__name__, error)


atexit.register(cleanup)

print("========================================")
print("POSTURE MONITOR START - rules", P.RULES_VERSION)
print("Model:", MODEL_PATH, "| input", MODEL_INPUT_SIZE)
print("CSV:", CSV_PATH, "| health:", HEALTH_PATH)
print("Alert enabled:", CONFIG.alert_enabled, "| hold:", CONFIG.bad_posture_hold_sec, "s")
print("Distance in decisions:", CONFIG.use_distance)
print("Laser:", "tracking on a servo, " + LASER.side + f" side, {LASER.offset_mm:.0f} mm"
      if laser is not None else "fixed (next to the camera)")
print("Visitor screen:", "on (port 7000)" if screen is not None else "off")
if GUIDED_TEST:
    print(f"Guided test: {GUIDED_SET} ({len(GUIDED_SEQUENCE)}단계, "
          f"{sum(s for _, s, _ in GUIDED_SEQUENCE) / 60:.1f}분) - 보정이 끝나면 시작")
print("========================================")

App.run(user_loop=loop)
