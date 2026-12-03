"""Visitor screen: the posture state on a phone or laptop over Wi-Fi.

The App Lab "WebUI - HTML" brick serves assets/index.html at
http://<board IP>:7000 and pushes one message per analysed frame over a
WebSocket. Anyone on the same Wi-Fi or phone hotspot can open it.

What it shows beyond the three LEDs:
  * the status in words, and a countdown to the red light
  * a stick figure of the upright posture (calibration) and of now
    (no camera picture is ever sent or stored)
  * how close head-forward, head-down and sideways are to their limits
  * this person's sitting time, share of good posture, red alerts and the
    longest good streak, a 3-minute timeline and a break reminder
  * a "calibrate again" button
  * a 3D figure of the upper body the visitor can turn around (pose3d.py),
    with the monitor, the servo and the laser beam that follows the head

Everything here is optional: if the brick or assets/index.html is missing,
or anything in this file fails, main.py keeps judging and driving the LEDs.
Pure Python apart from the brick, so tests/ can drive it with a fake UI.
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import posture as P

try:                                   # 3D figure is optional: the page keeps the 2D drawing without it
    import pose3d
except Exception:                      # pragma: no cover
    pose3d = None

# metric key prefix -> short name used by the page
POINTS = (("nose", "nose"), ("left_eye", "le"), ("right_eye", "re"), ("left_ear", "lea"),
          ("right_ear", "rea"), ("left_shoulder", "ls"), ("right_shoulder", "rs"),
          ("left_elbow", "lel"), ("right_elbow", "rel"), ("left_wrist", "lw"), ("right_wrist", "rw"))

KINDS = {
    P.GOOD: "good", P.TURTLE_NECK: "turtle", P.BODY_FORWARD: "forward",
    P.BODY_SIDE_LEAN: "side_body", P.HEAD_SIDE_SHIFT: "side_head", P.TURNED_HEAD: "turned",
    P.OCCLUDED: "occluded", P.BASELINE_READY: "ready", P.SEARCHING: "empty",
    P.ANALYSIS_ERROR: "error", "CAMERA_ERROR": "error",
}

HINTS = {
    "good": "좋아요! 지금 자세를 유지하세요.",
    "turtle": "턱을 살짝 당기고, 목을 등 위로 되돌려 보세요.",
    "forward": "등을 의자에 붙이고 상체를 뒤로 세워 보세요.",
    "side_body": "엉덩이를 의자 안쪽에 붙이고 양쪽 어깨 높이를 맞춰 보세요.",
    "side_head": "고개를 가운데로 세워 보세요.",
    "turned": "옆을 오래 보고 있어요. 화면 쪽으로 돌아와 주세요.",
    "occluded": "손이나 팔이 얼굴·어깨를 가리면 잠깐 판정을 멈춰요.",
    "calibrating": "편하게 바르게 앉아 주세요. 지금 자세를 기준으로 삼아요.",
    "ready": "기준 자세를 저장했어요.",
    "empty": "의자에 앉으면 시작해요.",
    "error": "카메라를 확인하고 있어요.",
    "silent": "효과 측정 중이라 알림을 끈 상태예요.",
}

BREAK_AFTER_SEC = 30 * 60          # sitting this long -> suggest standing up (screen only, never the LEDs)
STUCK_OCCLUDED_SEC = 60.0          # "covered" this long without a break: hands kept up, or the shoulders are not visible
STUCK_CALIBRATION_FACTOR = 2.5     # calibration still running after this x duration: face/shoulders not found


def kind_of(status: str) -> str:
    if status.startswith("CALIBRATING"):
        return "calibrating"
    return KINDS.get(status, "error")


def pose_from_metrics(metrics: Optional[P.Metrics], frame_w: int, frame_h: int) -> Optional[dict]:
    """Normalised (0-1) image points of the upper body from the metrics, i.e.
    after the camera-motion correction. None when nobody was seen."""
    if not metrics:
        return None
    pose = {}
    for key, name in POINTS:
        x, y = metrics.get(f"{key}_x"), metrics.get(f"{key}_y")
        if x is not None and y is not None:
            pose[name] = [round(float(x) / frame_w, 4), round(float(y) / frame_h, 4)]
    return pose or None


def median_pose(poses: list[dict]) -> Optional[dict]:
    names = {n for p in poses for n in p}
    out = {}
    for name in names:
        xs = sorted(p[name][0] for p in poses if name in p)
        ys = sorted(p[name][1] for p in poses if name in p)
        if len(xs) >= max(1, len(poses) // 2):          # seen in at least half of the frames
            out[name] = [xs[len(xs) // 2], ys[len(ys) // 2]]
    return out or None


class VisitorScreen:
    def __init__(self, cfg: P.Config, ui: Any = None, frame_size: tuple[int, int] = (640, 480),
                 history_sec: float = 180.0, log: Callable[..., None] = print):
        self.cfg = cfg
        self.ui = ui
        self.frame_w, self.frame_h = frame_size
        self.history_sec = history_sec
        self.log = log
        self.stats = P.SessionStats()
        self.base_pose: Optional[dict] = None
        self._calib_poses: list[dict] = []
        self._history: deque = deque()
        self._lock = threading.Lock()
        self._recalibrate = threading.Event()
        self._occluded_since: Optional[float] = None
        self.last_state: dict = {"kind": "empty", "status": "STARTING", "hint": "장치를 준비하고 있어요."}
        if ui is not None:
            ui.on_message("recalibrate", self._on_recalibrate)
            ui.on_connect(self._on_connect)
            try:
                ui.expose_api("GET", "/api/state", lambda: self.last_state)
            except Exception as error:                      # older brick: WebSocket only
                self.log("[SCREEN] /api/state 없이 진행:", type(error).__name__, error)

    # ---------------------------------------------------------------- setup
    @classmethod
    def create(cls, cfg: P.Config, enabled: bool = True, assets_dir: str = "/app/assets",
               frame_size: tuple[int, int] = (640, 480), log: Callable[..., None] = print
               ) -> Optional["VisitorScreen"]:
        """The screen with the WebUI brick, or None (and why) when it cannot run."""
        if not enabled:
            return None
        if not (Path(assets_dir) / "index.html").exists():
            # The brick refuses to start without index.html, and that would stop the whole app.
            log(f"[SCREEN] {assets_dir}/index.html이 없어 관람객 화면을 끕니다 (판정·LED는 그대로).")
            return None
        try:
            from arduino.app_bricks.web_ui import WebUI
        except Exception as error:
            log("[SCREEN] WebUI 브릭이 없어 관람객 화면을 끕니다 (App Lab에서 'WebUI - HTML' 브릭 추가):",
                type(error).__name__, error)
            return None
        try:
            ui = WebUI()
        except Exception as error:
            log("[SCREEN] WebUI 시작 실패, 관람객 화면 없이 계속:", type(error).__name__, error)
            return None
        screen = cls(cfg, ui, frame_size, log=log)
        url = getattr(ui, "url", None)
        log(f"[SCREEN] 관람객 화면: 같은 Wi-Fi/핫스팟에서 http://<보드 IP>:7000 접속"
            + (f" (보드가 알려 준 주소: {url})" if url else ""))
        return screen

    # ---------------------------------------------------------------- inputs from the browser
    def _on_recalibrate(self, sid: Any, data: Any = None) -> dict:
        self._recalibrate.set()
        return {"ok": True}

    def take_recalibrate_request(self) -> bool:
        """True once after the button was pressed; main.py then calls
        monitor.recalibrate()."""
        if not self._recalibrate.is_set():
            return False
        self._recalibrate.clear()
        self.stats.reset()
        self.base_pose, self._calib_poses = None, []
        return True

    def _on_connect(self, sid: Any) -> None:
        with self._lock:
            history = list(self._history)
        self._send("history", {"items": history, "span": self.history_sec}, room=sid)
        self._send("state", self.last_state, room=sid)

    # ---------------------------------------------------------------- per frame
    def on_event(self, event: str, metrics: Optional[P.Metrics]) -> None:
        if event in ("NEW_PERSON", "CALIBRATION_INTERRUPTED", "CALIBRATION_RESTARTED"):
            self._calib_poses = []
            self.base_pose = None
            self.stats.reset()
        elif event == "BASELINE_READY":
            self.base_pose = median_pose(self._calib_poses)
            self._calib_poses = []
            self.stats.reset()

    def update(self, now: float, step: P.Step, metrics: Optional[P.Metrics],
               calibrator: P.Calibrator, distance_mm: Optional[float], fps: float,
               frame_size: Optional[tuple[int, int]] = None, laser: Optional[dict] = None) -> dict:
        """Build and push the state for this frame; returns it (also for tests)."""
        if frame_size:
            self.frame_w, self.frame_h = int(frame_size[0]), int(frame_size[1])
        self.on_event(step.event, metrics)
        kind = kind_of(step.status)
        pose = pose_from_metrics(metrics, self.frame_w, self.frame_h)
        if kind == "calibrating" and pose and not (metrics.get("hand_near_face") or metrics.get("arm_raised")):
            self._calib_poses.append(pose)
        self.stats.update(step.status, step.alert_on, now)
        self._occluded_since = (self._occluded_since or now) if kind == "occluded" else None

        notice = ""
        if kind == "calibrating" and calibrator.started_at is not None:
            if now - calibrator.started_at > STUCK_CALIBRATION_FACTOR * self.cfg.calibration_duration + 2:
                notice = "얼굴과 양쪽 어깨가 카메라에 모두 보이게 앉아 주세요."
        elif kind == "occluded" and now - self._occluded_since >= STUCK_OCCLUDED_SEC:
            notice = "1분 넘게 판정을 멈췄어요. 손을 내리고, 양쪽 어깨까지 화면에 들어오게 앉아 주세요."
        elif self.stats.seated_sec >= BREAK_AFTER_SEC:
            notice = f"{BREAK_AFTER_SEC // 60:.0f}분 넘게 앉아 있었어요. 잠깐 일어나 스트레칭해 보세요."

        if not self.cfg.alert_enabled:
            # "Alert off" measurement: no feedback of any kind, as with the LEDs.
            state = {"kind": "silent", "status": step.status, "hint": HINTS["silent"],
                     "alert_enabled": False, "t": round(now, 1)}
        else:
            calib = None
            if kind == "calibrating" and calibrator.started_at is not None:
                calib = {"elapsed": round(max(0.0, now - calibrator.started_at), 1),
                         "duration": self.cfg.calibration_duration}
            done = calibrator.done
            state = {
                "kind": kind, "status": step.status, "t": round(now, 1), "alert_enabled": True,
                "led": step.led_level, "alert_on": step.alert_on, "bad_sec": round(step.bad_sec, 1),
                "hold_sec": (self.cfg.turned_head_hold_sec if kind == "turned"
                             else self.cfg.bad_posture_hold_sec),
                "calib": calib,
                "distance_mm": None if distance_mm is None else round(float(distance_mm)),
                "gauges": (P.posture_gauges(metrics, calibrator.baseline, distance_mm, self.cfg)
                           if done and metrics and kind not in ("occluded",) else None),
                "pose": pose, "base_pose": self.base_pose if done else None,
                "pose3d": self._pose3d(metrics, calibrator, distance_mm),
                "laser": laser,
                "laser_base_mm": (None if not done or calibrator.baseline.get("distance_mm") is None
                                  else round(float(calibrator.baseline["distance_mm"]))),
                "stats": self.stats.as_dict() if done else None,
                "hint": HINTS.get(kind, ""), "notice": notice,
                "fps": round(fps, 2), "rules": P.RULES_VERSION,
                "aspect": round(self.frame_h / float(self.frame_w), 4),
            }
        self.last_state = state
        with self._lock:
            self._history.append([round(now, 1), state["kind"], state.get("led", 0)])
            while self._history and now - self._history[0][0] > self.history_sec:
                self._history.popleft()
        self._send("state", state)
        return state

    def _pose3d(self, metrics: Optional[P.Metrics], calibrator: P.Calibrator,
                distance_mm: Optional[float]) -> Optional[dict]:
        """Joint angles for the 3D figure; None on any problem (display only)."""
        if pose3d is None or not metrics:
            return None
        try:
            return pose3d.estimate(metrics, calibrator.baseline if calibrator.done else {},
                                   distance_mm, self.cfg)
        except Exception as error:
            self.log("[SCREEN] 3D 자세 계산 실패:", type(error).__name__, error)
            return None

    def update_without_camera(self, now: float, hint: str) -> None:
        self.last_state = {"kind": "error", "status": "CAMERA_ERROR", "t": round(now, 1),
                           "hint": "카메라를 다시 연결하고 있어요.", "notice": hint,
                           "alert_enabled": self.cfg.alert_enabled}
        self._send("state", self.last_state)

    # ---------------------------------------------------------------- output
    def _send(self, message_type: str, payload: Any, room: Any = None) -> None:
        if self.ui is None:
            return
        if room is not None:
            try:
                self.ui.send_message(message_type, payload, room=room)
                return
            except TypeError:                      # older brick without rooms: tell everyone
                pass
        self.ui.send_message(message_type, payload)
