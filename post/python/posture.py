"""Posture judgment for the Posture Monitor.

Pure logic only: no camera, no model, no Bridge, no files. Everything here can
be tested on a PC with numpy alone (see tests/).

Pipeline per analysed frame
    keypoints (17x3, frame pixels)
      -> extract_metrics()        2D measurements from nose/eyes/ears/shoulders
      -> Calibrator.add()         first seconds (Config.calibration_duration): learn the upright posture
      -> PostureJudge.judge()     rules + hysteresis -> one status string
      -> AlertTimer.update()      how long bad posture has lasted, alert on/off
      -> led_level_for()          traffic-light level for the MCU

Statuses: CALIBRATING..., BASELINE_READY, GOOD_POSTURE, WARNING_TURTLE_NECK,
WARNING_BODY_FORWARD, WARNING_BODY_SIDE_LEAN, WARNING_HEAD_SIDE_SHIFT.
(SEARCHING and ANALYSIS_ERROR are produced by main.py.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Bump when a rule or default limit changes; written to every CSV row so data
# from different days can be told apart.
RULES_VERSION = "2026-11-29k"

GOOD = "GOOD_POSTURE"
TURTLE_NECK = "WARNING_TURTLE_NECK"
BODY_FORWARD = "WARNING_BODY_FORWARD"
BODY_SIDE_LEAN = "WARNING_BODY_SIDE_LEAN"
HEAD_SIDE_SHIFT = "WARNING_HEAD_SIDE_SHIFT"
TURNED_HEAD = "TURNED_HEAD"                # head turned away AND tilted/shifted: only a long hold makes it red
OCCLUDED = "OCCLUDED"                      # hand at the face / arm raised / shoulders hiked: not judged, timer paused
BASELINE_READY = "BASELINE_READY"
SEARCHING = "SEARCHING"
ANALYSIS_ERROR = "ANALYSIS_ERROR"

# COCO-17 keypoint indices used here.
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER = range(7)
LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST = 7, 8, 9, 10
HAND_AT_FACE_RADIUS = 1.35   # wrist within this many face widths of the eyes/nose = hand at the face

# LED levels understood by sketch.ino (set_led_level).
LED_OFF, LED_GREEN, LED_YELLOW, LED_RED_BLINK, LED_GREEN_BLINK = 0, 1, 2, 3, 4
LED_NAMES = {0: "OFF", 1: "GREEN", 2: "YELLOW", 3: "RED blink", 4: "GREEN blink"}

Metrics = dict[str, Optional[float]]
Point = Optional[tuple[float, float]]


def is_warning(status: str) -> bool:
    return status.startswith("WARNING_")


@dataclass
class Config:
    """All tunable limits. Values were chosen from the 2026-11-25 test
    (see README, 'Limits and why'); change them in main.py's CONFIG."""

    keypoint_conf: float = 0.25

    # Calibration (upright posture at start).
    calibration_duration: float = 10.0
    min_calibration_samples: int = 8
    calibration_trim: float = 0.25          # sizes = mean of the middle half of the samples (0 = plain mean)
    max_calibration_wait: float = 30.0
    calibration_gap_restart_sec: float = 2.0  # nobody seen this long DURING calibration -> start it over
                                              # (a visitor who sat down briefly must not lend samples to the next one)

    # Forward / downward head.
    turtle_y_offset_px: float = 18.0        # nose drops below ears by more (px); 12 flagged a relaxed chin (11-28 test)
    turtle_face_scale: float = 1.06         # face looks > 6% bigger
    body_scale_min: float = 1.04            # shoulders > 4% wider ...
    body_scale_match_tol: float = 0.08      # ... and face grew by about the same
    pitch_limit: float = 0.12               # eye fallback for head-down

    # Distance-invariant rules (default since 2026-11-28): sitting nearer or
    # farther is not a posture. Everything is compared as a ratio inside the
    # same frame: head size against shoulder size, nose drop against face width.
    distance_invariant: bool = True
    head_forward_ratio: float = 1.04        # face/shoulder size grew > 4% vs calibration (x tolerance 1.3 = 5.2%). 1.03 false alarms, 1.05 late turtle
    head_down_ratio: float = 0.135          # (nose-ear drop)/face width grew by more (= 18 px at 133 px face)
    body_forward_shoulder_scale: float = 1.10   # ... and the shoulders came > 10% closer -> body forward, else turtle
    laser_corrects_narrow_shoulders: bool = True  # shoulders narrower but laser not farther = torso turned, not a size change
    laser_same_distance_tol: float = 0.03   # laser within 3 % of calibration = "same distance" (sensor noise ~1.5 %)

    # Distance sensor (VL53L0X) in forward decisions; skipped without data.
    use_distance: bool = True
    body_forward_big_shoulder_scale: float = 1.10
    body_forward_big_drop_mm: float = 100.0
    close_body_scale: Optional[float] = None  # e.g. 1.25: head AND shoulders this much bigger (x tolerance) = leaning in with a straight neck. Off: it also fires when the chair is pulled ~25% nearer
    body_forward_min_drop_mm: float = 40.0

    # Sideways.
    shoulder_tilt_deg: float = 3.0          # shoulder line tilt -> body lean
    head_tilt_deg: float = 8.0              # eye line tilt -> head tilt
    head_offset_ratio: float = 0.06         # eye centre shift / shoulder width
    head_x_offset_px: float = 12.0          # old ear/shoulder fallback (px)

    # Eye fallback is used only while the face still looks frontal.
    eye_fallback_min_ratio: float = 0.75
    ignore_turned_head: bool = True         # head turned away (eye distance < eye_fallback_min_ratio) is not a side shift
    turned_head_hold_sec: float = 20.0      # turned + tilted head this long -> red (0 = never); short glances aside stay green
    pause_when_occluded: bool = True        # hand at the face / arm up / shoulders hiked -> OCCLUDED, not judged
    occluded_shoulder_vs_face: float = 0.87  # shoulders this much narrower than the face explains ...
    occluded_neck_ratio: float = 0.85        # ... and pulled this far up toward the eyes = both arms up
    occluded_max_face_scale: float = 1.20    # (not when the head itself came closer: that is a lean)
    occluded_one_side_deg: float = 10.0      # one shoulder line tilt this large while the head stays put = one arm up (11-29: 11.3 deg with the elbow out of frame)
    occluded_min_shoulder_conf: float = 0.6  # a shoulder point this unsure is covered
    occluded_margin_sec: float = 1.2         # a warning that starts this close before/after a covered
                                             # frame is the arm moving up or down: not counted

    # Keep a warning while values stay past limits moved 25% toward
    # calibration (stops flicker at a limit). 1.0 = off.
    hysteresis_relax: float = 0.75
    tolerance: float = 1.15                 # >1 = more forgiving: every posture limit is multiplied by this. Team chose 1.15 on 11-28 (1.3 felt too loose); 1.5 starts missing turtle neck

    # Alert.
    alert_enabled: bool = True              # False on "alert off" baseline days
    bad_posture_hold_sec: float = 5.0
    recalibrate_after_absent_sec: float = 10.0  # nobody seen this long -> next person gets a fresh calibration (0 = never)
    yellow_after_sec: float = 0.5           # yellow only from the 2nd warning frame: one jittery frame never flashes yellow


# ============================================================
# Metrics
# ============================================================

def valid_point(keypoints: np.ndarray, index: int, frame_w: int, frame_h: int,
                conf_threshold: float) -> Point:
    """(x, y) if the point is confident and inside the frame, else None."""
    if index < 0 or index >= len(keypoints):
        return None
    x, y, confidence = (float(v) for v in keypoints[index, :3])
    if not all(np.isfinite(v) for v in (x, y, confidence)):
        return None
    if confidence < conf_threshold:
        return None
    if x < 0 or y < 0 or x >= frame_w or y >= frame_h:
        return None
    return x, y


def _tilt_deg(left: Point, right: Point) -> Optional[float]:
    """Angle of the right->left line. + = the person's LEFT side is lower on
    the image. Uses |dx| so a mirrored camera gives the same sign."""
    if left is None or right is None:
        return None
    dx = abs(left[0] - right[0])
    if dx < 1.0:
        return None
    return float(np.degrees(np.arctan2(left[1] - right[1], dx)))


def extract_metrics(keypoints: np.ndarray, frame_w: int, frame_h: int,
                    conf_threshold: float = 0.25) -> Metrics:
    """2D measurements used by the rules, plus raw coordinates for the CSV."""
    pt = lambda i: valid_point(keypoints, i, frame_w, frame_h, conf_threshold)  # noqa: E731
    nose, l_eye, r_eye = pt(NOSE), pt(LEFT_EYE), pt(RIGHT_EYE)
    l_ear, r_ear = pt(LEFT_EAR), pt(RIGHT_EAR)
    l_sh, r_sh = pt(LEFT_SHOULDER), pt(RIGHT_SHOULDER)

    ears = [p for p in (l_ear, r_ear) if p is not None]
    shoulders = [p for p in (l_sh, r_sh) if p is not None]
    ear_x = float(np.mean([p[0] for p in ears])) if ears else None
    ear_y = float(np.mean([p[1] for p in ears])) if ears else None
    shoulder_x = float(np.mean([p[0] for p in shoulders])) if shoulders else None
    shoulder_y = float(np.mean([p[1] for p in shoulders])) if shoulders else None
    both_ears = l_ear is not None and r_ear is not None
    both_shoulders = l_sh is not None and r_sh is not None

    # Ear-based values need BOTH ears: with one ear the "ear centre" jumps by
    # about half a face width.
    nose_ear_y_diff = float(nose[1] - ear_y) if (nose is not None and both_ears) else None
    face_width = float(abs(l_ear[0] - r_ear[0])) if both_ears else None
    shoulder_width = float(abs(l_sh[0] - r_sh[0])) if both_shoulders else None
    # + = head right of the shoulder centre on the image.
    ear_shoulder_x_diff = (float(ear_x - shoulder_x)
                           if both_ears and both_shoulders else None)

    head_offset_ratio = None
    if l_eye is not None and r_eye is not None and shoulder_x is not None and shoulder_width:
        eye_center_x = (l_eye[0] + r_eye[0]) / 2.0
        head_offset_ratio = float((eye_center_x - shoulder_x) / shoulder_width)

    # Eye-based fallbacks for when an ear is missing.
    eye_dist = pitch = None
    if l_eye is not None and r_eye is not None:
        eye_dist = float(np.hypot(l_eye[0] - r_eye[0], l_eye[1] - r_eye[1]))
        if eye_dist < 5.0:
            eye_dist = None
        elif nose is not None:
            pitch = float((nose[1] - (l_eye[1] + r_eye[1]) / 2.0) / eye_dist)

    # Arms: a hand at the face or an arm above the shoulders hides or moves
    # the very points the rules read (11-28 long test), so such frames are
    # not judged at all (see evaluate()).
    # Arms need a firmer confidence: YOLO guesses out-of-frame arms at ~0.3.
    arm = lambda i: valid_point(keypoints, i, frame_w, frame_h, max(conf_threshold, 0.5))  # noqa: E731
    l_el, r_el, l_wr, r_wr = arm(LEFT_ELBOW), arm(RIGHT_ELBOW), arm(LEFT_WRIST), arm(RIGHT_WRIST)
    face_pts = [p for p in (nose, l_eye, r_eye) if p is not None]
    face_size = face_width if face_width else (2.3 * eye_dist if eye_dist else None)
    # A hand over the face puts the wrist at the chin or cheek, 0.9-1.3 face
    # widths from the eyes/nose (11-28 20:51 guided test), always above the
    # shoulder line. A phone or cup held at the chest stays below it.
    hand_near_face = False
    if face_pts and face_size:
        fc = np.mean(face_pts, axis=0)
        line = max(p[1] for p in shoulders) if shoulders else float(frame_h)
        hand_near_face = any(
            float(np.hypot(w[0] - fc[0], w[1] - fc[1])) < HAND_AT_FACE_RADIUS * face_size
            and w[1] < line
            for w in (l_wr, r_wr) if w is not None)
    # An upper arm lifted to shoulder height drags YOLO's shoulder point with
    # it. A hand held up with the elbow down (phone, cup, chin) does not, so
    # only the elbow counts here; a hand over the face is hand_near_face.
    arm_raised = False
    if shoulders:
        top = min(p[1] for p in shoulders)
        margin = 0.10 * shoulder_width if shoulder_width else 15.0
        arm_raised = any(e[1] < top + margin for e in (l_el, r_el) if e is not None)

    # Shoulders-to-eyes height in face widths: raised arms hike the shoulder
    # points up toward the head.
    neck_height = None
    if l_eye is not None and r_eye is not None and shoulder_y is not None and face_width:
        neck_height = float((shoulder_y - (l_eye[1] + r_eye[1]) / 2.0) / face_width)

    c = lambda p, axis: None if p is None else float(p[axis])  # noqa: E731
    conf = lambda i: float(keypoints[i, 2])  # noqa: E731
    return {
        "hand_near_face": hand_near_face, "arm_raised": arm_raised, "neck_height": neck_height,
        "left_elbow_x": c(l_el, 0), "left_elbow_y": c(l_el, 1),
        "right_elbow_x": c(r_el, 0), "right_elbow_y": c(r_el, 1),
        "left_wrist_x": c(l_wr, 0), "left_wrist_y": c(l_wr, 1),
        "right_wrist_x": c(r_wr, 0), "right_wrist_y": c(r_wr, 1),
        "left_elbow_conf": conf(LEFT_ELBOW), "right_elbow_conf": conf(RIGHT_ELBOW),
        "left_wrist_conf": conf(LEFT_WRIST), "right_wrist_conf": conf(RIGHT_WRIST),
        "nose_x": c(nose, 0), "nose_y": c(nose, 1),
        "ear_x": ear_x, "ear_y": ear_y,
        "shoulder_x": shoulder_x, "shoulder_y": shoulder_y,
        "nose_ear_y_diff": nose_ear_y_diff,
        "face_width": face_width,
        "shoulder_width": shoulder_width,
        "ear_shoulder_x_diff": ear_shoulder_x_diff,
        "shoulder_tilt_deg": _tilt_deg(l_sh, r_sh),
        "head_tilt_deg": _tilt_deg(l_eye, r_eye),
        "head_offset_ratio": head_offset_ratio,
        "eye_dist": eye_dist,
        "pitch": pitch,
        "left_eye_x": c(l_eye, 0), "left_eye_y": c(l_eye, 1),
        "right_eye_x": c(r_eye, 0), "right_eye_y": c(r_eye, 1),
        "left_ear_x": c(l_ear, 0), "left_ear_y": c(l_ear, 1),
        "right_ear_x": c(r_ear, 0), "right_ear_y": c(r_ear, 1),
        "left_shoulder_x": c(l_sh, 0), "left_shoulder_y": c(l_sh, 1),
        "right_shoulder_x": c(r_sh, 0), "right_shoulder_y": c(r_sh, 1),
        "nose_conf": conf(NOSE),
        "left_eye_conf": conf(LEFT_EYE), "right_eye_conf": conf(RIGHT_EYE),
        "left_ear_conf": conf(LEFT_EAR), "right_ear_conf": conf(RIGHT_EAR),
        "left_shoulder_conf": conf(LEFT_SHOULDER),
        "right_shoulder_conf": conf(RIGHT_SHOULDER),
    }


# ============================================================
# Calibration
# ============================================================

BASELINE_KEYS = ("nose_ear_y_diff", "face_width", "shoulder_width", "ear_shoulder_x_diff",
                 "distance_mm", "shoulder_tilt_deg", "head_tilt_deg", "head_offset_ratio",
                 "eye_dist", "pitch", "neck_height")
# Averaged (as in the original Colab code) vs. median (robust to outliers).
_MEAN_KEYS = ("nose_ear_y_diff", "face_width", "shoulder_width", "ear_shoulder_x_diff", "neck_height")
_MEDIAN_KEYS = ("distance_mm", "shoulder_tilt_deg", "head_tilt_deg", "head_offset_ratio",
                "eye_dist", "pitch")


def _trimmed_mean(values, cut: float) -> float:
    """Mean of the middle half: as calm as the mean, as robust as the median
    against a few frames where the person was still moving."""
    v = np.sort(np.asarray(values, dtype=float))
    k = int(len(v) * cut)
    return float(np.mean(v[k:len(v) - k])) if len(v) - 2 * k > 0 else float(np.median(v))


class Calibrator:
    """Learns the upright posture during the first seconds.

    Finishes after `calibration_duration` seconds once there are enough
    samples for head height (ears or eyes), face size (ears or eyes) and
    shoulder width. Gives up and restarts after `max_calibration_wait`.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.done = False
        self.started_at: Optional[float] = None
        self.baseline: dict[str, Optional[float]] = {k: None for k in BASELINE_KEYS}
        self.samples: dict[str, list[float]] = {k: [] for k in BASELINE_KEYS}
        self.last_event = ""

    def reset(self, now: float) -> None:
        self.started_at = now
        self.samples = {k: [] for k in BASELINE_KEYS}

    def count(self, key: str) -> int:
        return len(self.samples[key])

    def _enough(self, key: str) -> bool:
        return self.count(key) >= self.cfg.min_calibration_samples

    def ready(self) -> bool:
        return ((self._enough("nose_ear_y_diff") or self._enough("pitch"))
                and (self._enough("face_width") or self._enough("eye_dist"))
                and self._enough("shoulder_width"))

    def add(self, metrics: Metrics, distance_mm: Optional[float], now: float) -> str:
        """Add one frame. Returns BASELINE_READY when finished, otherwise a
        'CALIBRATING (x/10s)' status. A restart is reported as 'RESTARTED'
        in self.last_event for logging."""
        self.last_event = ""
        if self.started_at is None:
            self.reset(now)
        for key in BASELINE_KEYS:
            value = distance_mm if key == "distance_mm" else metrics.get(key)
            if value is not None:
                self.samples[key].append(float(value))

        elapsed = now - float(self.started_at)
        if elapsed >= self.cfg.calibration_duration and self.ready():
            def centre(values):
                return _trimmed_mean(values, self.cfg.calibration_trim)
            for key in _MEAN_KEYS:
                values = self.samples[key]
                if key == "shoulder_width" or (key in ("ear_shoulder_x_diff", "neck_height") and values) \
                        or self._enough(key):
                    self.baseline[key] = float(centre(values))
                else:
                    self.baseline[key] = None
            for key in _MEDIAN_KEYS:
                self.baseline[key] = (float(np.median(self.samples[key]))
                                      if self._enough(key) else None)
            self.done = True
            return BASELINE_READY

        if elapsed >= self.cfg.max_calibration_wait and not self.ready():
            self.reset(now)
            self.last_event = "RESTARTED"
        return f"CALIBRATING ({elapsed:.1f}/{self.cfg.calibration_duration:.0f}s)"


# ============================================================
# Rules
# ============================================================

def is_occluded(metrics: Metrics, baseline: dict[str, Optional[float]],
                distance_mm: Optional[float], cfg: Config) -> bool:
    """True when the frame cannot be judged because arms or hands are in the
    way. YOLO then moves the shoulder points with the arm (11-28 long test):
    a raised arm reads as a hiked, tilted or narrowed shoulder line.

    1. a wrist at the face, an elbow/wrist above the shoulders (seen directly),
       or a shoulder point the model is unsure about (covered);
    2. both shoulders narrower than the face explains AND pulled up toward the
       eyes while the head did not come closer (both arms up, out of view);
    3. the shoulder line tilted 10+ deg while the head neither tilts with it nor
       moves sideways (one arm up). A real side lean carries the head along.
    Ratios only, so the chair distance does not matter."""
    if metrics.get("hand_near_face") or metrics.get("arm_raised"):
        return True
    # A shoulder the model is unsure about is hidden behind an arm or hand
    # (labelled tests: never below 0.77; the 11-28 reach: 0.40-0.55).
    confs = [metrics.get(k) for k in ("left_shoulder_conf", "right_shoulder_conf")]
    if any(c is not None and c < cfg.occluded_min_shoulder_conf for c in confs):
        return True
    fw, fw0 = metrics.get("face_width"), baseline.get("face_width")
    sw, sw0 = metrics.get("shoulder_width"), baseline.get("shoulder_width")
    neck, neck0 = metrics.get("neck_height"), baseline.get("neck_height")
    if fw and fw0 and sw and sw0 and neck is not None and neck0:
        face_scale = float(fw) / float(fw0)
        if (face_scale < cfg.occluded_max_face_scale
                and (float(sw) / float(sw0)) / face_scale < cfg.occluded_shoulder_vs_face
                and float(neck) / float(neck0) < cfg.occluded_neck_ratio):
            return True
    tilt, tilt0 = metrics.get("shoulder_tilt_deg"), baseline.get("shoulder_tilt_deg")
    head, head0 = metrics.get("head_tilt_deg"), baseline.get("head_tilt_deg")
    off, off0 = metrics.get("head_offset_ratio"), baseline.get("head_offset_ratio")
    if None not in (tilt, tilt0, head, head0, off, off0):
        d_tilt = float(tilt) - float(tilt0)
        if abs(d_tilt) >= cfg.occluded_one_side_deg:
            follows = (float(head) - float(head0)) * np.sign(d_tilt)
            if follows < 0.25 * abs(d_tilt) and abs(float(off) - float(off0)) < 0.10:
                return True
    return False


def evaluate(metrics: Metrics, baseline: dict[str, Optional[float]],
             distance_mm: Optional[float], cfg: Config, relax: float = 1.0) -> str:
    """One frame -> one status. The first matching check wins.

    relax < 1 moves every limit toward the calibrated value; used only by
    PostureJudge to decide whether an existing warning should stay on.
    """
    relax = relax * cfg.tolerance                     # tolerance 1.3: 1.06 -> 1.078
    def ratio_limit(limit: float) -> float:          # 1.06 -> 1.045 at relax 0.75
        return 1.0 + (limit - 1.0) * relax

    def dev(key: str) -> Optional[float]:
        value, base = metrics.get(key), baseline.get(key)
        return None if value is None or base is None else float(value) - float(base)

    def scale(value: Optional[float], base: Optional[float]) -> Optional[float]:
        return None if value is None or not base else float(value) / float(base)

    if cfg.pause_when_occluded and is_occluded(metrics, baseline, distance_mm, cfg):
        return OCCLUDED

    eye_scale = scale(metrics.get("eye_dist"), baseline.get("eye_dist"))
    eyes_ok = eye_scale is not None and eye_scale >= cfg.eye_fallback_min_ratio
    face_scale = scale(metrics.get("face_width"), baseline.get("face_width"))
    if face_scale is None and eyes_ok:
        face_scale = eye_scale
    shoulder_scale = scale(metrics.get("shoulder_width"), baseline.get("shoulder_width"))

    distance_drop = None                              # mm closer than at calibration
    if cfg.use_distance and distance_mm is not None and baseline.get("distance_mm") is not None:
        distance_drop = float(baseline["distance_mm"]) - float(distance_mm)

    # Eye line tilt and eye centre shift only mean something while the face is
    # still roughly frontal. A head turned to the side (eye distance collapsed)
    # moves the eyes sideways and tilts the eye line without any head tilt.
    head_tilt_dev = dev("head_tilt_deg") if (eyes_ok or not cfg.ignore_turned_head) else None
    head_tilted = head_tilt_dev is not None and abs(head_tilt_dev) > cfg.head_tilt_deg * relax

    if cfg.distance_invariant:
        forward = _forward_rules_scale_free(metrics, baseline, distance_drop, face_scale,
                                            shoulder_scale, eyes_ok, head_tilted, cfg, relax,
                                            ratio_limit)
        if forward is not None:
            return forward
    else:
        forward = _forward_rules_by_size(metrics, baseline, distance_drop, face_scale,
                                         shoulder_scale, eyes_ok, head_tilted, cfg, relax,
                                         ratio_limit, dev)
        if forward is not None:
            return forward

    # 4. Sideways: shoulder line tilt = whole body; eye line tilt or eye
    #    centre shift = head. Old ear/shoulder offset when eyes are unusable.
    shoulder_tilt_dev = dev("shoulder_tilt_deg")
    if shoulder_tilt_dev is not None and abs(shoulder_tilt_dev) > cfg.shoulder_tilt_deg * relax:
        return BODY_SIDE_LEAN
    offset_dev = dev("head_offset_ratio") if (eyes_ok or not cfg.ignore_turned_head) else None
    if offset_dev is not None:
        head_shifted = abs(offset_dev) > cfg.head_offset_ratio * relax
    else:
        x_dev = dev("ear_shoulder_x_diff")
        if x_dev is not None and cfg.distance_invariant and metrics.get("shoulder_width"):
            # px offset as a share of the shoulder width, same limit as the eye offset
            head_shifted = abs(x_dev) / float(metrics["shoulder_width"]) > cfg.head_offset_ratio * relax
        else:
            head_shifted = x_dev is not None and abs(x_dev) > cfg.head_x_offset_px * relax
    if head_shifted or head_tilted:
        return HEAD_SIDE_SHIFT

    # Head turned away from the camera (eye distance collapsed). Looking at
    # someone beside you and tilting the head while turned look the same to a
    # front camera (11-28 guided test), so this is never a warning by itself;
    # AlertTimer turns it red only if it lasts turned_head_hold_sec.
    if cfg.ignore_turned_head and not eyes_ok and cfg.turned_head_hold_sec > 0:
        raw_tilt = dev("head_tilt_deg")
        raw_offset = dev("head_offset_ratio")
        if ((raw_tilt is not None and abs(raw_tilt) > cfg.head_tilt_deg * relax)
                or (raw_offset is not None and abs(raw_offset) > cfg.head_offset_ratio * relax)):
            return TURNED_HEAD

    return GOOD


def _head_vs_body(baseline, distance_drop, face_scale, shoulder_scale, cfg):
    """(head size change / body size change, laser size change). The ratio
    stays at 1.0 when the chair moves and grows when the head comes forward."""
    laser_scale = None                                 # expected size change from the laser
    if distance_drop is not None and baseline.get("distance_mm"):
        d0 = float(baseline["distance_mm"])
        if d0 - distance_drop > 0:
            laser_scale = d0 / (d0 - distance_drop)
    body_scale = shoulder_scale
    if (cfg.laser_corrects_narrow_shoulders and body_scale is not None
            and laser_scale is not None and body_scale < 1.0
            and laser_scale >= 1.0 - cfg.laser_same_distance_tol):
        # Shoulders look narrower while the laser says the body is not farther
        # away: the torso is turned or leaning sideways, not moving back.
        # Undo only that narrowing (never more than the calibrated size).
        body_scale = max(body_scale, min(laser_scale, 1.0))
    head_vs_body = None
    if face_scale is not None and body_scale is not None:
        head_vs_body = face_scale / body_scale
    elif face_scale is not None and laser_scale is not None:
        head_vs_body = face_scale / laser_scale
    return head_vs_body, laser_scale


def _forward_rules_scale_free(metrics, baseline, distance_drop, face_scale, shoulder_scale,
                              eyes_ok, head_tilted, cfg, relax, ratio_limit) -> Optional[str]:
    """Head down / head forward / body forward without absolute size.

    Moving the chair changes the size of head and shoulders by the same factor,
    so their ratio stays put. Leaning or pushing the head forward brings the
    head nearer than the shoulders, so the ratio grows (11-25 and 11-28 data:
    upright <= 1.03-1.06, turtle neck and forward lean 1.06-1.23).

    A whole-body lean is checked before head-down: people leaning in also
    look down, and the lean is the bigger problem to report."""
    head_vs_body, laser_scale = _head_vs_body(baseline, distance_drop, face_scale, shoulder_scale, cfg)
    head_ahead = head_vs_body is not None and head_vs_body > ratio_limit(cfg.head_forward_ratio)
    body_closer = ((shoulder_scale is not None
                    and shoulder_scale > ratio_limit(cfg.body_forward_shoulder_scale))
                   or (distance_drop is not None
                       and distance_drop >= cfg.body_forward_big_drop_mm * relax))

    # 1. Upper body leaning in: head ahead of the shoulders and the body nearer.
    if head_ahead and body_closer:
        return BODY_FORWARD
    # 1b. Whole upper body far nearer than calibrated, neck kept straight
    # (11-28 20:51: head and shoulders both 1.24x, laser 1.24x). Up to this
    # limit it reads as pulling the chair in; seated upright frames never
    # exceeded 1.06x in any test.
    if cfg.close_body_scale and shoulder_scale is not None and face_scale is not None:
        lim = ratio_limit(cfg.close_body_scale)
        if (shoulder_scale > lim and face_scale > lim
                and (laser_scale is None or laser_scale > 1.0 + 0.6 * (lim - 1.0))):
            return BODY_FORWARD

    # 2. Head down: nose drop below the ears as a share of the face width.
    if not head_tilted:
        y, fw = metrics.get("nose_ear_y_diff"), metrics.get("face_width")
        y0, fw0 = baseline.get("nose_ear_y_diff"), baseline.get("face_width")
        if None not in (y, fw, y0, fw0) and fw and fw0:
            if float(y) / float(fw) - float(y0) / float(fw0) > cfg.head_down_ratio * relax:
                return TURTLE_NECK
        elif eyes_ok:
            pitch, pitch0 = metrics.get("pitch"), baseline.get("pitch")
            if pitch is not None and pitch0 is not None and pitch - pitch0 > cfg.pitch_limit * relax:
                return TURTLE_NECK

    # 3. Head nearer than the shoulders.
    if head_ahead:
        return BODY_FORWARD if body_closer else TURTLE_NECK
    return None


def _forward_rules_by_size(metrics, baseline, distance_drop, face_scale, shoulder_scale,
                           eyes_ok, head_tilted, cfg, relax, ratio_limit, dev) -> Optional[str]:
    """Rules up to 2026-11-28 (distance_invariant=False): sizes compared with
    calibration, so sitting nearer counts as leaning forward (team decision A)."""
    # 0. Big lean of the whole upper body. The face is nearer the camera than
    #    the shoulders, so it grows faster and looked like turtle neck.
    if (shoulder_scale is not None
            and shoulder_scale > ratio_limit(cfg.body_forward_big_shoulder_scale)
            and distance_drop is not None
            and distance_drop >= cfg.body_forward_big_drop_mm * relax):
        return BODY_FORWARD

    # 1. Head down. Skipped while the head is tilted sideways (a sideways tilt
    #    also changes these heights). Ears in px if both visible, else eyes.
    if not head_tilted:
        y_dev = dev("nose_ear_y_diff")
        if y_dev is not None:
            if y_dev > cfg.turtle_y_offset_px * relax:
                return TURTLE_NECK
        elif eyes_ok:
            pitch_dev = dev("pitch")
            if pitch_dev is not None and pitch_dev > cfg.pitch_limit * relax:
                return TURTLE_NECK

    # 2. Face and shoulders grow together -> body forward. With a distance
    #    reading it must also be at least a little closer.
    if (face_scale is not None and shoulder_scale is not None
            and shoulder_scale > ratio_limit(cfg.body_scale_min)
            and abs(face_scale - shoulder_scale) < cfg.body_scale_match_tol
            and (distance_drop is None or distance_drop >= cfg.body_forward_min_drop_mm * relax)):
        return BODY_FORWARD

    # 3. Face bigger while shoulders did not follow -> head forward.
    if face_scale is not None and face_scale > ratio_limit(cfg.turtle_face_scale):
        return TURTLE_NECK
    return None


class PostureJudge:
    """evaluate() + hysteresis: a warning stays on while the values are still
    past the relaxed limits. reset() when nobody is seen."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.last = GOOD
        self.occluded_at: Optional[float] = None

    def reset(self) -> None:
        self.last = GOOD
        self.occluded_at = None

    def judge(self, metrics: Metrics, baseline: dict[str, Optional[float]],
              distance_mm: Optional[float], now: Optional[float] = None) -> str:
        status = evaluate(metrics, baseline, distance_mm, self.cfg)
        if status == OCCLUDED:
            # Judge afresh afterwards: the frame before an arm goes up is often
            # half-covered already, and hysteresis would carry that warning on.
            self.last = GOOD
            self.occluded_at = now
            return status
        if (is_warning(status) and now is not None and self.occluded_at is not None
                and now - self.occluded_at <= self.cfg.occluded_margin_sec):
            return OCCLUDED                      # the arm is still coming down
        if (status == GOOD and is_warning(self.last) and self.cfg.hysteresis_relax < 1.0
                and evaluate(metrics, baseline, distance_mm, self.cfg,
                             relax=self.cfg.hysteresis_relax) == self.last):
            status = self.last
        self.last = status
        return status


# ============================================================
# Alert and LEDs
# ============================================================

class AlertTimer:
    """Any WARNING_* keeps the timer running (even if the type changes);
    anything else resets it. Alert after `bad_posture_hold_sec`."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.since: Optional[float] = None
        self.turned_since: Optional[float] = None
        self._paused_at: Optional[float] = None
        self._last: tuple[float, bool] = (0.0, False)

    def update(self, status: str, now: float) -> tuple[float, bool]:
        if status == OCCLUDED:
            # Paused: the running bad time neither grows nor resets. A warning
            # that began only a frame before is the arm going up: drop it.
            if self._paused_at is None:
                self._paused_at = now
                if (self.since is not None and not self._last[1]
                        and now - self.since <= self.cfg.occluded_margin_sec):
                    self.since, self._last = None, (0.0, False)
            return self._last
        if self._paused_at is not None:
            gap = now - self._paused_at
            self.since = None if self.since is None else self.since + gap
            self.turned_since = None if self.turned_since is None else self.turned_since + gap
            self._paused_at = None
        self._last = self._update(status, now)
        return self._last

    def _update(self, status: str, now: float) -> tuple[float, bool]:
        if status == TURNED_HEAD:
            self.since = None
            if self.turned_since is None:
                self.turned_since = now
            turned = now - self.turned_since
            return turned, self.cfg.alert_enabled and turned >= self.cfg.turned_head_hold_sec
        self.turned_since = None
        if is_warning(status):
            if self.since is None:
                self.since = now
            bad_sec = now - self.since
        else:
            self.since = None
            bad_sec = 0.0
        return bad_sec, self.cfg.alert_enabled and bad_sec >= self.cfg.bad_posture_hold_sec


def led_level_for(status: str, alert_on: bool, alert_enabled: bool,
                  bad_sec: float = 0.0, yellow_after_sec: float = 0.0) -> int:
    """Green = good, yellow = bad but not yet alert, red blink = alert,
    green blink = calibrating. All off on 'alert off' days (no feedback).
    The first frame of a warning stays green when yellow_after_sec > 0, so a
    single jittery frame never shows up as a yellow flash."""
    if not alert_enabled:
        return LED_OFF
    if alert_on:
        return LED_RED_BLINK
    if is_warning(status):
        return LED_YELLOW if bad_sec >= yellow_after_sec else LED_GREEN
    if status in (GOOD, TURNED_HEAD):
        return LED_GREEN
    if status.startswith("CALIBRATING") or status == BASELINE_READY:
        return LED_GREEN_BLINK
    return LED_OFF


# ============================================================
# One frame -> everything the device shows (used by main.py and the replay)
# ============================================================

@dataclass
class Step:
    status: str
    bad_sec: float
    alert_on: bool
    led_level: int
    event: str = ""          # "BASELINE_READY", "CALIBRATION_RESTARTED", "NEW_PERSON"


class Monitor:
    """Calibration -> rules -> alert timer -> LED for one camera.

    main.py and tests/replay.py both drive this, so a recorded session is
    judged exactly as on the device. Pass metrics=None when nobody (or no
    usable frame) was seen; `no_person_status` says which.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.calibrator = Calibrator(cfg)
        self.judge = PostureJudge(cfg)
        self.timer = AlertTimer(cfg)
        self.absent_since: Optional[float] = None
        self._last_led = LED_OFF

    def recalibrate(self) -> None:
        """Forget the baseline now (e.g. the 'calibrate again' button of the
        visitor screen): the next frames learn the upright posture afresh."""
        self.calibrator = Calibrator(self.cfg)
        self.judge.reset()
        self.timer = AlertTimer(self.cfg)
        self.absent_since = None

    def step(self, metrics: Optional[Metrics], distance_mm: Optional[float], now: float,
             no_person_status: str = SEARCHING) -> Step:
        event = ""
        if metrics is None:
            self.judge.reset()
            if no_person_status == SEARCHING and self.absent_since is None:
                self.absent_since = now
            status = no_person_status
        else:
            if (self.absent_since is not None and self.calibrator.done
                    and self.cfg.recalibrate_after_absent_sec > 0
                    and now - self.absent_since >= self.cfg.recalibrate_after_absent_sec):
                # Seat was empty for a while: maybe someone else sat down.
                self.calibrator = Calibrator(self.cfg)
                self.judge.reset()
                event = "NEW_PERSON"
            elif (self.absent_since is not None and not self.calibrator.done
                    and self.calibrator.started_at is not None
                    and self.cfg.calibration_gap_restart_sec > 0
                    and now - self.absent_since >= self.cfg.calibration_gap_restart_sec):
                # Calibration was interrupted: whoever sits now starts afresh,
                # so two people's samples are never averaged into one baseline.
                self.calibrator = Calibrator(self.cfg)
                event = "CALIBRATION_INTERRUPTED"
            self.absent_since = None
            if not self.calibrator.done:
                hand = self.cfg.pause_when_occluded and bool(
                    metrics.get("hand_near_face") or metrics.get("arm_raised"))
                # do not learn "upright" from a frame with a hand in the way
                status = (self.calibrator.add({}, None, now) if hand
                          else self.calibrator.add(metrics, distance_mm, now))
                if status == BASELINE_READY:
                    event = "BASELINE_READY"
                elif self.calibrator.last_event == "RESTARTED":
                    event = "CALIBRATION_RESTARTED"
            else:
                status = self.judge.judge(metrics, self.calibrator.baseline, distance_mm, now)
        bad_sec, alert_on = self.timer.update(status, now)
        if status == OCCLUDED:
            # keep showing what was shown, unless the warning was just dropped
            led = (self._last_led if bad_sec > 0 or alert_on
                   else led_level_for(GOOD, False, self.cfg.alert_enabled))
        else:
            led = led_level_for(status, alert_on, self.cfg.alert_enabled, bad_sec,
                                self.cfg.yellow_after_sec)
            self._last_led = led
        return Step(status, bad_sec, alert_on, led, event)


def apply_affine(keypoints: np.ndarray, matrix: Optional[np.ndarray]) -> np.ndarray:
    """Map keypoints (17x3, frame pixels) with a 2x3 matrix, e.g. back into
    the camera position at calibration. Confidence is kept."""
    if matrix is None:
        return keypoints
    out = keypoints.copy()
    xy = keypoints[:, :2].astype(np.float64)
    out[:, 0] = matrix[0, 0] * xy[:, 0] + matrix[0, 1] * xy[:, 1] + matrix[0, 2]
    out[:, 1] = matrix[1, 0] * xy[:, 0] + matrix[1, 1] * xy[:, 1] + matrix[1, 2]
    return out


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def choose_person(boxes: list[tuple[float, float, float, float]],
                  previous: Optional[tuple[float, float, float, float]],
                  min_iou: float = 0.3) -> Optional[int]:
    """Which detected person is the one sitting at the desk.

    Keep following the box that overlaps the last chosen one; otherwise take
    the biggest box (the person nearest the camera), not the most confident
    one, so somebody walking past behind the chair is never judged."""
    if not boxes:
        return None
    if previous is not None:
        overlaps = [_iou(b, previous) for b in boxes]
        best = max(range(len(boxes)), key=lambda i: overlaps[i])
        if overlaps[best] >= min_iou:
            return best
    return max(range(len(boxes)), key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))


# ============================================================
# Visitor screen: how close to each limit, and the session so far
# (display only; the decision is always evaluate()'s)
# ============================================================

def posture_gauges(metrics: Optional[Metrics], baseline: dict[str, Optional[float]],
                   distance_mm: Optional[float], cfg: Config) -> dict[str, Optional[float]]:
    """0 = as calibrated, 1.0 = the warning limit (tolerance included) for
    head forward, head down and sideways. None = cannot be measured now.
    Uses the same ratios as evaluate(), so a gauge past 1.0 is what makes
    the warning (hysteresis and the rule order aside)."""
    out: dict[str, Optional[float]] = {"forward": None, "down": None, "side": None}
    if not metrics or not baseline:
        return out
    tol = cfg.tolerance

    def scale(value, base):
        return None if value is None or not base else float(value) / float(base)

    def dev(key):
        value, base = metrics.get(key), baseline.get(key)
        return None if value is None or base is None else float(value) - float(base)

    eye_scale = scale(metrics.get("eye_dist"), baseline.get("eye_dist"))
    eyes_ok = eye_scale is not None and eye_scale >= cfg.eye_fallback_min_ratio
    face_scale = scale(metrics.get("face_width"), baseline.get("face_width"))
    if face_scale is None and eyes_ok:
        face_scale = eye_scale
    shoulder_scale = scale(metrics.get("shoulder_width"), baseline.get("shoulder_width"))
    distance_drop = None
    if cfg.use_distance and distance_mm is not None and baseline.get("distance_mm") is not None:
        distance_drop = float(baseline["distance_mm"]) - float(distance_mm)
    head_vs_body, _ = _head_vs_body(baseline, distance_drop, face_scale, shoulder_scale, cfg)
    if head_vs_body is not None:
        out["forward"] = (head_vs_body - 1.0) / ((cfg.head_forward_ratio - 1.0) * tol)

    y, fw = metrics.get("nose_ear_y_diff"), metrics.get("face_width")
    y0, fw0 = baseline.get("nose_ear_y_diff"), baseline.get("face_width")
    if None not in (y, fw, y0, fw0) and fw and fw0:
        out["down"] = (float(y) / float(fw) - float(y0) / float(fw0)) / (cfg.head_down_ratio * tol)
    elif eyes_ok and dev("pitch") is not None:
        out["down"] = dev("pitch") / (cfg.pitch_limit * tol)

    sides = []
    if dev("shoulder_tilt_deg") is not None:
        sides.append(abs(dev("shoulder_tilt_deg")) / (cfg.shoulder_tilt_deg * tol))
    if eyes_ok or not cfg.ignore_turned_head:
        if dev("head_offset_ratio") is not None:
            sides.append(abs(dev("head_offset_ratio")) / (cfg.head_offset_ratio * tol))
        if dev("head_tilt_deg") is not None:
            sides.append(abs(dev("head_tilt_deg")) / (cfg.head_tilt_deg * tol))
    if sides:
        out["side"] = max(sides)
    return {k: None if v is None or not np.isfinite(v) else round(max(0.0, float(v)), 3)
            for k, v in out.items()}


class SessionStats:
    """Seated time, share of good posture, red alerts and streaks for the
    person now in the chair (reset when a new baseline is learned).
    Only frames that were judged count; a gap longer than max_gap_sec
    (camera stall, nobody there) is not counted as sitting time."""

    JUDGED = (GOOD, TURNED_HEAD, OCCLUDED)

    def __init__(self, max_gap_sec: float = 3.0):
        self.max_gap_sec = max_gap_sec
        self.reset()

    def reset(self) -> None:
        self.seated_sec = 0.0
        self.good_sec = 0.0
        self.bad_sec = 0.0
        self.alerts = 0
        self.streak_sec = 0.0          # good posture right now, without a warning in between
        self.best_streak_sec = 0.0
        self._last_t: Optional[float] = None
        self._last_alert = False

    def update(self, status: str, alert_on: bool, now: float) -> None:
        judged = status in self.JUDGED or is_warning(status)
        if self._last_t is not None and judged:
            dt = now - self._last_t
            if 0 < dt <= self.max_gap_sec:
                self.seated_sec += dt
                if is_warning(status):
                    self.bad_sec += dt
                    self.streak_sec = 0.0
                elif status != OCCLUDED:          # covered frames are neither good nor bad
                    self.good_sec += dt
                    self.streak_sec += dt
                    self.best_streak_sec = max(self.best_streak_sec, self.streak_sec)
        self._last_t = now if judged else None
        if alert_on and not self._last_alert:
            self.alerts += 1
        self._last_alert = alert_on

    @property
    def good_share(self) -> Optional[float]:
        judged = self.good_sec + self.bad_sec
        return None if judged < 1.0 else self.good_sec / judged

    def as_dict(self) -> dict[str, Optional[float]]:
        share = self.good_share
        return {"seated_sec": round(self.seated_sec, 1), "good_sec": round(self.good_sec, 1),
                "bad_sec": round(self.bad_sec, 1), "alerts": self.alerts,
                "good_pct": None if share is None else round(100.0 * share),
                "streak_sec": round(self.streak_sec, 1), "best_streak_sec": round(self.best_streak_sec, 1)}
