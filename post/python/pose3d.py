"""3D upper-body posture for the visitor screen's rotatable figure.

Turns one frame's 2D measurements (posture.extract_metrics) plus the laser
into a few joint angles RELATIVE TO THE CALIBRATED UPRIGHT POSTURE, so the
browser can pose a 3D mannequin that the visitor can turn around (side view
shows a turtle neck far better than the front camera does).

Only for display. Judgment stays in posture.py; nothing here changes a
warning, the LEDs or the CSV.

Geometry (checked against the synthetic body in tools/sim): an upright
person ~0.7 m from the camera, ear-to-ear ~150 mm, hips ~480 mm below the
shoulders, nose ~95 mm in front of the ears.

Image left/right vs the figure: YOLO's "left" is the person's own left.
All signs below are in the PERSON's frame:
  body_pitch  + = upper body leaning toward the screen (deg)
  body_roll   + = upper body leaning to the person's LEFT (left shoulder down)
  neck_fwd    + = head pushed forward of the shoulders (mm, turtle neck)
  head_pitch  + = chin down (deg, absolute: includes the body's lean)
  head_roll   + = head tilted toward the person's LEFT shoulder (absolute)
  head_yaw    + = face turned to the person's LEFT (deg)
  head_shift  + = head moved toward the person's LEFT (mm)
"""

from __future__ import annotations

import math
from typing import Optional

import posture as P

FACE_MM = 150.0            # ear to ear
NOSE_AHEAD_MM = 95.0       # nose in front of the ear axis
TORSO_MM = 480.0           # hips to shoulders
HEAD_ARM_MM = 700.0        # hips to ears (head travels this much farther than the shoulders)
SHOULDER_MM = 380.0
LASER_TO_EARS_MM = 50.0    # laser hits the face, the ears are behind it
SHOULDER_BEHIND_EARS_MM = 20.0
DEFAULT_DISTANCE_MM = 700.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _asin_deg(x: float) -> float:
    return math.degrees(math.asin(_clamp(x, -1.0, 1.0)))


def _arm(metrics: P.Metrics, side: str, body_roll: float) -> Optional[dict]:
    """Upper arm and forearm angle in the front plane for a RAISED arm or a
    hand at the face, from the 2D points (deg, 0 = hanging down, + = out to
    the person's own side). None = resting (the page draws hands on the desk):
    a hand on the desk is foreshortened in a front camera and its 2D angle
    would draw a hanging arm."""
    sh = (metrics.get(f"{side}_shoulder_x"), metrics.get(f"{side}_shoulder_y"))
    el = (metrics.get(f"{side}_elbow_x"), metrics.get(f"{side}_elbow_y"))
    wr = (metrics.get(f"{side}_wrist_x"), metrics.get(f"{side}_wrist_y"))
    if None in sh:
        return None
    raised = None not in el and el[1] < sh[1] + 0.10 * (metrics.get("shoulder_width") or 150.0)
    wrist_up = None not in wr and wr[1] < sh[1]
    if not (raised or wrist_up):
        return None
    # image x grows toward the person's LEFT; "outward" is + for both arms
    out = 1.0 if side == "left" else -1.0

    def angle(a, b):          # 0 = straight down, 90 = horizontal outward, 180 = straight up
        dx, dy = (b[0] - a[0]) * out, b[1] - a[1]
        return math.degrees(math.atan2(dx, dy))

    if None not in el:
        upper = angle(sh, el)
        fore = angle(el, wr) if None not in wr else upper
    else:                     # elbow out of frame, wrist above the shoulder: arm up
        upper = fore = angle(sh, wr)
    sign = 1.0 if side == "left" else -1.0          # remove the body's own tilt
    return {"upper": round(upper - sign * body_roll, 1), "fore": round(fore - sign * body_roll, 1),
            "face": bool(metrics.get("hand_near_face")) and not raised}


def estimate(metrics: Optional[P.Metrics], baseline: dict, distance_mm: Optional[float],
             cfg: P.Config) -> Optional[dict]:
    """Joint angles for the figure, or None when nobody is seen.
    Before calibration (no baseline) the figure sits upright with only the
    arms following, so the visitor sees it react from the start.
    A value of None means "keep the last one" (see the end)."""
    if not metrics:
        return None
    b = baseline or {}

    def scale(value, base):
        return None if value is None or not base else float(value) / float(base)

    def dev(key):
        v, v0 = metrics.get(key), b.get(key)
        return None if v is None or v0 is None else float(v) - float(v0)

    d0 = b.get("distance_mm") or DEFAULT_DISTANCE_MM
    z_ears0 = float(d0) + LASER_TO_EARS_MM
    z_sh0 = z_ears0 + SHOULDER_BEHIND_EARS_MM
    lead = HEAD_ARM_MM - TORSO_MM            # the head's extra travel in a lean, per unit

    eye_scale = scale(metrics.get("eye_dist"), b.get("eye_dist"))
    eyes_ok = eye_scale is not None and eye_scale >= cfg.eye_fallback_min_ratio
    face_scale = scale(metrics.get("face_width"), b.get("face_width"))
    shoulder_scale = scale(metrics.get("shoulder_width"), b.get("shoulder_width"))
    tilt = dev("head_tilt_deg") if eyes_ok else None

    # ---- toward the screen. A front camera only sees "bigger": the shoulders
    # came S mm nearer, the head Hf mm. Pulling the chair in moves both alike,
    # a lean about the hips moves the head 700/480 as far as the shoulders, a
    # turtle neck moves the head alone. Take the smallest lean both allow;
    # the rest of the head's travel is the neck, the rest of the shoulders'
    # travel is the chair (not drawn).
    S = None if shoulder_scale is None else z_sh0 * (1.0 - 1.0 / shoulder_scale)
    head_scale = face_scale if face_scale is not None else (eye_scale if eyes_ok else None)
    turned = eye_scale is not None and (not eyes_ok or (face_scale is not None and eye_scale < 0.8 * face_scale))
    if head_scale is not None and face_scale is not None and tilt is not None:
        # tilted ears look closer together on the image
        head_scale /= max(0.7, math.cos(math.radians(min(abs(tilt), 45.0))))
    Hf = None if (head_scale is None or turned) else z_ears0 * (1.0 - 1.0 / head_scale)
    if Hf is None and not turned and cfg.use_distance and distance_mm is not None and b.get("distance_mm") is not None:
        Hf = float(b["distance_mm"]) - float(distance_mm)                   # the laser sees the face
    body_pitch, neck_fwd = 0.0, None
    if S is not None and Hf is not None:
        D = Hf - S
        if S > 0 and D > 0:
            s = min(S / TORSO_MM, D / lead)
        elif S < 0 and D < 0:
            s = max(S / TORSO_MM, D / lead)
        else:
            s = 0.0
        body_pitch = _clamp(_asin_deg(s), -15.0, 45.0)
        neck_fwd = D - lead * math.sin(math.radians(body_pitch))
    elif Hf is not None:
        neck_fwd = Hf
    if neck_fwd is not None:
        neck_fwd = _clamp(neck_fwd, -20.0, 120.0)

    # ---- chin down: the nose drop below the ears grows by NOSE_AHEAD*sin(pitch)
    head_pitch = 0.0
    y, fw = metrics.get("nose_ear_y_diff"), metrics.get("face_width")
    y0, fw0 = b.get("nose_ear_y_diff"), b.get("face_width")
    if None not in (y, fw, y0, fw0) and fw and fw0:
        drop = float(y) / float(fw) - float(y0) / float(fw0)              # in face widths
        head_pitch = _asin_deg(drop * FACE_MM / NOSE_AHEAD_MM)
    elif eyes_ok and dev("pitch") is not None:
        head_pitch = _asin_deg(dev("pitch") * 0.9)
    head_pitch = _clamp(head_pitch, -40.0, 60.0)

    # ---- sideways (+ = the person's LEFT side lower / toward the LEFT)
    body_roll = _clamp(dev("shoulder_tilt_deg") or 0.0, -30.0, 30.0)
    head_roll = _clamp(tilt if tilt is not None else body_roll, -45.0, 45.0)
    off = dev("head_offset_ratio") if eyes_ok else None
    head_shift = 0.0 if off is None else off * SHOULDER_MM
    # relative to the shoulders, minus what the body tilt carries along
    head_shift = _clamp(head_shift - lead * math.sin(math.radians(body_roll)), -100.0, 100.0)

    # ---- face turned away: the eyes come together, the nose goes to one side
    head_yaw = 0.0
    if eye_scale is not None and b.get("eye_dist"):
        ref = face_scale if (face_scale is not None and eyes_ok) else (shoulder_scale or 1.0)
        ratio = _clamp(eye_scale / max(ref, 1e-6), 0.0, 1.0)
        if ratio < 0.92:
            yaw = math.degrees(math.acos(ratio))
            nx, lx, rx = metrics.get("nose_x"), metrics.get("left_eye_x"), metrics.get("right_eye_x")
            if None not in (nx, lx, rx):
                side = float(nx) - (float(lx) + float(rx)) / 2.0              # + = nose toward the person's left
            else:
                side = 1.0 if (metrics.get("left_ear_conf") or 1) < (metrics.get("right_ear_conf") or 1) else -1.0
            head_yaw = _clamp(math.copysign(yaw, side), -80.0, 80.0)

    if not b:
        body_pitch = head_pitch = body_roll = head_roll = head_shift = head_yaw = 0.0
        neck_fwd = 0.0
    # An arm up drags the shoulder points, a hand on the face moves the face
    # points: those numbers are not the posture. None = the page keeps the
    # last good value (the judge pauses in the same frames).
    keep_body = bool(metrics.get("arm_raised")) or any(
        (metrics.get(k) if metrics.get(k) is not None else 1.0) < cfg.occluded_min_shoulder_conf
        for k in ("left_shoulder_conf", "right_shoulder_conf"))
    keep_head = keep_body or bool(metrics.get("hand_near_face"))

    def r(v, d=1):
        return None if v is None else round(float(v), d)

    return {
        "body_pitch": None if keep_body else r(body_pitch),
        "body_roll": None if keep_body else r(body_roll),
        "neck_fwd": None if keep_head else r(neck_fwd, 0),
        "head_pitch": None if keep_head else r(head_pitch),
        "head_roll": None if keep_head else r(head_roll),
        "head_yaw": None if keep_head else r(head_yaw),
        "head_shift": None if keep_head else r(head_shift, 0),
        "arms": {"left": _arm(metrics, "left", body_roll), "right": _arm(metrics, "right", body_roll)},
    }
