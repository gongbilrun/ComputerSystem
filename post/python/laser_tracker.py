"""Linux half of the tracking laser (VL53L0X on a pan servo, sketch/tracker.h).

What it does each frame (about once a second):

  camera -> servo set point
      The camera knows WHERE the head is sideways (its bearing), the laser
      knows how far. How a camera bearing maps to a servo angle depends on
      where the sensor was mounted, and a wrong guess makes the camera drag
      the servo away from the head (the 12-03 board log: the head was found
      at ~35 cm, the guess said ~78 cm, and the servo was pulled to its end).
      So the map is LEARNED (AimModel): every time the laser's own sweep
      finds the head (the nearest dip, see tracker.h), the servo angle is
      paired with the camera bearing at that moment. Two such pairs far
      enough apart give a line  servo = a + b * bearing. Until then the set
      point is only a hint: the MCU sweeps its whole range and the camera
      never pulls the servo. LaserGeometry (the measured or guessed mount)
      is only the starting guess and the 3D picture.

  checks: is it really the head?
      A sweep finds the NEAREST thing, and that can be the monitor edge or
      something on the desk. The camera knows when the head comes nearer or
      goes away (face size). If the head moved 3.5 cm or more and the laser
      reading did not follow, the laser is on a fixed object: its finds are
      dropped and the MCU sweeps again, skipping that angle. A reading that
      follows the head is "verified" and may be used even before the map is
      learned. With a learned map, a locked angle far from the prediction is
      not the head ("mismatch"); six in a row and the map is forgotten.

  reading -> distance for the rules (sensor fusion)
      The VL53L0X averages everything in its ~25 deg cone, so its reading
      is not the head's true distance (a wall behind pulls it long, a nearer
      head fills more of the cone: the change runs 0.6x to 2.2x of the real
      one in the simulation). Only CHANGES are used: posture.py gets
      nominal face distance + (laser change / learned ratio), the ratio
      learned against the camera's face size while the face is frontal, and
      the result is kept near what the camera allows. Nothing is passed to
      the rules until the map is learned: an unverified lock might be a wall.

Coordinates for the geometry guess, seen from the camera (top centre of
the monitor), in mm:  x + = image right = the seated person's LEFT,
z + = from the monitor toward the person.  Pure Python (tools/sim drives it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import posture as P

MODES = {0: "park", 1: "search", 2: "track", 3: "hold"}
TRUSTED_BIT = 1 << 24
RESCAN_SKIP_BIT = 1 << 25        # sweep again, skipping the current angle
RESCAN_BIT = 1 << 26             # sweep again (learning: a new pair)


@dataclass
class LaserGeometry:
    """Where the sensor is, as far as anyone measured. Only a starting guess
    for the servo and the drawing in the 3D view; the aim is learned."""
    side: str = "right"            # monitor side, seen by the SEATED PERSON: "right" or "left"
    offset_mm: float = 300.0       # sideways from the camera to the sensor
    forward_mm: float = 0.0        # sensor in front (+) of the camera's plane
    mount_inward_deg: float = 20.0 # servo centre turned this far toward the seat
    servo_center_deg: float = 90.0
    servo_direction: int = 1       # +1: larger servo angle turns the beam toward image right
    servo_min_deg: float = 40.0
    servo_max_deg: float = 140.0
    camera_hfov_deg: float = 70.0  # webcam horizontal field of view
    head_radius_mm: float = 80.0
    default_depth_mm: float = 780.0  # head centre depth for the first guess
    nominal_face_mm: float = 680.0   # distance handed to posture.py at the reference moment
    aim_gate_deg: float = 8.0      # locked angle vs learned map: farther = not the head
    gain_min: float = 0.5          # cone-mixing ratio limits
    gain_max: float = 2.5
    camera_band: float = 0.4       # fused change kept within camera change x (1 +/- this) ...
    camera_band_mm: float = 25.0   # ... +/- this

    @property
    def x(self) -> float:          # person's right = image left = negative x
        return -self.offset_mm if self.side == "right" else self.offset_mm

    @property
    def mount_deg(self) -> float:  # beam bearing at the servo centre (+ toward image right)
        return self.mount_inward_deg if self.x < 0 else -self.mount_inward_deg

    def beam_deg(self, servo_deg: float) -> float:
        return self.mount_deg + (servo_deg - self.servo_center_deg) * self.servo_direction

    def servo_for(self, beam_deg: float) -> float:
        s = self.servo_center_deg + (beam_deg - self.mount_deg) * self.servo_direction
        return min(self.servo_max_deg, max(self.servo_min_deg, s))

    def guess_servo(self, camera_deg: float, depth_mm: Optional[float] = None) -> float:
        z = depth_mm or self.default_depth_mm
        hx = z * math.tan(math.radians(camera_deg))
        return self.servo_for(math.degrees(math.atan2(hx - self.x, z - self.forward_mm)))


class AimModel:
    """servo = a + b * camera_bearing, learned from the laser's own finds."""

    MIN_SPREAD_DEG = 4.0       # camera bearings this far apart before a line is fitted
    MIN_PAIRS = 3
    MAX_RESIDUAL_DEG = 4.0     # finds farther than this from the line: not one consistent target
    MIN_SLOPE, MAX_SLOPE = 0.4, 4.0    # |b|: a fixed object gives ~0

    def __init__(self):
        self.pairs: list[tuple[float, float]] = []
        self.a = self.b = None
        self.bad = 0

    @property
    def trusted(self) -> bool:
        return self.b is not None

    def reset(self) -> None:
        self.pairs, self.a, self.b, self.bad = [], None, None, 0

    def drop_near(self, servo: float, width: float = 6.0) -> None:
        """Finds at this servo angle were a fixed object, not the head."""
        self.pairs = [(p, s) for p, s in self.pairs if abs(s - servo) > width]
        if self.trusted and len(self.pairs) < 2:
            self.a = self.b = None

    def predict(self, phi: float) -> Optional[float]:
        return None if self.b is None else self.a + self.b * phi

    def spread(self) -> float:
        ps = [p for p, _ in self.pairs]
        return (max(ps) - min(ps)) if ps else 0.0

    def add(self, phi: float, servo: float) -> str:
        """One find. Returns 'learned', 'static' (a fixed object), or ''."""
        self.pairs = (self.pairs + [(phi, servo)])[-12:]
        if len(self.pairs) < self.MIN_PAIRS or self.spread() < self.MIN_SPREAD_DEG:
            return ""
        n = len(self.pairs)
        mp = sum(p for p, _ in self.pairs) / n
        ms = sum(s for _, s in self.pairs) / n
        sxx = sum((p - mp) ** 2 for p, _ in self.pairs)
        b = sum((p - mp) * (s - ms) for p, s in self.pairs) / sxx
        a = ms - b * mp
        resid = max(abs(s - (a + b * p)) for p, s in self.pairs)
        if abs(b) < self.MIN_SLOPE and resid <= self.MAX_RESIDUAL_DEG:
            return "static"
        if abs(b) > self.MAX_SLOPE or resid > self.MAX_RESIDUAL_DEG:
            self.pairs = self.pairs[-2:]           # inconsistent finds: keep only the newest
            return ""
        if abs(b) < self.MIN_SLOPE:
            return ""
        was = self.trusted
        self.a, self.b = a, b
        return "" if was else "learned"


@dataclass
class Reading:
    """One frame of the laser, already turned into what the rules need."""
    mode: str = "off"
    servo_deg: Optional[float] = None
    raw_mm: Optional[float] = None         # along the beam
    depth_mm: Optional[float] = None       # head centre from the monitor plane (geometry guess, display)
    head_x_mm: Optional[float] = None
    distance_mm: Optional[float] = None    # what posture.py gets (None = do not use)
    status: str = "no_reply"               # ok / learning / not_locked / mismatch / out_of_range / no_reply
    camera_deg: Optional[float] = None     # head bearing seen by the camera
    laser_deg: Optional[float] = None
    target_servo_deg: Optional[float] = None
    gain: Optional[float] = None
    aim_trusted: bool = False

    def as_dict(self, geo: LaserGeometry) -> dict:
        r = lambda v, d=1: None if v is None else round(float(v), d)  # noqa: E731
        return {"mode": self.mode, "status": self.status, "servo_deg": r(self.servo_deg),
                "beam_deg": r(None if self.servo_deg is None else geo.beam_deg(self.servo_deg)),
                "raw_mm": r(self.raw_mm, 0), "depth_mm": r(self.depth_mm, 0),
                "head_x_mm": r(self.head_x_mm, 0), "distance_mm": r(self.distance_mm, 0),
                "side": geo.side, "offset_mm": geo.offset_mm, "forward_mm": geo.forward_mm,
                "mount_deg": r(geo.mount_deg), "camera_deg": r(self.camera_deg),
                "laser_deg": r(self.laser_deg), "gain": r(self.gain, 2),
                "aim_trusted": self.aim_trusted, "on_head": self.status == "ok"}


def head_pixel_x(metrics: Optional[P.Metrics]) -> Optional[float]:
    """Head centre on the image: ear centre, else eye centre, else nose."""
    if not metrics:
        return None
    if metrics.get("left_ear_x") is not None and metrics.get("right_ear_x") is not None:
        return float(metrics["ear_x"])
    if metrics.get("left_eye_x") is not None and metrics.get("right_eye_x") is not None:
        return (float(metrics["left_eye_x"]) + float(metrics["right_eye_x"])) / 2.0
    return None if metrics.get("nose_x") is None else float(metrics["nose_x"])


class LaserTracker:
    FACE_MM = 150.0              # ear to ear, for the camera's head distance
    MOVE_MM = 40.0               # head moved this much (camera) -> did the laser follow?
    STATIC_FORGET_FRAMES = 300   # a "fixed object" angle is tried again after a few minutes
    LEARN_RESCAN_DEG = 3.0       # head moved this far since the last find: sweep for a new pair
    LEARN_RESCAN_FRAMES = 6      # ... but at most every this many frames (~5 s)
    MISMATCH_LIMIT = 6
    EXPLORE_FRAMES = 10          # learning: an unproven lock this old -> look at the next candidate once
    LOST_LIMIT = 12              # frames a trusted map may point at nothing before it is dropped
    # The camera steers: its head bearing and face-size distance give the
    # servo angle through LaserGeometry, the MCU searches only +/-24 deg
    # around it and pulls back hard past 9 deg; the line tracer fine-tunes.
    # Locks that follow the head correct the mount error (bias).
    CAMERA_DRIVEN = True
    BIAS_RATE = 0.3              # share of a verified lock's offset taken into the bias
    BIAS_MAX_DEG = 45.0

    def __init__(self, geo: LaserGeometry, min_mm: float = 30.0, max_mm: float = 2000.0):
        self.geo = geo
        self.min_mm, self.max_mm = min_mm, max_mm
        self.aim = AimModel()
        self.last: Reading = Reading()
        self.frame = 0
        self._last_rescan = -100
        self._pending = 0                       # flags for the next set point
        self._last_find_phi: Optional[float] = None
        self._recent_raw: list[float] = []      # verified readings, for the reference
        self.ref_raw: Optional[float] = None
        self.ref_face: Optional[float] = None
        self.ref_eye: Optional[float] = None
        self.ref_tilt: Optional[float] = None
        self._ratios: list[float] = []
        self.gain = 1.0
        self.anchored_now = False               # True in the frame the distance reference was (re)set
        self.events: list[str] = []             # for the log: learned / static / forgot
        self.lock: Optional[dict] = None        # the current find and how it behaved
        self._lost = 0
        self.bias = 0.0                         # learned servo offset on top of the geometry
        self.geo_checked = False                # a lock that followed the head agreed with the camera angle
        self._tentative: Optional[tuple[float, int]] = None   # candidate skipped once while learning
        self._tentative_miss = 0
        self.static_angles: list[tuple[float, int]] = []   # (servo angle, frame): fixed objects, forgotten later

    @property
    def ref_distance(self) -> float:
        return self.geo.nominal_face_mm

    # ------------------------------------------------------------ camera
    def camera_bearing(self, metrics: Optional[P.Metrics], frame_w: int) -> Optional[float]:
        u = head_pixel_x(metrics)
        if u is None:
            return None
        f = (frame_w / 2.0) / math.tan(math.radians(self.geo.camera_hfov_deg) / 2.0)
        return math.degrees(math.atan((u - frame_w / 2.0) / f))

    def camera_depth(self, metrics: Optional[P.Metrics], frame_w: int) -> Optional[float]:
        """Rough camera-to-head distance from the face width (for CHANGES only)."""
        if not metrics or not metrics.get("face_width"):
            return None
        f = (frame_w / 2.0) / math.tan(math.radians(self.geo.camera_hfov_deg) / 2.0)
        return f * self.FACE_MM / float(metrics["face_width"])

    def set_point(self, metrics: Optional[P.Metrics], frame_w: int) -> Optional[tuple[float, float, int]]:
        """(servo angle, expected reading, flags) toward the head the camera
        sees, or None when nobody is seen."""
        phi = self.camera_bearing(metrics, frame_w)
        flags, self._pending = self._pending, 0
        if phi is None:
            return None
        g = self.geo
        expect = sorted(self._recent_raw)[len(self._recent_raw) // 2] if self._recent_raw else 0.0
        if self.aim.trusted:
            servo = min(g.servo_max_deg, max(g.servo_min_deg, self.aim.predict(phi)))
            flags |= TRUSTED_BIT
        elif self.CAMERA_DRIVEN:
            servo = self.camera_servo(metrics, frame_w)       # the camera says where; the MCU stays near it
            flags |= TRUSTED_BIT
        else:
            servo, expect = g.guess_servo(phi), 0.0          # a hint only: the MCU sweeps everything
        self.last.target_servo_deg = servo
        return servo, expect, flags

    def camera_servo(self, metrics: Optional[P.Metrics], frame_w: int) -> Optional[float]:
        """Servo angle toward the head from the camera alone: bearing + face-size
        distance through the mount geometry, plus the learned bias."""
        phi = self.camera_bearing(metrics, frame_w)
        if phi is None:
            return None
        g = self.geo
        s = g.guess_servo(phi, self.camera_depth(metrics, frame_w)) + self.bias
        return min(g.servo_max_deg, max(g.servo_min_deg, s))

    def _raw_plausible(self, raw: float, metrics: Optional[P.Metrics], frame_w: int) -> bool:
        """Does the reading fit a head where the camera sees it? Sensor-to-head
        distance from the geometry; the cone reads long (background mixed in),
        never much short. A wall far behind or the monitor right next to the
        sensor does not fit."""
        phi, z = self.camera_bearing(metrics, frame_w), self.camera_depth(metrics, frame_w)
        if phi is None or z is None:
            return False
        g = self.geo
        hx = z * math.tan(math.radians(phi))
        expect = math.hypot(hx - g.x, z - g.forward_mm) - g.head_radius_mm
        return expect - 150.0 <= raw <= expect + 250.0

    def fixed_packed(self) -> int:
        """Angles of fixed objects for the MCU to skip (set_servo_fixed)."""
        self.static_angles = [(a, f) for a, f in self.static_angles if self.frame - f < self.STATIC_FORGET_FRAMES]
        angles = self.static_angles[-3:]
        if self._tentative is not None:
            angles = (angles + [self._tentative])[-3:]
        p = 0
        for i, (a, _) in enumerate(angles):
            p |= (int(round(a * 2)) + 1) << (9 * i)
        return p

    @staticmethod
    def pack_set_point(sp) -> int:
        if sp is None:
            return -1
        servo, expect, flags = sp if len(sp) == 3 else (sp[0], sp[1], 0)
        return (flags | int(min(4095, max(0, round(expect)))) * 4096
                | int(min(4095, max(0, round(servo * 10)))))

    # ------------------------------------------------------------ laser
    @staticmethod
    def unpack(value: int) -> tuple[str, float, Optional[float]]:
        value = int(value)
        mm = value & 0x3FFF
        servo = ((value >> 14) & 0xFFF) / 10.0
        mode = MODES.get((value >> 26) & 0x7, "park")
        return mode, servo, (float(mm) if mm > 0 else None)

    def _rescan(self, skip: bool) -> None:
        self._pending |= RESCAN_SKIP_BIT if skip else RESCAN_BIT
        self._last_rescan = self.frame

    def measure(self, packed: Optional[int], metrics: Optional[P.Metrics], frame_w: int) -> Reading:
        """Turn the MCU's (mode, servo angle, reading) into the rules' distance."""
        self.frame += 1
        self.anchored_now = False
        self.events = []
        g = self.geo
        prev_mode = self.last.mode
        rd = Reading(camera_deg=self.camera_bearing(metrics, frame_w),
                     target_servo_deg=self.last.target_servo_deg)
        if packed is None:
            rd.aim_trusted, rd.gain = self.aim.trusted, self.gain
            self.last = rd
            return rd
        rd.mode, rd.servo_deg, rd.raw_mm = self.unpack(packed)
        locked = rd.mode in ("track", "hold") and rd.raw_mm is not None
        covered = bool(metrics and (metrics.get("hand_near_face") or metrics.get("arm_raised")))
        phi = rd.camera_deg

        if not locked:
            rd.status = "not_locked"
        elif not self.min_mm <= rd.raw_mm <= self.max_mm:
            rd.status = "out_of_range"
        else:
            # display-only position from the geometry guess
            b = math.radians(g.beam_deg(rd.servo_deg))
            reach = rd.raw_mm + g.head_radius_mm
            rd.head_x_mm = g.x + reach * math.sin(b)
            rd.depth_mm = g.forward_mm + reach * math.cos(b)
            rd.laser_deg = g.beam_deg(rd.servo_deg)

            cam_z = None if covered else self.camera_depth(metrics, frame_w)
            # a fresh find (the sweep just ended): pair it with the camera bearing
            self.static_angles = [(a, f) for a, f in self.static_angles if self.frame - f < self.STATIC_FORGET_FRAMES]
            known_static = any(abs(rd.servo_deg - a) <= 6.0 for a, _ in self.static_angles)
            if prev_mode == "search" and known_static:
                # the sweep found that fixed object again: skip it straight away
                self.lock = None
                self._rescan(skip=True)
            elif prev_mode == "search" or self.lock is None or abs(rd.servo_deg - self.lock["servo"]) > 12.0:
                self.lock = {"servo": rd.servo_deg, "raw0": rd.raw_mm, "cam0": cam_z,
                             "head": 0, "static": 0, "verified": False,
                             "shape0": self._face_shape(metrics), "born": self.frame}
                if prev_mode == "search" and phi is not None and not covered:
                    result = self.aim.add(phi, rd.servo_deg)
                    self._last_find_phi = phi
                    if result == "static":
                        self.events.append("static")
                        self._mark_static(rd.servo_deg)
                        self.lock = None
                        self._rescan(skip=True)
                    elif result == "learned":
                        self.events.append("learned")
            pred = self.aim.predict(phi) if (self.aim.trusted and phi is not None) else None
            if pred is not None and not (g.servo_min_deg + 2 <= pred <= g.servo_max_deg - 2):
                pred = None                                    # map says "out of reach": cannot check
            cam_pred = None if (pred is not None or not self.CAMERA_DRIVEN or covered) \
                else self.camera_servo(metrics, frame_w)
            agrees = pred is not None and abs(rd.servo_deg - pred) <= g.aim_gate_deg
            if self.lock is not None and prev_mode != "search" and not agrees:
                # the learned map vouches for this angle: no need to doubt it
                self._check_lock(rd.raw_mm, cam_z, metrics)
            if self.lock is None:
                rd.status = "learning"
            elif pred is not None:
                if abs(rd.servo_deg - pred) > g.aim_gate_deg:
                    rd.status = "mismatch"
                    self.aim.bad += 1
                    if self.aim.bad >= self.MISMATCH_LIMIT:
                        self.events.append("forgot")
                        self.aim.reset()
                        self._unanchor()
                        self._rescan(skip=True)
                else:
                    self.aim.bad = 0
                    rd.status = "ok"
            elif self.lock["verified"]:
                rd.status = "ok"                              # followed the head: usable before the map
                if cam_pred is not None:                      # ... and tells how far the geometry is off
                    if abs(rd.servo_deg - cam_pred) <= g.aim_gate_deg:
                        self.geo_checked = True
                    self.bias += self.BIAS_RATE * (rd.servo_deg - cam_pred)
                    self.bias = max(-self.BIAS_MAX_DEG, min(self.BIAS_MAX_DEG, self.bias))
            elif (cam_pred is not None and abs(rd.servo_deg - cam_pred) <= g.aim_gate_deg
                    and (self.geo_checked or self._raw_plausible(rd.raw_mm, metrics, frame_w))):
                rd.status = "ok"                              # where the camera says the head is, at a head's distance
            else:
                rd.status = "learning"
            # still learning and this lock has not shown it follows the head:
            # look once at the next candidate (the nearest thing is often a
            # pen holder or the monitor edge, not the head)
            if (not self.aim.trusted and not self.CAMERA_DRIVEN and self.lock is not None
                    and not self.lock["verified"] and self._tentative is None and not covered
                    and self.frame - self.lock["born"] >= self.EXPLORE_FRAMES):
                self._tentative = (self.lock["servo"], self.frame)
                self.lock = None
                self._rescan(skip=True)
            elif (self._tentative is not None and self.lock is not None and not self.lock["verified"]
                    and self.frame - self.lock["born"] >= 2 * self.EXPLORE_FRAMES
                    and abs(self.lock["servo"] - self._tentative[0]) > 6.0):
                self._tentative = None          # the other candidate is no better: try both again
            if self.lock is not None and self.lock["verified"] and self._tentative is not None \
                    and abs(self.lock["servo"] - self._tentative[0]) <= 6.0:
                self._tentative = None          # the skipped one was the head after all
            if not self.aim.trusted and not self.CAMERA_DRIVEN and self.lock is not None:
                # ask for another find once the head has moved sideways enough
                if (phi is not None and self._last_find_phi is not None and not covered
                        and abs(phi - self._last_find_phi) >= self.LEARN_RESCAN_DEG
                        and self.frame - self._last_rescan >= self.LEARN_RESCAN_FRAMES):
                    self._rescan(skip=False)

            if rd.status == "ok":
                self._recent_raw = (self._recent_raw + [rd.raw_mm])[-8:]
                if self.ref_raw is None and len(self._recent_raw) >= 3:
                    self._anchor()
                rd.distance_mm = self._fuse(rd.raw_mm, metrics)
        # skipped a candidate and the sweep finds nothing else: bring it back
        if self._tentative is not None and rd.status == "not_locked":
            self._tentative_miss += 1
            if self._tentative_miss >= 6:
                self._tentative, self._tentative_miss = None, 0
        else:
            self._tentative_miss = 0
        if self._tentative is not None and (self.aim.trusted or self.frame - self._tentative[1] > 150):
            self._tentative = None
        # a trusted map that keeps pointing nowhere (servo pinned at a limit,
        # nothing found, or "out of reach") while the camera sees the face is wrong
        if self.aim.trusted and phi is not None and not covered:
            pred_any = self.aim.predict(phi)
            off_range = not (g.servo_min_deg + 2 <= pred_any <= g.servo_max_deg - 2)
            if rd.status in ("not_locked", "out_of_range") or off_range:
                self._lost += 1
                if self._lost >= self.LOST_LIMIT:
                    self.events.append("forgot")
                    self.aim.reset()
                    self._unanchor()
                    self._rescan(skip=False)
                    self._lost = 0
            else:
                self._lost = 0
        rd.aim_trusted, rd.gain = self.aim.trusted, self.gain
        self.last = rd
        return rd

    def _mark_static(self, servo: float) -> None:
        self.aim.drop_near(servo)
        self.static_angles = [(a, f) for a, f in self.static_angles if abs(a - servo) > 4.0]
        self.static_angles = (self.static_angles + [(servo, self.frame)])[-3:]

    @staticmethod
    def _face_shape(metrics: Optional[P.Metrics]) -> Optional[tuple[float, float]]:
        """(eye distance / face width, head tilt): changes when the head turns or tilts."""
        if not metrics or not metrics.get("face_width") or not metrics.get("eye_dist") \
                or metrics.get("head_tilt_deg") is None:
            return None
        return float(metrics["eye_dist"]) / float(metrics["face_width"]), float(metrics["head_tilt_deg"])

    def _check_lock(self, raw: float, cam_z: Optional[float], metrics: Optional[P.Metrics]) -> None:
        """Did the reading follow the head? A fixed object does not. Only
        frames with the face as it was at the find: a turned or tilted face
        looks narrower, which would read as 'farther'."""
        lk = self.lock
        if lk is None or cam_z is None:
            return
        shape = self._face_shape(metrics)
        if lk["shape0"] is None:
            lk["shape0"] = shape
        if shape is None or lk["shape0"] is None or abs(shape[0] / lk["shape0"][0] - 1.0) > 0.08 \
                or abs(shape[1] - lk["shape0"][1]) > 6.0:
            return
        # medians of 3 frames on both ends: single-frame face-size noise is ±2-3 %
        lk.setdefault("hist", []).append((cam_z, raw))
        hist = lk["hist"]
        if len(hist) < 3:
            return
        med = lambda xs: sorted(xs)[len(xs) // 2]
        if lk.get("ref") is None:
            lk["ref"] = (med([c for c, _ in hist[-3:]]), med([r for _, r in hist[-3:]]))
            return
        cur = (med([c for c, _ in hist[-3:]]), med([r for _, r in hist[-3:]]))
        d_cam, d_raw = cur[0] - lk["ref"][0], cur[1] - lk["ref"][1]
        if abs(d_cam) < self.MOVE_MM:
            return
        if d_raw * d_cam > 0 and abs(d_raw) >= 0.3 * abs(d_cam):
            lk["head"] += 1
            lk["verified"] = True
        elif abs(d_raw) < 0.2 * abs(d_cam):
            lk["static"] += 1
        lk["ref"], lk["hist"] = cur, []                      # next movement is judged afresh
        if lk["static"] >= 3 and lk["static"] > 2 * lk["head"]:
            self.events.append("static")
            self._mark_static(lk["servo"])
            self.lock = None
            self._unanchor()
            self._rescan(skip=True)

    # ------------------------------------------------------------ fusion
    def _anchor(self) -> None:
        raws = sorted(self._recent_raw)
        self.ref_raw = raws[len(raws) // 2]
        self._ratios, self.gain = [], 1.0
        self.anchored_now = True

    def _unanchor(self) -> None:
        self.ref_raw = None
        self._recent_raw = []

    def set_reference(self, baseline: dict) -> None:
        """Calibration finished: the camera's reference is the calibrated
        face; the laser's is its recent verified readings (if any)."""
        self.ref_face = baseline.get("face_width")
        self.ref_eye = baseline.get("eye_dist")
        self.ref_tilt = baseline.get("head_tilt_deg")
        if self._recent_raw:
            self._anchor()
        else:
            self.ref_raw = None

    def camera_change(self, metrics: Optional[P.Metrics]) -> Optional[float]:
        """Head distance change (mm, - = nearer) from the face size, only while
        the face is frontal and upright (turning or tilting shrinks it)."""
        if not metrics or not self.ref_face or not metrics.get("face_width"):
            return None
        fs = float(metrics["face_width"]) / float(self.ref_face)
        if self.ref_eye and metrics.get("eye_dist"):
            es = float(metrics["eye_dist"]) / float(self.ref_eye)
            if abs(es / fs - 1.0) > 0.08:                 # turned: eyes and ears disagree
                return None
        else:
            return None
        if self.ref_tilt is not None and metrics.get("head_tilt_deg") is not None \
                and abs(float(metrics["head_tilt_deg"]) - float(self.ref_tilt)) > 8.0:
            return None
        if metrics.get("hand_near_face") or metrics.get("arm_raised"):
            return None
        return (self.ref_distance + self.geo.head_radius_mm) * (1.0 / fs - 1.0)

    def _fuse(self, raw: float, metrics: Optional[P.Metrics]) -> Optional[float]:
        if self.ref_raw is None:
            return None
        g = self.geo
        d_raw = raw - self.ref_raw
        d_cam = self.camera_change(metrics)
        if d_cam is not None and abs(d_cam) >= 25.0 and d_raw * d_cam > 0:
            self._ratios = (self._ratios + [d_raw / d_cam])[-30:]
            if len(self._ratios) >= 3:
                rs = sorted(self._ratios)
                self.gain = min(g.gain_max, max(g.gain_min, rs[len(rs) // 2]))
        change = d_raw / self.gain
        if d_cam is not None:
            lo = min(d_cam * (1 - g.camera_band), d_cam * (1 + g.camera_band)) - g.camera_band_mm
            hi = max(d_cam * (1 - g.camera_band), d_cam * (1 + g.camera_band)) + g.camera_band_mm
            change = min(hi, max(lo, change))
        return self.ref_distance + change

    def forget_person(self) -> None:
        """New person in the chair: keep the learned aim (the sensor did not
        move), start the distance reference afresh."""
        self._unanchor()
        self._ratios, self.gain = [], 1.0
        self.ref_face = None
        self.lock = None
