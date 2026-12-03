"""Synthetic people for posture.py (tools/sim).

Synthetic guided test for posture.py.

A simple 3D upper-body model (head + shoulders + arms) is posed, projected
with a pinhole camera fitted to the real 12-03 calibration frame, given
YOLO-like jitter, and fed through posture.Monitor exactly like main.py does.
"""
import sys, csv, math, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]          # the app folder
sys.path.insert(0, str(ROOT / 'python'))
import posture as P

CFG = dict(alert_enabled=True, bad_posture_hold_sec=5.0, use_distance=True, hysteresis_relax=0.75,
           tolerance=1.12, distance_invariant=True, calibration_duration=5.0,
           min_calibration_samples=5, recalibrate_after_absent_sec=6.0)
W, H, CX, CY = 640, 480, 320.0, 240.0
CAM_V_SHIFT = 0.0                  # +px = camera tilted up (head lower in the picture)
FPS_DT = 0.82                      # 1.22 frames/s measured on the board
SETTLE = 2.0

# ---------------- body model from the real calibration frame ----------------
# body model: the 12-03 calibration frame (any CSV of this app works; the first row is calibration)
BODY_CSV = ROOT / 'data' / 'posture_yolo_2d_20261203_131317.csv'
row = next(csv.DictReader(open(BODY_CSV, encoding='utf-8')))
def uv(n): return float(row[n + '_x']), float(row[n + '_y'])
EAR_MM = 150.0
Z_EAR = 760.0                      # ears ~ laser (710 to face front) + 50
F = (float(row['face_width']) * Z_EAR) / EAR_MM
DEPTH = {'nose': -95, 'left_eye': -75, 'right_eye': -75, 'left_ear': 0, 'right_ear': 0,
         'left_shoulder': 20, 'right_shoulder': 20, 'left_elbow': 0, 'right_elbow': 0,
         'left_wrist': -150, 'right_wrist': -150}
KP = {'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4, 'left_shoulder': 5,
      'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8, 'left_wrist': 9, 'right_wrist': 10}
HEAD = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear']
BASE3D = {}
for n, dz in DEPTH.items():
    u, v = uv(n); z = Z_EAR + dz
    BASE3D[n] = np.array([(u - CX) * z / F, (v - CY) * z / F, z])
CONF = {n: float(row[n + '_confidence']) for n in KP}


def rot(axis, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    if axis == 'x':   return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':   return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Person:
    def __init__(self, rng, scale=1.0, dz=0.0, dx=0.0, natural_tilt=0.0, natural_head=0.0):
        self.rng = rng
        c = (BASE3D['left_shoulder'] + BASE3D['right_shoulder']) / 2
        self.pts = {}
        for n, p in BASE3D.items():           # body size and seat position
            q = c + (p - c) * scale
            self.pts[n] = q + np.array([dx, 0, dz])
        self.pose = {}
        self.natural = (natural_tilt, natural_head)
        self.sway = np.zeros(3)

    def pose_points(self, pose):
        """3D points (camera mm) of the posed body, current sway included."""
        p = {n: v.copy() for n, v in self.pts.items()}
        g = lambda k: pose.get(k, 0.0)
        sh_c = (p['left_shoulder'] + p['right_shoulder']) / 2
        ear_c = (p['left_ear'] + p['right_ear']) / 2
        hip = sh_c + np.array([0, 480, 30])
        neck_low = sh_c + np.array([0, -50, 0])          # C7
        neck_up = ear_c + np.array([0, 45, 15])          # C1
        nt, nh = self.natural
        g = lambda k: pose.get(k, 0.0)
        # --- arms
        if g('arms_up'):
            for side, sgn in (('left', 1), ('right', -1)):
                if g('arms_up') == 2 or side == 'left':
                    s = p[side + '_shoulder']
                    p[side + '_elbow'] = s + np.array([sgn * 90, -200, 0])
                    p[side + '_wrist'] = s + np.array([sgn * 40, -430, -20])
                    p[side + '_shoulder'] = s + np.array([-sgn * 25, -40, 0])   # YOLO drags the point
        if g('hand_face'):
            p['right_wrist'] = (p['nose'] + p['right_eye']) / 2 + np.array([-10, 40, -40])
            p['right_elbow'] = p['right_shoulder'] + np.array([20, 120, -150])
        # --- head relative to neck
        head_R = (rot('z', nh + g('head_roll')) @ rot('x', g('head_pitch')) @ rot('y', g('head_yaw')))
        for n in HEAD:
            p[n] = neck_up + head_R @ (p[n] - neck_up)
        if g('neck_fwd'):                                 # turtle: head slides forward, chin pokes
            for n in HEAD:
                p[n] = p[n] + np.array([0, 0.25 * g('neck_fwd'), -g('neck_fwd')])
        # --- whole upper body about the hips
        body_R = rot('z', nt + g('body_roll')) @ rot('x', g('body_pitch'))
        for n in p:
            p[n] = hip + body_R @ (p[n] - hip)
        if g('body_pitch'):                               # keep looking at the screen
            ec = (p['left_ear'] + p['right_ear']) / 2 + np.array([0, 45, 15])
            Rb = rot('x', -0.5 * g('body_pitch'))
            for n in HEAD:
                p[n] = ec + Rb @ (p[n] - ec)
        # --- chair / seat
        for n in p:
            p[n] = p[n] + np.array([g('seat_dx'), 0, g('seat_dz')]) + self.sway
        return p

    # pose parameters (all 0 = calibrated upright posture)
    def render(self, pose, noise=0.8, conf_scale=1.0, drop=0.0, laser_noise=12.0, cam_roll=0.0):
        p = self.pose_points(pose)
        g = lambda k: pose.get(k, 0.0)
        sh_c = (self.pts['left_shoulder'] + self.pts['right_shoulder']) / 2
        self.last3d = p
        # slow natural sway
        self.sway = 0.9 * self.sway + self.rng.normal(0, [2.0, 1.0, 3.0])
        # --- project
        kp = np.zeros((17, 3))
        Rc = rot('z', cam_roll)
        for n, i in KP.items():
            x, y, z = p[n]
            u = F * x / z + CX; v = F * y / z + CY + CAM_V_SHIFT
            if cam_roll:
                u, v = (Rc[:2, :2] @ np.array([u - CX, v - CY])) + [CX, CY]
            sd = noise * (1.5 if n.endswith('ear') else 1.0)
            c = CONF[n] * conf_scale
            if g('head_yaw') and abs(g('head_yaw')) > 35 and n == ('left_ear' if g('head_yaw') > 0 else 'right_ear'):
                c = 0.15                                  # far ear hidden
            if g('hand_face') and n in ('nose', 'right_eye'):
                c = 0.45
            if drop and self.rng.random() < drop:
                c = 0.1
            kp[i] = [u + self.rng.normal(0, sd), v + self.rng.normal(0, sd), min(c + self.rng.normal(0, 0.02), 0.999)]
        # laser at the face front (falls back to the chest when the head leaves the beam)
        face_z = (p['nose'][2] + p['left_eye'][2] + p['right_eye'][2]) / 3 + 35
        head_x = (p['nose'][0] - self.pts['nose'][0])
        laser = face_z if abs(head_x) < 90 else (sh_c[2] - 40 + g('seat_dz'))
        laser = laser + self.rng.normal(0, laser_noise)
        return kp, laser


# ---------------- guided sequences (same as main.py) ----------------
BASIC = [
    ("GOOD", 10, "바르게 앉기", {}),
    ("TURTLE", 12, "거북목: 목만 앞으로", {'neck_fwd': 'T'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("TURTLE", 12, "고개 숙이기", {'head_pitch': 'D'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("FORWARD", 12, "상체 앞으로 숙이기", {'body_pitch': 'F'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("SIDE", 12, "몸 한쪽으로 기울이기", {'body_roll': 'S'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("SIDE", 12, "귀만 어깨 쪽으로 기울이기", {'head_roll': 'R'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("GOOD", 10, "고개만 옆으로 돌리기", {'head_yaw': 'Y'}),
    ("GOOD", 10, "바르게 앉기", {}),
    ("GOOD", 10, "두 팔 머리 위로 (기지개)", {'arms_up': 2}),
    ("GOOD", 10, "한 팔만 들기", {'arms_up': 1}),
    ("GOOD", 10, "한 손으로 얼굴 가리기", {'hand_face': 1}),
    ("GOOD", 10, "바르게 앉기", {}),
]
EDGE = [
    ("GOOD", 10, "바르게 앉기", {}, {}),
    ("", 8, "의자 20cm 앞으로", {'seat_dz': -200}, {}),
    ("GOOD", 15, "당긴 자리에서 바르게", {'seat_dz': -200}, {}),
    ("", 8, "의자 20cm 뒤로", {'seat_dz': 200}, {}),
    ("GOOD", 15, "민 자리에서 바르게", {'seat_dz': 200}, {}),
    ("", 8, "원래 자리로", {}, {}),
    ("GOOD", 15, "카메라 3° 기울어짐 (보정 실패 가정)", {}, {'cam_roll': 3.0}),
    ("", 8, "불 끄기", {}, {'noise': 2.5, 'conf_scale': 0.6, 'drop': 0.08}),
    ("GOOD", 12, "어두운 상태로 바르게", {}, {'noise': 2.5, 'conf_scale': 0.6, 'drop': 0.08}),
    ("TURTLE", 12, "어두운 상태로 거북목", {'neck_fwd': 'T'}, {'noise': 2.5, 'conf_scale': 0.6, 'drop': 0.08}),
    ("", 8, "불 다시 켜기", {}, {}),
    ("GOOD", 10, "바르게 앉기", {}, {}),
]
EXPECT = {"GOOD": {P.GOOD, P.TURNED_HEAD, P.OCCLUDED},
          "TURTLE": {P.TURTLE_NECK}, "FORWARD": {P.BODY_FORWARD},
          "SIDE": {P.BODY_SIDE_LEAN, P.HEAD_SIDE_SHIFT}}
SHORT = {P.GOOD: 'GOOD', P.TURTLE_NECK: 'TURTLE', P.BODY_FORWARD: 'FORWARD', P.BODY_SIDE_LEAN: 'LEAN',
         P.HEAD_SIDE_SHIFT: 'HEADSIDE', P.TURNED_HEAD: 'TURNED', P.OCCLUDED: 'OCCL'}


def severity(rng, level):
    """Realistic magnitudes; level 'mild' / 'normal'."""
    lo = level == 'mild'
    return {'T': rng.uniform(30, 45) if lo else rng.uniform(50, 80),        # mm neck forward
            'D': rng.uniform(10, 15) if lo else rng.uniform(18, 30),        # deg head down
            'F': rng.uniform(8, 12) if lo else rng.uniform(14, 22),         # deg trunk forward
            'S': (rng.choice([-1, 1])) * (rng.uniform(4, 6) if lo else rng.uniform(7, 12)),
            'R': (rng.choice([-1, 1])) * (rng.uniform(8, 12) if lo else rng.uniform(14, 25)),
            'Y': (rng.choice([-1, 1])) * rng.uniform(45, 70)}


def run(person, seq, sev, edge=False, ramp=1.5):
    m = P.Monitor(P.Config(**CFG))
    t = 0.0
    # calibration: upright until baseline is ready
    while not m.calibrator.done:
        kp, laser = person.render({})
        m.step(P.extract_metrics(kp, W, H, 0.25), laser, round(t, 3)); t += FPS_DT
    results = []
    prev_pose = {}
    for step in seq:
        label, secs, text, pose = step[:4]
        render_kw = step[4] if edge else {}
        pose = {k: (sev[v] if isinstance(v, str) else v) for k, v in pose.items()}
        t0 = t; frames = []
        while t - t0 < secs:
            a = min(1.0, (t - t0) / ramp)      # move from previous to this posture
            cur = {k: prev_pose.get(k, 0) * (1 - a) + pose.get(k, 0) * a for k in set(pose) | set(prev_pose)}
            if a < 1 and ('arms_up' in cur or 'hand_face' in cur):
                cur = {k: (v if a > 0.5 else prev_pose.get(k, 0)) for k, v in cur.items()}
                cur = {k: round(v) if k in ('arms_up', 'hand_face') else v for k, v in cur.items()}
            kp, laser = person.render(cur, **render_kw)
            s = m.step(P.extract_metrics(kp, W, H, 0.25), laser, round(t, 3))
            frames.append((t - t0, s))
            t += FPS_DT
        prev_pose = pose
        results.append((label, text, frames))
    return results


def score(results):
    out = []
    for label, text, frames in results:
        if not label:
            continue
        scored = [s for dt, s in frames if dt >= SETTLE]
        ok = sum(s.status in EXPECT[label] for s in scored)
        red = any(s.alert_on for dt, s in frames if dt >= SETTLE)
        statuses = {}
        for s in scored:
            statuses[SHORT.get(s.status, s.status)] = statuses.get(SHORT.get(s.status, s.status), 0) + 1
        warn_any = sum(P.is_warning(s.status) for s in scored)
        out.append(dict(label=label, text=text, n=len(scored), ok=ok, red=red,
                        warn=warn_any, statuses=statuses))
    return out


def people(seed=0, n=8):
    rng = np.random.default_rng(seed)
    ps = []
    for i in range(n):
        ps.append(Person(np.random.default_rng(seed * 100 + i), scale=rng.uniform(0.9, 1.1),
                         dz=rng.uniform(-120, 120), dx=rng.uniform(-60, 60),
                         natural_tilt=rng.uniform(-2, 2), natural_head=rng.uniform(-3, 3)))
    return ps, rng
