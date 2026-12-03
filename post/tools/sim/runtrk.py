"""Tracking-laser simulation: the board's own sketch/tracker.h (compiled for
the PC), a VL53L0X cone model (tof.py) and synthetic people (sim.py), fed
through laser_tracker.py and posture.py exactly as main.py does.

  cd tools/sim
  gcc -O2 -shared -fPIC -o libtrk.so tracker_sim.c -lm      (Windows: libtrk.dll, MinGW)
  python compare2.py            # all tables;  basic / edge / hfov for one
"""
import sys, ctypes, math, time, collections, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim
from sim import *
sys.path.insert(0, str(HERE.parents[1] / 'python'))
import laser_tracker as LT
import tof

lib = ctypes.CDLL(str(HERE / ('libtrk.dll' if os.name == 'nt' else 'libtrk.so')))
lib.t_step.restype = ctypes.c_float; lib.t_step.argtypes = [ctypes.c_uint, ctypes.c_int]
lib.t_target.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_uint]
lib.t_packed.restype = ctypes.c_int; lib.t_aim.restype = ctypes.c_float
lib.t_set.argtypes = [ctypes.c_char_p, ctypes.c_float]

HFOV_TRUE = math.degrees(2 * math.atan(320 / sim.F))
TICK = 33; CAM_MS = 820; SERVO_SPEED = 0.5   # deg per ms (SG90 ~0.1 s / 60 deg)
RAMP = 1500

def timeline(seq, sev):
    segs = [(0, 8000, {}, 'calib')]
    t = 8000
    for step in seq:
        label, secs, text, pose = step[:4]
        pose = {k: (sev[v] if isinstance(v, str) else v) for k, v in pose.items()}
        segs.append((t, t + secs * 1000, pose, label or '-', text))
        t += secs * 1000
    return segs, t

def pose_at(segs, t):
    for i, s in enumerate(segs):
        if s[0] <= t < s[1]:
            prev = segs[i - 1][2] if i else {}
            a = min(1.0, (t - s[0]) / RAMP)
            keys = set(prev) | set(s[2])
            cur = {k: prev.get(k, 0) * (1 - a) + s[2].get(k, 0) * a for k in keys}
            for k in ('arms_up', 'hand_face'):
                if k in cur: cur[k] = round(s[2].get(k, 0) if a > 0.5 else prev.get(k, 0))
            return cur, i
    return {}, len(segs) - 1

def run(person, seq, sev, scenario, wall_z, hfov_cfg=None, seed=0, side='right', offset=300, inward=20):
    rng = np.random.default_rng(seed)
    if scenario == 'front':
        geo = LT.LaserGeometry(side='left', offset_mm=0.0, mount_inward_deg=0.0, camera_hfov_deg=hfov_cfg or HFOV_TRUE)
    else:
        geo = LT.LaserGeometry(side=side, offset_mm=offset, mount_inward_deg=inward, camera_hfov_deg=hfov_cfg or HFOV_TRUE)
    lt = LT.LaserTracker(geo)
    mon = P.Monitor(P.Config(**CFG))
    segs, total = timeline(seq, sev)
    p0 = person.pose_points({})
    _, head0 = tof.scene(p0)
    L = np.array([geo.x, head0[1], geo.forward_mm])
    true_beam0 = math.degrees(math.atan2(head0[0] - L[0], head0[2] - L[2]))
    _, hd = tof.scene(Person(np.random.default_rng(0)).pose_points({}))
    avg_beam = math.degrees(math.atan2(hd[0] - L[0], hd[2] - L[2]))
    fixed_servo = {'fixed_aim': geo.servo_for(true_beam0), 'fixed_mount': geo.servo_center_deg,
                   'fixed_avg': geo.servo_for(avg_beam),
                   'front': geo.servo_for(true_beam0)}.get(scenario)
    lib.t_init()
    servo = geo.servo_center_deg; cmd = servo
    t = 0; next_cam = 0; frames = []
    while t < total:
        pose, si = pose_at(segs, t)
        if scenario in ('fixed_aim', 'fixed_mount', 'fixed_avg', 'front'):
            servo = fixed_servo
        else:
            servo += max(-SERVO_SPEED * TICK, min(SERVO_SPEED * TICK, cmd - servo))
        reading = None
        if scenario == 'tracker':
            p = person.pose_points(pose); objs, _ = tof.scene(p)
            reading = tof.read(L, geo.beam_deg(servo), objs, wall_z, rng)
            cmd = lib.t_step(t, reading)
        if t >= next_cam:
            next_cam += CAM_MS
            kp, _ = person.render(pose)
            p = person.last3d; objs, head_c = tof.scene(p)
            met = P.extract_metrics(kp, W, H)
            if scenario == 'tracker':
                packed = lib.t_packed()
            else:
                mm = tof.read(L, geo.beam_deg(servo), objs, wall_z, rng)
                packed = (2 << 26) | (int(round(servo * 10)) << 14) | (mm if mm > 0 else 0)
            rd = lt.measure(packed, met, W)
            sp = lt.set_point(met, W)
            if scenario == 'tracker':
                if sp: lib.t_target(sp[0], sp[1], t + 30)
                else: lib.t_clear()
            elif scenario == 'cam_only' and sp:
                cmd = sp[0]
            true_depth = head_c[2]
            err = None if rd.depth_mm is None else abs(rd.depth_mm - true_depth)
            st = mon.step(met, rd.distance_mm, round(t / 1000, 3))
            if st.event == 'BASELINE_READY': lt.set_reference(mon.calibrator.baseline)
            frames.append(dict(est=rd.distance_mm, true=float(np.linalg.norm(head_c)), gain=rd.gain, t=t, seg=si, label=segs[si][3], lstatus=rd.status, err=err, mode=rd.mode,
                               status=st.status, alert=st.alert_on, servo=servo, true_beam=math.degrees(math.atan2(head_c[0]-L[0], head_c[2]-L[2])),
                               dt=t - segs[si][0]))
        t += TICK
    return frames, segs

def summarize(frames, segs):
    fr = [f for f in frames if f['seg'] > 0 and f['dt'] >= 2000]
    n = len(fr)
    ok = [f for f in fr if f['lstatus'] == 'ok']
    good = [f for f in ok if f['err'] < 40]
    bad = [f for f in ok if f['err'] >= 40]
    errs = [f['err'] for f in good]
    return dict(n=n, valid=100 * len(ok) / n, correct=100 * len(good) / n, wrong=100 * len(bad) / n,
                med=float(np.median(errs)) if errs else float('nan'))

if __name__ == '__main__x':
    ps, _ = people(0, 8)
    sev = severity(np.random.default_rng(1000), 'normal')
    t0 = time.time()
    fr, segs = run(ps[0], BASIC, sev, 'tracker', 1600)
    print('time', round(time.time() - t0, 1), summarize(fr, segs))
    by = collections.defaultdict(list)
    for f in fr: by[(f['seg'], segs[f['seg']][-1] if len(segs[f['seg']])>4 else 'calib')].append(f)
    for k, v in by.items():
        print(k, collections.Counter(x['lstatus'] for x in v).most_common(3), collections.Counter(x['mode'] for x in v).most_common(2), 'servo-err', round(np.mean([abs(LT.LaserGeometry(offset_mm=300).beam_deg(x['servo'])-x['true_beam']) for x in v]),1))

def run2(*a, **k):
    """run() plus true depth per frame for relative errors."""
    return run(*a, **k)

def evaluate(frames, segs):
    calib = [f for f in frames if f['seg'] == 0]
    est0 = [f['est'] for f in calib if f['est'] is not None]
    tr0 = [f['true'] for f in calib]
    fr = [f for f in frames if f['seg'] > 0 and f['dt'] >= 2000]
    n = len(fr)
    ok = [f for f in fr if f['lstatus'] == 'ok']
    rel = []
    if est0:
        b_est, b_true = np.median(est0), np.median(tr0)
        rel = [abs((f['est'] - b_est) - (f['true'] - b_true)) for f in ok]
    exp = {k: v for k, v in EXPECT.items()}
    acc = sum(f['status'] in exp[segs[f['seg']][3]] for f in fr if segs[f['seg']][3] in exp) / max(1, sum(segs[f['seg']][3] in exp for f in fr))
    return dict(valid=100 * len(ok) / n, rel_med=float(np.median(rel)) if rel else float('nan'),
                rel_ok=100 * sum(r < 40 for r in rel) / n, acc=100 * acc)
