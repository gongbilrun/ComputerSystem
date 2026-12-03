import os
"""Wrong installation guess: sensor really is somewhere else than LaserGeometry says."""
import sys, ctypes, math, collections, importlib.util
sys.path.insert(0, '/home/claude/sim/trk'); sys.path.insert(0, '/home/claude/sim')
import sim
from sim import *
sys.path.insert(0, '/home/claude/proj/python')
import laser_tracker as LTN
import tof
from runtrk import timeline, pose_at, TICK, CAM_MS, SERVO_SPEED, HFOV_TRUE
spec = importlib.util.spec_from_file_location('lt_old', '/home/claude/sim/old/laser_tracker_old.py')
LTO = importlib.util.module_from_spec(spec); sys.modules['lt_old'] = LTO; spec.loader.exec_module(LTO)

def load(path):
    lib = ctypes.CDLL(path)
    lib.t_step.restype = ctypes.c_float; lib.t_step.argtypes = [ctypes.c_uint, ctypes.c_int]
    lib.t_target.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_uint]
    lib.t_packed.restype = ctypes.c_int
    if hasattr(lib, 't_target2'):
        lib.t_target2.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint]
        lib.t_rescan.argtypes = [ctypes.c_uint]; lib.t_again.argtypes = [ctypes.c_uint]
    return lib
NEW = load('/home/claude/sim/trk/libtrk.so'); OLD = load('/home/claude/sim/old/libtrk_old.so')

def run(person, seq, sev, version, wall_z, true_geo, cfg_geo, seed=0):
    rng = np.random.default_rng(seed)
    lib = NEW if version == 'new' else OLD
    LTm = LTN if version == 'new' else LTO
    lt = LTm.LaserTracker(cfg_geo)
    mon = P.Monitor(P.Config(**CFG))
    segs, total = timeline(seq, sev)
    _, head0 = tof.scene(person.pose_points({}))
    L = np.array([true_geo.x, head0[1], true_geo.forward_mm])
    lib.t_init()
    servo = 90.0; cmd = 90.0; t = 0; next_cam = 0; frames = []
    while t < total:
        pose, si = pose_at(segs, t)
        servo += max(-SERVO_SPEED * TICK, min(SERVO_SPEED * TICK, cmd - servo))
        objs, head_c = tof.scene(person.pose_points(pose))
        # a fixed object near the sensor's view: the monitor edge / a wall stub at 25 cm
        reading = tof.read(L, true_geo.beam_deg(servo), objs + ([] if os.environ.get('NOSTUB') else [(L + np.array([120.0, 0, 200.0]), np.array([40, 200, 40]), 0.8)]), wall_z, rng)
        cmd = lib.t_step(t, reading)
        if t >= next_cam:
            next_cam += CAM_MS
            kp, _ = person.render(pose)
            met = P.extract_metrics(kp, W, H)
            rd = lt.measure(lib.t_packed(), met, W)
            sp = lt.set_point(met, W)
            if sp is None: lib.t_clear()
            elif version == 'new':
                lib.t_fixed(ctypes.c_uint(lt.fixed_packed()))
                p = LTm.LaserTracker.pack_set_point(sp)
                lib.t_target2((p & 4095) / 10.0, float((p >> 12) & 4095), (p >> 24) & 1, t + 30)
                if (p >> 25) & 1: lib.t_rescan(t + 30)
                elif (p >> 26) & 1: lib.t_again(t + 30)
            else:
                lib.t_target(sp[0], sp[1], t + 30)
            st = mon.step(met, rd.distance_mm, round(t / 1000, 3))
            if hasattr(lt, 'anchored_now') and lt.anchored_now and mon.calibrator.done and mon.calibrator.baseline.get('distance_mm') is None:
                mon.calibrator.baseline['distance_mm'] = lt.ref_distance
            if st.event == 'BASELINE_READY': lt.set_reference(mon.calibrator.baseline)
            true_beam = math.degrees(math.atan2(head_c[0] - L[0], head_c[2] - L[2]))
            frames.append(dict(seg=si, dt=t - segs[si][0], err=abs(true_geo.beam_deg(servo) - true_beam), servo=servo,
                               status=rd.status, mode=rd.mode, label=segs[si][3], st=st.status,
                               trusted=getattr(rd, 'aim_trusted', None)))
        t += TICK
    return frames, segs

def summary(frames):
    fr = [f for f in frames if f['seg'] > 0]
    on = sum(f['err'] < 10 for f in fr) / len(fr)          # head inside the cone (12.5 deg)
    stuck = sum(f['servo'] <= 41 or f['servo'] >= 139 for f in fr) / len(fr)
    ok = sum(f['status'] == 'ok' for f in fr) / len(fr)
    first_trust = next((i for i, f in enumerate(frames) if f['trusted']), None)
    acc = sum(f['st'] in EXPECT[f['label']] for f in fr if f['label'] in EXPECT and f['dt'] >= 2000) / max(1, sum(f['label'] in EXPECT and f['dt'] >= 2000 for f in fr))
    return dict(on_head=100 * on, at_limit=100 * stuck, used=100 * ok, trust_frame=first_trust, acc=100 * acc)
