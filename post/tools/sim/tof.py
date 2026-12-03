"""VL53L0X model: weighted average of everything in a ~25 deg cone."""
import numpy as np

HALF = np.radians(12.5)
SIGMA = np.radians(7.0)          # VCSEL brighter in the middle
N = 240
# sunflower directions inside the cone (local frame: +z = beam)
_i = np.arange(N) + 0.5
_r = np.sqrt(_i / N) * HALF
_phi = _i * np.pi * (3 - np.sqrt(5))
LOCAL = np.stack([np.sin(_r) * np.cos(_phi), np.sin(_r) * np.sin(_phi), np.cos(_r)], 1)
W = np.exp(-_r**2 / (2 * SIGMA**2))
P_REF = np.sum(W) * 0.5 / 1500.0**2
P_MIN = 0.06 * P_REF             # weaker than this = "out of range"

def rays(beam_deg):
    b = np.radians(beam_deg)
    # beam in the horizontal plane: local z -> (sin b, 0, cos b), local x -> (cos b, 0, -sin b), local y -> (0,1,0)
    zx, zz = np.sin(b), np.cos(b)
    X = np.array([zz, 0, -zx]); Y = np.array([0, 1.0, 0]); Z = np.array([zx, 0, zz])
    return LOCAL[:, :1] * X + LOCAL[:, 1:2] * Y + LOCAL[:, 2:3] * Z

def hit_ellipsoids(origin, dirs, objs):
    """objs: list of (center, radii, reflectance). Returns nearest t and reflectance per ray."""
    t_best = np.full(len(dirs), np.inf); refl = np.zeros(len(dirs))
    for c, rad, rf in objs:
        o = (origin - c) / rad; d = dirs / rad
        a = np.sum(d * d, 1); bq = 2 * np.sum(d * o, 1); cq = np.sum(o * o) - 1
        disc = bq * bq - 4 * a * cq
        ok = disc > 0
        t = np.full(len(dirs), np.inf)
        t[ok] = (-bq[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
        t[t <= 1] = np.inf
        better = t < t_best
        t_best[better] = t[better]; refl[better] = rf
    return t_best, refl

def scene(p, wall_z=None):
    ear = (p['left_ear'] + p['right_ear']) / 2
    sh = (p['left_shoulder'] + p['right_shoulder']) / 2
    head_c = ear + np.array([0, -15, -10])
    objs = [(head_c, np.array([78, 100, 95]), 0.45),
            ((ear + sh) / 2 + np.array([0, 20, 10]), np.array([50, 70, 50]), 0.45),
            (sh + np.array([0, 170, 30]), np.array([190, 230, 115]), 0.5)]
    for side in ('left', 'right'):
        objs.append((p[side + '_shoulder'], np.array([60, 60, 60]), 0.5))
        e, w = p[side + '_elbow'], p[side + '_wrist']
        s = p[side + '_shoulder']
        objs.append(((s + e) / 2, np.array([45, 45, 45]), 0.5))
        objs.append((e, np.array([42, 42, 42]), 0.5))
        objs.append(((e + w) / 2, np.array([38, 38, 38]), 0.45))
        objs.append((w, np.array([45, 45, 45]), 0.45))
    return objs, head_c

def read(origin, beam_deg, objs, wall_z, rng, noise=0.012):
    d = rays(beam_deg)
    t, rf = hit_ellipsoids(origin, d, objs)
    if wall_z is not None:
        tw = (wall_z - origin[2]) / np.maximum(d[:, 2], 1e-6)
        wall = (tw < t) & (tw > 0)
        t[wall] = tw[wall]; rf[wall] = 0.8
    hit = np.isfinite(t) & (t < 2400)
    if not hit.any():
        return -1
    pw = W[hit] * rf[hit] / t[hit]**2
    if pw.sum() < P_MIN:
        return -1
    mm = float(np.sum(pw * t[hit]) / pw.sum())
    mm *= 1 + rng.normal(0, noise)
    return int(round(mm)) if 30 <= mm <= 2000 else -1
