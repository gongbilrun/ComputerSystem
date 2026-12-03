from runtrk import *
import collections, sys
EDGE_SEQ = [s[:4] for s in EDGE if 'cam_roll' not in s[4] and 'noise' not in s[4]] + [
    ("GOOD", 10, "옆으로 15cm 옮겨 앉기", {'seat_dx': -150}), ("", 6, "원래 자리", {}),
    ("GOOD", 10, "반대로 15cm", {'seat_dx': 150}), ("", 6, "원래 자리", {}), ("TURTLE", 12, "거북목", {'neck_fwd': 'T'})]
def table(seq, title, scen, walls=((1600, '벽 1.6m'), (None, '뒤 비어 있음')), hfov=None, n=8):
    print('=====', title)
    for wall, wname in walls:
        for sc, name in scen:
            agg = collections.defaultdict(list)
            for i in range(n):
                p = people(0, 8)[0][i]
                sev = severity(np.random.default_rng(1000 + i), 'normal')
                fr, segs = run(p, seq, sev, sc, wall, seed=i, hfov_cfg=hfov)
                for k, v in evaluate(fr, segs).items(): agg[k].append(v)
            print(f"[{wname}] {name:24s} 유효 {np.mean(agg['valid']):5.1f}% | 변화량 4cm 이내 {np.mean(agg['rel_ok']):5.1f}% | 판정 {np.mean(agg['acc']):5.1f}%")
S_ALL = [('front', '예전: 카메라 옆 고정'), ('fixed_mount', '측면 고정: 20° 안쪽'), ('fixed_avg', '측면 고정: 평균 체형 조준'),
         ('fixed_aim', '측면 고정: 사람마다 정조준'), ('cam_only', '측면 서보: 카메라만'), ('tracker', '측면 서보: 라인트레이서+융합')]
which = sys.argv[1] if len(sys.argv) > 1 else 'all'
if which in ('all', 'basic'): table(BASIC, '기본 17단계', S_ALL)
if which in ('all', 'edge'): table(EDGE_SEQ, '경계: 의자 앞뒤 20cm·옆 15cm', S_ALL)
if which in ('all', 'hfov'):
    table(BASIC, '카메라 화각을 70°로 잘못 입력 (실제 57°)', [('cam_only', '측면 서보: 카메라만'), ('tracker', '측면 서보: 라인트레이서+융합')], hfov=70.0)
