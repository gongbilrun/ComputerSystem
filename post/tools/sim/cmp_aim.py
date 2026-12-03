from run_aim import *
CFG_GEO = dict(side='right', offset_mm=300, forward_mm=0, mount_inward_deg=20, servo_direction=1, camera_hfov_deg=HFOV_TRUE)
CASES = [
    ('설정과 실제가 같음', dict(CFG_GEO)),
    ('반대쪽·책상 위 40cm 앞·서보 반대 (오늘 보드와 비슷)', dict(side='left', offset_mm=250, forward_mm=400, mount_inward_deg=40, servo_direction=-1, camera_hfov_deg=HFOV_TRUE)),
    ('같은 쪽이지만 각도·위치 틀림', dict(side='right', offset_mm=180, forward_mm=250, mount_inward_deg=45, servo_direction=1, camera_hfov_deg=HFOV_TRUE)),
]
import collections
for cname, tg in CASES:
    print('=====', cname)
    for wall in (1600, None):
        for version in ('new',):
            agg = collections.defaultdict(list)
            for i in range(6):
                p = people(0, 8)[0][i]
                sev = severity(np.random.default_rng(1000 + i), 'normal')
                fr, segs = run(p, BASIC, sev, version, wall, LTN.LaserGeometry(**tg), (LTN if version=='new' else LTO).LaserGeometry(**{k:v for k,v in CFG_GEO.items()}), seed=i)
                for k, v in summary(fr).items():
                    if v is not None: agg[k].append(v)
            tf = agg.get('trust_frame')
            print(f"  [{'벽' if wall else '빈 뒤'}] {'예전' if version=='old' else '새것'}: 머리가 원뿔 안 {np.mean(agg['on_head']):5.1f}% | 서보 끝에 붙음 {np.mean(agg['at_limit']):5.1f}% | 판정에 쓰인 레이저 {np.mean(agg['used']):5.1f}% | 판정 {np.mean(agg['acc']):5.1f}%"
                  + ((f" | 학습까지 {np.mean(tf)*0.82:4.0f}초 ({len(tf)}/6명)" if tf else ' | 학습 0/6명') if version=='new' else ''))
