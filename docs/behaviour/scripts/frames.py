"""Per channel: x3d.wgpu grade, Babylon grade (same X_ITE recording), and X_ITE's frame intervals in that recording."""
import json, sys, numpy as np
d = sys.argv[1]; wj = json.load(open(d + '/behaviour-judge.json'))['runs'][sys.argv[2]]['scenes']
bj = json.load(open(sys.argv[3]))['runs']['recordings.json']['scenes']; rec = json.load(open(d + '/' + sys.argv[2]))
rows = []
for name, chans in wj.items():
    f = np.diff([s['t'] for s in rec['scenes'][name]['xite']['samples']])
    for k, v in chans.items():
        b = bj.get(name, {}).get(k, {})
        rows.append({'scene': name, 'channel': k, 'wgpu': v.get('grade'), 'wgpu_p95': v.get('p95'), 'unit': v.get('unit'),
                     'babylon': b.get('grade'), 'babylon_p95': b.get('p95'), 'xite_frame_ms_median': round(float(np.median(f)), 1),
                     'xite_frame_ms_p95': round(float(np.percentile(f, 95)), 1), 'xite_frame_ms_max': round(float(f.max()), 1)})
json.dump(rows, open(d + '/grades-vs-frames.json', 'w'), indent=1)
for r in rows:
    if r['wgpu'] != 'AGREE' or r['babylon'] != 'AGREE':
        print(f"{r['scene']:14s} {r['channel']:30s} wgpu {r['wgpu']:5s} {r['wgpu_p95']:<8} babylon {r['babylon']:5s} {r['babylon_p95']:<8} xite frame med/p95/max {r['xite_frame_ms_median']}/{r['xite_frame_ms_p95']}/{r['xite_frame_ms_max']}")
import collections
for g in ('AGREE', 'NEAR'):
    m = [r['xite_frame_ms_p95'] for r in rows if r['wgpu'] == g]
    print(g, len(m), 'channels; X_ITE frame p95 (ms) median over channels', round(float(np.median(m)), 1), 'min', min(m), 'max', max(m))
