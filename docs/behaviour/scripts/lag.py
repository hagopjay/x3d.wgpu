"""X_ITE's implied clock error per sample: the time at which the exact (x3d.wgpu, virtual-clock) trajectory is closest
to X_ITE's sampled value, minus X_ITE's own sample time (both timed from their own click). Click clocks only."""
import json, math, sys, numpy as np
d = sys.argv[1]; rec = json.load(open(d + '/recordings-wgpu.json')); beh = json.load(open(d + '/behaviour.json'))['scenes']
base = json.load(open(d + '/' + (sys.argv[2] if len(sys.argv) > 2 else 'recordings.json')))
bj = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
want = sys.argv[4].split(',') if len(sys.argv) > 4 else None
def q_aa(a):
    x, y, z, t = a; n = math.sqrt(x*x+y*y+z*z) or 1; s = math.sin(t/2); return [x/n*s, y/n*s, z/n*s, math.cos(t/2)]
out = {}
for name, r in rec['scenes'].items():
    for clock in beh[name]['clocks']:
        if not clock['trigger'].startswith('select:'): continue
        k = r['select'].index(clock['trigger'][7:])
        ta0, tb0 = r['xite']['clicks'][k] / 1e3, r['babylon']['clicks'][k] / 1e3
        for ch in clock['chans']:
            key = clock['ts'] + ':' + ch['def'] + '.' + ch['field']
            if want and name + '/' + key not in want: continue
            f = ch['field']; rot = f == 'rotation'
            def val(v): return np.array(v['quat'] if 'quat' in v else q_aa(v['rotation'])) if rot else np.array(v[f])
            W = [(s['t'] / 1e3 - tb0, val(s[ch['def']])) for s in r['babylon']['samples'] if ch['def'] in s]
            TW = np.array([t for t, _ in W]); VW = np.array([v for _, v in W])
            # dense exact trajectory: interpolate wgpu at 1 ms (moving part only)
            lags, frame = [], []
            XS = [(s['t'] / 1e3 - ta0, val(s[ch['def']])) for s in r['xite']['samples'] if ch['def'] in s]
            frame = np.diff([t for t, _ in XS])
            for t, v in XS:
                if t < 0.05 or t > clock['cycleInterval'] - 0.05: continue
                m = (TW > t - 0.6) & (TW < t + 0.6)
                if m.sum() < 3: continue
                if rot: e = np.degrees(2 * np.arccos(np.clip(np.abs(VW[m] @ v), 0, 1)))
                else: e = np.linalg.norm(VW[m] - v, axis=1)
                i = int(np.argmin(e))
                if 0 < i < m.sum() - 1:   # interior minimum only: the value is on the moving trajectory
                    lags.append(TW[m][i] - t)
            if not lags: continue
            L = np.array(lags) * 1e3
            g = None
            if bj:
                g = bj['runs']['recordings.json']['scenes'].get(name, {}).get(key, {})
                g = {k2: g.get(k2) for k2 in ('grade', 'p95', 'shift_s')}
            out[name + '/' + key] = {'xite_lag_ms_p5_p50_p95': [round(float(np.percentile(L, p)), 1) for p in (5, 50, 95)],
                                     'xite_lag_spread_p95_minus_p5_ms': round(float(np.percentile(L, 95) - np.percentile(L, 5)), 1),
                                     'xite_frame_ms_median_max': [round(float(np.median(frame)) * 1e3, 1), round(float(frame.max()) * 1e3, 1)],
                                     'n': len(L), 'babylon_vs_xite_same_channel': g}
print(json.dumps(out, indent=1))
