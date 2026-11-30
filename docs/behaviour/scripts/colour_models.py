"""Which ColorInterpolator rule reproduces X_ITE's samples? Each X_ITE sample is compared with each model evaluated at
X_ITE's own time (load clocks: phase fitted over the period; click clocks: from X_ITE's own click, shift fitted ±0.35 s)."""
import json, colorsys, sys, numpy as np
d = sys.argv[1]; rec = json.load(open(d + '/recordings.json'))['scenes']; beh = json.load(open(d + '/behaviour.json'))['scenes']
def hsv_model(rule):
    def f(a, b, u):
        if rule == 'rgb': return [x + (y - x) * u for x, y in zip(a, b)]
        ha, hb = list(colorsys.rgb_to_hsv(*a)), list(colorsys.rgb_to_hsv(*b))
        if rule == 'other-hue':
            if ha[1] == 0 or ha[2] == 0: ha[0] = hb[0]
            if hb[1] == 0 or hb[2] == 0: hb[0] = ha[0]
        if abs(hb[0] - ha[0]) > 0.5: ha[0] += 1.0 if hb[0] > ha[0] else -1.0
        h = [x + (y - x) * u for x, y in zip(ha, hb)]
        return list(colorsys.hsv_to_rgb(h[0] % 1.0, h[1], h[2]))
    return f
def interp(key, kv, f, lerp):
    if f <= key[0]: return kv[0]
    if f >= key[-1]: return kv[-1]
    hi = next(i for i, k in enumerate(key) if k > f); lo = hi - 1; u = (f - key[lo]) / (key[hi] - key[lo])
    return lerp(kv[lo], kv[hi], u)
import re
out = {}
for name in sys.argv[2:]:
    x3d = open(d + '/A/' + name + '.x3d').read()
    ci = re.search(r'<ColorInterpolator[^>]*key="([^"]*)"[^>]*keyValue="([^"]*)"', x3d)
    key = [float(v) for v in ci.group(1).split()]; vals = [float(v) for v in ci.group(2).replace(',', ' ').split()]; kv = [vals[i:i + 3] for i in range(0, len(vals), 3)]
    clock = beh[name]['clocks'][0]; ch = clock['chans'][0]; pid = 'ptr:' + ch['target'] + '.' + ch['field']
    r = rec[name]; cyc = clock['cycleInterval']; sel = clock['trigger'].startswith('select:')
    t0 = r['xite']['clicks'][0] / 1e3 if sel else 0.0
    S = [(s['t'] / 1e3 - t0, s[pid]['value'][:3]) for s in r['xite']['samples'] if pid in s]
    res = {}
    for rule in ('wgpu-hue0', 'other-hue', 'rgb'):
        lerp = hsv_model(rule)
        best = None
        shifts = np.arange(0, cyc, 0.005) if not sel else np.arange(-0.35, 0.35, 0.005)
        for sh in shifts:
            e = []
            for t, v in S:
                tt = t + sh
                if sel:
                    if tt < 0.05: continue
                    f = min(tt / cyc, 1.0)
                else: f = (tt / cyc) % 1.0
                m = interp(key, kv, f, lerp); e.append(max(abs(a - b) for a, b in zip(m, v)))
            p = float(np.percentile(e, 95)); best = p if best is None or p < best else best
        res[rule] = round(best, 4)
    out[name] = res; print(name, res)
json.dump(out, open(d + '/colour-models.json', 'w'), indent=1)
