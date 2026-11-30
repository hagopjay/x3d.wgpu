"""For each oracle mutant of tools/behaviour_fuzz.py: how many scenes could it change, and how many did it fail."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'tools'))
import behaviour_fuzz as f
d = pathlib.Path(sys.argv[1]); b = json.loads((d / 'behaviour.json').read_text())['scenes']
def longarc(c):
    if c['kind'] != 'OrientationInterpolator': return False
    q = [f.q_aa(v) for v in c['keyValue']]
    return any(sum(x * y for x, y in zip(q[i], q[i + 1])) < 0 and c['key'][i + 1] > c['key'][i] for i in range(len(q) - 1))
def seq(c):
    return c.get('interp') in ('IntegerSequencer', 'BooleanSequencer') and any(c['keyValue'][i] != c['keyValue'][i + 1] for i in range(len(c['keyValue']) - 1))
def colour(c): return c.get('interp') == 'ColorInterpolator'
def click(c, k): return k['trigger'] != 'load'
tests = {'rgb': lambda c, k: colour(c), 'longarc': lambda c, k: longarc(c), 'seqnext': lambda c, k: seq(c), 'clickfromload': click}
out = {}
for m, t in tests.items():
    o = {n for n, s in b.items() if any(t(c, k) for k in s['clocks'] for c in k['chans'])}
    fail = set(json.loads((d / f'fuzz-report-mutant-{m}.json').read_text())['failing'])
    out[m] = {'caught_of_observable': '%d of %d' % (len(fail & o), len(o)), 'failing_not_observable': len(fail - o), 'missed': sorted(o - fail)}
print(json.dumps(out, indent=1))
