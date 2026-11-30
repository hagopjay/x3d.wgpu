#!/usr/bin/env python3
"""Differential fuzzing of the x3d.wgpu animation runtime against an independent reading of the X3D spec.

usage: behaviour_fuzz.py OUTDIR [--n 200] [--seed 1] [--bin target/release/x3d-view] [--keep-going]

Writes OUTDIR/A/fuzz-NNN.x3d (random TimeSensor → interpolator / sequencer → target graphs, some started by a
TouchSensor click), OUTDIR/behaviour.json (the clocks and channels, in the schema of x3d.loom's behaviour judge, so
the same scenes can be recorded in X_ITE later), then runs `x3d-view behaviour` on each and compares every sample with
the value this script computes itself from 19775-1:

  TimeSensor 8.4.1   loop: f = fract(elapsed / cycle), 1 at a boundary after the start; one-shot: min(elapsed/cycle, 1),
                     nothing before the start; elapsed from load (startTime 0) or from the click (touchTime)
  interpolators 19.4 piecewise linear in key; below the first key the first value, above the last the last
                     Position / Scalar: componentwise; Orientation: slerp on the shortest arc; Color: HSV, hue the short way, a hueless end takes the other's hue
  sequencers 19.4    the value of the last key <= f
  targets            translation / rotation / scale, Material diffuseColor / transparency, Switch whichChoice, visible

Samples within 1e-4 (in fraction) of a key, a cycle boundary or a click are skipped and counted: there an f32 fraction
and an f64 one may land on different sides of a step. Tolerances: 1e-4 m / colour unit, 0.01 degree.
Writes OUTDIR/fuzz-report.json: per scene the largest error, the samples compared and skipped, and every failure.

--mutant NAME makes the oracle read the spec wrongly on purpose, to show the comparison can fail: rgb (ColorInterpolator
in RGB), longarc (slerp without the shortest-arc flip), seqnext (a sequencer one key late), clickfromload (click clocks
timed from load). Each must make scenes fail; the exit status is then inverted.
"""
import argparse
import colorsys
import json
import math
import pathlib
import random
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
TOL, TOL_DEG, EDGE = 1e-4, 0.01, 1e-4
MUTANT = None
KINDS = ['translation', 'rotation', 'scale', 'diffuseColor', 'transparency', 'whichChoice', 'visible']


def r3(rng, lo=-2, hi=2):
    return [round(rng.uniform(lo, hi), 3) for _ in range(3)]


def make_keys(rng):
    n = rng.randint(2, 6)
    keys = sorted(round(rng.uniform(0, 1), 3) for _ in range(n))
    if rng.random() < 0.6:
        keys[0] = 0.0
    if rng.random() < 0.6:
        keys[-1] = 1.0
    if n > 2 and rng.random() < 0.25:   # a repeated key: a step
        i = rng.randint(1, n - 2)
        keys[i + 1] = keys[i]
    return keys


def gen_scene(rng, i):
    """one scene: 1-3 clocks, each driving 1-3 channels on its own targets"""
    parts, routes, clocks, select = [], [], [], []
    for c in range(rng.randint(1, 3)):
        ts = 'T%d' % c
        cycle = round(rng.uniform(0.4, 4.0), 3)
        click = rng.random() < 0.35
        loop = (not click) or rng.random() < 0.3
        clock = {'ts': ts, 'trigger': 'select:Btn%d' % c if click else 'load', 'loop': loop, 'cycleInterval': cycle,
                 'chans': []}
        if click:
            select.append('Btn%d' % c)
            parts.append('<Transform DEF="Btn%d" translation="%d -3 0"><TouchSensor DEF="Touch%d"/>'
                         '<Shape><Box size="0.5 0.5 0.5"/></Shape></Transform>' % (c, c * 2 - 2, c))
            parts.append('<TimeSensor DEF="%s" cycleInterval="%r" loop="%s" startTime="-1"/>' % (ts, cycle, 'true' if loop else 'false'))
            routes.append(('Touch%d' % c, 'touchTime', ts, 'startTime'))
        else:
            parts.append('<TimeSensor DEF="%s" cycleInterval="%r" loop="true"/>' % (ts, cycle))
        for k in range(rng.randint(1, 3)):
            kind = rng.choice(KINDS)
            name = 'C%dK%d' % (c, k)
            keys = make_keys(rng)
            if kind in ('translation', 'scale'):
                kv = [r3(rng, 0.2 if kind == 'scale' else -2, 2) for _ in keys]
                interp, field = 'PositionInterpolator', kind
            elif kind == 'rotation':
                kv = [[*r3(rng, -1, 1), round(rng.uniform(-3.1, 3.1), 3)] for _ in keys]
                for v in kv:
                    if not any(v[:3]):
                        v[1] = 1.0
                interp, field = 'OrientationInterpolator', kind
            elif kind == 'diffuseColor':
                kv = [[round(rng.uniform(0, 1), 3) for _ in range(3)] for _ in keys]
                interp, field = 'ColorInterpolator', kind
            elif kind == 'transparency':
                kv = [round(rng.uniform(0, 1), 3) for _ in keys]
                interp, field = 'ScalarInterpolator', kind
            elif kind == 'whichChoice':
                kv = [rng.randint(-1, 2) for _ in keys]
                interp, field = 'IntegerSequencer', kind
            else:
                kv = [rng.random() < 0.5 for _ in keys]
                interp, field = 'BooleanSequencer', kind
            tgt = 'N' + name
            mat = 'M' + name
            if kind in ('diffuseColor', 'transparency'):
                parts.append('<Transform translation="%r 0 0"><Shape><Appearance><Material DEF="%s" diffuseColor="0.5 0.5 0.5"/>'
                             '</Appearance><Sphere/></Shape></Transform>' % (k * 1.5, mat))
                tgt = mat
            elif kind == 'whichChoice':
                parts.append('<Switch DEF="%s" whichChoice="0"><Shape><Box/></Shape><Shape><Sphere/></Shape>'
                             '<Shape><Cone/></Shape></Switch>' % tgt)
            elif kind == 'visible':
                parts.append('<Group DEF="%s"><Shape><Box/></Shape></Group>' % tgt)
            else:
                parts.append('<Transform DEF="%s"><Shape><Box/></Shape></Transform>' % tgt)
            fmt = lambda v: ('true' if v else 'false') if isinstance(v, bool) else (' '.join(map(repr, v)) if isinstance(v, list) else repr(v))
            parts.append('<%s DEF="I%s" key="%s" keyValue="%s"/>' % (interp, name, ' '.join(map(repr, keys)), ', '.join(fmt(v) for v in kv)))
            routes += [(ts, 'fraction_changed', 'I' + name, 'set_fraction'), ('I' + name, 'value_changed', tgt, field)]
            chans = clock['chans']
            if kind in ('translation', 'rotation', 'scale'):
                chans.append({'target': tgt, 'def': tgt, 'field': kind, 'kind': interp, 'key': keys, 'keyValue': kv})
            elif kind in ('diffuseColor', 'transparency'):
                chans.append({'kind': 'mat', 'target': mat, 'def': mat, 'matType': 'Material', 'field': 'baseColorFactor',
                              'fields': [kind], 'key': keys, 'keyValue': kv, 'interp': interp})
            elif kind == 'whichChoice':
                for eq in range(3):
                    chans.append({'kind': 'vis', 'target': '%s#child%d' % (tgt, eq), 'def': tgt, 'field': 'whichChoice',
                                  'eq': eq, 'childVisible': True, 'key': keys, 'keyValue': kv, 'interp': interp})
            else:
                chans.append({'kind': 'vis', 'target': tgt, 'def': tgt, 'field': 'visible', 'key': keys, 'keyValue': kv,
                              'interp': interp})
        clocks.append(clock)
    body = '\n'.join(parts + ['<ROUTE fromNode="%s" fromField="%s" toNode="%s" toField="%s"/>' % r for r in routes])
    x3d = ('<?xml version="1.0" encoding="UTF-8"?>\n<X3D profile="Interactive" version="4.0"><head><meta name="title" '
           'content="fuzz-%03d"/><meta name="generator" content="x3d.wgpu tools/behaviour_fuzz.py"/></head><Scene>\n'
           '<Viewpoint position="0 0 12"/>\n%s\n</Scene></X3D>\n' % (i, body))
    return x3d, {'clocks': clocks, 'select': select}


# --- the oracle: 19775-1 read independently ---------------------------------------------------------------------

def q_aa(a):
    x, y, z, t = a
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    s = math.sin(t / 2)
    return [x / n * s, y / n * s, z / n * s, math.cos(t / 2)]


def slerp(p, q, u):
    d = sum(a * b for a, b in zip(p, q))
    if d < 0 and MUTANT != 'longarc':
        q, d = [-x for x in q], -d
    if d > 0.9995:
        v = [a + (b - a) * u for a, b in zip(p, q)]
    else:
        th = math.acos(min(1.0, d))
        s = math.sin(th)
        v = [(math.sin((1 - u) * th) * a + math.sin(u * th) * b) / s for a, b in zip(p, q)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def hsv_lerp(a, b, u):
    if MUTANT == 'rgb':
        return [x + (y - x) * u for x, y in zip(a, b)]
    ha, hb = list(colorsys.rgb_to_hsv(*a)), list(colorsys.rgb_to_hsv(*b))
    if ha[1] == 0 or ha[2] == 0:   # no hue (grey, white, black): take the other end's (X_ITE's reading too)
        ha[0] = hb[0]
    elif hb[1] == 0 or hb[2] == 0:
        hb[0] = ha[0]
    if abs(hb[0] - ha[0]) > 0.5:
        ha[0] += 1.0 if hb[0] > ha[0] else -1.0
    h = [x + (y - x) * u for x, y in zip(ha, hb)]
    return list(colorsys.hsv_to_rgb(h[0] % 1.0, h[1], h[2]))


def interpolate(ch, f):
    key, kv, interp = ch['key'], ch['keyValue'], ch.get('interp') or ch['kind']
    if interp in ('IntegerSequencer', 'BooleanSequencer'):
        idx = max([i for i, k in enumerate(key) if k <= f] or [0])
        return kv[min(idx + 1, len(kv) - 1)] if MUTANT == 'seqnext' else kv[idx]
    if f <= key[0]:
        lo = hi = 0; u = 0.0
    elif f >= key[-1]:
        lo = hi = len(key) - 1; u = 0.0
    else:
        hi = next(i for i, k in enumerate(key) if k > f); lo = hi - 1
        span = key[hi] - key[lo]; u = (f - key[lo]) / span if span > 0 else 0.0
    a, b = kv[lo], kv[hi]
    if interp == 'OrientationInterpolator':
        return slerp(q_aa(a), q_aa(b), u)
    if interp == 'ColorInterpolator':
        return hsv_lerp(a, b, u)
    if interp == 'ScalarInterpolator':
        return a + (b - a) * u
    return [x + (y - x) * u for x, y in zip(a, b)]


def fraction(clock, t, click):
    """None: the clock has not sent anything yet; else (f, distance in fraction units to the nearest edge, moving)"""
    cyc = clock['cycleInterval']
    if clock['trigger'] == 'load' or MUTANT == 'clickfromload':
        start = 0.0
    else:
        if click is None or t < click:
            return None
        start = click
    e = (t - start) / cyc
    if clock['loop']:
        f = e - math.floor(e)
        edge = min(f, 1 - f)
        if f == 0 and e > 0:
            f = 1.0
        return f, edge, True
    return min(e, 1.0), abs(e - 1.0), e < 1.0


def expected(clock, ch, t, click):
    fr = fraction(clock, t, click)
    if fr is None:
        return None, 1.0
    f, edge, moving = fr
    # near a key the f32 and f64 fractions may pick different sides of a step; a finished one-shot sits still at 1
    edge = min([edge] + ([abs(f - k) for k in ch['key']] if moving else [])
               + ([abs(t - click) / clock['cycleInterval']] if click is not None else []))
    v = interpolate(ch, f)
    if ch['kind'] == 'mat':
        field = ch['fields'][0]
        col = v if field == 'diffuseColor' else [0.5, 0.5, 0.5]
        tr = min(max(v, 0.0), 1.0) if field == 'transparency' else 0.0
        return ('mat', field, col, 1 - tr), edge
    if ch['kind'] == 'vis':
        if ch['field'] == 'whichChoice':
            return ('vis', [float(v == ch['eq'])]), edge
        return ('vis', [float(bool(v))]), edge
    return ('rot', v) if ch['field'] == 'rotation' else ('vec', v), edge


def compare(scene, w, clicks):
    """every sample of every channel against the oracle"""
    worst, n, skipped, fails = 0.0, 0, 0, []
    for clock in scene['clocks']:
        click = clicks.get(clock['trigger'][7:]) if clock['trigger'].startswith('select:') else None
        for ch in clock['chans']:
            key = ('ptr:' + ch['target'] + '.' + ch['field'] + ('#%d' % ch['eq'] if ch.get('eq') is not None else '')
                   if ch['kind'] in ('mat', 'vis') else ch['def'])
            for row in w['samples']:
                t = row['t'] / 1000.0
                exp, edge = expected(clock, ch, t, click)
                got = row.get(key)
                if exp is None:   # before the clock starts nothing may have changed: compare with the file's value
                    if got is None:
                        continue
                    exp, edge = initial(ch), 1.0
                if edge < EDGE:
                    skipped += 1
                    continue
                if got is None:
                    fails.append({'t': row['t'], 'chan': key, 'why': 'no sample'})
                    continue
                if exp[0] == 'rot':
                    # 4·asin(|a − ±b| / 2), not 2·acos(|a·b|): acos near 1 cannot resolve f32 quaternions
                    # below ~0.05 degree
                    q, qe = got['quat'], exp[1]
                    sg = 1.0 if sum(x * y for x, y in zip(q, qe)) >= 0 else -1.0
                    chord = math.sqrt(sum((x - sg * y) ** 2 for x, y in zip(q, qe)))
                    e, tol = math.degrees(4 * math.asin(min(1.0, chord / 2))), TOL_DEG
                elif exp[0] == 'vec':
                    e, tol = max(abs(a - b) for a, b in zip(got[ch['field']], exp[1])), TOL
                elif exp[0] == 'mat':
                    g = got['value']
                    if exp[1] == 'diffuseColor':
                        e = max(abs(a - b) for a, b in zip(g[:3], exp[2]))
                    else:
                        e = abs(g[3] - exp[3])
                    tol = TOL
                else:
                    e, tol = abs(got['value'][0] - exp[1][0]), 0.5
                n += 1
                worst = max(worst, e / tol)
                if e > tol:
                    fails.append({'t': row['t'], 'chan': key, 'err': e, 'tol': tol, 'got': got, 'want': exp[1:]})
    return worst, n, skipped, fails


def initial(ch):
    """the value written in the file, before any event"""
    if ch['kind'] == 'mat':
        return ('mat', ch['fields'][0], [0.5, 0.5, 0.5], 1.0)
    if ch['kind'] == 'vis':
        return ('vis', [float(ch['eq'] == 0)] if ch['field'] == 'whichChoice' else [1.0])
    if ch['field'] == 'rotation':
        return ('rot', [0.0, 0.0, 0.0, 1.0])
    return ('vec', [1.0, 1.0, 1.0] if ch['field'] == 'scale' else [0.0, 0.0, 0.0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('out', type=pathlib.Path)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--bin', default=str(HERE / 'target' / 'release' / 'x3d-view'))
    ap.add_argument('--dur-ms', type=float, default=6000)
    ap.add_argument('--dt-ms', type=float, default=1000 / 60)
    ap.add_argument('--mutant', choices=['rgb', 'longarc', 'seqnext', 'clickfromload'])
    a = ap.parse_args()
    global MUTANT
    MUTANT = a.mutant
    rng = random.Random(a.seed)
    (a.out / 'A').mkdir(parents=True, exist_ok=True)
    beh, report = {'generator': 'x3d.wgpu tools/behaviour_fuzz.py', 'seed': a.seed, 'scenes': {}}, {}
    for i in range(a.n):
        name = 'fuzz-%03d' % i
        x3d, scene = gen_scene(rng, i)
        (a.out / 'A' / (name + '.x3d')).write_text(x3d)
        clicks = {s: round(rng.uniform(0.2, 2.0), 4) for s in scene['select']}
        scene['clicks_s'] = clicks
        beh['scenes'][name] = scene
        targets = sorted({c['def'] for k in scene['clocks'] for c in k['chans'] if c['kind'] not in ('mat', 'vis')})
        ptr = [{'id': c['target'] + '.' + c['field'] + ('#%d' % c['eq'] if c.get('eq') is not None else ''),
                'kind': c['kind'], 'def': c['def'], 'field': c['field'], 'eq': c.get('eq'),
                'childVisible': c.get('childVisible'), 'matType': c.get('matType')}
               for k in scene['clocks'] for c in k['chans'] if c['kind'] in ('mat', 'vis')]
        cmd = [a.bin, 'behaviour', str(a.out / 'A' / (name + '.x3d')), '--targets', ','.join(targets),
               '--ptr', json.dumps(ptr), '--dur-ms', repr(a.dur_ms), '--dt-ms', repr(a.dt_ms)]
        for s, t in clicks.items():
            cmd += ['--click', '%s@%r' % (s, t * 1000)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            report[name] = {'error': p.stderr.strip()[-300:]}
            continue
        w = json.loads(p.stdout)
        worst, n, skipped, fails = compare(scene, w, {d['group']: d['at_ms'] / 1000 for d in w['delivered']})
        report[name] = {'worst_over_tol': worst, 'compared': n, 'skipped_near_edges': skipped,
                        'missing': w['missing'], 'failures': len(fails), 'first_failures': fails[:5]}
    (a.out / 'behaviour.json').write_text(json.dumps(beh, indent=1))
    bad = {k: v for k, v in report.items() if v.get('error') or v.get('failures') or v.get('missing')}
    summary = {'scenes': a.n, 'seed': a.seed, 'mutant': a.mutant, 'dt_ms': a.dt_ms, 'dur_ms': a.dur_ms,
               'samples_compared': sum(v.get('compared', 0) for v in report.values()),
               'samples_skipped_near_edges': sum(v.get('skipped_near_edges', 0) for v in report.values()),
               'scenes_failing': len(bad), 'worst_error_over_tolerance': max((v.get('worst_over_tol', 0) for v in report.values()), default=0),
               'tolerances': {'m_or_colour': TOL, 'deg': TOL_DEG, 'edge_skip_fraction': EDGE}}
    (a.out / ('fuzz-report%s.json' % ('-mutant-' + a.mutant if a.mutant else ''))).write_text(json.dumps({'summary': summary, 'failing': bad, 'scenes': report}, indent=1))
    print(json.dumps(summary, indent=1))
    for k, v in list(bad.items())[:10]:
        print(k, json.dumps(v)[:400])
    return (0 if bad else 1) if a.mutant else (1 if bad else 0)


if __name__ == '__main__':
    sys.exit(main())
