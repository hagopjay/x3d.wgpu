#!/usr/bin/env python3
"""Put x3d.wgpu under the x3d.loom behaviour judge as a third runtime.

usage: behaviour_wgpu.py JUDGE_DIR [--recordings recordings.json] [--out recordings-wgpu.json]
                         [--bin target/release/x3d-view] [--dt-ms 16.667] [--control reverse|speed2|nostart]

JUDGE_DIR is a tools/behaviour_judge.js run of x3d.loom/x3d.export: behaviour.json (clocks and channels per scene),
A/NAME.x3d (the source scenes) and a recordings file (X_ITE and Babylon, recorded in headless Chromium).

For every recorded scene this runs `x3d-view behaviour` on A/NAME.x3d with the judge's own targets, pointer channels
and duration, clicking each select target at the time X_ITE's page stamped its click, and writes OUT in the grader's
format: X_ITE's samples copied into the 'xite' slot and x3d.wgpu's into the 'babylon' slot ('side': 'wgpu'), so the
unmodified grader compares x3d.wgpu against X_ITE:

    python3 x3d.export/tools/behaviour_judge.py JUDGE_DIR recordings-wgpu.json

--control plants a fault in a copy of each scene before x3d.wgpu plays it (the judge's own controls, done on the X3D
side): reverse = every interpolator's / sequencer's keyValue in reverse order, speed2 = every cycleInterval halved,
nostart = every TimeSensor disabled. Each must be caught.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent.parent
WIDTH = {'PositionInterpolator': 3, 'ColorInterpolator': 3, 'OrientationInterpolator': 4, 'ScalarInterpolator': 1,
         'PositionInterpolator2D': 2, 'IntegerSequencer': 1, 'BooleanSequencer': 1}


def is_ptr(c):
    return c.get('kind') in ('mat', 'vis')


def pid(c):
    return c['target'] + '.' + c['field'] + ('#%d' % c['eq'] if c.get('eq') is not None else '')


def ptr_specs(scene):
    """the pointer channels, exactly as tools/behaviour_judge.js builds them"""
    return [{'id': pid(c), 'kind': c['kind'], 'def': c['def'], 'field': c['field'], 'eq': c.get('eq'),
             'childVisible': c.get('childVisible'), 'matType': c.get('matType'), 'target': c['target']}
            for k in scene['clocks'] for c in k['chans'] if is_ptr(c)]


def plant(text, control):
    """a copy of an X3D file with one planted fault"""
    def each_tag(names, fn):
        return re.sub(r'<(%s)\b[^>]*>' % '|'.join(names), lambda m: fn(m.group(1), m.group(0)), text)

    if control == 'reverse':
        def rev(name, tag):
            def kv(m):
                q, body = m.group(1), m.group(2)
                v = body.replace(',', ' ').split()
                w = WIDTH[name]
                rows = [v[i:i + w] for i in range(0, len(v), w)][::-1]
                return 'keyValue=%s%s%s' % (q, ', '.join(' '.join(r) for r in rows), q)
            return re.sub(r'keyValue=(["\'])(.*?)\1', kv, tag, flags=re.S)
        return each_tag(list(WIDTH), rev)
    if control == 'speed2':
        def fast(_, tag):
            m = re.search(r'cycleInterval=(["\'])(.*?)\1', tag)
            c = float(m.group(2)) if m else 1.0
            tag = re.sub(r'\s+cycleInterval=(["\']).*?\1', '', tag)
            return tag.replace('<TimeSensor', '<TimeSensor cycleInterval="%r"' % (c / 2), 1)
        return each_tag(['TimeSensor'], fast)
    if control == 'nostart':
        def off(_, tag):
            tag = re.sub(r'\s+enabled=(["\']).*?\1', '', tag)
            return tag.replace('<TimeSensor', '<TimeSensor enabled="false"', 1)
        return each_tag(['TimeSensor'], off)
    raise SystemExit('unknown control ' + control)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('dir', type=pathlib.Path)
    ap.add_argument('--recordings', default='recordings.json')
    ap.add_argument('--out', default=None)
    ap.add_argument('--bin', default=str(HERE / 'target' / 'release' / 'x3d-view'))
    ap.add_argument('--dt-ms', type=float, default=1000 / 60)
    ap.add_argument('--control', choices=['reverse', 'speed2', 'nostart'])
    ap.add_argument('--scenes', nargs='*', help='only these scenes')
    a = ap.parse_args()
    out_name = a.out or ('recordings-wgpu' + ('-' + a.control if a.control else '') + '.json')
    beh = json.loads((a.dir / 'behaviour.json').read_text())['scenes']
    rec = json.loads((a.dir / a.recordings).read_text())
    try:
        sha = subprocess.run(['git', '-C', str(HERE), 'describe', '--always', '--dirty'], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    version = subprocess.run([a.bin, '--version'], capture_output=True, text=True, check=True).stdout.strip()
    out = {'chromium': rec.get('chromium'), 'xite': rec.get('xite'),
           'babylon': 'x3d.wgpu %s (%s)' % (sha, version), 'side': 'wgpu',
           'control': a.control, 'source': {'recordings': a.recordings, 'babylon_was': rec.get('babylon')},
           'clock': 'virtual, dt %.4f ms' % a.dt_ms, 'scenes': {}}
    tmp = pathlib.Path(tempfile.mkdtemp(prefix='wgpu-beh-'))
    for name, r in rec['scenes'].items():
        if a.scenes and name not in a.scenes:
            continue
        o = {k: r.get(k) for k in ('targets', 'ptr', 'select', 'dur', 'clickAt')}
        if r.get('error') or 'xite' not in r:
            out['scenes'][name] = dict(o, error='no X_ITE recording: %s' % r.get('error'))
            continue
        src = a.dir / 'A' / (name + '.x3d')
        if a.control:
            planted = tmp / (name + '.x3d')
            planted.write_text(plant(src.read_text(), a.control))
            src = planted
        clicks = ['%s@%r' % (t, ms) for t, ms in zip(r.get('select') or [], r['xite']['clicks'])]
        spec = tmp / (name + '.ptr.json')
        spec.write_text(json.dumps(ptr_specs(beh[name])))
        cmd = [a.bin, 'behaviour', str(src), '--targets', ','.join(r['targets']), '--ptr', '@' + str(spec),
               '--dur-ms', repr(float(r['dur'])), '--dt-ms', repr(a.dt_ms)] + sum((['--click', c] for c in clicks), [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            out['scenes'][name] = dict(o, xite=r['xite'], error=p.stderr.strip()[-300:])
            print(name, 'ERROR', p.stderr.strip()[-200:])
            continue
        w = json.loads(p.stdout)
        out['scenes'][name] = dict(o, xite=r['xite'], babylon={'samples': w['samples'], 'clicks': w['clicks']},
                                   wgpu={k: w[k] for k in ('missing', 'delivered', 'routes', 'report', 'dt_ms')})
        print('%-24s %4d samples  clicks %s  missing %s' % (name, len(w['samples']), w['clicks'], w['missing'] or '-'))
    (a.dir / out_name).write_text(json.dumps(out))
    print('wrote', a.dir / out_name)


if __name__ == '__main__':
    sys.exit(main())
