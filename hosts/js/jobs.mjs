// The S2 cross-engine jobs, shared by the Node check (check.mjs) and the browser page (check.html).
// `files` maps the hand-off names to ArrayBuffers; `jsGuest` is the URL of guests/boids-js/boids.mjs.
export function jobs(files, jsGuest) {
  const wasm = { kind: 'wasm', bytes: files['boids.wasm'] };
  const js = { kind: 'js', url: jsGuest };
  return [
    { name: 'wasm, whole run from the first call', tape: files['full.tape'], guest: wasm, expect: 'match' },
    { name: 'wasm, restored from the wasmi snapshot at 300, run to 600', tape: files['tail.tape'], snapshot: files['s300.snap'], guest: wasm, expect: 'match' },
    { name: 'wasm, this engine snapshots at tick 300 and restores into a fresh instance', tape: files['full.tape'], guest: wasm, restartAt: 300, expect: 'match' },
    { name: 'JS guest (same ABI), whole run', tape: files['full.tape'], guest: js, sameModule: false, expect: 'match' },
    { name: 'JS guest, snapshot at tick 300 restored into a fresh instance', tape: files['full.tape'], guest: js, sameModule: false, restartAt: 300, expect: 'match' },
    { name: 'control: wasmi snapshot with one byte flipped', tape: files['tail.tape'], snapshot: files['s300-damaged.snap'], guest: wasm, expect: 'refused' },
    { name: 'control: one bit of live state flipped and resealed', tape: files['tail.tape'], snapshot: files['s300-live-flip.snap'], guest: wasm, expect: 'mismatch' },
    { name: 'control: JS guest computing the cohesion term in double precision', tape: files['full.tape'], guest: { ...js, opts: { sloppy: true } }, sameModule: false, expect: 'mismatch' },
    { name: 'control: the JS guest given a Wasm-only check (module sha256)', tape: files['full.tape'], guest: js, sameModule: true, expect: 'refused' },
  ];
}

export const NAMES = ['boids.wasm', 'full.tape', 'tail.tape', 's300.snap', 's300-damaged.snap', 's300-live-flip.snap', 'meta.json'];

export function verdict(job, res) {
  const got = !res.ok ? 'refused' : res.mismatches === 0 ? 'match' : 'mismatch';
  return { ...res, expect: job.expect, got, pass: got === job.expect };
}
