// The boids guest of guests/boids, written in JavaScript on the same Script ABI (v1).
// A port of guests/boids/src/core.rs, line for line: every f32 operation is rounded with
// Math.fround, which gives the same bits as f32 arithmetic for + - * / (a double holds the exact
// product of two f32s, and one rounding of a double sum or quotient to f32 is correctly rounded).
//
// All state lives in one WebAssembly.Memory, laid out below, so a host can snapshot and restore
// this guest exactly as it does a Wasm guest. `opts.sloppy` (a control) computes the cohesion term
// in double precision without rounding, as a careless port would; it must not match.

const F = Math.fround;
const MAX = 1024;
const MAX_OBST = 64;
// Byte layout of the guest's memory.
const POS = 0;                       // 3 * MAX f32, slot 0
const OBST = POS + 12 * MAX;         // 3 * MAX_OBST f32, slot 1
const SCRATCH = OBST + 12 * MAX_OBST; // 16 f32
const VEL = SCRATCH + 64;            // 3 * MAX f32
const STATE = VEL + 12 * MAX;        // i32 n, i32 nobst, f32 cohesion, f32 predator[3], i32 alarmed, i32 hang
const END = STATE + 32;

export function instantiate(imports, opts = {}) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const f32 = () => new Float32Array(memory.buffer);
  const i32 = () => new Int32Array(memory.buffer);
  const S = STATE / 4; // word index of the state block
  const emit = imports.x3d.emit;
  const sloppy = !!opts.sloppy;
  // Constants as f32, as the Rust literals are.
  const RADIUS2 = F(F(1.5) * F(1.5));
  const SEP2 = F(F(0.35) * F(0.35));
  const MAX_SPEED = F(1.2);
  const F32_MAX = 3.4028234663852886e38;

  {
    const w = i32(), f = f32();
    w[S] = 0; w[S + 1] = 0; f[S + 2] = F(0.8); f[S + 3] = F(1e6); f[S + 4] = F(1e6); f[S + 5] = F(1e6); w[S + 6] = 0; w[S + 7] = 0;
  }

  function init(n, seed) {
    const w = i32(), f = f32();
    n = Math.min(n, MAX);
    w[S] = n;
    const mask = (1n << 64n) - 1n;
    let s = BigInt.asUintN(64, seed) | 1n;
    for (let k = 0; k < 3 * n; k++) {
      s ^= (s << 13n) & mask;
      s ^= s >> 7n;
      s ^= (s << 17n) & mask;
      f[VEL / 4 + k] = F(F(F(F(Number(s >> 40n)) / F(16777216)) - F(0.5)) * F(0.4));
    }
  }

  function step(dt) {
    const w = i32(), m = f32();
    const n = w[S], nobst = w[S + 1];
    const cohesion = m[S + 2];
    const pred = [m[S + 3], m[S + 4], m[S + 5]];
    const pos = POS / 4, vel = VEL / 4, obst = OBST / 4;
    const acc = new Float32Array(3 * n);
    let nearest = F32_MAX;
    for (let i = 0; i < n; i++) {
      const xi = m[pos + 3 * i], yi = m[pos + 3 * i + 1], zi = m[pos + 3 * i + 2];
      const c = [0, 0, 0], a = [0, 0, 0], s = [0, 0, 0];
      let k = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const d = [F(m[pos + 3 * j] - xi), F(m[pos + 3 * j + 1] - yi), F(m[pos + 3 * j + 2] - zi)];
        const r2 = F(F(F(d[0] * d[0]) + F(d[1] * d[1])) + F(d[2] * d[2]));
        if (r2 < RADIUS2) {
          k++;
          for (let q = 0; q < 3; q++) {
            c[q] = F(c[q] + d[q]);
            a[q] = F(a[q] + m[vel + 3 * j + q]);
            if (r2 < SEP2) s[q] = F(s[q] - F(d[q] / F(r2 + F(1.0e-3))));
          }
        }
      }
      const p = [F(pred[0] - xi), F(pred[1] - yi), F(pred[2] - zi)];
      const pr2 = F(F(F(p[0] * p[0]) + F(p[1] * p[1])) + F(p[2] * p[2]));
      if (pr2 < nearest) nearest = pr2;
      const ob = [0, 0, 0];
      for (let o = 0; o < nobst; o++) {
        const e = [F(xi - m[obst + 3 * o]), F(yi - m[obst + 3 * o + 1]), F(zi - m[obst + 3 * o + 2])];
        const r2 = F(F(F(e[0] * e[0]) + F(e[1] * e[1])) + F(e[2] * e[2]));
        if (r2 < 1.0) {
          for (let q = 0; q < 3; q++) ob[q] = F(ob[q] + F(F(F(2.0) * e[q]) / F(r2 + F(0.05))));
        }
      }
      for (let q = 0; q < 3; q++) {
        let f = 0;
        if (k > 0) {
          const kf = F(k);
          if (sloppy) {
            f = F(f + (cohesion * c[q] / kf + 0.3 * (a[q] / kf - m[vel + 3 * i + q])));
          } else {
            const t1 = F(F(cohesion * c[q]) / kf);
            const t2 = F(F(0.3) * F(F(a[q] / kf) - m[vel + 3 * i + q]));
            f = F(f + F(t1 + t2));
          }
        }
        f = F(f + F(F(0.05) * s[q]));
        f = F(f - F(F(0.02) * m[pos + 3 * i + q]));
        if (pr2 < F(F(2.5) * F(2.5))) f = F(f - F(F(F(3.0) * p[q]) / F(pr2 + F(0.05))));
        if (nobst > 0) f = F(f + ob[q]);
        acc[3 * i + q] = f;
      }
    }
    for (let i = 0; i < n; i++) {
      const v = [0, 0, 0];
      for (let q = 0; q < 3; q++) v[q] = F(m[vel + 3 * i + q] + F(acc[3 * i + q] * dt));
      const sp2 = F(F(F(v[0] * v[0]) + F(v[1] * v[1])) + F(v[2] * v[2]));
      const over = F(sp2 - F(MAX_SPEED * MAX_SPEED));
      const lim = over > 0 ? F(F(1.0) / F(F(1.0) + over)) : F(1.0);
      for (let q = 0; q < 3; q++) {
        m[vel + 3 * i + q] = F(v[q] * lim);
        m[pos + 3 * i + q] = F(m[pos + 3 * i + q] + F(m[vel + 3 * i + q] * dt));
      }
    }
    const alarm = nearest < 1.0 ? 1 : 0;
    if (alarm !== w[S + 6]) { w[S + 6] = alarm; return alarm; }
    return -1;
  }

  const exports = {
    memory,
    x3d_abi: () => 1,
    x3d_capacity: (slot) => (slot === 0 ? 3 * MAX : slot === 1 ? 3 * MAX_OBST : 0),
    x3d_bound: (slot, count) => { if (slot === 1) i32()[S + 1] = Math.min(Math.max(count, 0), MAX_OBST); },
    x3d_buffer: (slot) => (slot === 0 ? POS : slot === 1 ? OBST : 0),
    x3d_scratch: () => SCRATCH,
    x3d_init: (n, seed) => init(n, seed),
    x3d_event(field) {
      const m = f32(), w = i32(), sc = SCRATCH / 4;
      if (field === 0) m[S + 2] = m[sc];
      else if (field === 1) { m[S + 3] = m[sc]; m[S + 4] = m[sc + 1]; m[S + 5] = m[sc + 2]; }
      else if (field === 3) w[S + 7] = m[sc] !== 0 ? 1 : 0;
      else if (field === 4 && m[sc] !== 0) { emit(1, SCRATCH, 3); emit(9, SCRATCH, 1); m[OBST / 4] = F(m[OBST / 4] + F(100)); }
    },
    x3d_tick(dt) {
      // A hung guest (field 3) is not ported: with no fuel here it would freeze the Worker; a web
      // host stops it with a Worker timeout instead.
      const alarm = step(F(dt));
      if (alarm >= 0) { f32()[SCRATCH / 4 + 8] = alarm; emit(2, SCRATCH + 32, 1); }
    },
  };
  if (END > 65536) throw new Error('layout exceeds one page');
  return { exports };
}
