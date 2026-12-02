// x3d.wgpu Script host for JavaScript engines (browser, Worker, Node): the guest ABI of
// crates/x3d-scene/src/script.rs, on the engine's own WebAssembly (a JIT, not an interpreter),
// with the same snapshot format, and a replayer for the tapes the Rust host records.
//
// A guest is either a Wasm module, or a JS module on the same ABI: it exports
// `instantiate(imports, opts) -> { exports }`, where `exports` has `memory` (a WebAssembly.Memory)
// and the same x3d_* functions. Its state must live in that memory, as a Wasm guest's does, so a
// snapshot of the memory is a snapshot of the guest.
//
// No fuel here: the browser's engine cannot meter. Budgets on the web need fuel injected into the
// bytecode at load (not built); this host is for replay, restore and comparison.

const enc = new TextEncoder();
const dec = new TextDecoder();

export const SNAPSHOT_MAGIC = enc.encode('X3DSNAP\x01');
export const TAPE_MAGIC = enc.encode('X3DTAPE\x01');

export async function sha256(bytes) {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
}

const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');

class Reader {
  constructor(bytes) { this.b = bytes; this.v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength); this.at = 0; }
  done() { return this.at >= this.b.length; }
  u8() { return this.b[this.at++]; }
  u16() { const x = this.v.getUint16(this.at, true); this.at += 2; return x; }
  u32() { const x = this.v.getUint32(this.at, true); this.at += 4; return x; }
  i32() { const x = this.v.getInt32(this.at, true); this.at += 4; return x; }
  u64() { const x = this.v.getBigUint64(this.at, true); this.at += 8; return x; }
  f32() { const x = this.v.getFloat32(this.at, true); this.at += 4; return x; }
  bytes(n) { const s = this.b.subarray(this.at, this.at + n); this.at += n; return s; }
  str() { return dec.decode(this.bytes(this.u32())); }
  floats() { const n = this.u32(); return this.bytes(4 * n); } // raw little-endian f32 bytes, kept exact
}

class Writer {
  constructor() { this.parts = []; }
  u8(x) { this.parts.push(Uint8Array.of(x)); }
  u16(x) { const b = new Uint8Array(2); new DataView(b.buffer).setUint16(0, x, true); this.parts.push(b); }
  u32(x) { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, x, true); this.parts.push(b); }
  i32(x) { const b = new Uint8Array(4); new DataView(b.buffer).setInt32(0, x, true); this.parts.push(b); }
  raw(b) { this.parts.push(b); }
  floats(raw) { this.u32(raw.length / 4); this.parts.push(raw); }
  bytes() {
    const n = this.parts.reduce((s, p) => s + p.length, 0);
    const out = new Uint8Array(n);
    let at = 0;
    for (const p of this.parts) { out.set(p, at); at += p.length; }
    return out;
  }
}

/** Parse a snapshot (checks magic and checksum). */
export async function parseSnapshot(snap) {
  if (snap.length < 44 || !eq(snap.subarray(0, 8), SNAPSHOT_MAGIC)) throw new Error('not an x3d.wgpu Script snapshot');
  const body = snap.subarray(0, snap.length - 32);
  if (!eq(await sha256(body), snap.subarray(snap.length - 32))) {
    throw new Error('snapshot damaged: its checksum does not match its contents');
  }
  const r = new Reader(body);
  r.at = 8;
  const guests = [];
  for (let n = r.u32(); n > 0; n--) {
    const def = r.str();
    const moduleSha = r.bytes(32);
    const suspended = r.u8() !== 0;
    const abi = r.u8();
    const globals = [];
    for (let g = r.u32(); g > 0; g--) globals.push([r.str(), r.u64()]);
    const len = Number(r.u64());
    guests.push({ def, moduleSha, suspended, abi, globals, memory: r.bytes(len) });
  }
  if (!r.done()) throw new Error('snapshot has trailing bytes');
  return guests;
}

/** Load a guest: `{ kind: 'wasm', bytes }` or `{ kind: 'js', url, opts }`. */
export async function loadGuest(spec) {
  const box = { memory: null, sent: [], bad: 0 };
  const imports = {
    x3d: {
      emit(field, ptr, len) {
        const n = Math.max(0, Math.min(16, len));
        const mem = new Uint8Array(box.memory.buffer);
        if (ptr < 0 || ptr + 4 * n > mem.length) { box.bad++; return; }
        box.sent.push([field, mem.slice(ptr, ptr + 4 * n)]);
      },
    },
  };
  let exports;
  let moduleSha = null;
  if (spec.kind === 'wasm') {
    moduleSha = await sha256(spec.bytes);
    ({ instance: { exports } } = await WebAssembly.instantiate(spec.bytes, imports));
  } else {
    const mod = await import(spec.url);
    ({ exports } = mod.instantiate(imports, spec.opts ?? {}));
  }
  box.memory = exports.memory;
  const abi = exports.x3d_abi ? exports.x3d_abi() : 0;
  return { exports, box, abi, moduleSha };
}

function restoreMemory(guest, bytes) {
  const mem = guest.exports.memory;
  const have = mem.buffer.byteLength;
  if (have > bytes.length) throw new Error('memory is larger than the snapshot\'s');
  if (bytes.length > have) mem.grow((bytes.length - have) / 65536);
  new Uint8Array(mem.buffer).set(bytes);
  guest.box.sent = [];
  guest.box.bad = 0;
}

/** This host's own snapshot of one guest's memory (for a restart inside the replay). */
function memoryOf(guest) {
  return new Uint8Array(guest.exports.memory.buffer).slice();
}

/** The 'O' record a call produced, byte for byte as the Rust host writes it. */
function outputs(gi, sent, back, bad) {
  const w = new Writer();
  w.u8(0x4f); w.u16(gi);
  w.u32(sent.length);
  for (const [field, raw] of sent) { w.i32(field); w.floats(raw); }
  w.u32(back.length);
  for (const [slot, raw] of back) { w.u32(slot); w.floats(raw); }
  w.u32(bad);
  return w.bytes();
}

/**
 * Replay a tape on fresh guests, comparing every call's outputs with the tape's.
 *   tape       the Rust host's tape (Uint8Array)
 *   guest      spec for loadGuest (every guest of the tape gets the same spec)
 *   snapshot   optional Uint8Array: restore it before the first call (the tape then starts mid-run)
 *   sameModule refuse a guest whose module sha256 is not the tape's (true for Wasm, false for a JS port)
 *   restartAt  optional tick count: before that tick, snapshot this host's guest memory, load a
 *              fresh guest, restore into it and go on (the snapshot/restore witness, in this engine)
 * Returns { calls, ticks, mismatches, first, tickMs }.
 */
export async function replay({ tape, guest: spec, snapshot, sameModule = true, restartAt = -1 }) {
  if (!eq(tape.subarray(0, 8), TAPE_MAGIC)) throw new Error('not an x3d.wgpu tape');
  const r = new Reader(tape);
  r.at = 8;
  const snap = snapshot ? await parseSnapshot(snapshot) : null;
  const guests = [];
  let calls = 0, ticks = 0, mismatches = 0, first = null;
  const tickMs = [];
  let pending = null; // [gi, bytes] of the output this host produced, compared with the next 'O'
  const writeFloats = (g, ptr, raw) => new Uint8Array(g.exports.memory.buffer).set(raw, ptr);
  while (!r.done()) {
    const tag = r.u8();
    const gi = r.u16();
    let g = guests[gi];
    switch (tag) {
      case 0x47: { // 'G' guest
        const abi = r.u8(); const def = r.str(); const sha = r.bytes(32);
        if (!g) {
          g = guests[gi] = await loadGuest(spec);
          g.def = def;
          if (sameModule && !g.moduleSha) throw new Error(`Script ${def}: a JS guest has no module hash, so it cannot be the tape's module`);
          if (sameModule && !eq(g.moduleSha, sha)) throw new Error(`Script ${def}: not the tape's module (${hex(g.moduleSha)} vs ${hex(sha)})`);
          if (g.abi !== abi) throw new Error(`Script ${def}: guest ABI ${g.abi}, tape ${abi}`);
          if (snap) {
            const s = snap[gi];
            if (!s || s.def !== def) throw new Error(`snapshot has no guest ${def}`);
            if (sameModule && !eq(s.moduleSha, g.moduleSha)) throw new Error(`Script ${def}: the snapshot is of a different module`);
            restoreMemory(g, s.memory);
          }
        }
        break;
      }
      case 0x42: { // 'B' bound
        const slot = r.u32(); const count = r.u32();
        g.exports.x3d_bound(slot, count);
        break;
      }
      case 0x4e: { // 'N' init
        const n = r.u32(); const seed = r.u64();
        g.exports.x3d_init(n, BigInt.asIntN(64, seed));
        calls++;
        pending = [gi, outputs(gi, g.box.sent.splice(0), [], g.box.bad)]; g.box.bad = 0;
        break;
      }
      case 0x45: { // 'E' event
        const field = r.i32(); const raw = r.floats();
        writeFloats(g, g.exports.x3d_scratch(), raw);
        g.exports.x3d_event(field, raw.length / 4);
        calls++;
        pending = [gi, outputs(gi, g.box.sent.splice(0), [], g.box.bad)]; g.box.bad = 0;
        break;
      }
      case 0x54: { // 'T' tick
        const dt = r.f32();
        const slots = [];
        for (let n = r.u32(), i = 0; i < n; i++) { const w = r.u8() !== 0; slots.push([w, r.floats()]); }
        if (ticks === restartAt) {
          const mem = memoryOf(g);
          const fresh = await loadGuest(spec);
          fresh.def = g.def;
          restoreMemory(fresh, mem);
          g = guests[gi] = fresh;
        }
        slots.forEach(([, raw], i) => writeFloats(g, g.exports.x3d_buffer(i), raw));
        const t0 = performance.now();
        g.exports.x3d_tick(dt);
        tickMs.push(performance.now() - t0);
        const back = [];
        slots.forEach(([w, raw], i) => {
          if (!w) return;
          const p = g.exports.x3d_buffer(i);
          back.push([i, new Uint8Array(g.exports.memory.buffer).slice(p, p + raw.length)]);
        });
        ticks++; calls++;
        pending = [gi, outputs(gi, g.box.sent.splice(0), back, g.box.bad)]; g.box.bad = 0;
        break;
      }
      case 0x4f: { // 'O' outputs: compare with what this host produced
        const start = r.at - 3;
        const ns = r.u32();
        for (let i = 0; i < ns; i++) { r.i32(); r.floats(); }
        const nb = r.u32();
        for (let i = 0; i < nb; i++) { r.u32(); r.floats(); }
        r.u32();
        const want = tape.subarray(start, r.at);
        if (!pending || pending[0] !== gi || !eq(pending[1], want)) {
          mismatches++;
          if (!first) first = { call: calls, tick: ticks };
        }
        pending = null;
        break;
      }
      default:
        throw new Error(`unknown tape record ${tag} at byte ${r.at - 3}`);
    }
  }
  return { calls, ticks, mismatches, first, tickMs };
}

/** A job as the Worker takes it (all bytes as ArrayBuffers), and its result with timing summarised. */
export async function runJob(job) {
  const t0 = performance.now();
  try {
    const guest = job.guest.kind === 'wasm' ? { kind: 'wasm', bytes: new Uint8Array(job.guest.bytes) } : job.guest;
    const res = await replay({
      tape: new Uint8Array(job.tape),
      guest,
      snapshot: job.snapshot ? new Uint8Array(job.snapshot) : undefined,
      sameModule: job.sameModule ?? true,
      restartAt: job.restartAt ?? -1,
    });
    const ms = res.tickMs.slice(10).sort((a, b) => a - b);
    return { name: job.name, ok: true, calls: res.calls, ticks: res.ticks, mismatches: res.mismatches, first: res.first,
      medianTickMs: ms.length ? ms[ms.length >> 1] : null, wallMs: performance.now() - t0 };
  } catch (e) {
    return { name: job.name, ok: false, error: String(e.message ?? e), wallMs: performance.now() - t0 };
  }
}
