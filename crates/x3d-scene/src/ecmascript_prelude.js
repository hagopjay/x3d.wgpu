// The X3D ECMAScript binding (19777-1), the part Scripts in the wild use: field objects, MF arrays,
// Browser.print, and the field plumbing the host calls. Loaded into every Script's own context before
// its code. Names starting with __x3d_ are the host's.
"use strict";

const __x3d_num = (v, d = 0) => (typeof v === "number" ? v : Number(v ?? d));

class SFVec2f {
  constructor(x = 0, y = 0) { this.x = __x3d_num(x); this.y = __x3d_num(y); }
  get 0() { return this.x; } set 0(v) { this.x = v; }
  get 1() { return this.y; } set 1(v) { this.y = v; }
  add(v) { return new this.constructor(this.x + v.x, this.y + v.y); }
  subtract(v) { return new this.constructor(this.x - v.x, this.y - v.y); }
  multiply(s) { return new this.constructor(this.x * s, this.y * s); }
  divide(s) { return new this.constructor(this.x / s, this.y / s); }
  dot(v) { return this.x * v.x + this.y * v.y; }
  length() { return Math.hypot(this.x, this.y); }
  normalize() { const l = this.length() || 1; return this.divide(l); }
  negate() { return this.multiply(-1); }
  distance(v) { return this.subtract(v).length(); }
  lerp(v, t) { return this.add(v.subtract(this).multiply(t)); }
  equals(v, e = 0) { return Math.abs(this.x - v.x) <= e && Math.abs(this.y - v.y) <= e; }
  toString() { return `${this.x} ${this.y}`; }
  __x3d_flat() { return [this.x, this.y]; }
}
class SFVec2d extends SFVec2f {}

class SFVec3f {
  constructor(x = 0, y = 0, z = 0) { this.x = __x3d_num(x); this.y = __x3d_num(y); this.z = __x3d_num(z); }
  get 0() { return this.x; } set 0(v) { this.x = v; }
  get 1() { return this.y; } set 1(v) { this.y = v; }
  get 2() { return this.z; } set 2(v) { this.z = v; }
  add(v) { return new this.constructor(this.x + v.x, this.y + v.y, this.z + v.z); }
  subtract(v) { return new this.constructor(this.x - v.x, this.y - v.y, this.z - v.z); }
  multiply(s) { return new this.constructor(this.x * s, this.y * s, this.z * s); }
  divide(s) { return new this.constructor(this.x / s, this.y / s, this.z / s); }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
  cross(v) {
    return new this.constructor(this.y * v.z - this.z * v.y, this.z * v.x - this.x * v.z, this.x * v.y - this.y * v.x);
  }
  length() { return Math.hypot(this.x, this.y, this.z); }
  normalize() { const l = this.length() || 1; return this.divide(l); }
  negate() { return this.multiply(-1); }
  distance(v) { return this.subtract(v).length(); }
  lerp(v, t) { return this.add(v.subtract(this).multiply(t)); }
  equals(v, e = 0) {
    return Math.abs(this.x - v.x) <= e && Math.abs(this.y - v.y) <= e && Math.abs(this.z - v.z) <= e;
  }
  toString() { return `${this.x} ${this.y} ${this.z}`; }
  __x3d_flat() { return [this.x, this.y, this.z]; }
}
class SFVec3d extends SFVec3f {}

class SFVec4f {
  constructor(x = 0, y = 0, z = 0, w = 0) {
    this.x = __x3d_num(x); this.y = __x3d_num(y); this.z = __x3d_num(z); this.w = __x3d_num(w);
  }
  get 0() { return this.x; } set 0(v) { this.x = v; }
  get 1() { return this.y; } set 1(v) { this.y = v; }
  get 2() { return this.z; } set 2(v) { this.z = v; }
  get 3() { return this.w; } set 3(v) { this.w = v; }
  add(v) { return new this.constructor(this.x + v.x, this.y + v.y, this.z + v.z, this.w + v.w); }
  subtract(v) { return new this.constructor(this.x - v.x, this.y - v.y, this.z - v.z, this.w - v.w); }
  multiply(s) { return new this.constructor(this.x * s, this.y * s, this.z * s, this.w * s); }
  divide(s) { return this.multiply(1 / s); }
  dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z + this.w * v.w; }
  length() { return Math.hypot(this.x, this.y, this.z, this.w); }
  normalize() { const l = this.length() || 1; return this.divide(l); }
  negate() { return this.multiply(-1); }
  toString() { return `${this.x} ${this.y} ${this.z} ${this.w}`; }
  __x3d_flat() { return [this.x, this.y, this.z, this.w]; }
}
class SFVec4d extends SFVec4f {}

class SFColor {
  constructor(r = 0, g = 0, b = 0) { this.r = __x3d_num(r); this.g = __x3d_num(g); this.b = __x3d_num(b); }
  get 0() { return this.r; } set 0(v) { this.r = v; }
  get 1() { return this.g; } set 1(v) { this.g = v; }
  get 2() { return this.b; } set 2(v) { this.b = v; }
  getHSV() {
    const { r, g, b } = this, max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
    let h = 0;
    if (d > 0) {
      if (max === r) h = ((g - b) / d) % 6;
      else if (max === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h = (h * Math.PI) / 3;
      if (h < 0) h += 2 * Math.PI;
    }
    return [h, max > 0 ? d / max : 0, max];
  }
  setHSV(h, s, v) {
    h = (((h * 3) / Math.PI) % 6 + 6) % 6;
    const c = v * s, x = c * (1 - Math.abs((h % 2) - 1)), m = v - c;
    const [r, g, b] = [[c, x, 0], [x, c, 0], [0, c, x], [0, x, c], [x, 0, c], [c, 0, x]][Math.floor(h) % 6];
    this.r = r + m; this.g = g + m; this.b = b + m;
  }
  lerp(c, t) { return new SFColor(this.r + (c.r - this.r) * t, this.g + (c.g - this.g) * t, this.b + (c.b - this.b) * t); }
  toString() { return `${this.r} ${this.g} ${this.b}`; }
  __x3d_flat() { return [this.r, this.g, this.b]; }
}

class SFColorRGBA {
  constructor(r = 0, g = 0, b = 0, a = 0) {
    this.r = __x3d_num(r); this.g = __x3d_num(g); this.b = __x3d_num(b); this.a = __x3d_num(a);
  }
  get 0() { return this.r; } set 0(v) { this.r = v; }
  get 1() { return this.g; } set 1(v) { this.g = v; }
  get 2() { return this.b; } set 2(v) { this.b = v; }
  get 3() { return this.a; } set 3(v) { this.a = v; }
  toString() { return `${this.r} ${this.g} ${this.b} ${this.a}`; }
  __x3d_flat() { return [this.r, this.g, this.b, this.a]; }
}

// Rotations: an axis and an angle outside, a unit quaternion inside.
const __x3d_quat = (x, y, z, a) => {
  const l = Math.hypot(x, y, z);
  if (l === 0) return [0, 0, 0, 1];
  const s = Math.sin(a / 2) / l;
  return [x * s, y * s, z * s, Math.cos(a / 2)];
};
const __x3d_qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

class SFRotation {
  // (x, y, z, angle), (axis SFVec3f, angle), or (from SFVec3f, to SFVec3f).
  constructor(a = 0, b = 0, c = 1, d = 0) {
    if (a instanceof SFVec3f && b instanceof SFVec3f) {
      const f = a.normalize(), t = b.normalize(), axis = f.cross(t), dot = Math.max(-1, Math.min(1, f.dot(t)));
      if (axis.length() < 1e-9) {
        // Parallel: no turn, or half a turn about any axis at right angles.
        const other = Math.abs(f.x) < 0.9 ? new SFVec3f(1, 0, 0) : new SFVec3f(0, 1, 0);
        const p = f.cross(other).normalize();
        this.__x3d_set(dot > 0 ? [0, 0, 0, 1] : __x3d_quat(p.x, p.y, p.z, Math.PI));
      } else {
        this.__x3d_set(__x3d_quat(axis.x, axis.y, axis.z, Math.acos(dot)));
      }
    } else if (a instanceof SFVec3f) {
      this.__x3d_set(__x3d_quat(a.x, a.y, a.z, __x3d_num(b)));
    } else {
      this.x = __x3d_num(a); this.y = __x3d_num(b); this.z = __x3d_num(c); this.angle = __x3d_num(d);
    }
  }
  __x3d_set(q) {
    let [x, y, z, w] = q;
    if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
    const s = Math.sqrt(Math.max(0, 1 - w * w));
    this.angle = 2 * Math.acos(Math.min(1, w));
    if (s < 1e-9) { this.x = 0; this.y = 0; this.z = 1; } else { this.x = x / s; this.y = y / s; this.z = z / s; }
    return this;
  }
  __x3d_q() { return __x3d_quat(this.x, this.y, this.z, this.angle); }
  get 0() { return this.x; } set 0(v) { this.x = v; }
  get 1() { return this.y; } set 1(v) { this.y = v; }
  get 2() { return this.z; } set 2(v) { this.z = v; }
  get 3() { return this.angle; } set 3(v) { this.angle = v; }
  getAxis() { return new SFVec3f(this.x, this.y, this.z); }
  setAxis(v) { this.x = v.x; this.y = v.y; this.z = v.z; }
  inverse() { return new SFRotation(this.x, this.y, this.z, -this.angle); }
  // this × r: r first, then this (as X3D's Transform nesting composes).
  multiply(r) { return new SFRotation().__x3d_set(__x3d_qmul(this.__x3d_q(), r.__x3d_q())); }
  multVec(v) {
    const q = this.__x3d_q(), p = [v.x, v.y, v.z, 0], c = [-q[0], -q[1], -q[2], q[3]];
    const r = __x3d_qmul(__x3d_qmul(q, p), c);
    return new SFVec3f(r[0], r[1], r[2]);
  }
  slerp(r, t) {
    const a = this.__x3d_q();
    let b = r.__x3d_q();
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (d < 0) { b = b.map((x) => -x); d = -d; }
    if (d > 0.9995) {
      const q = a.map((x, i) => x + (b[i] - x) * t), l = Math.hypot(...q);
      return new SFRotation().__x3d_set(q.map((x) => x / l));
    }
    const th = Math.acos(d), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
    return new SFRotation().__x3d_set(a.map((x, i) => x * wa + b[i] * wb));
  }
  equals(r, e = 0) {
    const a = this.__x3d_q(), b = r.__x3d_q();
    return Math.abs(Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]) - 1) <= Math.max(e, 1e-9);
  }
  toString() { return `${this.x} ${this.y} ${this.z} ${this.angle}`; }
  __x3d_flat() { return [this.x, this.y, this.z, this.angle]; }
}

// MF fields are arrays (their events cannot leave a Script yet, but scripts use them as data).
class MFBool extends Array {}
class MFInt32 extends Array {}
class MFFloat extends Array {}
class MFDouble extends Array {}
class MFTime extends Array {}
class MFString extends Array {}
class MFVec2f extends Array {}
class MFVec2d extends Array {}
class MFVec3f extends Array {}
class MFVec3d extends Array {}
class MFVec4f extends Array {}
class MFVec4d extends Array {}
class MFColor extends Array {}
class MFColorRGBA extends Array {}
class MFRotation extends Array {}
class MFNode extends Array {}
const SFNode = null;

const __x3d_printed = [];
const print = (...a) => { __x3d_printed.push(a.join(" ")); };
const Browser = {
  name: "x3d.wgpu",
  version: "4.1",
  currentSpeed: 0,
  currentFrameRate: 60,
  print,
  println: print,
  getName() { return this.name; },
  getVersion() { return this.version; },
  getCurrentSpeed() { return 0; },
  getCurrentFrameRate() { return 60; },
  getWorldURL() { return ""; },
  setDescription(d) { this.description = d; },
  // The event's timestamp while a Script runs (set by the host before each call).
  currentTime: 0,
  // A scene from X3D text: parsed by the host at the end of the cascade. Its rootNodes hold one node that
  // stands for all of them (they are added and removed together).
  createX3DFromString(text) {
    const k = __x3d_created_base + __x3d_created.length;
    __x3d_created.push(String(text));
    const root = {
      __x3d_created: k,
      getNodeName: () => "",
      getNodeTypeName: () => "X3DRootNodes",
      getTypeName: () => "X3DRootNodes",
      toString: () => "X3DRootNodes " + k,
    };
    return { rootNodes: MFNode.from([root]), getRootNodes() { return this.rootNodes; } };
  },
  currentScene: {
    addRootNode(n) { __x3d_struct.push([-1, 1, __x3d_created_of(n)]); },
    removeRootNode(n) { __x3d_struct.push([-1, 0, __x3d_created_of(n)]); },
  },
};

let __x3d_created = []; // X3D texts handed to createX3DFromString this call
let __x3d_created_base = 0; // where the first of them goes in the scene's list
let __x3d_struct = []; // [parent id (-1: root), 1 add / 0 remove / 2 replace, [created index…]]
const __x3d_created_of = (v) =>
  (v instanceof Array ? Array.from(v) : [v]).filter((n) => n && n.__x3d_created !== undefined).map((n) => n.__x3d_created);

// What this call created and changed: [texts, edits].
function __x3d_struct_take() {
  const out = [__x3d_created, __x3d_struct];
  __x3d_created = [];
  __x3d_struct = [];
  return out;
}
const X3DConstants = {
  initializeOnly: 0, inputOnly: 1, outputOnly: 2, inputOutput: 3,
};

// ---- The host's side ----

const __x3d_sf = {
  SFVec2f, SFVec2d, SFVec3f, SFVec3d, SFVec4f, SFVec4d, SFColor, SFColorRGBA, SFRotation,
};
const __x3d_mf_of = {
  MFVec2f: SFVec2f, MFVec2d: SFVec2d, MFVec3f: SFVec3f, MFVec3d: SFVec3d, MFVec4f: SFVec4f,
  MFVec4d: SFVec4d, MFColor: SFColor, MFColorRGBA: SFColorRGBA, MFRotation: SFRotation,
};
const __x3d_width = {
  SFVec2f: 2, SFVec2d: 2, SFVec3f: 3, SFVec3d: 3, SFVec4f: 4, SFVec4d: 4, SFColor: 3, SFColorRGBA: 4, SFRotation: 4,
};

// A field value of type `ty` from what the host sends: a number, a boolean, a string or a list of numbers.
function __x3d_wrap(ty, raw) {
  if (__x3d_sf[ty]) return new __x3d_sf[ty](...(Array.isArray(raw) ? raw : [raw]));
  if (ty.startsWith("MF") && ty !== "MFNode") return __x3d_wrap_mf(ty, raw);
  switch (ty) {
    case "SFBool": return Boolean(raw);
    case "SFInt32": return Math.trunc(Number(raw)) | 0;
    case "SFFloat": case "SFDouble": case "SFTime": return Number(raw);
    case "SFString": return String(raw);
    case "SFNode": return null;
    default: return raw;
  }
}

// A field's `value` attribute, parsed by type.
function __x3d_parse(ty, text) {
  if (ty === "SFString") {
    const m = /^\s*"((?:[^"\\]|\\.)*)"\s*$/.exec(text);
    return m ? m[1].replace(/\\(.)/g, "$1") : text;
  }
  if (ty === "MFString") {
    const out = new MFString();
    for (const m of text.matchAll(/"((?:[^"\\]|\\.)*)"/g)) out.push(m[1].replace(/\\(.)/g, "$1"));
    return out;
  }
  if (ty === "SFNode") return null;
  if (ty === "MFNode") return new MFNode();
  const words = text.split(/[\s,]+/).filter((w) => w.length > 0);
  const nums = words.map((w) => (/^true$/i.test(w) ? 1 : /^false$/i.test(w) ? 0 : Number(w)));
  if (ty === "SFBool") return words.length > 0 && /^true$/i.test(words[0]);
  if (ty.startsWith("SF")) {
    const n = __x3d_width[ty];
    if (n) return words.length >= n ? __x3d_wrap(ty, nums.slice(0, n)) : new __x3d_sf[ty]();
    return __x3d_wrap(ty, nums.length > 0 ? nums[0] : 0);
  }
  // MF
  const Mf = globalThis[ty] ?? Array;
  const out = new Mf();
  const one = __x3d_mf_of[ty];
  if (one) {
    const n = __x3d_width["SF" + ty.slice(2)];
    for (let i = 0; i + n <= nums.length; i += n) out.push(new one(...nums.slice(i, i + n)));
  } else if (ty === "MFBool") {
    for (const w of words) out.push(/^true$/i.test(w));
  } else {
    for (const v of nums) out.push(ty === "MFInt32" ? v | 0 : v);
  }
  return out;
}

// What a value goes back to the host as.
function __x3d_flat(ty, v) {
  if (v === null || v === undefined) return null;
  // Nodes go back as their DEF names (a node without one cannot be named outside the Script).
  const name = (x) => (x && typeof x.getNodeName === "function" ? x.getNodeName() : null);
  if (ty === "MFNode") return Array.isArray(v) ? Array.from(v, name).filter((n) => n) : null;
  if (ty === "SFNode") return name(v) ? [name(v)] : null;
  if (ty.startsWith("MF")) {
    if (!Array.isArray(v)) return null;
    const one = "SF" + ty.slice(2);
    return Array.from(v, (x) => __x3d_flat(one, x));
  }
  if (typeof v.__x3d_flat === "function") return v.__x3d_flat();
  if (Array.isArray(v) && __x3d_width[ty]) return v.slice(0, __x3d_width[ty]).map(Number);
  switch (ty) {
    case "SFBool": return Boolean(v);
    case "SFString": return String(v);
    case "SFInt32": case "SFFloat": case "SFDouble": case "SFTime": return Number(v);
    default: return null;
  }
}

const __x3d_fields = {}; // name → { ty, access, value }
const __x3d_out = new Set(); // output fields assigned since the last collect
let __x3d_snap = {};

const __x3d_key = (f) => {
  try { return JSON.stringify(__x3d_flat(f.ty, f.value)); } catch (e) { return "?"; }
};

function __x3d_field(name, ty, access, text) {
  const f = { ty, access, value: __x3d_parse(ty, text ?? "") };
  __x3d_fields[name] = f;
  const output = access === "outputOnly" || access === "inputOutput";
  // An inputOnly field has no value to read: its name is free for the function that takes it.
  if (access === "inputOnly") return;
  Object.defineProperty(globalThis, name, {
    configurable: true,
    get() { return f.value; },
    set(v) {
      f.value = ty.startsWith("SF") && !(v instanceof Object) ? __x3d_wrap(ty, v) : v;
      if (output) __x3d_out.add(name);
    },
  });
  if (output) __x3d_snap[name] = __x3d_key(f);
}

// Output fields that were assigned, or changed in place (`pos.x = 1`), since the last call:
// [name, flat value, …], flattened.
function __x3d_collect() {
  const out = [];
  for (const [name, f] of Object.entries(__x3d_fields)) {
    if (f.access !== "outputOnly" && f.access !== "inputOutput") continue;
    const key = __x3d_key(f);
    if (__x3d_out.has(name) || key !== __x3d_snap[name]) {
      const flat = __x3d_flat(f.ty, f.value);
      if (flat !== null) out.push(name, flat);
    }
    __x3d_snap[name] = key;
  }
  __x3d_out.clear();
  return out;
}

const __x3d_call = (name, ...args) => {
  const fn = globalThis[name];
  if (typeof fn === "function") fn(...args);
};

// An event arrives on field `name` at `time`.
function __x3d_event(name, raw, time) {
  Browser.currentTime = time;
  const f = __x3d_fields[name];
  if (!f) return [];
  const v = __x3d_wrap(f.ty, raw);
  if (f.access === "inputOutput") {
    f.value = v;
    __x3d_snap[name] = __x3d_key(f); // taking an event in is not sending one
    if (typeof globalThis["set_" + name] === "function") globalThis["set_" + name](v, time);
    else __x3d_call(name, v, time);
  } else {
    __x3d_call(name, v, time);
  }
  return __x3d_collect();
}

// Every event of this timestamp has been delivered (19777-1 6.6, 19775-1 29.2.5): eventsProcessed runs
// once, not once per event.
function __x3d_processed(time) {
  Browser.currentTime = time;
  __x3d_call("eventsProcessed");
  return __x3d_collect();
}

function __x3d_lifecycle(name, time) {
  Browser.currentTime = time;
  __x3d_call(name, time);
  return __x3d_collect();
}

// ---- MF values and other nodes (SFNode fields) ----

const __x3d_norm = (f) => {
  f = f.startsWith("set_") ? f.slice(4) : f;
  return f.endsWith("_changed") ? f.slice(0, -8) : f;
};

// An MF field from the host's flat form: a list of numbers, strings, booleans or number lists.
function __x3d_wrap_mf(ty, raw) {
  const Mf = globalThis[ty] ?? Array;
  const out = new Mf();
  const one = __x3d_mf_of[ty];
  for (const item of Array.isArray(raw) ? raw : []) {
    if (one) out.push(new one(...(Array.isArray(item) ? item : [item])));
    else if (ty === "MFInt32") out.push(Math.trunc(Number(item)) | 0);
    else if (ty === "MFBool") out.push(Boolean(item));
    else if (ty === "MFString") out.push(String(item));
    else out.push(Number(item));
  }
  return out;
}

// What type a value written to another node's field (whose type we don't know) most likely is.
function __x3d_guess(v) {
  if (typeof v === "boolean") return "SFBool";
  if (typeof v === "number") return Number.isInteger(v) ? "SFInt32" : "SFFloat";
  if (typeof v === "string") return "SFString";
  if (v && v.constructor && /^[SM]F/.test(v.constructor.name)) return v.constructor.name;
  if (Array.isArray(v)) {
    if (v.every((x) => typeof x === "string")) return "MFString";
    if (v.length > 0 && v[0] instanceof SFVec3f) return "MFVec3f";
    return "MFFloat";
  }
  return "";
}

const __x3d_state = {}; // anim id → { field: flat value }, refreshed before each call
let __x3d_direct = []; // [id, field, type, value] written this call
let __x3d_reads = []; // [id, field, type, value, key] read this call (for in-place changes)
let __x3d_locals = []; // per-node caches to clear after the call

function __x3d_snapshot(json) {
  const o = JSON.parse(json);
  for (const k of Object.keys(o)) __x3d_state[k] = o[k];
}

// desc: { id (-1: no events), def, type, fields: { name: type }, kids: { field: [isMF, [desc…]] } }
function __x3d_make_node(desc) {
  if (desc === null) return null;
  const kids = {};
  for (const [f, [mf, list]] of Object.entries(desc.kids)) {
    const nodes = list.map(__x3d_make_node);
    kids[f] = mf ? MFNode.from(nodes) : (nodes[0] ?? null);
  }
  const local = {};
  __x3d_locals.push(local);
  const base = {
    getNodeName: () => desc.def,
    getNodeTypeName: () => desc.type,
    getTypeName: () => desc.type,
    toString: () => desc.type + (desc.def ? " " + desc.def : ""),
  };
  return new Proxy(base, {
    get(t, p) {
      if (typeof p !== "string" || p in t) return t[p];
      if (p in kids) return kids[p];
      const name = __x3d_norm(p);
      if (name in kids) return kids[name];
      if (name in local) return local[name];
      const ty = desc.fields[name];
      if (ty === undefined || desc.id < 0) return undefined;
      const raw = (__x3d_state[desc.id] || {})[name];
      if (raw === undefined) return undefined;
      const v = ty.startsWith("MF") ? __x3d_wrap_mf(ty, raw) : __x3d_wrap(ty, raw);
      __x3d_reads.push([desc.id, name, ty, v, __x3d_key({ ty, value: v })]);
      local[name] = v;
      return v;
    },
    set(t, p, v) {
      if (typeof p !== "string") return false;
      const name = __x3d_norm(p);
      // Children made by Browser.createX3DFromString go in and out (see browser.rs).
      if (name === "addChildren" || name === "removeChildren" || name === "children") {
        const op = name === "removeChildren" ? 0 : name === "children" ? 2 : 1;
        if (desc.id >= 0) __x3d_struct.push([desc.id, op, __x3d_created_of(v)]);
        return true;
      }
      if (name in kids) return true; // replacing loaded children is not supported
      const ty = desc.fields[name] ?? __x3d_guess(v);
      local[name] = v;
      if (desc.id >= 0 && ty) __x3d_direct.push([desc.id, name, ty, v]);
      return true;
    },
  });
}

function __x3d_node_field(name, json) {
  const descs = JSON.parse(json);
  const f = __x3d_fields[name];
  const nodes = descs.map(__x3d_make_node);
  const value = f && f.ty === "MFNode" ? MFNode.from(nodes) : (nodes[0] ?? null);
  if (f) f.value = value;
  else globalThis[name] = value;
}

// Writes to other nodes this call, flattened: [id, field, type, flat value, …]. Values read and then
// changed in place (`node.translation.x = 1`) count as written.
function __x3d_direct_take() {
  const out = [];
  const written = new Set();
  for (const [id, name, ty, v] of __x3d_direct) {
    const flat = __x3d_flat(ty, v);
    if (flat !== null) { out.push(id, name, ty, flat); written.add(id + "." + name); }
  }
  for (const [id, name, ty, v, key] of __x3d_reads) {
    if (written.has(id + "." + name)) continue;
    if (__x3d_key({ ty, value: v }) !== key) {
      const flat = __x3d_flat(ty, v);
      if (flat !== null) { out.push(id, name, ty, flat); written.add(id + "." + name); }
    }
  }
  __x3d_direct = [];
  __x3d_reads = [];
  for (const l of __x3d_locals) for (const k of Object.keys(l)) delete l[k];
  return out;
}

function __x3d_json(text) { return JSON.parse(text); }
