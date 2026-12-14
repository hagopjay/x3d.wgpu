// The robot, read from hub.x3d alone: the org.x3d.robotics.* metadata is a complete
// robot description (schema urn:x3d-robotics:2). No URDF, no JSON: this is the claim the
// page tests every frame against the Rust kinematics computed from the URDF.

export const SCHEMA = "urn:x3d-robotics:2";

// ---- tiny math: quaternions [x,y,z,w], vectors [x,y,z], rigid transforms {p,q} ----
export const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const qrot = (q, v) => {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
};
export const qaxis = (axis, angle) => {
  const s = Math.sin(angle / 2);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
export const compose = (a, b) => ({ p: add(a.p, qrot(a.q, b.p)), q: norm4(qmul(a.q, b.q)) });
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm4 = (q) => { const l = Math.hypot(...q) || 1; return q.map((v) => v / l); };
export const IDENTITY = { p: [0, 0, 0], q: [0, 0, 0, 1] };

/** Column-major 4x4 from a rigid transform (optionally scaled). */
export function matrix(t, s = [1, 1, 1]) {
  const [x, y, z, w] = t.q;
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  return new Float32Array([
    (1 - 2 * (yy + zz)) * s[0], 2 * (xy + wz) * s[0], 2 * (xz - wy) * s[0], 0,
    2 * (xy - wz) * s[1], (1 - 2 * (xx + zz)) * s[1], 2 * (yz + wx) * s[1], 0,
    2 * (xz + wy) * s[2], 2 * (yz - wx) * s[2], (1 - 2 * (xx + yy)) * s[2], 0,
    t.p[0], t.p[1], t.p[2], 1,
  ]);
}

// ---- metadata reading ----
const mf = (text) => {
  const out = []; let i = 0;
  while ((i = text.indexOf('"', i)) >= 0) {
    let s = ""; i++;
    for (; i < text.length && text[i] !== '"'; i++) s += text[i] === "\\" ? text[++i] : text[i];
    out.push(s); i++;
  }
  return out;
};
const kid = (set, tag, name) => [...set.children].find((c) => c.tagName === tag && c.getAttribute("name") === name);
const str = (set, name) => { const n = kid(set, "MetadataString", name); return n ? mf(n.getAttribute("value"))[0] : undefined; };
const strs = (set, name) => { const n = kid(set, "MetadataString", name); return n ? mf(n.getAttribute("value")) : []; };
const nums = (set, tag, name) => { const n = kid(set, tag, name); return n ? n.getAttribute("value").trim().split(/[\s,]+/).map(Number) : undefined; };
const floats = (set, name) => nums(set, "MetadataFloat", name);
const dbl = (set, name) => nums(set, "MetadataDouble", name)?.[0];
const tf = (set, name) => { const v = floats(set, name); return { p: v.slice(0, 3), q: v.slice(3, 7) }; };
const sets = (doc, name) => [...doc.getElementsByTagName("MetadataSet")].filter((s) => s.getAttribute("name") === name);

function geometry(set) {
  const kind = str(set, "urdf.geometry");
  if (kind === "box") return { kind, size: floats(set, "urdf.size") };
  if (kind === "sphere") return { kind, radius: floats(set, "urdf.radius")[0] };
  if (kind === "cylinder") return { kind, radius: floats(set, "urdf.radius")[0], length: floats(set, "urdf.length")[0] };
  return { kind, filename: str(set, "urdf.filename"), scale: floats(set, "urdf.scale") };
}

/** Parse hub.x3d text into a kinematic model. */
export function readHub(xmlText) {
  const doc = new DOMParser().parseFromString(xmlText, "application/xml");
  const err = doc.querySelector("parsererror");
  if (err) throw new Error("hub.x3d is not well-formed XML");
  const robotSet = sets(doc, "org.x3d.robotics.robot")[0];
  if (!robotSet || str(robotSet, "robot.schema") !== SCHEMA) throw new Error(`no ${SCHEMA} robot in this X3D`);
  const model = { name: str(robotSet, "robot.name"), root: str(robotSet, "robot.root"), links: new Map(), joints: [], metadataNodes: 0 };
  model.metadataNodes = doc.querySelectorAll("MetadataSet, MetadataString, MetadataFloat, MetadataDouble, MetadataInteger").length;

  for (const set of sets(doc, "org.x3d.robotics.link")) {
    const name = str(set, "urdf.link_name");
    const inertial = kid(set, "MetadataSet", "urdf.inertial");
    const owner = set.parentElement;
    const link = {
      name, def: owner.getAttribute("DEF"), usd: str(set, "usd.prim_path"), visuals: [], collisions: [],
      inertial: inertial && { mass: dbl(inertial, "mass"), origin: tf(inertial, "origin"), inertia: nums(inertial, "MetadataDouble", "inertia") },
    };
    // Visuals/collisions whose nearest link Transform is this one.
    for (const part of owner.querySelectorAll("MetadataSet")) {
      const kind = part.getAttribute("name");
      if (kind !== "org.x3d.robotics.visual" && kind !== "org.x3d.robotics.collision") continue;
      let t = part.parentElement.parentElement;
      while (t && !(t.tagName === "Transform" && [...t.children].some((c) => c.tagName === "MetadataSet" && c.getAttribute("name") === "org.x3d.robotics.link"))) t = t.parentElement;
      if (t !== owner) continue;
      const rec = { name: str(part, "urdf.name"), origin: tf(part, "urdf.origin"), geometry: geometry(part) };
      if (kind === "org.x3d.robotics.visual") {
        const m = kid(part, "MetadataSet", "urdf.material");
        rec.material = m && { name: str(m, "name"), rgba: floats(m, "rgba") };
        // The rendering material the hub chose (PhysicalMaterial in this visual's Shape).
        const pm = part.parentElement.querySelector("PhysicalMaterial");
        if (pm) {
          const v = (a, d) => (pm.getAttribute(a) ?? d).trim().split(/\s+/).map(Number);
          rec.look = { def: pm.getAttribute("DEF"), base: v("baseColor", "1 1 1"), metallic: v("metallic", "1")[0], roughness: v("roughness", "1")[0], emissive: v("emissiveColor", "0 0 0"), transparency: v("transparency", "0")[0] };
        }
        const ig = part.parentElement.querySelector("InlineGeometry");
        if (ig) rec.url = mf(ig.getAttribute("url"))[0];
        link.visuals.push(rec);
      } else {
        const ig = part.parentElement.querySelector("InlineGeometry");
        if (ig) rec.url = mf(ig.getAttribute("url"))[0];
        link.collisions.push(rec);
      }
    }
    model.links.set(name, link);
  }

  for (const set of sets(doc, "org.x3d.robotics.joint")) {
    const limit = kid(set, "MetadataSet", "urdf.limit");
    const mimic = kid(set, "MetadataSet", "urdf.mimic");
    const motion = set.parentElement.querySelector(":scope > Transform[DEF^='RB_MOTION_']");
    model.joints.push({
      name: str(set, "urdf.joint_name"), type: str(set, "urdf.joint_type"),
      index: nums(set, "MetadataInteger", "urdf.index")?.[0] ?? 0,
      parent: str(set, "urdf.parent_link"), child: str(set, "urdf.child_link"),
      origin: tf(set, "urdf.origin"), axis: floats(set, "urdf.axis"), usd: str(set, "usd.prim_path"),
      lower: limit && dbl(limit, "lower"), upper: limit && dbl(limit, "upper"),
      effort: limit && dbl(limit, "effort"), velocity: limit && dbl(limit, "velocity"),
      mimic: mimic && { joint: str(mimic, "joint"), multiplier: dbl(mimic, "multiplier"), offset: dbl(mimic, "offset") },
      motionDef: motion?.getAttribute("DEF"),
    });
  }
  model.joints.sort((a, b) => a.index - b.index);
  model.byName = new Map(model.joints.map((j) => [j.name, j]));
  model.children = new Map();
  for (const j of model.joints) (model.children.get(j.parent) ?? model.children.set(j.parent, []).get(j.parent)).push(j);
  model.actuated = model.joints.filter((j) => (j.type === "revolute" || j.type === "prismatic" || j.type === "continuous") && !j.mimic).map((j) => j.name);
  model.sync = mf(doc.querySelector("MetadataString[name='sync']")?.getAttribute("value") ?? "");
  model.routes = doc.getElementsByTagName("ROUTE").length;
  return model;
}

/** Joint values, mimics resolved: name → value. */
export function resolve(model, q) {
  const v = new Map(model.actuated.map((n, i) => [n, q[i]]));
  for (const j of model.joints) if (j.mimic) v.set(j.name, v.get(j.mimic.joint) * j.mimic.multiplier + j.mimic.offset);
  return v;
}

/** A joint's own motion at value `x`. */
export function motion(j, x) {
  if (j.type === "prismatic") return { p: scale(j.axis, x), q: [0, 0, 0, 1] };
  if (j.type === "revolute" || j.type === "continuous") return { p: [0, 0, 0], q: qaxis(j.axis, x) };
  return IDENTITY;
}

/** Forward kinematics in the URDF root frame: link name → {p,q}; also joint frames. */
export function forward(model, q) {
  const values = resolve(model, q);
  const world = new Map([[model.root, IDENTITY]]);
  const frames = new Map();
  const stack = [model.root];
  while (stack.length) {
    const parent = stack.pop();
    for (const j of model.children.get(parent) ?? []) {
      const frame = compose(world.get(parent), j.origin);
      frames.set(j.name, frame);
      world.set(j.child, compose(frame, motion(j, values.get(j.name) ?? 0)));
      stack.push(j.child);
    }
  }
  return { world, frames, values };
}
