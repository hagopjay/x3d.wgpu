// X3D Robotics Hub: one hub.x3d, two engines, one ROS JointState stream.
// Engine A is x3d.wgpu (Rust → WebAssembly → WebGPU) loading hub.x3d as-is and posed
// through the hub's live handles. Engine B is a WebGL2 renderer posed by kinematics this
// page reads from hub.x3d's metadata. Every frame the page checks B's kinematics against
// the Rust kinematics the bake computed from the URDF.

import { readHub, forward, motion, matrix, compose, qrot, sub, len, add, scale as vscale } from "./x3dhub.js";
import { parseGLB, parseSTL, creased } from "./meshes.js";
import { HubRenderer, M4, BASIS, toWorld, sphereMesh, boxMesh } from "./gl.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const fmt = (v, d = 2) => (v === undefined || v === null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const sci = (v) => (v === 0 ? "0" : Number(v).toExponential(1));
const DATA = "./data/";

const state = {
  t: 0, playing: true, speed: 1, last: performance.now(), selected: "fer_joint4",
  layers: { limits: true, trail: true, ellipsoid: true, com: true, inertia: false, collision: false, reach: false, twin: true, heat: true, axes: true },
  cam: { target: [0.24, 0.30, 0.0], distance: 1.62, yaw: 0.78, pitch: 0.30, fov: 0.62 },
  fkResidual: 0, fkWorst: 0, fkFrames: 0, engineA: null, aMs: 0, bMs: 0, fps: 0,
};

let A = null, B = null, hub, hubText, an, tr, usdW, reach;
const items = { robot: [], ghost: [], collision: [], inertia: [], cube: null, ell: null, com: null };

// ------------------------------------------------------------------ boot
async function boot() {
  const get = (f, kind = "json") => fetch(DATA + f).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[kind](); });
  [hubText, an, tr] = await Promise.all([get("hub.x3d", "text"), get("analysis.json"), get("trajectory.json")]);
  usdW = await get("usd_witness.json").catch(() => null);
  reach = new Float32Array(await get("reach.bin", "arrayBuffer"));
  hub = readHub(hubText);
  $("robotName").textContent = `${hub.name.toUpperCase()} · Franka Emika Panda`;

  const urls = new Set();
  for (const l of hub.links.values()) for (const v of [...l.visuals, ...l.collisions]) if (v.url) urls.add(v.url);
  const files = new Map(await Promise.all([...urls].map(async (u) => [u, await (await fetch(DATA + u)).arrayBuffer()])));
  $("loadNote").textContent = `${urls.size} mesh files · ${(hubText.length / 1024).toFixed(0)} KB hub · ${hub.metadataNodes} metadata nodes · ${hub.routes} ROUTEs`;

  setupB(files);
  buildPanels();
  setupInput();
  requestAnimationFrame(loop);
  setupA(files).catch((e) => { $("aNote").textContent = `x3d.wgpu: ${e.message ?? e}`; });
}

// ------------------------------------------------------------------ engine B (WebGL2)
function setupB(files) {
  B = new HubRenderer($("glB"));
  const meshCache = new Map();
  const meshFor = (url, crease) => {
    if (!meshCache.has(url)) {
      const buf = files.get(url);
      const raw = url.endsWith(".stl") ? parseSTL(buf) : parseGLB(buf);
      meshCache.set(url, B.vao(crease ? creased(raw, 0.62) : raw));
    }
    return meshCache.get(url);
  };
  const prims = { box: B.vao(boxMesh()), sphere: B.vao(sphereMesh()) };
  let id = 1;
  hub.linkIndex = new Map();
  for (const link of hub.links.values()) {
    hub.linkIndex.set(id, link.name);
    for (const v of link.visuals) {
      if (!v.url) continue;
      const look = v.look ?? { base: [0.8, 0.8, 0.8], metallic: 0, roughness: 0.5, emissive: [0, 0, 0] };
      const s = v.geometry.scale ?? [1, 1, 1];
      const base = { mesh: meshFor(v.url, true), link: link.name, origin: v.origin, s, id };
      items.robot.push({ ...base, base: look.base, metallic: look.metallic, roughness: look.roughness, emissive: look.emissive });
      items.ghost.push({ ...base, base: [0.25, 0.95, 1.0], mode: 2, alpha: 0.55, additive: true });
    }
    for (const c of link.collisions) {
      if (!c.url && c.geometry.kind !== "box") continue;
      const mesh = c.url ? meshFor(c.url, false) : prims.box;
      const s = c.url ? (c.geometry.scale ?? [1, 1, 1]) : c.geometry.size;
      items.collision.push({ mesh, link: link.name, origin: c.origin, s, base: [0.15, 0.85, 1.0], mode: 2, alpha: 0.9, additive: true });
    }
    if (link.inertial) {
      const info = an.links.find((l) => l.name === link.name)?.inertial;
      if (info && info.mass > 0.05) {
        const [I1, I2, I3] = info.principal, m = info.mass;
        const ax = [I2 + I3 - I1, I1 + I3 - I2, I1 + I2 - I3].map((v) => Math.sqrt(Math.max(v, 1e-9) * 5 / (2 * m)));
        const hue = (id * 0.137) % 1;
        items.inertia.push({ mesh: prims.sphere, link: link.name, info, ax, base: hsl(hue, 0.85, 0.55), mode: 2, alpha: 0.6, additive: true });
      }
    }
    id++;
  }
  items.cube = { mesh: prims.box, base: [1.0, 0.42, 0.08], metallic: 0.05, roughness: 0.32, emissive: [0.05, 0.012, 0], s: [tr.cube.size, tr.cube.size, tr.cube.size] };
  items.ell = { mesh: prims.sphere, base: [0.45, 0.75, 1.0], mode: 2, alpha: 0.45, additive: true };
  items.ellCore = { mesh: prims.sphere, base: [0.15, 0.35, 0.65], mode: 1, alpha: 0.06, emissive: [0.03, 0.08, 0.16] };
  items.com = { mesh: prims.sphere, base: [1.0, 0.78, 0.2], mode: 1, emissive: [1.2, 0.7, 0.1], castsShadow: false };
  B.reach = B.pointCloud(reach);
  $("bNote").textContent = `WebGL2 · ${B.float ? "HDR RGBA16F" : "LDR"} · MSAA 4× · PCF shadows · planar reflection · bloom`;
}

function hsl(h, s, l) {
  const f = (n) => { const k = (n + h * 12) % 12, a = s * Math.min(l, 1 - l); return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [f(0), f(8), f(4)];
}

// ------------------------------------------------------------------ engine A (x3d.wgpu)
async function setupA(files) {
  const mod = await import("./pkg/x3d_web.js");
  await mod.default();
  const notes = [];
  const forced = new URLSearchParams(location.search).get("backend");
  let viewer = null;
  for (const backend of forced === "gl" ? ["gl"] : ["webgpu", "gl"]) {
    try { viewer = await mod.Viewer.create($("glA"), backend); break; } catch (e) { notes.push(`${backend}: ${e}`); }
  }
  if (!viewer) throw new Error(notes.join("; "));
  for (const [u, buf] of files) viewer.provide_file(u, new Uint8Array(buf));
  resize();
  // hub.x3d, untouched, plus one demo prop (the cube) and the two floor pads, added as X3D.
  const c = tr.cube, [px, py] = c.pick, [lx, ly] = c.place;
  const props = `
<Transform DEF='DEMO_PROPS' rotation='1 0 0 -1.5707963'>
  <Transform DEF='DEMO_CUBE' translation='${px} ${py} ${c.size / 2}'>
    <MetadataString containerField='metadata' name='sync' value='"DEMO_CUBE"'/>
    <Shape><Appearance><PhysicalMaterial baseColor='1 0.42 0.08' metallic='0.05' roughness='0.32' emissiveColor='0.05 0.012 0'/></Appearance><Box size='${c.size} ${c.size} ${c.size}'/></Shape>
  </Transform>
  <Transform translation='${px} ${py} 0.0005' rotation='1 0 0 1.5707963'><Shape><Appearance><PhysicalMaterial baseColor='1 0.5 0.1' emissiveColor='0.9 0.4 0.05'/></Appearance><Cylinder radius='0.062' height='0.001'/></Shape></Transform>
  <Transform translation='${lx} ${ly} 0.0005' rotation='1 0 0 1.5707963'><Shape><Appearance><PhysicalMaterial baseColor='0.3 1 0.5' emissiveColor='0.2 0.9 0.4'/></Appearance><Cylinder radius='0.062' height='0.001'/></Shape></Transform>
</Transform>`;
  const summary = viewer.load_scene(hubText.replace("</Scene>", props + "\n</Scene>"));
  for (const [k, v] of [["tone_map", 1], ["bloom", 0.2], ["exposure", 1.1], ["shadows", 1], ["taa", 1], ["ao", 0.8], ["ao_radius", 0.1]]) { try { viewer.set_option(k, v); } catch { /* not on this backend */ } }
  const scalar = hub.joints.filter((j) => j.motionDef);
  const handles = {
    joints: scalar.map((j) => ({ j, h: viewer.handle(j.motionDef) })),
    cube: viewer.handle("DEMO_CUBE"),
    collisions: hub.sync.filter((d) => d.startsWith("RB_COLLISION_")).map((d) => viewer.handle(d)),
    materials: [],
  };
  for (const link of hub.links.values()) for (const v of link.visuals) if (v.look?.def) handles.materials.push({ h: viewer.handle(v.look.def), link: link.name, look: v.look });
  const bound = handles.joints.filter((x) => x.h >= 0).length;
  state.engineA = { viewer, handles, summary, adapter: viewer.adapter(), bound };
  $("aNote").textContent = `${viewer.adapter().split(" (")[0]} · ${summary} · ${bound}/${scalar.length} joint handles · ${handles.materials.length} material handles`;
  $("gpuA").textContent = viewer.adapter().split(" on ")[0];
  state.collisionShown = null;
}

// ------------------------------------------------------------------ input (shared camera)
function setupInput() {
  for (const id of ["glA", "glB", "ovA", "ovB"]) {
    const el = $(id);
    let drag = null;
    el.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2, moved: 0 }; el.setPointerCapture(e.pointerId); });
    el.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
      const c = state.cam;
      if (drag.pan) {
        const k = c.distance * 0.0016, cy = Math.cos(c.yaw), sy = Math.sin(c.yaw);
        c.target = [c.target[0] - dx * k * cy, c.target[1] + dy * k, c.target[2] + dx * k * sy];
      } else { c.yaw -= dx * 0.006; c.pitch = Math.max(-0.1, Math.min(1.45, c.pitch + dy * 0.005)); }
    });
    el.addEventListener("pointerup", (e) => {
      if (drag && drag.moved < 4 && id.endsWith("B")) pickAt(e);
      drag = null;
    });
    el.addEventListener("wheel", (e) => { e.preventDefault(); state.cam.distance = Math.max(0.4, Math.min(6, state.cam.distance * Math.exp(e.deltaY * 0.0012))); }, { passive: false });
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener("dblclick", () => { state.cam = { target: [0.24, 0.30, 0.0], distance: 1.62, yaw: 0.78, pitch: 0.30, fov: 0.62 }; });
  }
  window.addEventListener("resize", resize);
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.code === "Space") { state.playing = !state.playing; e.preventDefault(); }
    if (e.key === "ArrowRight") state.t += 1 / tr.rate * (e.shiftKey ? 30 : 1);
    if (e.key === "ArrowLeft") state.t -= 1 / tr.rate * (e.shiftKey ? 30 : 1);
  });
  $("play").onclick = () => { state.playing = !state.playing; };
  $("speed").onchange = (e) => { state.speed = Number(e.target.value); };
  for (const chip of document.querySelectorAll("[data-layer]")) {
    const k = chip.dataset.layer;
    chip.classList.toggle("on", state.layers[k]);
    chip.onclick = () => { state.layers[k] = !state.layers[k]; chip.classList.toggle("on", state.layers[k]); };
  }
  for (const tab of document.querySelectorAll("#tabs button")) tab.onclick = () => showTab(tab.dataset.tab);
  const tl = $("timeline");
  let scrub = false;
  const seek = (e) => { const r = tl.getBoundingClientRect(); state.t = Math.max(0, Math.min(1, (e.clientX - r.left - 120) / (r.width - 132))) * duration(); };
  tl.addEventListener("pointerdown", (e) => { scrub = true; tl.setPointerCapture(e.pointerId); seek(e); });
  tl.addEventListener("pointermove", (e) => { if (scrub) seek(e); });
  tl.addEventListener("pointerup", () => { scrub = false; });
  resize();
}

function pickAt(e) {
  const r = $("glB").getBoundingClientRect(), k = $("glB").width / r.width;
  const id = B.pick(items.robot, (e.clientX - r.left) * k, (e.clientY - r.top) * k);
  if (id < 0) return;
  const link = hub.linkIndex.get(id);
  // The joint that moves this link (walk up through fixed joints).
  let at = link, joint = null;
  while (at) { const j = hub.joints.find((x) => x.child === at); if (!j) break; if (j.type !== "fixed") { joint = j.name; break; } at = j.parent; }
  select(joint ?? hub.joints.find((x) => x.child === link)?.name ?? state.selected, link);
}

function resize() {
  for (const [cv, ov] of [["glA", "ovA"], ["glB", "ovB"]]) {
    const box = $(cv).parentElement.getBoundingClientRect(), k = Math.min(devicePixelRatio, 2);
    for (const id of [cv, ov]) { $(id).width = Math.max(2, box.width * k | 0); $(id).height = Math.max(2, box.height * k | 0); }
  }
  if (state.engineA) state.engineA.viewer.resize($("glA").width, $("glA").height);
  const tl = $("timeline"), r = tl.getBoundingClientRect();
  tl.width = r.width * devicePixelRatio; tl.height = r.height * devicePixelRatio;
}

// ------------------------------------------------------------------ playback
const duration = () => tr.t[tr.t.length - 1];
function sampleAt(t) {
  const f = Math.max(0, Math.min(tr.t.length - 1.0001, t * tr.rate));
  const i = Math.floor(f), a = f - i;
  const q = tr.q[i].map((v, k) => v + (tr.q[i + 1][k] - v) * a);
  return { i, a, q };
}

function loop(now) {
  const dt = Math.min(0.1, (now - state.last) / 1000); state.last = now;
  state.fps = state.fps * 0.92 + (1 / Math.max(dt, 1e-3)) * 0.08;
  if (state.playing) state.t += dt * state.speed;
  if (state.t > duration()) state.t = 0;
  if (state.t < 0) state.t = duration();
  const s = sampleAt(state.t);
  const fk = forward(hub, s.q);
  const exact = forward(hub, tr.q[s.i]);
  // The live witness: TCP from hub.x3d metadata (this page) vs TCP from the URDF (Rust bake).
  const tcpJs = exact.world.get(an.tip), tcpRust = tr.rows[s.i].tcp;
  state.fkResidual = len(sub(tcpJs.p, tcpRust.slice(0, 3)));
  state.fkWorst = Math.max(state.fkWorst, state.fkResidual); state.fkFrames++;
  const measured = forward(hub, tr.stream.measured[s.i]);

  const t0 = performance.now();
  drawB(fk, measured, s);
  state.bMs = state.bMs * 0.9 + (performance.now() - t0) * 0.1;
  const t1 = performance.now();
  if (state.engineA) drawA(fk, s);
  state.aMs = state.aMs * 0.9 + (performance.now() - t1) * 0.1;
  overlays(fk, measured, s);
  if ((state.frame = (state.frame ?? 0) + 1) % 4 === 0) { updatePanels(fk, s); drawTimeline(s); }
  requestAnimationFrame(loop);
}

function linkModel(world, link, origin, s) {
  return M4.mul(BASIS, M4.mul(matrix(world.get(link)), matrix(origin, s)));
}

function heatOf(i) {
  // Per link: |holding torque| / effort of the actuated joint that carries it, as a colour.
  const map = new Map();
  for (const [k, name] of tr.names.entries()) {
    const j = hub.byName.get(name);
    const ratio = Math.min(1, Math.abs(tr.rows[i].tau[k]) / (j.effort || 1));
    map.set(name, ratio);
  }
  return map;
}
function heatColour(r) {
  const c = r < 0.5 ? [0.0, 0.35 + r, 1.0 - r] : [Math.min(1, (r - 0.3) * 2.2), 0.85 - (r - 0.5) * 1.3, 0.1];
  return vscale(c, Math.pow(r, 1.6) * 0.55);
}
function drivingJoint(link) {
  let at = link;
  while (at) { const j = hub.joints.find((x) => x.child === at); if (!j) return null; if (j.type !== "fixed") return j.mimic ? j.mimic.joint : j.name; at = j.parent; }
  return null;
}

function drawB(fk, measured, s) {
  const L = state.layers, row = tr.rows[s.i];
  const heat = L.heat ? heatOf(s.i) : null;
  const opaque = [], transparent = [];
  for (const it of items.robot) {
    it.model = linkModel(fk.world, it.link, it.origin, it.s);
    const dj = heat && drivingJoint(it.link);
    it.heat = dj && heat.has(dj) ? heatColour(heat.get(dj)) : [0, 0, 0];
    const sel = state.selectedLink && it.link === state.selectedLink;
    it.emissive = sel ? [0.0, 0.10, 0.16] : (hub.links.get(it.link).visuals.find((v) => v.url && it.mesh)?.look?.emissive ?? [0, 0, 0]);
    opaque.push(it);
  }
  // Cube.
  const c = row.cube;
  items.cube.model = M4.mul(BASIS, matrix({ p: c.slice(0, 3), q: c.slice(3, 7) }, items.cube.s));
  opaque.push(items.cube);
  if (L.twin) {
    // The twin glows in proportion to how far the measured pose lags the command.
    const drift = tr.stream.drift_mm[s.i], a = Math.min(0.55, 0.05 + drift / 30);
    for (const g of items.ghost) { g.model = linkModel(measured.world, g.link, g.origin, g.s); g.alpha = a; transparent.push(g); }
  }
  if (L.collision) for (const g of items.collision) { g.model = linkModel(fk.world, g.link, g.origin, g.s); transparent.push(g); }
  if (L.inertia) for (const g of items.inertia) {
    const w = fk.world.get(g.link), o = g.info;
    const frame = compose(w, { p: o.com, q: o.origin_rot });
    const ax = o.axes; // principal axes (columns) in the inertial frame
    const rot = new Float32Array([ax[0][0], ax[0][1], ax[0][2], 0, ax[1][0], ax[1][1], ax[1][2], 0, ax[2][0], ax[2][1], ax[2][2], 0, 0, 0, 0, 1]);
    g.model = M4.mul(BASIS, M4.mul(matrix(frame), M4.mul(rot, M4.scale(g.ax))));
    transparent.push(g);
  }
  if (L.ellipsoid) {
    const e = row.ell, k = 0.085 / Math.max(e[9], 1e-6);
    const tcp = row.tcp;
    const rot = new Float32Array([e[0], e[1], e[2], 0, e[3], e[4], e[5], 0, e[6], e[7], e[8], 0, 0, 0, 0, 1]);
    const m = M4.mul(BASIS, M4.mul(M4.translate(tcp.slice(0, 3)), M4.mul(rot, M4.scale([e[9] * k, e[10] * k, Math.max(e[11] * k, 0.004)]))));
    items.ell.model = m; items.ellCore.model = m;
    transparent.push(items.ellCore, items.ell);
  }
  if (L.com) {
    const p = row.com;
    items.com.model = M4.mul(BASIS, M4.mul(M4.translate(p), M4.scale([0.016, 0.016, 0.016])));
    opaque.push(items.com);
  }
  const lines = [], tris = [];
  overlayGeometry(fk, measured, s, lines, tris);
  const pick = tr.cube.pick, place = tr.cube.place;
  B.setCamera(state.cam, $("glB").width / $("glB").height);
  B.render({ opaque, transparent, lines: new Float32Array(lines), tris: new Float32Array(tris), points: L.reach ? B.reach : null, pads: { pick: [pick[0], -pick[1]], place: [place[0], -place[1]] }, time: performance.now() / 1000 });
}

function seg(out, a, b, ca, cb = ca) { out.push(...toWorld(a), ...ca, ...toWorld(b), ...cb); }

function overlayGeometry(fk, measured, s, lines, tris) {
  const L = state.layers, row = tr.rows[s.i];
  if (L.trail) {
    const n = Math.round(2.6 * tr.rate), from = Math.max(0, s.i - n);
    for (let k = from; k < s.i; k++) {
      const a = (k - from) / n;
      seg(lines, tr.rows[k].tcp, tr.rows[k + 1].tcp, [0.35 * a + 0.1, 0.9 * a, 1.6 * a, a]);
    }
    for (let k = s.i; k < Math.min(tr.rows.length - 1, s.i + 2 * tr.rate); k += 2) {
      const a = 1 - (k - s.i) / (2 * tr.rate);
      seg(lines, tr.rows[k].tcp, tr.rows[k + 1].tcp, [1.4 * a, 0.7 * a, 0.15 * a, 0.5 * a]);
    }
  }
  if (L.com) {
    const p = row.com, f = [p[0], p[1], 0];
    seg(lines, p, f, [1.4, 0.9, 0.2, 0.9], [1.4, 0.9, 0.2, 0.1]);
    for (let k = 0; k < 40; k++) {
      const a0 = (k / 40) * Math.PI * 2, a1 = ((k + 1) / 40) * Math.PI * 2;
      seg(lines, [f[0] + 0.03 * Math.cos(a0), f[1] + 0.03 * Math.sin(a0), 0.001], [f[0] + 0.03 * Math.cos(a1), f[1] + 0.03 * Math.sin(a1), 0.001], [1.5, 0.9, 0.2, 0.9]);
      // Base support footprint: the COM's floor shadow should stay inside it for a free-standing base.
      seg(lines, [0.11 * Math.cos(a0), 0.11 * Math.sin(a0), 0.001], [0.11 * Math.cos(a1), 0.11 * Math.sin(a1), 0.001], [0.3, 0.6, 0.9, 0.6]);
    }
  }
  if (L.limits || L.axes) {
    for (const [k, name] of tr.names.entries()) {
      const j = hub.byName.get(name);
      if (j.type !== "revolute") continue;
      const frame = fk.frames.get(name);
      const axisW = qrot(frame.q, j.axis);
      if (L.axes) seg(lines, sub(frame.p, vscale(axisW, 0.07)), add(frame.p, vscale(axisW, 0.11)), [2.2, 0.8, 0.2, 1.0], [2.2, 0.8, 0.2, 0.0]);
      if (!L.limits) continue;
      // Arc across [lower, upper] in the plane normal to the axis, joint-frame zero direction.
      const u0 = Math.abs(j.axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
      const r = name === state.selected ? 0.115 : 0.088;
      const q = s.q[k], lo = j.lower, hi = j.upper;
      const at = (th, rr = r) => add(frame.p, qrot(frame.q, qrot([j.axis[0] * Math.sin(th / 2), j.axis[1] * Math.sin(th / 2), j.axis[2] * Math.sin(th / 2), Math.cos(th / 2)], vscale(u0, rr))));
      const N = 72;
      for (let m = 0; m < N; m++) {
        const a = lo + (hi - lo) * (m / N), b = lo + (hi - lo) * ((m + 1) / N);
        const margin = Math.min(a - lo, hi - a) / (hi - lo);
        const col = margin < 0.06 ? [1.6, 0.25, 0.15, 0.9] : [0.15, 0.75, 0.95, 0.55];
        seg(lines, at(a), at(b), col);
        // Filled wedge from 0 to q: how far the joint is from its zero.
        const wa = Math.min(q, 0) + (Math.abs(q) * m) / N, wb = Math.min(q, 0) + (Math.abs(q) * (m + 1)) / N;
        tris.push(...toWorld(frame.p), 0.1, 0.4, 0.6, 0.0, ...toWorld(at(wa, r * 0.96)), 0.1, 0.55, 0.8, 0.22, ...toWorld(at(wb, r * 0.96)), 0.1, 0.55, 0.8, 0.22);
      }
      const nearLimit = Math.min(q - lo, hi - q) < 0.15;
      seg(lines, frame.p, at(q, r * 1.18), nearLimit ? [2.4, 0.35, 0.2, 1] : [2.2, 2.0, 1.6, 1]);
    }
  }
  if (L.ellipsoid) {
    const e = row.ell, k = 0.085 / Math.max(e[9], 1e-6), p = row.tcp;
    for (let a = 0; a < 3; a++) {
      const ax = e.slice(a * 3, a * 3 + 3), l = e[9 + a] * k;
      seg(lines, sub(p, vscale(ax, l)), add(p, vscale(ax, l)), [0.5, 0.9, 1.6, 0.9]);
    }
  }
  if (L.twin) {
    const a = measured.world.get(an.tip).p, b = fk.world.get(an.tip).p;
    seg(lines, a, b, [0.2, 1.4, 1.6, 1]);
  }
}

function drawA(fk, s) {
  const { viewer, handles } = state.engineA;
  const values = fk.values, hs = [], vs = [];
  for (const { j, h } of handles.joints) {
    if (h < 0) continue;
    const m = motion(j, values.get(j.name) ?? 0);
    hs.push(h); vs.push(...m.p, ...m.q, 1, 1, 1);
  }
  const c = tr.rows[s.i].cube;
  if (handles.cube >= 0) { hs.push(handles.cube); vs.push(...c, 1, 1, 1); }
  viewer.set_trs(new Int32Array(hs), new Float32Array(vs));
  if (state.layers.collision !== state.collisionShown) {
    state.collisionShown = state.layers.collision;
    viewer.set_field(new Int32Array(handles.collisions), "whichChoice", 1, new Float32Array(handles.collisions.map(() => (state.layers.collision ? 0 : -1))));
  }
  if (state.frame % 3 === 0) {
    const heat = state.layers.heat ? heatOf(s.i) : null, mh = [], mv = [];
    for (const m of handles.materials) {
      if (m.h < 0) continue;
      const dj = heat && drivingJoint(m.link);
      const e = dj && heat.has(dj) ? heatColour(heat.get(dj)) : [0, 0, 0];
      mh.push(m.h); mv.push(...m.look.base, ...add(m.look.emissive, vscale(e, 0.9)), m.look.metallic, m.look.roughness);
    }
    viewer.set_materials(new Int32Array(mh), new Float32Array(mv));
  }
  const c2 = state.cam;
  viewer.set_camera(c2.target[0], c2.target[1], c2.target[2], c2.distance, c2.yaw, c2.pitch);
  viewer.frame(state.t);
}

// ------------------------------------------------------------------ 2D overlays
function overlays(fk, measured, s) {
  const row = tr.rows[s.i];
  for (const id of ["ovA", "ovB"]) {
    const cv = $(id), g = cv.getContext("2d"), k = cv.width / cv.getBoundingClientRect().width;
    g.clearRect(0, 0, cv.width, cv.height);
    g.save(); g.scale(k, k);
    B.setCamera(state.cam, cv.width / cv.height);
    const P = (p) => { const r = B.project(toWorld(p)); return r && [r[0] / k * (cv.width / $("glB").width), r[1] / k * (cv.height / $("glB").height)]; };
    g.font = "600 10px 'JetBrains Mono', ui-monospace, monospace"; g.textBaseline = "middle";
    {
      for (const [n, name] of tr.names.entries()) {
        if (id === "ovA" && name !== state.selected) continue;
        const j = hub.byName.get(name);
        if (j.type !== "revolute") continue;
        const p = P(fk.frames.get(name).p); if (!p) continue;
        const tau = row.tau[n], ratio = Math.abs(tau) / j.effort;
        const sel = name === state.selected;
        const x = p[0] + 16, y = p[1] - 14;
        g.strokeStyle = sel ? "rgba(255,200,90,.9)" : "rgba(120,220,255,.45)"; g.lineWidth = 1;
        g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(x - 2, y); g.stroke();
        const label = `J${n + 1} ${fmt((s.q[n] * 180) / Math.PI, 1)}°`;
        const w = g.measureText(label).width + 50;
        g.fillStyle = sel ? "rgba(40,24,6,.82)" : "rgba(4,14,22,.72)"; g.fillRect(x, y - 8, w, 16);
        g.fillStyle = sel ? "#ffd27a" : "#bfeaff"; g.fillText(label, x + 4, y);
        g.fillStyle = "rgba(255,255,255,.08)"; g.fillRect(x + w - 42, y - 3, 38, 6);
        g.fillStyle = ratio > 0.6 ? "#ff5a3c" : ratio > 0.3 ? "#ffb02e" : "#3fd6ff"; g.fillRect(x + w - 42, y - 3, 38 * Math.min(1, ratio), 6);
      }
      const tcp = P(row.tcp.slice(0, 3));
      if (tcp) tag(g, tcp, `TCP ${fmt(row.tcp[0], 3)} ${fmt(row.tcp[1], 3)} ${fmt(row.tcp[2], 3)} m`, "#ffcf7a", -1);
      if (state.layers.com) { const c = P(row.com); if (c) tag(g, c, `COM ${fmt(an.total_mass + (tr.carry[s.i] ? tr.cube.mass : 0), 2)} kg`, "#ffc23d", 1); }
      if (state.layers.twin && id === "ovB") { const m = P(measured.world.get(an.tip).p); if (m) tag(g, m, `twin Δ ${fmt(tr.stream.drift_mm[s.i], 1)} mm`, "#5ff0ff", 1, 26); }
      if (state.layers.ellipsoid && id === "ovB" && tcp) tag(g, [tcp[0], tcp[1] + 30], `w = ${fmt(row.w, 4)}  (√det JvJvᵀ)`, "#8fc7ff", -1, 0);
    }
    g.restore();
  }
  const A0 = state.engineA;
  $("hudA").textContent = A0 ? `${fmt(state.aMs, 1)} ms/frame CPU · set_trs ×${A0.bound + 1} · ${A0.handles.materials.length} materials live` : "starting…";
  $("hudB").textContent = `${fmt(state.bMs, 1)} ms/frame CPU · ${fmt(state.fps, 0)} fps · FK(X3D) − FK(URDF) ${sci(state.fkResidual)} m`;
}

function tag(g, p, text, colour, side = 1, dy = 0) {
  const w = g.measureText(text).width + 10, x = side > 0 ? p[0] + 18 : p[0] - 18 - w, y = p[1] + dy;
  g.strokeStyle = colour; g.globalAlpha = 0.6; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(side > 0 ? x : x + w, y); g.stroke(); g.globalAlpha = 1;
  g.fillStyle = "rgba(3,10,16,.78)"; g.fillRect(x, y - 8, w, 16);
  g.fillStyle = colour; g.fillText(text, x + 5, y);
}

// ------------------------------------------------------------------ panels
function showTab(name) {
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const p of document.querySelectorAll(".tab")) p.hidden = p.id !== `tab-${name}`;
}

function select(joint, link) {
  state.selected = joint; state.selectedLink = link ?? hub.byName.get(joint)?.child;
  renderRosetta();
  for (const r of document.querySelectorAll("#jointRows .jrow")) r.classList.toggle("sel", r.dataset.j === joint);
}

function buildPanels() {
  const ledger = an.ledger, st = ledger.stream;
  const BAD = new Set(["nan", "length-mismatch", "over-limit", "duplicate-name"]);
  const injected = tr.stream.events.filter((e) => BAD.has(e.kind)).length;
  // Header chips.
  const usdOk = usdW?.ok;
  const chips = [
    ["URDF ⇄ X3D", ledger.round_trip_exact ? "bit-exact" : "DIFFERS", ledger.round_trip_exact],
    ["X3D ROUTE actuators", `${sci(ledger.x3d_actuator_residual_m)} m`, ledger.x3d_actuator_residual_m < 1e-5],
    ["USD · UsdPhysics", usdW ? `${usdW.checks.filter((c) => c.ok).length}/${usdW.checks.length} pxr` : "not run", usdOk],
    ["ROS JointState", `${st.verdicts.rejected ?? 0}/${injected} bad msgs caught`, (st.verdicts.rejected ?? 0) === injected],
    ["IK", `${sci(ledger.ik_worst_position_m)} m`, ledger.ik_worst_position_m < 1e-4],
  ];
  $("chips").innerHTML = chips.map(([k, v, ok]) => `<span class="chip ${ok ? "ok" : ok === false ? "bad" : ""}"><b>${esc(k)}</b>${esc(v)}</span>`).join("");

  // Joints table.
  const rows = tr.names.map((name, k) => {
    const j = hub.byName.get(name);
    return `<div class="jrow" data-j="${esc(name)}"><span class="jn">${j.type === "prismatic" ? "F" : "J" + (k + 1)}</span><span class="jname">${esc(name)}</span>
      <span class="jq" id="q${k}">—</span>
      <span class="bar lim"><i class="soft"></i><i class="pos" id="pos${k}"></i></span>
      <span class="bar vel"><i id="vel${k}"></i></span>
      <span class="bar tau"><i id="tau${k}"></i></span><span class="jt" id="t${k}">—</span></div>`;
  });
  const mimics = hub.joints.filter((j) => j.mimic).map((j) => `<div class="jrow mimic" data-j="${esc(j.name)}"><span class="jn">=</span><span class="jname">${esc(j.name)}</span><span class="jq">mimic of ${esc(j.mimic.joint)} ×${j.mimic.multiplier}</span></div>`);
  $("jointRows").innerHTML = rows.join("") + mimics.join("");
  for (const r of document.querySelectorAll("#jointRows .jrow")) r.onclick = () => { select(r.dataset.j); showTab("rosetta"); };
  // Soft limits on the limit bars.
  tr.names.forEach((name, k) => {
    const j = an.joints.find((x) => x.name === name), soft = document.querySelectorAll("#jointRows .jrow")[k].querySelector(".soft");
    if (j?.safety && j.lower !== null) {
      const a = (j.safety.soft_lower - j.lower) / (j.upper - j.lower), b = (j.safety.soft_upper - j.lower) / (j.upper - j.lower);
      soft.style.left = `${a * 100}%`; soft.style.width = `${(b - a) * 100}%`;
    }
  });

  // Ledger.
  const W = [
    ["C", "URDF → X3D → URDF is bit-exact", `${ledger.carried.links} links, ${ledger.carried.joints} joints, ${ledger.carried.inertials} inertials, ${ledger.carried.visuals} visuals, ${ledger.carried.collisions} collisions, ${ledger.carried.dynamics} dynamics, ${ledger.carried.safety} safety controllers, ${ledger.carried.mimic} mimic survive as typed X3D metadata; RobotModel equality after both hops (Rust, cargo test + this bake).`, ledger.round_trip_exact],
    ["C", "The cycle is a fixed point", "A second URDF → X3D pass writes the identical hub text.", ledger.round_trip_fixed_point],
    ["C", "Standard X3D nodes pose the robot", `ScalarInterpolator → Orientation/PositionInterpolator ROUTEs (no Script, no host) vs Rust FK over every 3rd frame: worst ${sci(ledger.x3d_actuator_residual_m)} m. Measured in x3d-scene's event graph.`, ledger.x3d_actuator_residual_m < 1e-5],
    ["C", "This page's kinematics come from the X3D alone", `JS forward kinematics built from hub.x3d metadata vs Rust FK from the URDF, TCP position, live: worst so far <b id="fkWorst">—</b> over <b id="fkFrames">0</b> frames.`, true],
    ...(usdW ? usdW.checks.map((c) => ["C", `USD: ${c.name}`, `${c.detail} (Pixar usd-core ${usdW.usd_version})`, c.ok]) : [["S", "USD witness not run", "Install usd-core and rebuild.", null]]),
    ["C", "ROS JointState adapter catches every injected fault", `${st.messages} messages; ${injected} malformed or out-of-range messages injected, plus 3 late arrivals: ${Object.entries(st.verdicts).map(([k, v]) => `${v} ${k}`).join(", ")}. The strict default would have rejected ${st.strict_default_verdicts.rejected} healthy messages (gripper parked on its hard stop + 0.2 mrad noise); the new limit_tolerance band clamps ${st.clamped_within_tolerance} of them and still rejects the out-of-range readings.`, true],
    ["C", "IK holds the Cartesian path", `Damped least squares with null-space rest pull: worst ${sci(ledger.ik_worst_position_m)} m, ${sci(ledger.ik_worst_orientation_rad)} rad.`, ledger.ik_worst_position_m < 1e-4],
    ["C", "Inside the Panda's envelope", `Peak joint speed ${fmt(ledger.velocity_peak_ratio * 100, 0)} % of URDF velocity limits; peak static holding torque ${fmt(ledger.effort_peak_ratio * 100, 0)} % of effort limits (payload ${tr.cube.mass} kg included).`, ledger.velocity_peak_ratio < 1 && ledger.effort_peak_ratio < 1],
    ["L", "Two engines draw one file", "Engine A loads hub.x3d unchanged (plus a cube and two pads as X3D); engine B reads the same file. Their pictures are compared by eye, not by pixels.", null],
    ["S", "Not run here", "Isaac Sim / Omniverse import (needs an RTX host); PhysxMimicJointAPI attributes (usd-core does not define the schema); the r2r ROS 2 adapter (no ROS install on this machine).", null],
  ];
  $("ledger").innerHTML = W.map(([g, h, d, ok]) => `<div class="w ${ok === true ? "ok" : ok === false ? "bad" : "na"}"><span class="g g${g}">${g}</span><div><h4>${esc(h)}</h4><p>${d.replace(/<(?!\/?b( id="\w+")?>)/g, "&lt;")}</p></div></div>`).join("");

  // Stream tab.
  const bars = (v) => Object.entries(v).map(([k, n]) => `<div class="sb"><span>${esc(k)}</span><i style="width:${(n / st.messages) * 100}%"></i><b>${n}</b></div>`).join("");
  $("streamStats").innerHTML = `<div class="cols"><div><h5>strict default (JointLimitPolicy::Reject)</h5>${bars(st.strict_default_verdicts)}</div><div><h5>with limit_tolerance = 1 mm / 1 mrad</h5>${bars(st.verdicts)}</div></div>
    <p class="note">measured = command delayed 2 samples (33 ms) + 0.2 mrad noise; ${st.dropped_in_transit} messages lost in transit; a foreign joint (<code>base/wheel_left</code>) rides along every 15th message and is ignored. Twin drift: mean ${fmt(st.drift_mm_mean, 1)} mm, max ${fmt(st.drift_mm_max, 1)} mm.</p>`;
  $("events").innerHTML = tr.stream.events.map((e) => `<div class="ev ${e.verdict.startsWith("rej") ? "rej" : e.verdict.startsWith("drop") ? "drop" : "acc"}" data-i="${e.i}"><span>${fmt(tr.t[e.at], 2)} s</span><b>${esc(e.kind)}</b><em>${esc(e.verdict)}</em></div>`).join("");
  for (const ev of document.querySelectorAll("#events .ev")) ev.onclick = () => { state.t = tr.t[Number(ev.dataset.i)]; state.playing = false; };

  // Omniverse tab.
  const map = [
    ["Robot", "&lt;robot&gt;", "MetadataSet org.x3d.robotics.robot on RB_ROBOT_ROOT", "Xform + PhysicsArticulationRootAPI"],
    ["Link", "&lt;link&gt;", "Transform DEF RB_LINK_… + MetadataSet …link", "Xform + PhysicsRigidBodyAPI"],
    ["Inertia", "&lt;inertial&gt; 6-term tensor", "MetadataDouble mass / inertia + MetadataFloat origin (exact)", "PhysicsMassAPI: mass, centerOfMass, diagonalInertia + principalAxes (eigen)"],
    ["Joint frame", "&lt;origin xyz rpy&gt;", "Transform + MetadataFloat urdf.origin (xyz + quat)", "localPos0 / localRot0 · align"],
    ["Joint axis", "any unit vector", "MetadataFloat urdf.axis; motion Transform RB_MOTION_…", "token X|Y|Z only → frames rotated by align"],
    ["Revolute limits", "radians", "MetadataDouble lower / upper (radians)", "physics:lowerLimit / upperLimit in <b>degrees</b>"],
    ["Effort, velocity", "&lt;limit effort velocity&gt;", "MetadataDouble effort / velocity", "drive:angular:physics:maxForce · physxJoint:maxJointVelocity (deg/s)"],
    ["Mimic", "&lt;mimic&gt;", "MetadataSet urdf.mimic + shared actuator relay", "PhysxMimicJointAPI (gearing = −multiplier)"],
    ["Dynamics", "&lt;dynamics damping friction …vendor&gt;", "MetadataDouble + MetadataString extra (verbatim)", "physxJoint:jointFriction · custom damping"],
    ["Safety", "&lt;safety_controller&gt;", "MetadataSet urdf.safety_controller", "— (no UsdPhysics concept)"],
    ["Visual", "mesh + material", "Shape · InlineGeometry (X3D 4.1) · PhysicalMaterial DEF RB_MAT_…", "UsdGeom.Mesh + displayColor"],
    ["Collision", "&lt;collision&gt;", "Switch RB_COLLISION_… (x-ray toggle) + metadata", "PhysicsCollisionAPI + MeshCollisionAPI convexHull"],
    ["Live pose", "sensor_msgs/JointState", "set_trs on sync handles, or set_fraction on RB_DRIVE_… (pure X3D)", "drive targetPosition / articulation state"],
    ["Unknown tags", "&lt;transmission&gt; &lt;gazebo&gt; …", "MetadataString urdf.extensions (raw XML, verbatim)", "— (kept in X3D, not invented in USD)"],
  ];
  $("rosettaMap").innerHTML = `<table><tr><th></th><th>URDF</th><th>X3D 4.1 hub (${esc(an.schema)})</th><th>USD / UsdPhysics</th></tr>${map.map((r) => `<tr><th>${r[0]}</th><td>${r[1]}</td><td>${r[2]}</td><td>${r[3]}</td></tr>`).join("")}</table>`;
  $("downloads").innerHTML = [["hub.x3d", "X3D hub"], ["robot.usda", "USD stage"], ["roundtrip.urdf", "URDF from X3D"], ["panda.urdf", "source URDF"]].map(([f, l]) => `<a href="${DATA}${f}" download>${l}<small>${f}</small></a>`).join("");
  select(state.selected);
  showTab("joints");
}

function highlight(code, kind) {
  let s = esc(code);
  if (kind === "usd") s = s.replace(/\b(def|rel|uniform|custom|prepend)\b/g, '<i class="k">$1</i>').replace(/(physics:\w+|drive:\w+:physics:\w+|physx\w*:\w+(?::\w+)*|x3drobotics:\w+)/g, '<i class="a">$1</i>');
  else s = s.replace(/(&#60;\/?)([\w:]+)/g, '$1<i class="k">$2</i>').replace(/\b(name|value|containerField|xyz|rpy|lower|upper|effort|velocity|link|joint)=/g, '<i class="a">$1</i>=');
  return s;
}

function renderRosetta() {
  const j = an.joints.find((x) => x.name === state.selected);
  const l = state.selectedLink && an.links.find((x) => x.name === state.selectedLink);
  if (!j) return;
  $("rosTitle").innerHTML = `<b>${esc(j.name)}</b> · ${esc(j.type)} · ${esc(j.parent)} → ${esc(j.child)} · USD axis token <b>${esc(j.usd.axis_token)}</b>${j.mimic ? ` · mimic of ${esc(j.mimic.joint)}` : ""}`;
  $("rosUrdf").innerHTML = highlight(j.rosetta.urdf, "xml");
  $("rosX3d").innerHTML = highlight(j.rosetta.x3d, "xml");
  $("rosUsd").innerHTML = highlight(j.rosetta.usd, "usd");
  $("rosLink").innerHTML = l ? `<h5>link ${esc(l.name)}${l.inertial ? ` · ${fmt(l.inertial.mass, 3)} kg · principal I ${l.inertial.principal.map((v) => v.toExponential(2)).join(" / ")} kg·m²` : ""}</h5><pre>${highlight(l.rosetta.x3d, "xml")}</pre>` : "";
}

function updatePanels(fk, s) {
  const row = tr.rows[s.i], prev = tr.q[Math.max(0, s.i - 1)];
  tr.names.forEach((name, k) => {
    const j = hub.byName.get(name), q = s.q[k];
    const rev = j.type !== "prismatic";
    $(`q${k}`).textContent = rev ? `${fmt((q * 180) / Math.PI, 1)}°` : `${fmt(q * 1000, 1)} mm`;
    $(`pos${k}`).style.left = `${((q - j.lower) / (j.upper - j.lower)) * 100}%`;
    const v = Math.abs(tr.q[s.i][k] - prev[k]) * tr.rate / j.velocity;
    $(`vel${k}`).style.width = `${Math.min(1, v) * 100}%`;
    const t = row.tau[k], r = t / j.effort;
    const el = $(`tau${k}`);
    el.style.width = `${Math.min(0.5, Math.abs(r) / 2) * 100}%`; el.style.left = r < 0 ? `${50 - Math.min(0.5, Math.abs(r) / 2) * 100}%` : "50%";
    el.className = Math.abs(r) > 0.6 ? "hot" : Math.abs(r) > 0.3 ? "warm" : "";
    $(`t${k}`).textContent = rev ? `${fmt(t, 1)} N·m` : `${fmt(t, 2)} N`;
  });
  const phase = tr.phases.find((p) => state.t >= p.t0 && state.t <= p.t1) ?? tr.phases[0];
  $("phase").innerHTML = `<b>${esc(phase.name)}</b> ${esc(phase.note)}`;
  $("clock").textContent = `${fmt(state.t, 2)} / ${fmt(duration(), 1)} s`;
  $("play").textContent = state.playing ? "❚❚" : "▶";
  if ($("fkWorst")) { $("fkWorst").textContent = `${sci(state.fkWorst)} m`; $("fkFrames").textContent = state.fkFrames; }
  $("payload").textContent = tr.carry[s.i] ? `payload ${tr.cube.mass} kg on TCP` : "no payload";
  $("manip").textContent = fmt(row.w, 4);
  $("drift").textContent = `${fmt(tr.stream.drift_mm[s.i], 1)} mm`;
}

// ------------------------------------------------------------------ timeline
function drawTimeline(s) {
  const cv = $("timeline"), g = cv.getContext("2d"), k = devicePixelRatio;
  const W = cv.width / k, H = cv.height / k, x0 = 120, x1 = W - 12, T = duration();
  const X = (t) => x0 + (t / T) * (x1 - x0);
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  g.font = "600 9.5px 'JetBrains Mono', ui-monospace, monospace"; g.textBaseline = "middle";
  // Phase bands.
  tr.phases.forEach((p, i) => {
    g.fillStyle = i % 2 ? "rgba(80,160,200,.06)" : "rgba(80,160,200,.11)"; g.fillRect(X(p.t0), 0, X(p.t1) - X(p.t0), 16);
    if (X(p.t1) - X(p.t0) > g.measureText(p.name).width + 8) { g.fillStyle = "#7fb6c9"; g.fillText(p.name, X(p.t0) + 4, 8); }
  });
  // Heat strip: |τ|/effort per joint.
  const rowsY = 20, rh = 7;
  if (!state.heatImg) {
    const off = document.createElement("canvas"); off.width = tr.rows.length; off.height = tr.names.length;
    const o = off.getContext("2d"), img = o.createImageData(off.width, off.height);
    tr.rows.forEach((r, i) => r.tau.forEach((t, j) => {
      const x = Math.min(1, Math.abs(t) / hub.byName.get(tr.names[j]).effort);
      const c = x < 0.5 ? [20, 60 + x * 300, 120 + x * 200] : [255 * Math.min(1, x * 1.4), 200 - (x - 0.5) * 300, 60];
      const o4 = (j * off.width + i) * 4; img.data.set([c[0], c[1], c[2], 255], o4);
    }));
    o.putImageData(img, 0, 0); state.heatImg = off;
  }
  g.imageSmoothingEnabled = false; g.drawImage(state.heatImg, x0, rowsY, x1 - x0, rh * tr.names.length);
  tr.names.forEach((n, j) => { g.fillStyle = "#6f93a3"; g.fillText(`τ ${j < 7 ? "J" + (j + 1) : "F"}`, 8, rowsY + j * rh + rh / 2); });
  // Lines: manipulability and drift.
  const line = (vals, y, h, colour, max) => {
    g.strokeStyle = colour; g.lineWidth = 1.2; g.beginPath();
    vals.forEach((v, i) => { const x = X(tr.t[i]), yy = y + h - (Math.min(v, max) / max) * h; i ? g.lineTo(x, yy) : g.moveTo(x, yy); });
    g.stroke();
  };
  const y2 = rowsY + rh * tr.names.length + 6;
  const wmax = Math.max(...tr.rows.map((r) => r.w));
  line(tr.rows.map((r) => r.w), y2, 22, "#7fc4ff", wmax); g.fillStyle = "#7fc4ff"; g.fillText("manipulability", 8, y2 + 11);
  line(tr.stream.drift_mm, y2 + 26, 22, "#4ff0e8", 20); g.fillStyle = "#4ff0e8"; g.fillText("twin drift mm", 8, y2 + 37);
  // Events.
  for (const e of tr.stream.events) {
    g.fillStyle = e.verdict.startsWith("rej") ? "#ff4d5e" : e.verdict.startsWith("drop") ? "#ffb02e" : "#59f2a0";
    g.fillRect(X(tr.t[e.at]) - 1, y2 + 52, 2, 9);
  }
  g.fillStyle = "#c58a8a"; g.fillText("adapter events", 8, y2 + 56);
  // Carry band.
  g.fillStyle = "rgba(255,120,30,.35)";
  let start = null;
  tr.carry.forEach((c, i) => { if (c && start === null) start = i; if ((!c || i === tr.carry.length - 1) && start !== null) { g.fillRect(X(tr.t[start]), H - 5, X(tr.t[i]) - X(tr.t[start]), 3); start = null; } });
  // Playhead.
  const x = X(state.t);
  g.strokeStyle = "#ffd27a"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
  g.fillStyle = "#ffd27a"; g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 5, 0); g.lineTo(x, 6); g.fill();
}

boot().catch((e) => { console.error(e); $("fatal").hidden = false; $("fatal").textContent = `Could not start: ${e.message ?? e}`; });
