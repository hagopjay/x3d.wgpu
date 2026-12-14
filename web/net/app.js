// A shared X3D scene: this viewer is one replica; ops travel through an x3dsync/1 relay (x3dgo relay, room
// mode=ops). The Rust side keeps the CRDT (x3d_scene::net::Book) and encodes ops; this file only moves octets.
import init, { Viewer } from "../pkg/x3d_web.js";

const $ = (id) => document.getElementById(id);
const UPDATE = 0x01, HELLO = 0x10, SYNCED = 0x11, PEERS = 0x13;
const params = new URLSearchParams(location.search);
let viewer, ws = null, peer = 0, head = 0, synced = false, chaos = null, t0 = performance.now();
const log = [];
const now = () => (performance.now() - t0) / 1000;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

function note(text) { log.unshift(text); log.length = Math.min(log.length, 40); $("log").innerHTML = log.map((l) => `<div>${esc(l)}</div>`).join(""); }

function connect() {
  if (ws) { ws.onclose = null; ws.close(); }
  const u = new URL($("url").value);
  if (peer) u.searchParams.set("id", String(peer)); // keep our replica id across reconnects
  u.searchParams.set("name", params.get("name") || "x3d.wgpu");
  ws = new WebSocket(u);
  ws.binaryType = "arraybuffer";
  $("status").textContent = "connecting"; $("status").className = "dim"; synced = false;
  ws.onmessage = (ev) => {
    const m = new Uint8Array(ev.data), dv = new DataView(ev.data);
    if (m[0] === HELLO) {
      const h = JSON.parse(new TextDecoder().decode(m.subarray(1)));
      if (h.mode !== "ops") note(`room is mode=${h.mode}: use ?mode=ops for x3d.wgpu ops`);
      peer = h.peer; viewer.net_join(peer); $("me").textContent = peer;
    } else if (m[0] === UPDATE) {
      head = Number(dv.getBigUint64(1));
      if (!viewer.net_receive(m.subarray(9))) note(`entry ${head}: not an op, skipped`);
    } else if (m[0] === SYNCED) {
      synced = true; $("status").textContent = "synced"; $("status").className = "ok";
      note(`synced at log entry ${Number(dv.getBigUint64(1))}`);
    } else if (m[0] === PEERS) {
      const ps = JSON.parse(new TextDecoder().decode(m.subarray(1)));
      $("peers").innerHTML = ps.map((p) => `<div>#${p.peer} ${esc(p.name)}${p.peer === peer ? " (this page)" : ""}</div>`).join("");
    }
  };
  ws.onclose = () => { $("status").textContent = "offline, retrying"; $("status").className = "bad"; synced = false; setTimeout(connect, 1500); };
}

// A local edit: applied here at once, sent to the relay. Offline edits are kept by the replica but not
// re-sent in this slice; the buttons are disabled until the page is synced.
function edit(def, field, kind, values) {
  if (!synced) return false;
  const op = viewer.net_edit(def, field, kind, new Float32Array(values), now());
  if (!op.length) return false;
  const b = new Uint8Array(op.length + 1); b[0] = UPDATE; b.set(op, 1); ws.send(b);
  note(`me: ${def}.${field} = ${values.map((v) => v.toFixed(2)).join(" ")}`);
  return true;
}
const rnd = (a, b) => a + Math.random() * (b - a);
const moves = {
  nudge: () => edit("Crate", "translation", "vec3", [rnd(-1.5, 1.5), 0, rnd(-1.5, 1.5)]),
  paint: () => edit("Paint", "diffuseColor", "vec3", [Math.random(), Math.random(), Math.random()]),
  grow: () => { const s = rnd(0.5, 1.6); return edit("Lamp", "scale", "vec3", [s, s, s]); },
  turn: () => edit("Crate", "rotation", "rotation", [0, 1, 0, rnd(0, 6.28)]),
};
for (const k of ["nudge", "paint", "grow"]) $(k).onclick = moves[k];
$("chaos").onclick = () => {
  const on = !chaos; $("chaos").setAttribute("aria-pressed", on);
  if (on) chaos = setInterval(() => { const ks = Object.keys(moves); moves[ks[(Math.random() * ks.length) | 0]](); }, 1000 / Number(params.get("rate") || 8));
  else { clearInterval(chaos); chaos = null; }
};
$("join").onclick = connect;

function frame() {
  requestAnimationFrame(frame);
  viewer.net_tick();
  viewer.frame(now());
}
setInterval(() => {
  const s = JSON.parse(viewer?.net_stats() || "null");
  if (!s) return;
  $("digest").textContent = s.digest; $("applied").textContent = s.applied; $("overruled").textContent = s.overruled;
  $("waiting").textContent = s.waiting; $("gaps").textContent = s.gaps; $("head").textContent = head;
}, 250);

// For tests and other pages: window.shared.{stats(), edit(), random(n)}.
window.shared = {
  stats: () => ({ ...JSON.parse(viewer.net_stats() || "null"), head, synced }),
  edit, random: (n) => { let k = 0; const ks = Object.keys(moves); for (let i = 0; i < n; i++) k += moves[ks[(Math.random() * ks.length) | 0]]() ? 1 : 0; return k; },
};

async function start() {
  await init();
  const canvas = $("c");
  const resize = () => { const k = Math.min(devicePixelRatio, 2); canvas.width = canvas.clientWidth * k; canvas.height = canvas.clientHeight * k; viewer?.resize(canvas.width, canvas.height); };
  resize();
  const forced = params.get("backend");
  for (const b of forced === "gl" ? ["gl"] : ["webgpu", "gl"]) { try { viewer = await Viewer.create(canvas, b); break; } catch (e) { note(`${b}: ${e}`); } }
  if (!viewer) { $("status").textContent = "no graphics API"; return; }
  new ResizeObserver(resize).observe($("view"));
  viewer.load_scene(await (await fetch("./shared.x3d")).text());
  if (params.get("relay")) $("url").value = params.get("relay");
  connect();
  requestAnimationFrame(frame);
}
start();
