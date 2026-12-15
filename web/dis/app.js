// The DIS scope in a page. The WebAssembly side makes real PDU octets, feeds them to the scene and reports
// them back; everything here only draws what it is told.
import init, { Viewer } from "./pkg/x3d_web.js";

const $ = (id) => document.getElementById(id);
const scope = $("scope"), overlay = $("overlay");
// The scene's OrthoViewpoint rectangle, in metres.
const VIEW = { w: 5800, h: 3400 };
const MODELS = ["air", "sea", "land", "other", "raider", "interceptor", "blast1", "blast2", "blast3", "blast4", "blast5"];
const DR_NAMES = ["", "Static", "FPW", "RPW", "RVW", "FVW", "FPB", "RPB", "RVB", "FVB"];
const TYPE_COLOURS = { "ENTITY STATE": "#69ffb0", FIRE: "#ffc24d", DETONATION: "#ff4d63", "REMOVE ENTITY": "#6b8cff" };

// Markings and details come out of PDUs: never let them be markup.
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

let viewer, board = null;
// ?gateway=ws://127.0.0.1:8080/ws joins a live exercise through `x3dgo disgw` (hagopjay/x3d.go) instead of
// running the in-page raid: a page cannot open a UDP socket, the gateway can.
const gatewayUrl = new URLSearchParams(location.search).get("gateway");
let gateway = null;
const inbox = [];
let sim = 0, last = null, speed = 1, paused = false, labels = true;
let total = 0, lastBoard = -1;
const recent = []; // {at, len, type} of the last second
const rates = []; // PDU/s, sampled with the board
const history = []; // {t, id, range, shot}
const wire = [], events = [];

function fail(message) {
  $("error").style.display = "grid";
  $("error").textContent = message;
  $("gpu").textContent = "no picture";
}

async function start() {
  await init();
  const notes = [];
  // ?backend=gl forces the fallback.
  const forced = new URLSearchParams(location.search).get("backend");
  for (const backend of forced === "gl" ? ["gl"] : ["webgpu", "gl"]) {
    try { viewer = await Viewer.create(scope, backend); break; } catch (e) { notes.push(`${backend}: ${e}`); }
  }
  if (!viewer) return fail(`No usable graphics API.\n${notes.join("\n")}`);
  for (const name of MODELS) {
    const bytes = await (await fetch(`./scenes/dis/${name}.x3d`)).arrayBuffer();
    viewer.provide_file(`dis/${name}.x3d`, new Uint8Array(bytes));
  }
  resize();
  viewer.load_scene(await (await fetch("./scenes/27_dis_scope.x3d")).text());
  try { viewer.set_option("bloom", 0.35); } catch { /* no HDR on this adapter */ }
  viewer.dis_start();
  if (gatewayUrl) joinGateway();
  $("gpu").textContent = viewer.adapter().split(" on ")[0].split(" (")[0];
  requestAnimationFrame(frame);
}

function resize() {
  const box = $("mid").getBoundingClientRect(), k = Math.min(devicePixelRatio, 2);
  for (const c of [scope, overlay]) { c.width = Math.max(1, box.width * k); c.height = Math.max(1, box.height * k); }
  if (viewer) viewer.resize(scope.width, scope.height);
}
new ResizeObserver(resize).observe($("mid"));

function frame(now) {
  requestAnimationFrame(frame);
  const dt = last === null ? 0 : Math.min((now - last) / 1000, 0.1);
  last = now;
  if (gateway) {
    sim += dt;
    for (const m of inbox.splice(0)) take(JSON.parse(viewer.dis_feed(m)));
    viewer.frame(sim);
    const out = viewer.dis_outgoing();
    if (out.length && gateway.readyState === WebSocket.OPEN) gateway.send(out);
    if (sim - lastBoard >= 0.25) { lastBoard = sim; drawWire(); }
    drawLabels();
    return;
  }
  if (!paused) {
    // Small steps, so a fast clock still sends by the same thresholds.
    for (let k = 0; k < speed; k++) {
      sim += dt;
      take(JSON.parse(viewer.dis_step(sim)));
      viewer.frame(sim);
    }
  } else {
    viewer.frame(sim);
  }
  if (sim - lastBoard >= 0.1 || sim < lastBoard) {
    lastBoard = sim;
    board = JSON.parse(viewer.dis_board(sim));
    if (board) draw();
  }
  drawLabels();
}

function joinGateway() {
  viewer.dis_live(Date.now() / 1000, sim);
  $("raidNo").textContent = "LIVE";
  $("raidT").textContent = gatewayUrl;
  gateway = new WebSocket(gatewayUrl);
  gateway.binaryType = "arraybuffer";
  gateway.onmessage = (ev) => inbox.push(new Uint8Array(ev.data));
  gateway.onclose = (ev) => {
    $("raidT").textContent = `gateway closed (${ev.code} ${ev.reason}); retrying`;
    setTimeout(joinGateway, 2000);
  };
}

// Live mode has no raid board: show the wire and the rates only.
function drawWire() {
  while (recent.length && sim - recent[0].at > 1) recent.shift();
  $("pps").textContent = recent.length;
  $("kbps").textContent = (recent.reduce((n, p) => n + p.len, 0) * 8 / 1000).toFixed(0);
  $("total").textContent = total;
  $("wire").innerHTML = wire.join("");
}

function take(pdus) {
  for (const p of pdus) {
    total++;
    recent.push({ at: sim, len: p.len, type: p.type });
    const stamp = sim.toFixed(2).padStart(7);
    wire.unshift(`<div><span class="dim">${stamp}</span> ${p.tx ? "TX" : "RX"} <span style="color:${TYPE_COLOURS[p.type]}">${p.type}</span> #${p.id} <span class="dim">${p.len}B ${esc(p.detail.slice(0, 44))}</span></div>`);
    if (p.type === "FIRE") events.unshift(`<div class="gold">${stamp}  SHOT ${p.id - 129} away at BANDIT ${Number(p.detail.split(" ")[1]) - 99}</div>`);
    if (p.type === "DETONATION") {
      const target = Number(p.detail.split(" ")[1]) - 99;
      const leak = board && !history.some((h) => h.id === p.id && sim - h.t < 3);
      events.unshift(leak ? `<div class="hot">${stamp}  BANDIT ${target} GOT THROUGH</div>` : `<div class="air">${stamp}  SPLASH BANDIT ${target}</div>`);
    }
    if (total % 7 === 0 || p.type !== "ENTITY STATE") showOctets(p);
  }
  wire.length = Math.min(wire.length, 60);
  events.length = Math.min(events.length, 14);
}

// The 12-octet PDU header, coloured by field.
function showOctets(p) {
  const cut = [[0, 1, "#ff9ad5"], [1, 2, "#ffc24d"], [2, 3, "#ff4d63"], [3, 4, "#b39cff"], [4, 8, "#6bd5ff"], [8, 10, "#ffffff"], [10, 12, "#3f8f77"]];
  const pairs = p.hex.match(/../g);
  const head = cut.map(([a, b, c]) => `<i style="color:${c}">${pairs.slice(a, b).join(" ")}</i>`).join(" ");
  $("hex").innerHTML = `${head} ${pairs.slice(12, 120).join(" ")}${pairs.length > 120 ? " …" : ""}`;
  $("hexName").textContent = `${p.type} · ${p.len} octets`;
  $("detail").textContent = p.detail;
}

const polar = (t) => ({ range: Math.hypot(t.x, t.z), bearing: (Math.atan2(t.x, -t.z) * 180 / Math.PI + 360) % 360 });
const isBandit = (t) => t.name.startsWith("BANDIT");
const isShot = (t) => t.name.startsWith("SHOT");

function draw() {
  $("raidNo").textContent = board.raid + 1;
  $("raidT").textContent = `T+${board.tau.toFixed(1)} / ${board.cycle}s`;
  $("splashed").textContent = board.splashed;
  $("leaked").textContent = board.leaked;
  $("volley").setAttribute("aria-pressed", board.volley);
  $("layered").setAttribute("aria-pressed", !board.volley);

  const rows = board.tracks.map((t) => ({ ...t, ...polar(t) }));
  rows.sort((a, b) => isBandit(b) - isBandit(a) || isShot(b) - isShot(a) || a.range - b.range);
  $("trackCount").textContent = `${rows.length} live · ${rows.filter(isBandit).length} hostile`;
  $("tracks").innerHTML = rows.map((t) => {
    const colour = isBandit(t) ? "hot" : isShot(t) ? "gold" : t.domain === 3 ? "sea" : t.domain === 1 ? "gold" : "air";
    const err = t.error === undefined ? "–" : t.error.toFixed(2);
    return `<tr class="${isBandit(t) ? "bandit" : ""}"><td class="${colour}">${esc(t.name)}</td><td>${t.range.toFixed(0)}</td><td>${t.bearing.toFixed(0).padStart(3, "0")}</td><td>${t.y.toFixed(0)}</td><td>${t.speed.toFixed(0)}</td><td class="dim">${DR_NAMES[t.alg]}</td><td>${t.age.toFixed(1)}</td><td class="${t.error > 5 ? "hot" : t.error > 1 ? "gold" : ""}">${err}</td></tr>`;
  }).join("");

  while (recent.length && sim - recent[0].at > 1) recent.shift();
  $("pps").textContent = recent.length;
  $("kbps").textContent = (recent.reduce((n, p) => n + p.len, 0) * 8 / 1000).toFixed(0);
  $("total").textContent = total;
  $("wire").innerHTML = wire.join("");
  $("events").innerHTML = events.join("");

  if (!paused) {
    rates.push(recent.length);
    if (rates.length > 300) rates.shift();
    for (const t of rows) if (isBandit(t) || isShot(t)) history.push({ t: sim, id: t.id, range: t.range, shot: isShot(t) });
    while (history.length && sim - history[0].t > 30) history.shift();
  }
  drawRate(); drawTypes(); drawThreat(); drawDr(rows);
}

function context(id) {
  const c = $(id), k = Math.min(devicePixelRatio, 2), w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * k) || c.height !== Math.round(h * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); }
  const g = c.getContext("2d");
  g.setTransform(k, 0, 0, k, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = "9px ui-monospace, Menlo, monospace";
  return [g, w, h];
}

function drawRate() {
  const [g, w, h] = context("rate");
  const top = Math.max(100, ...rates);
  g.fillStyle = "#1d6f57";
  rates.forEach((r, i) => { const bh = (r / top) * (h - 10); g.fillRect(6 + i * (w - 12) / 300, h - bh, Math.max(1, (w - 12) / 300), bh); });
  g.fillStyle = "#3f8f77";
  g.fillText(`PDU/s, peak ${Math.max(0, ...rates)}`, 6, 9);
}

function drawTypes() {
  const [g, w] = context("types");
  const names = Object.keys(TYPE_COLOURS);
  const counts = names.map((n) => recent.filter((p) => p.type === n).length);
  const top = Math.max(1, ...counts);
  names.forEach((n, i) => {
    const y = 4 + i * 15;
    g.fillStyle = TYPE_COLOURS[n];
    g.fillText(n, 6, y + 9);
    g.fillRect(96, y + 2, (w - 140) * counts[i] / top, 9);
    g.fillText(counts[i], w - 36, y + 9);
  });
}

function drawThreat() {
  const [g, w, h] = context("threat");
  const x = (t) => 36 + (1 - (sim - t) / 30) * (w - 40);
  const y = (r) => h - 4 - (r / 2400) * (h - 10);
  g.strokeStyle = "#0f3b31"; g.fillStyle = "#3f8f77";
  for (const r of [0, 500, 1000, 1500, 2000]) { g.beginPath(); g.moveTo(36, y(r)); g.lineTo(w, y(r)); g.stroke(); g.fillText(r, 4, y(r) + 3); }
  for (const p of history) { g.fillStyle = p.shot ? "#ffc24d" : "#ff4d63"; g.fillRect(x(p.t), y(p.range) - 1, 2.5, 2.5); }
}

function drawDr(rows) {
  const [g, w, h] = context("dr");
  const mean = DR_NAMES.map((_, a) => {
    const e = rows.filter((t) => t.alg === a && t.error !== undefined).map((t) => t.error);
    return e.length ? e.reduce((s, v) => s + v, 0) / e.length : 0;
  });
  // Square-root scale: a metre and fifteen metres both stay readable.
  const top = Math.sqrt(Math.max(4, ...mean)), bw = (w - 8) / 9;
  for (let a = 1; a <= 9; a++) {
    const bh = (Math.sqrt(mean[a]) / top) * (h - 26), x = 4 + (a - 1) * bw;
    g.fillStyle = mean[a] > 5 ? "#ff4d63" : mean[a] > 1 ? "#ffc24d" : "#69ffb0";
    g.fillRect(x + 3, h - 12 - bh, bw - 6, bh);
    g.fillText(mean[a].toFixed(mean[a] < 10 ? 2 : 0), x + 3, h - 15 - bh);
    g.fillStyle = "#3f8f77";
    g.fillText(DR_NAMES[a], x + 3, h - 2);
  }
}

// Names and hostile lines over the render. The scene is seen from above: x east, z south.
function drawLabels() {
  const g = overlay.getContext("2d");
  g.clearRect(0, 0, overlay.width, overlay.height);
  if (!board || !labels) return;
  const k = Math.min(devicePixelRatio, 2);
  const s = Math.min(overlay.width / VIEW.w, overlay.height / VIEW.h);
  g.font = `${9 * k}px ui-monospace, Menlo, monospace`;
  for (const t of board.tracks) {
    const x = overlay.width / 2 + t.x * s, y = overlay.height / 2 + t.z * s;
    if (isBandit(t)) {
      g.strokeStyle = "rgba(255,77,99,0.35)"; g.setLineDash([4 * k, 5 * k]);
      g.beginPath(); g.moveTo(x, y); g.lineTo(overlay.width / 2, overlay.height / 2); g.stroke(); g.setLineDash([]);
    }
    g.fillStyle = isBandit(t) ? "#ff8a97" : isShot(t) ? "#ffe39a" : "rgba(200,255,232,0.75)";
    g.fillText(t.name, x + 9 * k, y - 7 * k);
    if (isBandit(t)) g.fillText(`${polar(t).range.toFixed(0)} m`, x + 9 * k, y + 3 * k);
  }
}

const setVolley = (on) => viewer && viewer.dis_volley(on, sim);
const toggle = (id, value) => $(id).setAttribute("aria-pressed", value);
$("volley").onclick = () => setVolley(true);
$("layered").onclick = () => setVolley(false);
$("pause").onclick = () => toggle("pause", (paused = !paused));
$("labels").onclick = () => toggle("labels", (labels = !labels));
$("speed").onclick = () => { speed = speed === 4 ? 1 : speed * 2; $("speed").textContent = `SPEED ${speed}×`; };
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === "Space") { e.preventDefault(); $("pause").click(); }
  if (e.key === "v" || e.key === "V") setVolley(!board?.volley);
  if (e.key === "l" || e.key === "L") $("labels").click();
});

start().catch((e) => fail(String(e)));
