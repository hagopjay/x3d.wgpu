// X3D 4 Sound on Web Audio: plays the graphs x3d-scene reads (Viewer.sound_graph) and moves
// panners and the listener from Viewer.sound_poses() every frame.
//
// X3D 4's Sound component was modelled on Web Audio, so most nodes map one to one. A processing
// node's X3D `children` are its inputs: SpatialSound ⟵ BiquadFilter ⟵ OscillatorSource is the
// chain oscillator → filter → panner → destination.
//
// Mapped: SpatialSound, Sound (legacy, as an inverse-distance panner), AudioDestination,
// ListenerPointSource, OscillatorSource + PeriodicWave, AudioClip, BufferAudioSource, Gain,
// BiquadFilter, Delay, DynamicsCompressor, WaveShaper, Convolver, Analyser, ChannelMerger,
// ChannelSplitter, ChannelSelector. MicrophoneSource and StreamAudioSource stay silent (they need
// a media stream this page does not ask for); StreamAudioDestination plays to the speakers.
//
// AcousticProperties: Viewer.sound_paths() traces each source's first reflections off the surfaces
// (image sources: an echo is the source's mirror image, delayed by the longer path and scaled by the
// surface's specular share) and how much of the direct sound gets through them (refraction);
// update() feeds each echo through a delay and a panner standing at the image. Viewer.sound_room()
// gives the late reverb: Sabine's RT60 for the room the surfaces enclose and how much they reflect;
// setRoom() mixes in a convolution reverb with a decaying noise impulse of that length.
//
// Live fields: ROUTEs and Scripts that write a Gain's `gain`, an OscillatorSource's `frequency`, a
// BiquadFilter's `qualityFactor`… reach Web Audio through Viewer.sound_events(): pass it to apply()
// (or as update()'s third argument) every frame and each change ramps the matching AudioParam.

const num = (f, k, d) => (f[k] === undefined ? d : Number(String(f[k]).trim().split(/[\s,]+/)[0]));
const nums = (f, k) => (f[k] === undefined ? [] : String(f[k]).trim().split(/[\s,]+/).filter(Boolean).map(Number));
const bool = (f, k, d) => (f[k] === undefined ? d : String(f[k]).trim() === "true");
const str = (f, k, d) => (f[k] === undefined ? d : String(f[k]).trim().replace(/^"|"$/g, ""));
const urls = (f) => [...String(f.url ?? "").matchAll(/"([^"]*)"/g)].map((m) => m[1]);
const enumLower = (f, k, d) => str(f, k, d).toLowerCase();
const ECHOES = 6; // x3d_scene::sound::MAX_ECHOES
const DISTANCE = { LINEAR: "linear", INVERSE: "inverse", EXPONENTIAL: "exponential" };

export class X3DSound {
  constructor(ctx = new AudioContext()) {
    this.ctx = ctx;
    this.out = new GainNode(ctx, { gain: 1 });
    this.out.connect(ctx.destination);
    this.panners = []; // index = graph order; null for graphs without a position
    this.spatial = []; // index = graph order: { feed, direct, options, taps } for graphs with a panner
    this.sources = [];
    this.listener = null; // a ListenerPointSource that does not track the view
    this.notes = [];
    this.byDef = new Map();
    this.live = new Map(); // DEF → { kind, gain, base, enabled, src, proc, panner } for apply()
  }

  /** Build every graph from Viewer.sound_graph() JSON; `base` resolves relative urls. */
  async load(json, base = location.href) {
    this.stop();
    const graphs = JSON.parse(json);
    for (const g of graphs) this.panners.push(await this.root(g.root, base));
    return this.notes;
  }

  /** The reverb of Viewer.sound_room() JSON ({rt60, wet} or null: none). */
  setRoom(json) {
    const room = JSON.parse(json);
    if (this.reverb) { this.reverb.disconnect(); this.reverb = null; }
    if (!room || !(room.wet > 0)) return;
    const c = this.ctx, seconds = Math.min(6, Math.max(0.05, room.rt60)), len = Math.ceil(seconds * c.sampleRate);
    const ir = c.createBuffer(2, len, c.sampleRate);
    // -60 dB at rt60: amplitude e^(-6.91 t / rt60).
    for (let ch = 0; ch < 2; ch++) {
      const d = ir.getChannelData(ch);
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp((-6.91 * i) / (room.rt60 * c.sampleRate));
    }
    const conv = new ConvolverNode(c, { buffer: ir });
    const wet = new GainNode(c, { gain: room.wet });
    this.out.connect(conv).connect(wet).connect(c.destination);
    this.reverb = conv;
  }

  stop() {
    for (const s of this.sources) { try { s.stop(); } catch { /* never started */ } }
    this.out.disconnect();
    if (this.reverb) { this.reverb.disconnect(); this.reverb = null; }
    this.out = new GainNode(this.ctx, { gain: 1 });
    this.out.connect(this.ctx.destination);
    this.panners = []; this.spatial = []; this.sources = []; this.listener = null; this.notes = []; this.byDef = new Map();
    this.live = new Map();
  }

  /** events = Viewer.sound_events(): JSON [["DEF", "field", "value"], …], the Sound fields that
   *  ROUTEs and Scripts changed since the last frame. Each one ramps the AudioParam it maps to. */
  apply(events) {
    const list = typeof events === "string" ? JSON.parse(events) : events;
    if (!list || !list.length) return;
    const t = this.ctx.currentTime, ramp = (p, v) => { if (p && Number.isFinite(v)) { p.cancelScheduledValues(t); p.setTargetAtTime(v, t, 0.006); } };
    for (const [def, field, text] of list) {
      const n = this.live.get(def);
      if (!n) continue;
      const v = Number(String(text).trim().split(/[\s,]+/)[0]);
      const level = () => ramp(n.gain?.gain, n.enabled ? n.base * n.intensity : 0);
      switch (field) {
        case "gain": n.base = v; level(); break;
        case "intensity": n.intensity = v; level(); break;
        case "enabled": n.enabled = String(text).trim() === "true"; level(); break;
        case "frequency": ramp(n.src?.frequency ?? n.proc?.frequency, v); break;
        case "detune": ramp(n.src?.detune ?? n.proc?.detune, v); break;
        case "qualityFactor": ramp(n.proc?.Q, v); break;
        case "delayTime": ramp(n.proc?.delayTime, v); break;
        case "playbackRate": case "pitch": ramp(n.src?.playbackRate, v); break;
        case "threshold": case "knee": case "ratio": case "attack": case "release": ramp(n.proc?.[field], v); break;
        case "referenceDistance": if (n.panner) n.panner.refDistance = v; break;
        case "maxDistance": if (n.panner) n.panner.maxDistance = v; break;
        case "rolloffFactor": if (n.panner) n.panner.rolloffFactor = v; break;
        case "coneOuterGain": if (n.panner) n.panner.coneOuterGain = v; break;
        case "type": {
          const ty = String(text).trim().replace(/^"|"$/g, "").toLowerCase();
          try { if (n.src instanceof OscillatorNode && ty !== "custom") n.src.type = ty; else if (n.proc instanceof BiquadFilterNode) n.proc.type = ty; } catch { /* not a Web Audio type */ }
          break;
        }
        default: break; // location and direction arrive through sound_poses()
      }
    }
  }

  /** poses = Viewer.sound_poses(): 6 floats per graph, then the camera's eye, forward and up.
   *  paths = Viewer.sound_paths() (optional): per graph, the direct path's transmission, then
   *  MAX_ECHOES × (delay, gain, image x, y, z). */
  update(poses, paths, events) {
    if (events) this.apply(events);
    const t = this.ctx.currentTime, L = this.ctx.listener;
    if (paths && paths.length) this.echo(paths, t);
    this.panners.forEach((p, i) => {
      if (!p) return;
      const o = i * 6;
      p.positionX.setTargetAtTime(poses[o], t, 0.02); p.positionY.setTargetAtTime(poses[o + 1], t, 0.02); p.positionZ.setTargetAtTime(poses[o + 2], t, 0.02);
      p.orientationX.value = poses[o + 3]; p.orientationY.value = poses[o + 4]; p.orientationZ.value = poses[o + 5];
    });
    let o = this.panners.length * 6;
    let [ex, ey, ez, fx, fy, fz, ux, uy, uz] = poses.slice(o, o + 9);
    if (this.listener) [ex, ey, ez, fx, fy, fz, ux, uy, uz] = this.listener;
    if (L.positionX) {
      L.positionX.value = ex; L.positionY.value = ey; L.positionZ.value = ez;
      L.forwardX.value = fx; L.forwardY.value = fy; L.forwardZ.value = fz;
      L.upX.value = ux; L.upY.value = uy; L.upZ.value = uz;
    } else { L.setPosition(ex, ey, ez); L.setOrientation(fx, fy, fz, ux, uy, uz); }
  }

  /** Move each graph's echo taps to its image sources and set the direct path's transmission. */
  echo(paths, t) {
    const per = 1 + 5 * ECHOES;
    this.spatial.forEach((s, i) => {
      if (!s) return;
      const o = i * per;
      if (o + per > paths.length) return;
      s.direct.gain.setTargetAtTime(paths[o], t, 0.02);
      if (!s.taps) {
        s.taps = [];
        for (let k = 0; k < ECHOES; k++) {
          const delay = new DelayNode(this.ctx, { maxDelayTime: 2 }), gain = new GainNode(this.ctx, { gain: 0 });
          const panner = new PannerNode(this.ctx, s.options);
          s.feed.connect(delay).connect(gain).connect(panner).connect(this.out);
          s.taps.push({ delay, gain, panner });
        }
      }
      s.taps.forEach((tap, k) => {
        const e = o + 1 + 5 * k;
        tap.delay.delayTime.setTargetAtTime(Math.min(2, paths[e]), t, 0.02);
        tap.gain.gain.setTargetAtTime(paths[e + 1], t, 0.02);
        tap.panner.positionX.setTargetAtTime(paths[e + 2], t, 0.02);
        tap.panner.positionY.setTargetAtTime(paths[e + 3], t, 0.02);
        tap.panner.positionZ.setTargetAtTime(paths[e + 4], t, 0.02);
      });
    });
  }

  async root(n, base) {
    const f = n.fields, c = this.ctx;
    if (n.kind === "ListenerPointSource") {
      if (!bool(f, "trackCurrentView", false)) {
        const p = nums(f, "position"), q = nums(f, "orientation"); // axis-angle
        const [ax = 0, ay = 0, az = 1, a = 0] = q, [px = 0, py = 0, pz = 10] = p;
        const rot = (v) => rotate(v, [ax, ay, az], a);
        this.listener = [px, py, pz, ...rot([0, 0, -1]), ...rot([0, 1, 0])];
      }
      return null;
    }
    const enabled = bool(f, "enabled", true);
    const gain = new GainNode(c, { gain: enabled ? num(f, "gain", 1) * num(f, "intensity", 1) : 0 });
    let panner = null;
    if (n.kind === "SpatialSound" || n.kind === "Sound") {
      const legacy = n.kind === "Sound";
      const deg = (r) => (r * 180) / Math.PI;
      const options = {
        panningModel: bool(f, "enableHRTF", false) ? "HRTF" : "equalpower",
        distanceModel: legacy ? "inverse" : DISTANCE[str(f, "distanceModel", "INVERSE")] ?? "inverse",
        refDistance: legacy ? Math.max(1e-3, num(f, "minFront", 1)) : num(f, "referenceDistance", 1),
        maxDistance: legacy ? num(f, "maxFront", 10) : num(f, "maxDistance", 10000),
        rolloffFactor: num(f, "rolloffFactor", 1),
        coneInnerAngle: legacy ? 360 : Math.min(360, deg(num(f, "coneInnerAngle", 2 * Math.PI))),
        coneOuterAngle: legacy ? 360 : Math.min(360, deg(num(f, "coneOuterAngle", 2 * Math.PI))),
        coneOuterGain: num(f, "coneOuterGain", 0),
      };
      panner = new PannerNode(c, options);
      // Echoes come from mirror images, so they leave the cone out (an image faces another way).
      const direct = new GainNode(c, { gain: 1 });
      gain.connect(panner).connect(direct).connect(this.out);
      if (bool(f, "spatialize", true) === false) { panner.disconnect(); gain.connect(this.out); }
      else this.spatial[this.panners.length] = { feed: gain, direct, options: { ...options, coneInnerAngle: 360, coneOuterAngle: 360 }, taps: null };
    } else {
      gain.connect(this.out); // AudioDestination, StreamAudioDestination
    }
    if (n.def) {
      this.byDef.set(n.def, gain);
      this.live.set(n.def, { kind: n.kind, gain, base: num(f, "gain", 1), intensity: num(f, "intensity", 1), enabled, panner });
    }
    for (const i of n.inputs) (await this.node(i, base))?.connect(gain);
    return panner;
  }

  async node(n, base) {
    const f = n.fields, c = this.ctx;
    if (n.def && this.byDef.has(n.def) && n.kind !== "PeriodicWave") return this.byDef.get(n.def); // USE
    let out = null, input = null, src = null;
    const g = () => new GainNode(c, { gain: bool(f, "enabled", true) ? num(f, "gain", 1) : 0 });
    switch (n.kind) {
      case "OscillatorSource": {
        const o = new OscillatorNode(c, { frequency: num(f, "frequency", 440), detune: num(f, "detune", 0) });
        const wave = n.inputs.find((i) => i.kind === "PeriodicWave");
        const type = wave ? str(wave.fields, "type", "SINE") : str(f, "type", "SINE");
        if (wave && type === "CUSTOM") {
          const re = nums(wave.fields, "optionsReal"), im = nums(wave.fields, "optionsImag");
          const len = Math.max(2, re.length, im.length), pad = (a) => Float32Array.from({ length: len }, (_, k) => a[k] ?? 0);
          o.setPeriodicWave(c.createPeriodicWave(pad(re), pad(im)));
        } else o.type = type.toLowerCase();
        out = g(); o.connect(out); o.start(); this.sources.push(o); src = o;
        break;
      }
      case "AudioClip": case "BufferAudioSource": {
        out = g();
        const s = new AudioBufferSourceNode(c, { loop: bool(f, "loop", false), playbackRate: num(f, "pitch", num(f, "playbackRate", 1)), detune: num(f, "detune", 0) });
        s.connect(out); src = s;
        const buf = await this.fetchAudio(urls(f), base);
        if (buf) { s.buffer = buf; s.start(); this.sources.push(s); } else this.notes.push(`${n.kind}${n.def ? " " + n.def : ""}: no playable url`);
        break;
      }
      case "MicrophoneSource": case "StreamAudioSource":
        this.notes.push(`${n.kind}: silent (needs a media stream)`); return null;
      case "Gain": input = out = g(); break;
      case "BiquadFilter":
        input = new BiquadFilterNode(c, { type: enumLower(f, "type", "LOWPASS"), frequency: num(f, "frequency", 350), Q: num(f, "qualityFactor", 1), detune: num(f, "detune", 0), gain: 0 });
        out = g(); input.connect(out); break;
      case "Delay":
        input = new DelayNode(c, { maxDelayTime: Math.max(0.01, num(f, "maxDelayTime", 1)), delayTime: num(f, "delayTime", 0) });
        out = g(); input.connect(out); break;
      case "DynamicsCompressor":
        input = new DynamicsCompressorNode(c, { threshold: num(f, "threshold", -24), knee: num(f, "knee", 30), ratio: num(f, "ratio", 12), attack: num(f, "attack", 0.003), release: num(f, "release", 0.25) });
        out = g(); input.connect(out); break;
      case "WaveShaper": {
        const curve = nums(f, "curve");
        input = new WaveShaperNode(c, { oversample: str(f, "oversample", "NONE") === "NONE" ? "none" : enumLower(f, "oversample", "none") });
        if (curve.length > 1) input.curve = Float32Array.from(curve);
        out = g(); input.connect(out); break;
      }
      case "Convolver": {
        input = new ConvolverNode(c, { disableNormalization: !bool(f, "normalize", true) });
        const b = nums(f, "buffer");
        if (b.length) { const ab = c.createBuffer(1, b.length, c.sampleRate); ab.copyToChannel(Float32Array.from(b), 0); input.buffer = ab; }
        out = g(); input.connect(out); break;
      }
      case "Analyser":
        input = new AnalyserNode(c, { fftSize: num(f, "fftSize", 2048), smoothingTimeConstant: num(f, "smoothingTimeConstant", 0.8) });
        out = g(); input.connect(out); break;
      case "ChannelMerger": case "ChannelSplitter": case "ChannelSelector":
        input = out = g(); // channel routing is folded to a pass-through mix
        this.notes.push(`${n.kind}: mixed, channels not routed`); break;
      case "PeriodicWave": return null; // read by its OscillatorSource
      default: this.notes.push(`${n.kind}: not a sound node`); return null;
    }
    if (n.def) {
      this.byDef.set(n.def, out);
      this.live.set(n.def, { kind: n.kind, gain: out, base: num(f, "gain", 1), intensity: 1, enabled: bool(f, "enabled", true), src, proc: input !== out ? input : null });
    }
    for (const i of n.inputs) (await this.node(i, base))?.connect(input ?? out);
    return out;
  }

  async fetchAudio(list, base) {
    for (const u of list) {
      try {
        const r = await fetch(new URL(u, base));
        if (r.ok) return await this.ctx.decodeAudioData(await r.arrayBuffer());
      } catch { /* try the next url */ }
    }
    return null;
  }
}

function rotate(v, [x, y, z], a) { // Rodrigues
  const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l;
  const c = Math.cos(a), s = Math.sin(a), d = (x * v[0] + y * v[1] + z * v[2]) * (1 - c);
  return [v[0] * c + (y * v[2] - z * v[1]) * s + x * d, v[1] * c + (z * v[0] - x * v[2]) * s + y * d, v[2] * c + (x * v[1] - y * v[0]) * s + z * d];
}
