# Browser demos

Two standalone, single-file pages. Open them over HTTP from the repo root (`python3 -m http.server 8000`, then `/web/demos/`). WebGPU needs a secure context (localhost or HTTPS).

## compute-lab.html: Field Study compute lab

A polished, self-contained version of `web/compute-lab/` (all WGSL inlined, no fetch).

- WGSL compute pass updates 4K, 16K or 64K particles in place in a storage buffer; the render pass instances quads from the same buffer in one command buffer. No per-frame readback.
- Badge reads **WEBGPU ACTIVE** or **CPU PREVIEW** (illustrative Canvas 2D port, 6,144 particles). On device loss it drops to the CPU preview and says so.
- Telemetry: CPU-observed fps with a 60 s sparkline, CPU encode ms, GPU compute-pass time via `timestamp-query` when the adapter exposes it, dispatch count, buffer size, adapter info and limits.
- Live 64-byte uniform table, presets, keyboard (Space, R, F), source tabs for the browser kernel, render pass, ComputeHost `flow.wgsl`, `field.x3d` and the native smoke test, plus an ABI comparison.

## agent-studio.html: Spatial Agent Studio

- Router: 27-word × 4-intent softmax, run as a WebNN graph (`dispatch` or legacy `compute`) when present, else the same math in JS. Adjustable confidence gate; below it the command is escalated (simulated, nothing sent).
- Every caller (router, buttons, WebMCP, `window.studio.call`) goes through one validator: enums, clamped coordinates, target checks, object cap, undo history.
- X3D 4.0 document is the single source of truth, shown live with the last-touched node highlighted.
- Ops replicate to Peer B over a WebRTC DataChannel loopback; if ICE is blocked (sandboxed hosts) it falls back to a MessageChannel and labels it. FNV-1a hashes of both documents prove convergence.
- HRTF earcons through Web Audio, shaped per sample by a 54-byte hand-assembled WASM soft clip.
- Decision trace with per-intent probabilities, op pipeline strip, telemetry, and a profit lab with observed escalation.

Both pages report what actually ran in this browser and never claim a capability they fell back from.

## v2 showpieces (WebGPU first)

### field-study-webgpu.html
Full-screen 3D. A WGSL compute pass (workgroups of 256) moves 256K to 4M particles (default 1M) through a three-octave curl-noise current with orbiting attractors, a swirl, a spring and a pointer push; dead particles re-emit on the mood's shape. Scene pass into RGBA16F with trails, six-level dual-filter bloom, ACES, chromatic split, grain. Five moods (1-5): Nebula, Vortex, Knot, Field Study (the original kernel's forces), Storm. GPU frame and compute times from timestamp-query. **Copy as X3D** reads back 4,096 particles and writes a ComputeHost-ready `field.x3d`. No WebGPU: a labelled Canvas 2D preview.

### agent-studio-webgpu.html
The studio on three.js r171 `WebGPURenderer` (import map from jsDelivr): physically based shapes on a reflective stage, 4K PCF soft shadows, rim lights, instanced motes, bloom and ACES; materialize beams and floor rings on every op; labels on the objects. Same router, validator, undo, wire, WASM earcons, WebMCP and cost lab as v1, in glass panels with a pipeline rail. Falls back to three.js's WebGL2 backend and says so.

## v3: behaviour as data, post FX

### agent-studio-webgpu.html
- **X3D behaviour graph.** A fifth intent and tool, `animate` (spin, bob, orbit, pulse, stop), writes a `TimeSensor`, a `Position`/`OrientationInterpolator` and two `ROUTE`s into the document. A small event runtime compiles the ROUTE graph and evaluates it every frame on Peer A (3D) and independently on Peer B (minimap), so motion replicates as data, not as frames.
- **load_scene tool + Import tab.** Paste any X3D 4.0 XML (or load the orrery sample: 6 objects, 12 ROUTEs). An import guard rebuilds only supported nodes with every number clamped.
- **Per-op X3D diffs** in the decision trace; X3D node, ROUTE and size telemetry.
- **Rendering:** planar reflector across the stage and floor, GTAO ambient occlusion via MRT (WebGPU; off on the WebGL2 fallback), orbit paths drawn from interpolator keyValues.
- **Post FX rack (F):** Film, Streak, Recolor, Glitch, Dither, Kaleido, in TSL, inspired by keijiro's Kino effects (written from scratch). Every replicated op and every escalation kicks a glitch pulse. URL flags: `?fxm=0..5`, `?ao=0`, `?refl=0`, `?fx=0`.

### field-study-webgpu.html
- **Velocity-stretched streak particles** (Streaks slider): each quad aligns with its image-plane velocity, energy-normalised.
- **Post FX rack (E)** in the WGSL composite: Film, Streak (anamorphic, from the bloom chain), Recolor, Glitch, Dither, Kaleido. `?fx=0..5`.
- **field.x3d · live** card: the TimeSensor → Script → GaussianSplats ROUTE graph with the live Script field values bound to the sliders.

## v4: sound as X3D, FFT visualizers

### agent-studio-webgpu.html
- **X3D 4 Sound in the document.** A sixth intent and tool, `sonify` (drone, pad, chime, buzz, mute), writes a `SpatialSound` (HRTF, INVERSE distance) with `BiquadFilter` and `OscillatorSource`/`PeriodicWave` children under the object's `Transform`. Sound replicates, diffs, undoes, imports and exports like geometry.
- **Compiled to Web Audio the way X_ITE does it:** each node owns an input gain and an output, children connect into their parent, SpatialSound = Gain(intensity·gain) → PannerNode, with panner positions written in view space each frame (listener = camera). Only voices whose subtree changed are rebuilt, with 30 ms fades.
- **ROUTEs drive sound:** when an object both moves and sounds, its TimeSensor also feeds a `ScalarInterpolator` routed to the filter's `set_frequency` (or `set_intensity`). The orrery sample is now a sounding orrery: 6 voices, 14 ROUTEs.
- **Visualizer:** 4096-point FFT (AnalyserNode, Blackman) into 96 log-frequency bands → a spectral ring around the stage, a circular oscilloscope triggered on zero crossings, a waterfall spectrogram wall, per-voice halos and emissive levels; spectral-flux onset detection kicks the glitch FX. The sound card shows spectrum + scope with peak (parabolic interpolation), centroid, flatness and dBFS. Sound graph tab in the X3D sheet. M mutes.

### field-study-webgpu.html
- **GPU sonification:** a compute pass reduces the swarm into 8 octants (workgroup-shared atomics; count and mean speed), read back asynchronously every third frame. Eight HRTF voices (one per octant, chord per mood): density sets intensity, speed opens the filter; a noise "wind" follows total speed. View-space panning as above.
- **Visualizer:** radial log spectrum and circular scope around the swarm, spectrogram and FFT readouts in the field.x3d card, bass-reactive bloom and brightness, onset-driven glitch. `Copy as X3D` now also writes the 8 octant SpatialSound nodes. M toggles sound.

## v5: sound moves the world

### field-study-webgpu.html
- **Music drives the compute pass.** Drop an audio file anywhere (X3D AudioClip semantics) or press **L** for the microphone (MicrophoneSource). Its own 4096-point FFT feeds a new `au` uniform: spectral-flux onsets launch expanding shockwave shells that push particles outward as they pass, the mid band multiplies curl turbulence, the high band adds sparkle. The octant synth ducks while external audio plays.

### agent-studio-webgpu.html
- **Rhythm as X3D.** A seventh intent and tool, `beat` (four, eighths, offbeat, clave, gallop, sparse, off; optional bpm), writes a 16-step gate: a `ScalarInterpolator` whose duplicated keys give instant attacks and short decays, routed from one shared `TimeSensor DEF="tempo"` to the voice's `SpatialSound.set_intensity`. The pattern name rides along as `MetadataString`. Quarter notes flash the outer ring.
- **Web of Worlds naming.** Every op in the trace shows its WoW REST call and event (`POST /spatial/studio/node/o6 ⇢ node_created`, `PUT … ⇢ node_updated`, `DELETE … ⇢ node_deleted`); replicated wire messages carry the event name.

## v6: portal tour

Both pages: press **T** (or add `?tour` to the URL). Every 5–8 s a portal opens ahead, the camera dives through it, a swirl + radial zoom-blur tunnel with per-channel scale and a flash carry you across, and a new post FX takes over.

- **Field Study:** each portal lands in a new mood (forces, palette, chord) and FX, with a frequency-sweep whoosh and a shockwave on arrival. FX rack now 10: Film, Streak, Recolor, Glitch, Dither, Kaleido, CRT, Thermal, Melt, Bokeh.
- **Studio:** a 3D portal (counter-rotating emissive tori, event-horizon disc) faces the camera; crossing it loads the next X3D world through the same `load_scene` tool an agent uses (sounding orrery, crystal garden, rhythm machine, studio), so each world replicates to Peer B, shows its diff and WoW `PUT /world`, and can be undone. The worlds are generated by running the studio's own tools on scratch documents. TSL FX rack now 9 (adds CRT, Thermal, Melt).

## v7: arena edition (`agent-studio-arena.html`)

The v6 studio stays as it was in `agent-studio-webgpu.html`. v7 is a separate page that turns the stage into an esports arena.

- **Arena.** The X3D floor is now 36 × 24 m (`<Box size="36 0.02 24"/>`, LIM ±7.5 m, 40 objects). Around it: dasher boards with a scrolling LED ribbon and a glass barrier, 12 tiers of stands with about 2,300 seated fans whose phone lights are coloured, waved and beat-pulsed in TSL from `instanceIndex`, a truss ring with 14 moving-head fixtures (volumetric cone beams plus 4 real spotlights and floor pools), and a four-sided jumbotron fed live by a second camera rendered to a texture through an LED pixel mask.
- **AI director.** A broadcast director cuts every 5–8 s between seven shots: crane, FPV dive (Catmull-Rom path with banking roll), chase, spider-cam, top down, long lens from the stands and low dolly. It reacts to events (a spawn or an explosion triggers a matching shot), adds handheld shake and shows a LIVE lower-third with shot name and timecode. Drag or scroll to take the camera; the director cuts back in 10 s.
- **Rigid bodies as X3D.** A new `spawn` tool writes `RigidBodyCollection > RigidBody > CollidableShape > Shape` with a `PhysicalMaterial` and a `finish` `MetadataString`. Kinds: crates, balls, tower, dominoes, rain. It is seeded, so Peer B writes identical nodes, and undo, export and import keep them. Rapier 0.21 (WASM, from jsDelivr) simulates them; X3D shapes become kinematic colliders that follow their interpolators. A simple integrator stands in if Rapier fails to load. `explode` is an event sent to every peer, not a document change. Contact-force events play HRTF impact sounds voiced by finish.
- **Materials.** Glass (a clear-coated shell with a TSL fresnel rim, no transmission because r171's backdrop copy breaks inside the reflector pass), brushed metal (roughness streak map), carbon fibre (twill texture under clear coat), holographic (iridescence), neon (beat-pulsed emissive) and an animated TSL energy shader.
- **Router.** An eighth intent, physics: "drop 24 glass crates", "build a neon tower", "dominoes", "rain 40 holo balls", "explode".
- **Keys.** H cycles full UI → cinema → clean feed. C director, 1–7 cut to a shot, P photo mode (letterbox, slow motion, no UI), B crates, G tower, N dominoes, R rain, O balls, X explode, L light show drop, Space slow motion, ? help. T, F, M, D and / work as before.
- **URL switches.** `?dir=0` starts in free orbit, `?jumbo=0` skips the jumbotron camera pass, `?phys=0` uses the fallback integrator.

## v8: stadium edition (`agent-studio-stadium.html`)

v7 stays as it was in `agent-studio-arena.html`. v8 adds:

- **Stadium sound, all synthesized.**
  - A crowd bed (pink noise through moving formant bands) that swells with excitement, plus cheers, "ooh"s and rhythmic claps.
  - A 124 bpm arena track (kick, claps, hats, Am–F–C–G bass, off-beat stabs) that drives the beat-reactive lights. **U** toggles it.
  - A goal horn, a siren, a buzzer and a six-drawbar stadium organ with Leslie tremolo, playing the traditional "Charge!" call.
  - A convolution reverb.
  - A PA announcer through the Web Speech API, with on-screen captions. It ducks the music and the crowd while it speaks. **A** toggles the voice.
- **Match.**
  - There are goals at both ends; EDGE defends x < 0 and CLOUD defends x > 0. Any rigid body that lands in a goal scores.
  - A scoreboard and a 90 s round clock appear on screen and on a jumbotron score band.
  - A goal triggers the horn, siren, beacons, confetti, pyro, a crowd jump, a goal-cam shot and an announcer line. The buzzer ends each round.
  - Autopilot (**Q**) runs stunts after 20 s of idle time.
- **Stunts (`stunt` tool, sent to every peer).**
  - Cannon (**K**): six balls fired at a goal on ballistic arcs. The balls are real RigidBody nodes.
  - Vortex (**V**): a swirling force field with a particle funnel.
  - Wrecking ball (**W**): a Rapier spherical joint hung from above the action.
  - Confetti and pyro (**E**): 1,600 fluttering quads and four ember jets.
  - Crowd wave (**J**), horn (**Y**) and organ (**I**).
- **Crowd on the GPU.** Fans jump on goals and stand in a travelling Mexican wave, driven by TSL `positionNode` from `instanceIndex` and the seat's position around the bowl.
- **One World.**
  - 32 national flags are drawn into one canvas atlas: Japan, France, Italy, Germany, the UK, the US, Brazil, India, China, Nigeria, Mexico, Sweden, Norway, Switzerland, Argentina, Ukraine, Ghana, South Africa, Indonesia, Spain, Greece, Türkiye, Bangladesh, Jamaica, Colombia, Canada, South Korea, Kenya, Ireland, the Netherlands, Egypt and Australia.
  - The atlas feeds 32 waving banners on poles around the upper bowl and about 600 fans holding their nation's flag in contiguous national sections; the wave raises those flags section by section.
  - It also feeds a unity ribbon ("ONE WORLD · ONE LEAGUE", "32 NATIONS · ONE ARENA") and a holographic globe above the jumbotron ringed by orbiting flags.
  - Flag cloth waves in TSL.
- **Director.**
  - Continuous flow is the default: shots glide into each other with smootherstep-interpolated position, look, FOV and roll, lifting over the arena on long moves. **Shift+C** or `?cuts` switches back to broadcast cuts.
  - Two new shots: goal cam (**8**) and jumbo orbit (**9**).
- **Router.** New words: cannon, vortex, tornado, wrecking, confetti, celebrate, pyro, fireworks, horn, siren, organ, buzzer, wave.
- **URL switches.** `?auto=0` turns autopilot off and `?cuts` selects broadcast cuts; v7's switches still work.

## v9: shader atlas (`agent-studio-shader-atlas.html`)

v8 stays as it was in `agent-studio-stadium.html`. v9 is the full stadium plus a **Shaders** panel (**S**) that measures, in the browser that opens it, how the stadium's shaders reach the GPU. It is the live companion to the [GPU shader ecosystem masterclass](https://hagopjay.github.io/x3d.demo/demos/gpu-masterclass/v1/).

- **Route.** Detects and draws the real compile chain (for example WGSL → Tint → MSL → Metal → the GPU), the WebGL2 chain through ANGLE, and how x3d.wgpu with Naga would run in the same browser. The LED ribbon shows the same chain.
- **Compiler at work.** Counts every shader module and pipeline as it compiles (vertex, fragment, compute), with p50 and p95 pipeline times and any compiler messages. Each portal on the tour (**T**) reports what its new world cost the compiler.
- **Shader X-ray.** Pick any object to see the WGSL or GLSL three.js generated for it, then recompile it here and time it.
- **ANGLE peek.** Sends a GLSL shader written like an X3D ComposedShader through ANGLE (`WEBGL_debug_shaders`) and shows the translation.
- **WGSL compute lab.** A 4M-float sum as a workgroup reduction and, where the device has subgroups, with `subgroupAdd`; both are checked against JavaScript.

Checked in headless Chrome on the WebGL2 lane (route, X-ray, ANGLE translation). On WebGPU both compute kernels compile in Tint and match JavaScript; the headless SwiftShader GPU process drops the full stadium scene after about 6 s, as it does for v8, so the WebGPU panel was not watched on a full scene there.

## Phosphor Treads (`phosphor-treads.html`)

An original tank arena shooter drawn with WebGPU: four hover-tanks in a neon X3D 4.0 arena, ricochet shells, power-up prisms, bloom and spatial sound. Modes: a duel against one bot, a four-way match against three scripted bots, or four bots on their own. An optional Claude commander picks one bot's tactics. A wire panel shows DIS-style entity state packets and dead-reckoning ghosts, as a preview of the DIS component.

## Rain Delay (`rain-delay.html`)

An original night street racer in the rain, drawn with WebGPU: four neon cars on a generated X3D 4.0 circuit through a wet city, with reflections, lens droplets and tail-light bloom. Rival cars arrive over a simulated laggy network, and you can switch live between five smoothing methods (snap, dead reckoning, linear and cubic blending, an interpolation buffer) or split the screen into the truth and your view.
