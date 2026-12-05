# Wasm Script ABI v1, snapshots and tapes (stage S2)

**Status:** project extension, one implementation pair. The native host is x3d.wgpu (`crates/x3d-scene/src/script.rs`, wasmi). The web host is `hosts/js`, using the engine's own WebAssembly.

**The interface in WIT:** [`docs/wit/x3d-script.wit`](wit/x3d-script.wit). What both hosts run today is the core-module lowering below.

## The Script

A plain X3D `Script`:
- `url` is Wasm code;
- its `<field>`s are numbered in declaration order;
- each binding is a `MetadataString`:

```xml
<Script DEF='Flock' url='"boids.wasm"'>
  <field name='cohesion' type='SFFloat' accessType='initializeOnly' value='0.8'/>
  <field name='predator' type='SFVec3f' accessType='inputOnly'/>
  <field name='alarm'    type='SFBool'  accessType='outputOnly'/>
  <MetadataString name='bind' value='"Swarm" "translation" "rw"'/>   <!-- slot 0 -->
  <MetadataString name='bind' value='"Rocks" "translation" "r"'/>    <!-- slot 1 -->
</Script>
```

A binding gives the guest one field of every `Transform` child of a DEF'd Group: `translation`, `scale` or `center` (3 floats), or `rotation` or `scaleOrientation` (axis-angle, 4 floats).

## Core-module lowering

**The guest exports:**

| export | v0 | v1 |
|---|---|---|
| `memory` | ✓ | ✓ |
| `x3d_abi() -> i32` | absent | returns 1 |
| `x3d_capacity(slot) -> i32` | absent | floats the slot holds |
| `x3d_bound(slot, count)` | absent | once per binding, before init |
| `x3d_buffer(slot) -> ptr` | slot 0 holds every binding, in order | one buffer per binding |
| `x3d_scratch() -> ptr` | 16 floats for one event value | same |
| `x3d_init(n: i32, seed: i64)` | ✓ | ✓ |
| `x3d_event(field: i32, len: i32)` | the value is in scratch | same |
| `x3d_tick(dt: f32)` | ✓ | ✓ |

**The guest imports** `x3d.emit(field: i32, ptr: i32, len: i32)`.

**At load:**
1. `x3d_abi`.
2. For v1, each binding's `x3d_buffer` and `x3d_capacity`. **A binding larger than its slot is refused, and the Script is not started.** v0 had no such check: an oversized binding overwrote the guest's other statics.
3. `x3d_bound` for each binding.
4. `x3d_init(n, 1)`.
5. The initial values of initializeOnly and inputOutput fields, as events.

**Each frame:**
1. Every binding is copied into its slot.
2. `x3d_tick(dt)` runs.
3. Only the `rw` slots are copied back into the scene.
4. The guest's emits are checked and joined to the event cascade.

The guest never sees the host's memory.

## Snapshot

A snapshot is everything a guest is between frames.

```
"X3DSNAP\x01"  u32 guests
per guest:  u32 len, DEF  |  sha256 of the module (32)  |  u8 suspended  |  u8 abi
            u32 globals, each: u32 len, name, u64 bits   (exported mutable globals)
            u64 len, linear memory
sha256 of all the above (32)
```

**Restore** is all or nothing. It is refused when:
- the checksum fails;
- the DEFs or their order differ;
- a module's sha256 differs, even by an inert custom section;
- the exported globals differ;
- the memory is larger than the snapshot's.

**What it rests on:**
- Between calls, a guest's state is its linear memory and its globals.
- The one global a Rust or C guest does not export, `__stack_pointer`, is back at its initial value after every call.
- Measured: flipping a byte of leftover stack changes nothing, while flipping one bit of the flock's velocities does. See control E below.

**A JS guest on the same ABI keeps its state in a `WebAssembly.Memory`,** so the same snapshot works for it.

## Tape

A tape records every call into a guest, with what it was given and what it gave back.
- Another engine replays it and compares every output byte for byte.
- It is also S8's record/replay in miniature.

```
"X3DTAPE\x01", then records: u8 tag, u16 guest, payload
  'G' u8 abi, u32 len, DEF, sha256(32)          a guest (at load, or when recording starts)
  'B' u32 slot, u32 count                        x3d_bound
  'N' u32 n, u64 seed                            x3d_init                      → then 'O'
  'E' i32 field, u32 n, f32 × n                  x3d_event                     → then 'O'
  'T' f32 dt, u32 slots, per slot: u8 rw, u32 n, f32 × n (bound data in)   → then 'O'
  'O' u32 emits, each: i32 field, u32 n, f32 × n
      u32 slots out, each: u32 slot, u32 n, f32 × n (rw slots after a tick)
      u32 emits with a bad pointer
```

Floats stay as raw little-endian bytes all the way through, so even NaN payloads survive.

## Witness (2026-12-02)

**The scene:**
- 256 boids bound `rw`;
- 6 rocks bound `r` (one rock moved by a PositionInterpolator);
- a predator sweeping through by ROUTE;
- 600 frames at 60 Hz.

**Native**, from `cargo test -p x3d-scene --features wasm-script --release --test wasm_script_v1 -- --nocapture`, run on an Apple M3 with other sessions loading the machine:

| check | result |
|---|---|
| two bindings, guest vs native build of the same source | max \|Δ\| = **0**. Boids came within 0.16 m of a rock. The read-only rocks never moved, though the guest scribbled on its copy. |
| snapshot at 300 restored into a fresh instance on a copy of the scene, run to 600 | boids max \|Δ\| = **0**. The guest's whole memory at 600 is byte-identical (1,114,112 bytes), so the two snapshots at 600 are the same bytes. |
| A: no Rocks binding | 9.96 m apart: the second binding is seen |
| B: 65 rocks (195 floats) into a 192-float slot | refused at load; 64 rocks start |
| C: fresh instance at 300, no restore | 4.90 m apart: the snapshot carries state the scene doesn't |
| D: one byte flipped | refused (checksum) |
| E: one bit of flock state flipped, resealed | 0.149 m apart at 600. The same flip in leftover stack: 0. |
| F: restored into the same module plus one custom section | refused (different module) |

**Across engines:**
- Receipts: `docs/receipts/s2-wasm-v1-node.json` and `-chromium.json`.
- Commands: `node hosts/js/check.mjs <hand-off>` and `hosts/js/check_browser.cjs`.

| job | Node 23.7 (V8, worker_thread) | Chromium headless (module Web Worker) |
|---|---|---|
| boids.wasm replays the whole wasmi run | 0 mismatched of 1,202 calls | 0 |
| boids.wasm restored from the **wasmi** snapshot at 300, run to 600 | 0 of 600 | 0 |
| this engine snapshots at 300 and restores into a fresh instance | 0 | 0 |
| **JS guest** (`guests/boids-js`, same ABI) replays the whole run | 0 | 0 |
| JS guest, snapshot and restore at 300 | 0 | 0 |
| control: damaged snapshot | refused | refused |
| control: live bit flipped and resealed | 300 of 300 ticks mismatch, from tick 1 | same |
| control: JS guest with the cohesion term in double precision | 587 of 600 ticks mismatch, from tick 3 | same |
| control: JS guest held to a Wasm module hash | refused | refused |

**Time per boids tick (256 boids, 6 rocks; medians; a loaded machine, so indicative):**

| engine | ms |
|---|---|
| wasmi, fuel metered (the whole frame, which the tick dominates) | 16.4 |
| V8 in Node | **0.54** |
| V8 in Chromium | 0.3 (that browser rounds timers to 0.1 ms) |
| JS guest in Node | 1.6 |

The S1 spike measured the native step at 0.198 ms, without rocks. So a JIT host closes most of the 61× interpreter gap: V8 is about 30× faster than wasmi here [E: one run each, under load].

## Not done

- **No fuel on the web host.** A budget there needs fuel injected into the bytecode at load, or a Worker timeout as a coarse stop. A hung guest would freeze its Worker.
- **The web host is not wired into `x3d-web`.** It replays tapes and restores snapshots; it does not run a scene.
- **The WIT is not checked by a tool,** and no Component-Model build exists.
- **Snapshots are whole memories,** 1.1 MB for this guest. No delta, no compression.
- **A guest that keeps state in an unexported mutable global** other than the stack pointer would not be captured. The host cannot see one without parsing the module, and doesn't.
- **The lamp in this scene never lit** (whichChoice −1 in every run), so its check here is weak. The S1 scene, without rocks, does light it.
- **The JS guest is a hand port.** Equality is shown on this run's tape, not proven in general.
