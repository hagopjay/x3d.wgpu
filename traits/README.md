# Traits: typed behaviour contracts for PROTOs (project extension)

A **trait** is a named, versioned contract that a PROTO can claim. It has two parts:

| part | file | what it fixes |
|---|---|---|
| signature | [`registry.x3d`](registry.x3d) | an `ExternProtoDeclare` with the trait id in `appinfo`: the fields, their types and access types (an interface without a body) |
| conformance pack | `NAME.test.json` | the behaviour: SAI `set` steps and the `event` / `noevent` each must cause, in the Loom bridge's step format |

A PROTO claims a trait by putting the id in its own `appinfo` (an attribute ProtoDeclare already has):

```xml
<ProtoDeclare name="Crate" appinfo="x3d:Damageable/1 x3d:Grabbable/1"> ...
```

It conforms when (1) it declares every signature field with the same type and accessType (more fields are fine), and (2) its instances pass the pack. Nothing here is new X3D syntax: a conforming PROTO is plain X3D 4.0 and runs in any browser. The `x3d:` prefix is this project's convention, not a Web3D registration.

## The three traits (version 1)

### Activatable
`active` SFBool initializeOnly (start state) · `activate` SFBool inputOnly · `isActive` SFBool outputOnly.
`activate` TRUE flips the state and `isActive` sends the new state; FALSE does nothing.
Reference: [`Activatable.x3d`](Activatable.x3d), one `BooleanToggle`, no Script.

### Damageable
`maxHealth` SFFloat initializeOnly · `damage`, `heal` SFFloat inputOnly · `health` SFFloat outputOnly · `isDead` SFBool outputOnly.
- `health` starts at `maxHealth`.
- `damage` lowers health by max(amount, 0), not below 0, and sends it. At 0, `isDead` sends TRUE once.
- `heal` raises health by max(amount, 0), not above `maxHealth`, and sends it.
- A dead instance ignores both.

Reference: [`Damageable.x3d`](Damageable.x3d). The Script has two implementations of the same behaviour: ECMAScript in the CDATA (X_ITE, the Loom Babylon reader) and `damageable.wasm` in `url` (x3d.wgpu). Each engine runs the one it can.

### Grabbable
`grab` SFBool inputOnly · `moveTo` SFVec3f inputOnly · `isGrabbed` SFBool outputOnly · `position` SFVec3f outputOnly.
- `grab` sets the grabbed state; `isGrabbed` sends it only when it changes.
- `moveTo` sends `position` only while grabbed.

Reference: [`Grabbable.x3d`](Grabbable.x3d). A ROUTE inside the body moves the box with `position`.

## Compiling to glTF (KHR_interactivity)

`node tools/khr.cjs NAME.x3d out.gltf` compiles the *trait*, not the PROTO body. Each instance of a PROTO that claims a known trait becomes that trait's graph template, filled with the instance's values. The PROTO body is the X3D implementation; the template is the glTF one; the pack judges both.

The binding between the two:
- Interface events are KHR custom events named `DEF.field`, each with one value socket `value`:
  - an inputOnly field is an `event/receive`;
  - an outputOnly field is an `event/send`.
- Each instance is a glTF node named DEF. Grabbable moves it with `pointer/set /nodes/i/translation`.
- The graph follows the ratified ordering rule (value connections from earlier nodes, flows to later ones). Babylon enforces it.

The compiled files are in [`gltf/`](gltf/).

## Checking a PROTO

- **x3d.wgpu:** `cargo test -p x3d-scene --features wasm-script --test traits -- --nocapture`. `x3d_scene::proto::trait_check` does the signature check; the test replays each pack through SAI `inject_with` with the Wasm Script host.
- **X_ITE and the Loom Babylon reader:** copy `NAME.x3d`, `NAME.test.json` and the `.wasm` files into the Loom bridge's `fixtures/` and run `tools/run-tests.js NAME` (see the bridge README for `XITE_DIR` and `CHROMIUM_EXECUTABLE`).
- **glTF in Babylon.js:** `BABYLON_JS=…/babylon.js BABYLON_LOADERS=…/babylonjs.loaders.min.js node tools/khr_check.cjs receipt.json`. It compiles all three, runs each pack against Babylon's own KHR_interactivity loader (NullEngine, custom events), and runs two controls on Damageable:
  - the heal clamp inverted in the graph;
  - every flow into `event/send` cut.

## Results (2026-12-02)

| pack | X_ITE 16.6.0 (X3D, ECMAScript) | Loom Babylon reader (X3D) | x3d.wgpu (X3D, Wasm) | Babylon.js 9.32.0 (glTF, KHR_interactivity) |
|---|---|---|---|---|
| Activatable | pass 11/11 | pass 11/11 | pass 6/6 judged | pass 6/6 judged |
| Damageable | pass 22/22 | **fail** (see below) | pass 13/13 judged | pass 13/13 judged |
| Grabbable | pass 17/17 | pass 17/17 | pass 9/9 judged | pass 9/9 judged; G1's node moved to (1, 2, 3), G2's stayed |
| Damageable, inverted heal clamp (control) | **fail** at step 7 | fail | **fail** at step 7 (5 of 13 wrong) | **fail** at step 7 (5 of 13 wrong, the same five steps) |
| Damageable, sends cut (control) | – | – | – | **fail** (8 of 13 wrong: every `event` step) |

**Sources:**
- The X_ITE and Loom reader columns are [`receipts/loom-rig-2026-12-02.json`](receipts/loom-rig-2026-12-02.json). They count every step, sets and waits included.
- The x3d.wgpu column is the test output, which counts only `event`/`noevent` steps.
- The Babylon column is [`receipts/khr-babylon-2026-12-02.json`](receipts/khr-babylon-2026-12-02.json).
- The signature control: a Damageable that declares `health` SFInt32 and drops `isDead` is reported on both counts; an unknown trait id is reported.

**The Loom reader failure is a reader bug, not a pack bug.** The reader fails Damageable only for D1, the instance that keeps the interface default `maxHealth` 100. The default never reaches the Script's field through `IS`, so D1 starts at 0. D2, given a `fieldValue`, behaves. X_ITE and x3d.wgpu both follow the spec here.

## Not done yet

- **x3d.onto terms for the trait ids.** That is a change to x3d.onto, not here.
- **A second glTF engine.** The x3d.export KHR runtime runs the graphs but has no way to take an event from outside the graph; it would need a small `receive` entry point.
- **Event values are single-valued in x3d.wgpu.** Every trait field is SF; MF trait fields would need MF events in the runtime.
- **Three implementations, written separately:** ECMAScript, Wasm, and the KHR template. The pack is the contract, and it is only as strong as its steps.
- **The compiler reads the trait file with regular expressions,** which is enough for these files but is not a general X3D reader.
