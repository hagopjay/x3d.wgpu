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

## Checking a PROTO

- **x3d.wgpu:** `cargo test -p x3d-scene --features wasm-script --test traits -- --nocapture`. `x3d_scene::proto::trait_check` does the signature check; the test replays each pack through SAI `inject_with` with the Wasm Script host.
- **X_ITE and the Loom Babylon reader:** copy `NAME.x3d`, `NAME.test.json` and the `.wasm` files into the Loom bridge's `fixtures/` and run `tools/run-tests.js NAME` (see the bridge README for `XITE_DIR` and `CHROMIUM_EXECUTABLE`).

## Results (2026-12-02)

| pack | X_ITE 16.6.0 | Loom Babylon reader | x3d.wgpu (Wasm) |
|---|---|---|---|
| Activatable | pass 11/11 | pass 11/11 | pass 6/6 judged |
| Damageable | pass 22/22 | **fail** (see below) | pass 13/13 judged |
| Grabbable | pass 17/17 | pass 17/17 | pass 9/9 judged |
| Damageable, inverted-clamp mutant (control) | **fail** at step 7 | fail | **fail** at step 7 (5 of 13 wrong) |

**Sources:**
- The first two columns are [`receipts/loom-rig-2026-12-02.json`](receipts/loom-rig-2026-12-02.json). They count every step, sets and waits included.
- The x3d.wgpu column is the test output, which counts only `event`/`noevent` steps.
- The signature control: a Damageable that declares `health` SFInt32 and drops `isDead` is reported on both counts; an unknown trait id is reported.

**The Loom reader failure is a reader bug, not a pack bug.** The reader fails Damageable only for D1, the instance that keeps the interface default `maxHealth` 100. The default never reaches the Script's field through `IS`, so D1 starts at 0. D2, given a `fieldValue`, behaves. X_ITE and x3d.wgpu both follow the spec here.

## Not done yet

- **Compiling traits to glTF `KHR_interactivity`** (through the Director bridge) and judging the same pack in Babylon on the glTF side. This is the other half of roadmap stage S3.
- **Event values are single-valued in x3d.wgpu.** Every trait field is SF; MF trait fields would need MF events in the runtime.
- **The two Script implementations are not one program.** The ECMAScript and the Wasm are written separately and judged by the same pack. The pack is the contract, and it is only as strong as its steps.
- **No `x3d.onto` terms for the traits yet.**
