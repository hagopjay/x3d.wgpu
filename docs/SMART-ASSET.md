# Smart-asset GLB (project extension, roadmap S5)

A `.glb` that any glTF viewer opens, and that carries the X3D it came from: its trait behaviour, its Wasm Scripts and its provenance. x3d.wgpu runs the X3D. A glTF engine runs the glTF compiled from it. One conformance pack judges both.

## Layout (x3d-pack 0.1)

```
GLB v2
├─ JSON chunk: glTF 2.0
│   ├─ KHR_interactivity graph: the trait templates (traits/tools/khr.cjs)
│   ├─ nodes: one per trait instance, named by DEF
│   └─ extensions (listed in extensionsUsed only, never extensionsRequired):
│       ├─ EXT_x3d_source  {bufferView, mimeType "model/x3d+xml", encoding "gzip",
│       │                   byteLength, sha256 (of the X3D bytes), provenance "x3dprov/0.1"}
│       └─ EXT_x3d_script  {scripts: [{url, bufferView, mimeType "application/wasm", byteLength, sha256}]}
└─ BIN chunk: gzip(X3D) | script 1 | script 2 …   (4-byte aligned)
```

**Deterministic.** gzip runs with mtime 0, and the JSON is written with sorted keys and no spaces. Packing the same file twice gives the same bytes, and so do `unpack` then `repack`.

**Provenance.** `pack` appends an x3dprov step to the X3D before storing it: `{op "pack", tool "x3d-pack/0.1", gltf_sha256, scripts: [{url, sha256}]}` (x3d.ML `src/x3dprov.py`, schema `x3dprov/0.1`). `verify` checks three things:
- the chain, and that the X3D content still matches its last recorded output;
- that the glTF part and the scripts are the ones the pack step recorded;
- that every declared hash and length matches.

**Names.** `EXT_x3d_source` and `EXT_x3d_script` are not registered with Khronos. They are this project's names until a registration or a vendor prefix is chosen.

## Tools

| | |
|---|---|
| `tools/x3d_pack.py pack SCENE.x3d OUT.glb` | compile, record, pack (needs `X3DPROV` = x3d.ML/src, lxml, node) |
| `tools/x3d_pack.py unpack IN.glb DIR` / `repack DIR OUT.glb` | round trip |
| `tools/x3d_pack.py verify IN.glb` | provenance + hashes |
| `tools/x3d_pack_check.py [receipt]` | the S5 witnesses and controls |
| `x3d_scene::smart::read_glb` (feature `smart-asset`) | x3d.wgpu reads the GLB alone: X3D text + scripts, hashes checked |

## Results (2026-12-02, receipt `traits/receipts/pack-2026-12-02.json`)

| asset | bytes | x3dprov | unpack → repack | Babylon.js 9.32.0 runs the glTF | x3d.wgpu runs the X3D from the GLB alone |
|---|---|---|---|---|---|
| Activatable | 3,816 | verified | identical | 6/6 judged | 6/6 judged |
| Damageable | 8,936 | verified | identical | 13/13 judged | 13/13 judged, with the packed Wasm |
| Grabbable | 7,132 | verified | identical | 9/9 judged | 9/9 judged, with the packed Wasm |

**Controls, all caught:**
- The source edited after packing and repacked consistently: x3dprov says `stale`.
- The Wasm swapped for the mutant: it differs from the pack step's record.
- One byte flipped in the gzipped source: the CRC fails, and x3d.wgpu refuses it too.
- One byte flipped in a script: x3d.wgpu refuses it, naming the script.

## Not done

- **Signing** (x3dprov 0.2 or C2PA). Hashes show accidents and pipeline gaps; they do not prove origin against an adversary.
- **Meshes.** The packed glTF holds only the behaviour graph and named empty nodes. Compiling the X3D geometry (x3d.export) into the same GLB is the next step.
- **Only trait files have been packed.** A general scene packs with an empty graph (`--no-khr`).
- **No glTF Validator run.**
