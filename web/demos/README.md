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
