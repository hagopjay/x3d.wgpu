# x3d-rc: X3DRC 0.1 for x3d.wgpu

X3DRC lets a second program read, write and watch fields of a scene another program runs: an
operator console on a tablet, a notebook, a ROS bridge, a test harness or an AI agent. It is
JSON-RPC 2.0 over WebSocket (`/x3drc`, subprotocol `x3drc.0`) or stdio.

The wire contract is [x3d-cpp](https://github.com/delta9000/x3d-cpp)'s X3DRC 0.1 (MIT, © 2026
Ben Sandbrook; `docs/wiki/reference/x3drc.md` there). Nothing of x3d-cpp is copied: this is an
independent server for the same contract, so x3d-cpp's Python client, browser console, MCP adapter
and acceptance suite work against x3d.wgpu unchanged.

```bash
export X3D_UOM=/path/to/X3dUnifiedObjectModel-4.1.xml        # Web3D's object model (x3d-cpp ships it)
cargo run --release -p x3d-rc --bin x3drc-serve -- scene.x3d --policy policy.json --listen 127.0.0.1:8765
cargo run --release -p x3d-rc --bin x3drc-serve -- scene.x3d --stdio          # one session on stdin/stdout
conformance/x3drc/accept.sh /path/to/x3d-cpp                                 # the acceptance suite
```

Options, limits and exit codes are x3d-cpp's `x3drc-serve` ones, plus `--uom FILE`.

## How it fits x3d.wgpu

| Module | Does |
|---|---|
| `uom` | Node types, fields, access, defaults, enumerations and ranges from the X3D Unified Object Model |
| `value` | Field values: the XML encoding in, the X3D JSON value forms out, the checks on writes (JSON Pointers, int32, single-precision range, lone surrogates, enumerations, ranges) |
| `world` | Every node of the document with its type, DEF, `/roots/…` path and current values, and the file's ROUTEs |
| `engine` | x3d-scene's event graph with its ECMAScript host, stepped one tick at a time with `Scene::step_traced` |
| `policy` | Tokens → roles, `expose` rules, ranges, labels, the denylist |
| `server` | Sessions, handles, admission, one submission per tick, subscriptions (`latest`, `every`), frames, overflow and loss, statuses, the audit log |
| `transport` | WebSocket (upgrade checks, framing limits and close codes), the console page, stdio |

x3d-scene keeps no general field reflection, so the server keeps the field values itself: built
from the file with the object model's defaults, then kept current from each tick's events and the
values the file's ROUTEs deliver. Two consequences:

- A value x3d-scene changes without sending an event (an HAnim motion, physics, a streamed movie)
  is not seen.

For the deletion case of the contract, x3d-scene's Scripts now send SFNode / MFNode outputs as the
DEF names of the nodes (a node with no DEF cannot be named outside its Script).

## Status

x3d-cpp's acceptance suite (`adapters/x3drc/tests/acceptance/test_acceptance.py`): **52 of 52**,
three runs in a row. That covers the handshake and its close codes, addressing and handles,
admission, composition and preflight, the queue and its caps, values and pointers, reads,
subscriptions and frames, back-pressure (overflow, the 4008 close), liveness, roles and the
denylist, host and origin checks, the audit log, policy checks, stdio, the MCP adapter and the
console page.

Not in 0.1 (as in x3d-cpp): inputOnly writes and subscriptions, node-valued writes, structural
edits, PROTO interfaces, ROUTE edits, world loads, reconnect, clock control, export and logs.
Not yet here: Inline contexts (`Rig::Head#…`), IMPORT/EXPORT names, and WebSocket ping replies.
