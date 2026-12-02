#!/usr/bin/env python3
"""S5 check: pack the three trait files, and for each GLB:
  - x3dprov verify passes;
  - unpack then repack gives the same bytes;
  - Babylon.js runs the glTF part and passes the pack (when BABYLON_JS / BABYLON_LOADERS are set).
Controls (each must be caught by `verify`):
  A. the source edited after packing (maxHealth 50 -> 51) and repacked consistently: x3dprov "stale";
  B. the packed Wasm swapped for the mutant and repacked consistently: differs from the pack step's record;
  C. one byte flipped inside the gzipped source: refused.

  X3DPROV=…/x3d.ML/src python tools/x3d_pack_check.py [receipt.json]
Writes traits/packed/*.glb.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x3d_pack as xp  # noqa: E402

TRAITS = os.path.join(HERE, "..", "traits")


def babylon(name, glb_path):
    if not (os.environ.get("BABYLON_JS") and os.environ.get("BABYLON_LOADERS")):
        return {"skipped": "BABYLON_JS / BABYLON_LOADERS not set"}
    r = subprocess.run(["node", os.path.join(TRAITS, "tools", "judge_khr.cjs"), os.path.join(TRAITS, name + ".test.json"), glb_path],
                       capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    return json.loads(line[-1]) if line else {"error": r.stderr[-400:]}


def main():
    out, ok = {"tool": "x3d-pack 0.1", "assets": {}, "controls": {}}, True
    os.makedirs(os.path.join(TRAITS, "packed"), exist_ok=True)
    for name in ["Activatable", "Damageable", "Grabbable"]:
        path = os.path.join(TRAITS, "packed", name + ".glb")
        glb = xp.pack(os.path.join(TRAITS, name + ".x3d"))
        with open(path, "wb") as f:
            f.write(glb)
        v = xp.verify(glb)
        base, source, scripts, problems = xp.unpack(glb)
        stable = xp.assemble(base, source, scripts) == glb
        b = babylon(name, path)
        row = {"bytes": len(glb), "sha256": xp.sha(glb), "verify": v["x3dprov"]["status"], "problems": v["problems"],
               "repack_identical": stable, "babylon": {k: b.get(k) for k in ("engine", "judged", "wrong", "positions", "skipped", "error") if k in b}}
        out["assets"][name] = row
        ok = ok and v["ok"] and stable and (not b.get("wrong") and "error" not in b)
        print(f"{name}: {len(glb)} bytes; x3dprov {row['verify']}; repack identical {stable}; Babylon {b.get('judged')} judged, {len(b.get('wrong') or [])} wrong {b.get('skipped', '')}")

    glb = open(os.path.join(TRAITS, "packed", "Damageable.glb"), "rb").read()
    base, source, scripts, _ = xp.unpack(glb)
    # A: an edit after packing, repacked so the container is consistent.
    edited = source.replace(b'<fieldValue name="maxHealth" value="50"/>', b'<fieldValue name="maxHealth" value="51"/>')
    assert edited != source
    va = xp.verify(xp.assemble(base, edited, scripts))
    # B: the script swapped for the mutant, repacked consistently.
    mutant = open(os.path.join(TRAITS, "damageable-mutant.wasm"), "rb").read()
    vb = xp.verify(xp.assemble(base, source, [(scripts[0][0], mutant)]))
    # C: a flipped byte in the gzipped source.
    gltf, _ = xp.split(glb)
    v0 = gltf["bufferViews"][gltf["extensions"][xp.EXT_SRC]["bufferView"]]
    jl = int.from_bytes(glb[12:16], "little")
    at = 20 + jl + 8 + v0["byteOffset"] + v0["byteLength"] // 2
    flipped = bytearray(glb)
    flipped[at] ^= 1
    try:
        xp.verify(bytes(flipped))
        vc = {"refused": False}
    except ValueError as e:
        vc = {"refused": True, "why": str(e)}
    out["controls"] = {
        "A source edited after packing (maxHealth 50 -> 51)": {"caught": not va["ok"], "x3dprov": va["x3dprov"]["status"], "problems": va["x3dprov"]["problems"]},
        "B script swapped for the mutant": {"caught": not vb["ok"], "problems": vb["problems"]},
        "C one byte flipped in the gzipped source": {"caught": vc["refused"], **vc},
    }
    for k, c in out["controls"].items():
        print(f"control {k}: {'caught' if c['caught'] else 'NOT CAUGHT'} {c.get('x3dprov', '')} {c.get('problems', c.get('why', ''))}")
        ok = ok and c["caught"]
    out["ok"] = ok
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    print("ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
