#!/usr/bin/env python3
"""x3d-pack 0.1: a smart-asset GLB (project extension, roadmap S5).

One .glb that every glTF viewer opens, and that carries the X3D it came from:
- **JSON chunk:** the glTF that `traits/tools/khr.cjs` compiles from the X3D's trait instances
  (KHR_interactivity), plus two project extensions. They are listed in `extensionsUsed` only, never
  `extensionsRequired`, so plain glTF viewers ignore them:
  - `EXT_x3d_source` (top level): `{bufferView, mimeType "model/x3d+xml", encoding "gzip", byteLength,
    sha256 of the X3D bytes, provenance "x3dprov/0.1"}`;
  - `EXT_x3d_script` (top level): `{scripts: [{url, bufferView, mimeType "application/wasm", byteLength, sha256}]}`.
    These are the Wasm files the X3D's Scripts name, so x3d.wgpu can run the source with no other files.
- **BIN chunk:** the gzipped X3D, then each script, each 4-byte aligned.

`pack` appends an x3dprov step (op "pack") to the X3D before it is stored. Two rules make the
format deterministic: gzip runs with mtime 0, and JSON is written with sorted keys and no spaces.
So `unpack` then `repack` gives the same bytes.

  x3d_pack.py pack   SCENE.x3d OUT.glb [--no-khr]
  x3d_pack.py unpack IN.glb DIR
  x3d_pack.py repack DIR OUT.glb
  x3d_pack.py verify IN.glb

Needs x3dprov (x3d.ML src/x3dprov.py, which imports lxml): set X3DPROV to the folder that holds it.
Needs node for the KHR compile, unless --no-khr is given.
"""
import gzip
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KHR = os.path.join(HERE, "..", "traits", "tools", "khr.cjs")
EXT_SRC, EXT_SCRIPT = "EXT_x3d_source", "EXT_x3d_script"


def _prov():
    path = os.environ.get("X3DPROV")
    if not path:
        sys.exit("set X3DPROV to the folder holding x3dprov.py (x3d.ML/src)")
    sys.path.insert(0, path)
    import x3dprov  # noqa: E402

    return x3dprov


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _dumps(d) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compile_khr(xml: str) -> dict:
    code = "process.stdout.write(JSON.stringify(require(process.argv[1]).compile(require('fs').readFileSync(0,'utf8')).gltf))"
    out = subprocess.run(["node", "-e", code, os.path.abspath(KHR)], input=xml.encode("utf-8"), capture_output=True, check=True)
    return json.loads(out.stdout)


def wasm_urls(xml: str):
    """The .wasm urls of the scene's Scripts, in document order, without repeats."""
    seen = []
    for m in re.finditer(r"<Script\b[^>]*\surl=(['\"])(.*?)\1", xml, re.S):
        for u in re.findall(r'"([^"]+)"|&quot;(.+?)&quot;', m.group(2)):
            u = u[0] or u[1]
            if u.strip().endswith(".wasm") and u not in seen:
                seen.append(u)
    return seen


def assemble(gltf: dict, source: bytes, scripts: list) -> bytes:
    """glTF (without our extensions) + X3D bytes + [(url, bytes)] -> GLB bytes. Deterministic."""
    g = json.loads(json.dumps(gltf))
    if g.get("buffers"):
        raise ValueError("the base glTF already has buffers; x3d-pack 0.1 does not merge them")
    views = g.setdefault("bufferViews", [])
    binary = bytearray()

    def add(data: bytes) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(views) - 1

    gz = gzip.compress(source, compresslevel=9, mtime=0)
    ext = g.setdefault("extensions", {})
    ext[EXT_SRC] = {"bufferView": add(gz), "mimeType": "model/x3d+xml", "encoding": "gzip",
                    "byteLength": len(source), "sha256": sha(source), "provenance": "x3dprov/0.1"}
    if scripts:
        ext[EXT_SCRIPT] = {"scripts": [{"url": u, "bufferView": add(b), "mimeType": "application/wasm",
                                        "byteLength": len(b), "sha256": sha(b)} for u, b in scripts]}
    binary.extend(b"\0" * (-len(binary) % 4))
    g["buffers"] = [{"byteLength": len(binary)}]
    g["extensionsUsed"] = sorted(set(g.get("extensionsUsed", [])) | {EXT_SRC} | ({EXT_SCRIPT} if scripts else set()))
    js = _dumps(g)
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))


def split(glb: bytes):
    """GLB bytes -> (glTF dict, BIN bytes). Checks the header and chunk lengths."""
    magic, version, total = struct.unpack_from("<4sII", glb, 0)
    if magic != b"glTF" or version != 2 or total != len(glb):
        raise ValueError("not a GLB v2 (or its length is wrong)")
    jl, jt = struct.unpack_from("<I4s", glb, 12)
    if jt != b"JSON":
        raise ValueError("first chunk is not JSON")
    gltf = json.loads(glb[20:20 + jl])
    at = 20 + jl
    binary = b""
    if at < len(glb):
        bl, bt = struct.unpack_from("<I4s", glb, at)
        if bt != b"BIN\0":
            raise ValueError("second chunk is not BIN")
        binary = glb[at + 8:at + 8 + bl]
    return gltf, binary


def unpack(glb: bytes):
    """GLB -> (base glTF, X3D bytes, [(url, bytes)], problems). Problems: hash or length mismatches."""
    gltf, binary = split(glb)
    problems = []
    view = lambda i: binary[gltf["bufferViews"][i]["byteOffset"]:gltf["bufferViews"][i]["byteOffset"] + gltf["bufferViews"][i]["byteLength"]]
    ext = gltf.get("extensions", {})
    if EXT_SRC not in ext:
        raise ValueError("no EXT_x3d_source: not a smart asset")
    s = ext[EXT_SRC]
    try:
        source = gzip.decompress(view(s["bufferView"]))
    except (OSError, EOFError) as e:
        raise ValueError(f"EXT_x3d_source does not gunzip: {e}") from e
    if sha(source) != s["sha256"] or len(source) != s["byteLength"]:
        problems.append("EXT_x3d_source: sha256 or length differs from the declared value")
    scripts = []
    for e in ext.get(EXT_SCRIPT, {}).get("scripts", []):
        b = view(e["bufferView"])
        if sha(b) != e["sha256"] or len(b) != e["byteLength"]:
            problems.append(f"EXT_x3d_script {e['url']}: sha256 or length differs from the declared value")
        scripts.append((e["url"], b))
    # The base glTF: what the compile produced, before assemble() added ours.
    ours = {s["bufferView"]} | {e["bufferView"] for e in ext.get(EXT_SCRIPT, {}).get("scripts", [])}
    base = json.loads(json.dumps(gltf))
    for k in (EXT_SRC, EXT_SCRIPT):
        base["extensions"].pop(k, None)
    if not base["extensions"]:
        base.pop("extensions")
    base["extensionsUsed"] = [x for x in base.get("extensionsUsed", []) if x not in (EXT_SRC, EXT_SCRIPT)]
    if not base["extensionsUsed"]:
        base.pop("extensionsUsed")
    if ours != set(range(len(base["bufferViews"]) - len(ours), len(base["bufferViews"]))):
        problems.append("our bufferViews are not the last ones; repack would not reproduce the file")
    base["bufferViews"] = base["bufferViews"][:len(base["bufferViews"]) - len(ours)]
    if not base["bufferViews"]:
        base.pop("bufferViews")
    base.pop("buffers", None)
    return base, source, scripts, problems


def pack(scene_path: str, khr: bool = True) -> bytes:
    prov = _prov()
    with open(scene_path, encoding="utf-8") as f:
        xml = f.read()
    folder = os.path.dirname(os.path.abspath(scene_path))
    scripts = []
    for u in wasm_urls(xml):
        p = os.path.normpath(os.path.join(folder, u))
        if os.path.isfile(p):
            with open(p, "rb") as f:
                scripts.append((u, f.read()))
    gltf = compile_khr(xml) if khr else {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}
    gltf["asset"]["generator"] = "x3d-pack 0.1" + (" + " + gltf["asset"]["generator"] if "generator" in gltf["asset"] else "")
    step = {"op": "pack", "tool": "x3d-pack/0.1", "gltf_sha256": sha(_dumps(gltf)),
            "scripts": [{"url": u, "sha256": sha(b)} for u, b in scripts]}
    xml = prov.add_step(xml, step)
    return assemble(gltf, xml.encode("utf-8"), scripts)


def verify(glb: bytes) -> dict:
    base, source, scripts, problems = unpack(glb)
    v = _prov().verify(source.decode("utf-8"))
    steps = _prov().summary(source.decode("utf-8"))
    last = steps[-1] if steps else {}
    if last.get("op") == "pack":
        if last.get("gltf_sha256") != sha(_dumps(base)):
            problems.append("the glTF part differs from the one recorded by the pack step")
        if [s["sha256"] for s in last.get("scripts", [])] != [sha(b) for _, b in scripts]:
            problems.append("the scripts differ from the ones recorded by the pack step")
    ok = v["ok"] and not problems
    return {"ok": ok, "x3dprov": v, "problems": problems, "scripts": [u for u, _ in scripts],
            "bytes": {"glb": len(glb), "x3d": len(source)}}


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd = argv[1]
    if cmd == "pack":
        out = pack(argv[2], khr="--no-khr" not in argv)
        with open(argv[3], "wb") as f:
            f.write(out)
        print(f"{argv[3]}: {len(out)} bytes, sha256 {sha(out)[:16]}")
    elif cmd == "unpack":
        with open(argv[2], "rb") as f:
            base, source, scripts, problems = unpack(f.read())
        os.makedirs(os.path.join(argv[3], "scripts"), exist_ok=True)
        with open(os.path.join(argv[3], "source.x3d"), "wb") as f:
            f.write(source)
        with open(os.path.join(argv[3], "gltf.json"), "wb") as f:
            f.write(_dumps(base))
        with open(os.path.join(argv[3], "scripts.json"), "w") as f:
            json.dump([u for u, _ in scripts], f)
        for i, (u, b) in enumerate(scripts):
            with open(os.path.join(argv[3], "scripts", str(i)), "wb") as f:
                f.write(b)
        print(json.dumps({"problems": problems, "scripts": [u for u, _ in scripts]}))
        return 1 if problems else 0
    elif cmd == "repack":
        d = argv[2]
        with open(os.path.join(d, "gltf.json"), "rb") as f:
            base = json.loads(f.read())
        with open(os.path.join(d, "source.x3d"), "rb") as f:
            source = f.read()
        with open(os.path.join(d, "scripts.json")) as f:
            urls = json.load(f)
        scripts = []
        for i, u in enumerate(urls):
            with open(os.path.join(d, "scripts", str(i)), "rb") as f:
                scripts.append((u, f.read()))
        out = assemble(base, source, scripts)
        with open(argv[3], "wb") as f:
            f.write(out)
        print(f"{argv[3]}: {len(out)} bytes, sha256 {sha(out)[:16]}")
    elif cmd == "verify":
        with open(argv[2], "rb") as f:
            v = verify(f.read())
        print(json.dumps(v))
        return 0 if v["ok"] else 1
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
