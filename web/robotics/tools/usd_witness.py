"""Independent check of robot.usda with Pixar's USD (pip install usd-core).

For every UsdPhysics joint: world(body0)·localPose0 and world(body1)·localPose1 must
differ only by the joint's own motion (a turn about its axis token by the joint value
for revolute, a slide for prismatic, nothing for fixed). Also: stage metadata, masses,
body placement against the Rust FK, and UsdPhysics' own parser where available.

Usage: python -I usd_witness.py <data dir>   (writes usd_witness.json there)
"""
import json, math, sys, pathlib
from pxr import Usd, UsdGeom, UsdPhysics, Gf

data = pathlib.Path(sys.argv[1])
stage = Usd.Stage.Open(str(data / "robot.usda"))
analysis = json.loads((data / "analysis.json").read_text())
out = {"usd_version": ".".join(map(str, Usd.GetVersion())), "checks": []}

def check(name, ok, detail):
    out["checks"].append({"name": name, "ok": bool(ok), "detail": detail})

root = stage.GetDefaultPrim()
check("default prim + units", root and UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z",
      f"defaultPrim={root.GetPath() if root else None} metersPerUnit={UsdGeom.GetStageMetersPerUnit(stage)} upAxis={UsdGeom.GetStageUpAxis(stage)}")
check("articulation root", root.HasAPI(UsdPhysics.ArticulationRootAPI), str(root.GetAppliedSchemas()))

cache = UsdGeom.XformCache()
bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
check("rigid bodies = URDF links", len(bodies) == len(analysis["links"]), f"{len(bodies)} bodies, {len(analysis['links'])} links")

mass = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0 for p in bodies if p.HasAPI(UsdPhysics.MassAPI))
check("total mass", abs(mass - analysis["total_mass"]) < 1e-4, f"USD {mass:.5f} kg, URDF {analysis['total_mass']:.5f} kg")

by_name = {p.GetCustomDataByKey("x") or p.GetAttribute("x3drobotics:urdf_link").Get(): p for p in bodies}
worst_place = 0.0
for link in analysis["links"]:
    p = by_name.get(link["name"])
    if p is None:
        continue
    t = cache.GetLocalToWorldTransform(p).ExtractTranslation()
    worst_place = max(worst_place, (Gf.Vec3d(*link["home"]) - Gf.Vec3d(t)).GetLength())
check("body placement = Rust FK (home pose)", worst_place < 1e-5, f"worst {worst_place:.2e} m")

def local_pose(joint, side):
    pos = joint.GetLocalPos0Attr().Get() if side == 0 else joint.GetLocalPos1Attr().Get()
    rot = joint.GetLocalRot0Attr().Get() if side == 0 else joint.GetLocalRot1Attr().Get()
    m = Gf.Matrix4d()
    m.SetTransform(Gf.Rotation(Gf.Quatd(rot)), Gf.Vec3d(pos))
    return m

worst_res, joints, kinds = 0.0, 0, {}
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.Joint):
        continue
    j = UsdPhysics.Joint(prim)
    b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
    kinds[prim.GetTypeName()] = kinds.get(prim.GetTypeName(), 0) + 1
    if not b0 or not b1:
        continue  # the world anchor
    joints += 1
    w0 = local_pose(j, 0) * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b0[0]))
    w1 = local_pose(j, 1) * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b1[0]))
    rel = w1 * w0.GetInverse()  # joint motion expressed in the body0 joint frame (row-vector convention)
    q = prim.GetAttribute("x3drobotics:position").Get() or 0.0
    expect = Gf.Matrix4d(1)
    if prim.IsA(UsdPhysics.RevoluteJoint):
        axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()]
        expect.SetRotate(Gf.Rotation(axis, math.degrees(q)))
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[UsdPhysics.PrismaticJoint(prim).GetAxisAttr().Get()]
        expect.SetTranslate(axis * q)
    diff = max(abs(rel[r][c] - expect[r][c]) for r in range(4) for c in range(4))
    worst_res = max(worst_res, diff)
check("joint frames close at the posed values", worst_res < 1e-5, f"{joints} joints, worst matrix residual {worst_res:.2e}; types {kinds}")

try:
    parsed = UsdPhysics.LoadUsdPhysicsFromRange(stage, [str(root.GetPath())])
    summary = {str(k).split(".")[-1]: len(v[0]) for k, v in parsed.items()}
    check("UsdPhysics parser", True, f"descriptors {summary}")
except Exception as e:  # older usd-core
    check("UsdPhysics parser", None, f"not available: {e.__class__.__name__}")

meshes = sum(1 for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
check("meshes inlined", meshes > 0, f"{meshes} UsdGeom.Mesh prims")
out["ok"] = all(c["ok"] is not False for c in out["checks"])
(data / "usd_witness.json").write_text(json.dumps(out, indent=1))
for c in out["checks"]:
    print(("PASS" if c["ok"] else "n/a " if c["ok"] is None else "FAIL"), c["name"], "—", c["detail"])
