"""Take one corner of a lab (or any USD stage, Z up, metres) as a scene for the Unreal renderer.  Any python with OpenUSD and numpy.

    python export_from_usd.py LAB.usda OUT_DIR --center 23.2 2.7 --radius 2.5 --eye 21.9 3.9 1.7 --look 23.5 2.6 1.1
    python build_ue_stage.py OUT_DIR work/scenes/balance

OUT_DIR/export.json holds the pose of every rigid body in that corner, the camera, and the path of the stage; build_ue_stage.py
reads it.  A running simulator whose stage is open in the same python can call packet() after each step and hand the result to
ue5_client.Ue5Frames.render(): that is all the renderer needs.
"""
import argparse
import json
import math
import os

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def bodies_near(stage, center, radius):
    """{name: prim path} of the rigid bodies whose box comes within `radius` (horizontal) of center"""
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    out = {}
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        r = bb.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        a, b = r.GetMin(), r.GetMax()
        if math.hypot(max(a[0] - center[0], 0, center[0] - b[0]), max(a[1] - center[1], 0, center[1] - b[1])) <= radius:
            parts = str(p.GetPath()).strip("/").split("/")
            name = "_".join(parts[-2:])
            out[name if name not in out else "_".join(parts)] = str(p.GetPath())
    return out


def camera(eye, look, width=848, height=480, fov_deg=69.0):
    """camera dict of the client: K, size, T_world2c (OpenCV: x right, y down, z forward); fov_deg = horizontal"""
    e = Gf.Vec3d(*eye)
    z = (Gf.Vec3d(*look) - e).GetNormalized()
    x = Gf.Cross(z, Gf.Vec3d(0, 0, 1)).GetNormalized()
    y = Gf.Cross(z, x)
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    T = [[v[0], v[1], v[2], -(v * e)] for v in (x, y, z)] + [[0.0, 0.0, 0.0, 1.0]]
    return {"K": [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]], "width": width, "height": height, "T_world2c": T}


def packet(stage, bodies, cameras, step=0, t_sim_s=0.0):
    """what ue5_client.Ue5Frames.render() takes: the pose of every body now, read from the stage"""
    xc = UsdGeom.XformCache()
    out = []
    for n, path in bodies.items():
        m = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        q = m.RemoveScaleShear().ExtractRotationQuat().GetNormalized()
        t, i = m.ExtractTranslation(), q.GetImaginary()
        out.append({"name": n, "usd_path": path, "pose": [t[0], t[1], t[2], i[0], i[1], i[2], q.GetReal()]})
    return {"step_id": step, "t_sim_s": t_sim_s, "frame": "world", "bodies": out, "joints": {}, "cameras": cameras}


def main():
    ap = argparse.ArgumentParser(description="Take one corner of a lab as a scene for the Unreal renderer.")
    ap.add_argument("stage")
    ap.add_argument("out")
    ap.add_argument("--center", type=float, nargs=2, required=True, metavar=("X", "Y"), help="middle of the corner, metres")
    ap.add_argument("--radius", type=float, default=2.5, help="metres (default 2.5)")
    ap.add_argument("--eye", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="where the camera is")
    ap.add_argument("--look", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="what it looks at")
    ap.add_argument("--size", type=int, nargs=2, default=[848, 480], metavar=("W", "H"))
    ap.add_argument("--fov", type=float, default=69.0, help="horizontal field of view, degrees")
    a = ap.parse_args()
    path = os.path.abspath(a.stage)
    stage = Usd.Stage.Open(path)
    b = bodies_near(stage, a.center, a.radius)
    if not b:
        raise SystemExit("no rigid body in that corner")
    pk = packet(stage, b, {"scene": camera(a.eye, a.look, a.size[0], a.size[1], a.fov)})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "export.json"), "w") as f:
        json.dump({"stage": path, "region": {"center": a.center, "radius": a.radius}, "pose_packet": pk}, f, indent=1)
    print(f"{len(b)} bodies -> {os.path.join(a.out, 'export.json')}")


if __name__ == "__main__":
    main()
