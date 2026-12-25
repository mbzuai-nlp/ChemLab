"""The fume hood's fitting for an exhaust line (12-22/23).  Setting HOST2_HOOD_FITTING=1; default 0 = the room as it was.

The text world vents an apparatus "into the hood": connect <instrument>:gas_outlet hood_exhaust:in (lab 3, CuO reduction: the tube furnace's outlet).  The build
gives that end a frame in the hood asset (plugin_acts_stub.PORTS: 0.105 m in front of the baffle, 0.09 m over the work floor, in mid air: "the hood exhaust
spigot .. no physical end") on the build's own hood, which a room parks outside (lab 3: 62 m from the room); the room's hood (the same Esco Frontier Acela
EFA-5UDUVW asset as a room unit) has no fitting, and its sash is shut with no step of the task that opens it.  So the judge asked for a tube end 62 m away.

What a lab has for this: a bulkhead union in the hood's post, beside its other services, piped on into the hood behind the liner.  Here:
- the part: Swagelok SS-200-61, a 316 stainless bulkhead union for 1/8 in. tube (products.swagelok.com/en/c/bulkhead-unions/p/SS-200-61: 1/8 in. Swagelok
  tube fitting on both sides): the same tube fitting as the lab's tube ends (the build's stub: tube SS-T2-S-028 with nut SS-202-1);
- its place: the front face of the hood's LEFT post, on the line of the post's gas and water valves (the asset's knob_gas 0.29 m and knob_water 0.40 m over
  the hood's base), 0.10 m above the water valve: AT, in the hood's own frame; it stands LEN out of the post's face, its opening to the front;
- its body: the lab's own collision ring of a 1/8 in. tube port (the tube furnace's gas_outlet in the asset library: 24 boxes, bore 6 mm, 15 mm outside,
  20 mm long), a drawn prism of the same size and a jam nut's washer on the post; static, parts of the hood's base;
- the port: hood_exhaust:in is, in a room, the fitting's front face with the build's own outward direction (to the front); the build's seat test, its
  tolerances and its thread joint are read as they are.

Sizes of the part (Swagelok catalogue MS-01-140, the bulkhead union's row -200-61, read 12-23 from a copy of the catalogue, to be confirmed against
Swagelok's own file): overall length 2.02 in. (51.3 mm), body hex 1/2 in. across flats, panel hole 21/64 in.  The drawn body is that hex.
ESTIMATES: how far the fitting's nut seat stands out of the panel's face (LEN, 20 mm: the front half of the 51.3 mm less the tube nut) and its place on
the post (the asset has no drawing of the post's services); the collision is the lab's port ring, not the fitting's own thread."""
from __future__ import annotations

import math
import os

ENV = "HOST2_HOOD_FITTING"
PORT = "hood_exhaust:in"
UNIT = "esco_efa5uduvw_"
AT = (-0.7065, -0.45, 0.50)            # on the post's front face, the hood's frame (post: x -0.762 .. -0.650, front face y -0.45)
OUT = (0.0, -1.0, 0.0)                 # the port's outward direction in the hood's frame (the build's own for this port)
LEN = 0.020
RING = {"n": 24, "r": 0.00525, "radial": 0.0045, "tangential": 0.0019747874638109376}     # the asset library's ring of a 1/8 in. tube port (carbolite_tf1 gas_outlet)
HEX_AF_M = 0.0127                     # 1/2 in. across flats (MS-01-140)
DRAWN_R, WASHER = HEX_AF_M / math.sqrt(3.0), (0.0095, 0.003)
STATE: dict = {"units": {}, "wrapped": False, "frame": None}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def ring() -> list:
    """[(centre, (axis, radial, tangential) unit vectors, (length, radial, tangential) sizes)] of the ring's boxes in the hood's frame."""
    a = OUT
    e1, e2 = (0.0, 0.0, 1.0), (a[1] * 1.0 - a[2] * 0.0, a[2] * 0.0 - a[0] * 1.0, 0.0)          # e2 = a x e1
    c0 = tuple(AT[i] + a[i] * 0.5 * LEN for i in range(3))
    out = []
    for k in range(RING["n"]):
        w = 2 * math.pi * k / RING["n"]
        u = tuple(math.cos(w) * e1[i] + math.sin(w) * e2[i] for i in range(3))
        t = (a[1] * u[2] - a[2] * u[1], a[2] * u[0] - a[0] * u[2], a[0] * u[1] - a[1] * u[0])
        out.append((tuple(c0[i] + RING["r"] * u[i] for i in range(3)), (a, u, t), (LEN, RING["radial"], RING["tangential"])))
    return out


def face() -> tuple:
    """(point, outward direction) of the port in the hood's frame: the fitting's front face."""
    return tuple(AT[i] + OUT[i] * LEN for i in range(3)), OUT


def _prism(r, y0, y1, n=16):
    pts = [(AT[0] + r * math.cos(2 * math.pi * k / n), y, AT[2] + r * math.sin(2 * math.pi * k / n)) for y in (y0, y1) for k in range(n)]
    cnt, idx = [n, n], list(range(n)) + [n + k for k in reversed(range(n))]
    for k in range(n):
        a, b = k, (k + 1) % n
        cnt.append(4)
        idx += [a, a + n, b + n, b]
    return pts, cnt, idx


def build(stage, root) -> dict:
    """The fitting on every hood of the room, written into the stage before the physics starts: {unit: (port point, direction) in the world}."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    if not on():
        return {}
    got = {}
    for u in [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName().startswith(UNIT) and p.GetName()[len(UNIT):].isdigit()]:
        base = stage.GetPrimAtPath(f"{u.GetPath()}/Geometry/base_link")
        prox = stage.GetPrimAtPath(f"{base.GetPath()}/urdf_collision_proxies")
        like = next((c for c in (prox.GetChildren() if prox else []) if c.IsA(UsdGeom.Cube) and c.HasAPI(UsdPhysics.CollisionAPI)), None)
        if not base or like is None or u.IsInstance() or u.IsInstanceProxy():
            raise RuntimeError(f"hood fitting: {u.GetPath()}: no base link with box colliders that can be written")
        if stage.GetPrimAtPath(f"{prox.GetPath()}/exhaust_fitting__collision_0000"):
            continue
        for k, (c, (a, r_, t), (sa, sr, st)) in enumerate(ring()):
            q = UsdGeom.Cube.Define(stage, f"{prox.GetPath()}/exhaust_fitting__collision_{k:04d}").GetPrim()
            for s in like.GetAppliedSchemas():
                q.AddAppliedSchema(s)
            for at in like.GetAttributes():
                if at.HasAuthoredValue() and not at.GetName().startswith("xformOp"):
                    q.CreateAttribute(at.GetName(), at.GetTypeName(), at.IsCustom()).Set(at.Get())
            for rel in like.GetRelationships():
                if rel.HasAuthoredTargets():
                    q.CreateRelationship(rel.GetName(), rel.IsCustom()).SetTargets(rel.GetTargets())
            UsdGeom.Xformable(q).ClearXformOpOrder()
            UsdGeom.Xformable(q).AddTransformOp().Set(Gf.Matrix4d(sa * a[0], sa * a[1], sa * a[2], 0, sr * r_[0], sr * r_[1], sr * r_[2], 0, st * t[0], st * t[1], st * t[2], 0, c[0], c[1], c[2], 1))
        mat = UsdShade.Material.Define(stage, f"{u.GetPath()}/Looks/mat_exhaust_fitting")
        sh = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.72, 0.72, 0.74))
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        for name, (r, y0, y1, sides) in (("body", (DRAWN_R, AT[1] - LEN, AT[1], 6)), ("washer", (WASHER[0], AT[1] - WASHER[1], AT[1], 16))):
            pts, cnt, idx = _prism(r, y0, y1, sides)
            m = UsdGeom.Mesh.Define(stage, f"{base.GetPath()}/exhaust_fitting_{name}")
            V = Vt.Vec3fArray([Gf.Vec3f(*p_) for p_ in pts])
            m.CreatePointsAttr(V)
            m.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
            m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(V))
            m.CreateSubdivisionSchemeAttr("none")
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        M = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        P, n = face()
        Pw, nw = M.Transform(Gf.Vec3d(*P)), M.TransformDir(Gf.Vec3d(*n))
        got[u.GetName()] = ([round(float(c), 5) for c in Pw], [round(float(c), 5) for c in nw])
    STATE["units"], STATE["frame"] = got, None
    if got:
        wrap()
    return got


def frame(inner=None):
    """(point, outward direction) of hood_exhaust:in in the env frame, or None: the fitting of the hood the room's fume hood station names, else the only one."""
    units = STATE.get("units") or {}
    if not on() or not units:
        return None
    if STATE.get("frame") is not None:
        return STATE["frame"]
    name, eo = None, (0.0, 0.0, 0.0)
    if inner is not None:
        try:
            from rua.host2 import scene as SC

            eo = tuple(float(c) for c in SC.env_origin(inner))
            name = (SC.stations(inner).get("fume_hood") or {}).get("unit")
        except Exception:  # noqa: BLE001
            return None
    row = units.get(name) or (next(iter(units.values())) if len(units) == 1 else None)
    if row is None:
        return None
    fr = (tuple(row[0][i] - eo[i] for i in range(3)), tuple(row[1]))
    if inner is not None:
        STATE["frame"] = fr                    # (a room and its hoods stand still for the life of the process)
    return fr


def wrap() -> bool:
    """The build's port frame of hood_exhaust:in is the room's fitting (once per process; without a fitting the build's own answer)."""
    from matterix_tasks.chemlab_embodied import plugin_acts_stub as PAS

    if STATE["wrapped"]:
        return False
    f0 = PAS._port_pose_inst

    def _port_pose_inst(ex, port, _f0=f0):
        fr = frame(ex) if port == PORT else None
        return fr if fr is not None else _f0(ex, port)
    PAS._port_pose_inst = _port_pose_inst
    STATE["wrapped"] = True
    return True
