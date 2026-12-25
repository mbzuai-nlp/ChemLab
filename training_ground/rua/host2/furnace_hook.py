"""The tube furnace's hook, in a lab room.  Setting HOST2_FURNACE_HOOK=1; default 0 = the lab as before.

What was wrong: a boat belongs in the middle of the Carbolite TF1 12/60/300 work tube, 318 mm inside a 44 mm bore from either end.  No hand goes there, and no person's
hand either: the boat is laid into the tube's mouth and slid to the middle with a long rod, and drawn back with the rod's hooked end (University of Bristol tube furnace
SOP; UIUC MMS cleanroom "Tube Furnace Procedure" V2.0 steps 3.7 / 3.9: "each tube has its own rod, kept in a holder"; University of Florida NRF Thermcraft procedure p. 6-7;
sources and access dates in the build's assets/tools_rod_specs.py).  The lab had no such rod, so both boat steps at carbolite_tf1_12_60_300:tube could only be done by the
helper.  (The end seal was never the obstacle: the text world's own call scene.set_end_seal withdraws the left seal 0.12 m and parks it 0.10 m aside before the boat goes
in, and the room mirrors that call.)

What is added, only in a task whose inventory uses a slot of the furnace:
  the hook   a rod on sale: MTI Corporation "Furnace Handle Hook (26'' L) - FLG-kit-2", SKU FLG-KIT: 670 mm long; as in
             the build's asset (tools_rod_specs.HOOK, whose assumptions hold here too): 6 mm bar, the last 14 mm bent square, stainless 1.4301, 0.153 kg, a 6 x 6 mm
             section in collision, steel friction 0.40 / 0.35.  Unlike the build's copy it is a free body with gravity: a hand holds it by friction or not at all.
  its rest   the build's rest for it (tools_rod_specs.HOOK_REST): the Biotage 416301SP rack's outer box, 148 x 108 x 58 mm, standing on the bench; the hook lies across its
             top, its centre of mass 20 mm inside the rack's edge, the bent end hanging free on one side and 0.32 m of plain bar on the other.
  the tube   the work tube does not slide in the furnace while this is on: the asset's work_tube_joint (0 .. 0.8 m, no drive, damping 1 N s/m: the text world's way of
             taking a tube out) let anything that touched the bore carry the 2.8 kg tube along; measured 12-22: 59 mm after one boat was laid into its mouth, and the
             boat then fell out of the mouth.  A real tube lies in its supports between the insulation plugs.  The joint's travel is held to 0 .. 0.2 mm, the same hold
             the build's own rod verbs put on (tools_rod._rod_tube_hold), here for the whole task.
Where: on the front strip of the bench top LEFT of the furnace, parallel to the tube, the bent end toward the furnace: the side where the tube is loaded, so that the
hand that takes the rod stands where it pushes (a rod held loosely does not survive the base's turn: measured 12-22; with the rest right of the furnace it fell at every
carry).  Lying parallel to the tube the rod needs no turn in the hand between its rest and the tube.  Numbers in the furnace's own frame (base_link: x along the tube to
the right seen from the front, y to the back, z up from the bench top) below.

Both are drawn (plain shapes with a colour: the picture program exports them with the stage and follows the hook's pose) and both collide.  The hook is no item of the text
world: nothing judges it, no step asks for it, the place / pick judges of the boat are untouched.  The step's facts name it and say where it lies now (facts(), read by
rua/skills/_facts.py for a step at a slot of the furnace).

A simulated body is never removed from a running stage (the tensor views of every articulation die with it: measured 12-22): made once per stage, then only put back."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_FURNACE_HOOK"
IID = "carbolite_tf1_12_60_300"
ROOT = "/World/envs/env_0/rua_furnace_hook"
LENGTH_M, BAR_M, BEND_M, MASS_KG = 0.670, 0.006, 0.014, 0.153          # tools_rod_specs.HOOK (read again at install; these stand when the build has no such file)
REST_M = (0.148, 0.108, 0.058)                                          # tools_rod_specs.HOOK_REST size_m
FRICTION = (0.40, 0.35)                                                 # the build's mti_flg_kit_furnace_hook_670mm.usda: steel
LINE_Y_M = -0.2777         # the rod's line: this far in front of the furnace's middle: on the bench's front strip, 27 mm from its edge, 68 mm before the row of the gas
                           # lines' tube ends that stand further left (room/plug2.py)
REST_BEHIND_LINE_M = 0.030 # the rest stands this much further back than the rod's line (its front flush with the bench's edge zone): the rod lies 24 mm from its front edge
BEND_X_M = -0.238          # the bent end: 13 mm left of the control box's left end; the rod runs on to the left from there (its plain end at x -0.908)
COM_FROM_BEND_M = 0.328    # bar 670 mm + 14 mm bend of the same section: the centre of mass 6.6 mm nearer the bent end than the bar's middle
COM_INSIDE_REST_M = 0.020  # the rest stands toward the bent end: the centre of mass this far inside its edge, the bar beside that edge free for a hand
ENV_LINE = "HOST2_FURNACE_HOOK_LINE"   # 12-23: 1 = the rod and its rest lie BEHIND the row of the gas line's tube ends (0, the default: in front of it, as on 12-22)
LINE_Y_BACK_M = -0.103     # the back line: 175 mm further back, about 105 mm behind the tube ends' row and 80 mm in front of the work tube's axis (the tube's end is 0.34 m up)
BEND_X_BACK_M = -0.255     # there the bent end lies 8 mm left of the side guards' left face (x -0.247), nothing of the housing over the rod
TUBE_JOINT, TUBE_TRAVEL_M = "work_tube_joint", 0.0002
ENV_HANDLE = "HOST2_FURNACE_HOOK_HANDLE"   # ("just add the handle"): 1 = the plain end carries a handle; 0, the default: the plain bar as before
HANDLE = {"length_m": 0.120, "diameter_m": 0.028, "mass_kg": 0.050, "sides": 16, "friction": (0.50, 0.45), "material": "beech, oiled (720 kg/m3)",
          "note": "ESTIMATED, the maker gives no handle size: MTI's page for FLG-KIT 'Furnace Handle Hook (26 in L)' names a handle and gives the 670 mm only. A straight round sleeve "
                  "over the last 120 mm of the bar, sized for a human hand's power grip (100 .. 130 mm long, 25 .. 32 mm thick); inside the 670 mm"}
"""The handle: a sleeve on the bar's plain end, coaxial, its outer end flush with the bar's end.  Drawn and colliding as the same 16-sided prism of the circle's area (flats 27.8 mm,
corners 28.4 mm).  Mass: (pi x 14^2 - 6 x 6) mm2 x 120 mm = 69.6 cm3 of beech = 50 g, on top of the bar's 153 g; friction of oiled wood on the hand, an estimate too."""
COM_INSIDE_REST_HANDLE_M = 0.050   # with the handle the hand takes the handle, not the bar beside the rest: the centre of mass 50 mm inside the rest's edge (steadier when it is laid back)
HANDLE_LINE_FRONT_M = 0.040
"""With the handle the back line lies this much nearer the bench's front (furnace y -0.143).  Measured 12-23 (slot 87): on the back line itself the handle lay 48 mm in front of the
Alicat's laboratory jack (HOST2_ALICAT_FIX; its knob 107 mm behind the handle's axis, level with it) and an open hand coming down over the handle met the knob with its
middle finger (31 N).  40 mm nearer the front the open fingers end 40 mm before the knob, and the row of the gas line's tube ends still stands 53 mm in front of the handle
(their pad's line 107 mm in front of the old line): 4 takes of 4 there, none touched either."""
ENV_OVAL = "HOST2_FURNACE_HOOK_OVAL"   # ("an oval handle (two flats, 28 x 20 mm, ESTIMATED as before)"): 1 = the handle is oval; 0, the default: round. Needs the handle
OVAL = {"width_m": 0.028, "thickness_m": 0.020, "mass_kg": 0.041, "arc_points": 8,
        "note": "ESTIMATED like the handle itself (the maker gives no handle size): the round sleeve of 28 mm with two flat sides 20 mm apart, as wooden tool handles are, so that it "
                "cannot turn in a closed hand; the flats lie across the bent end's direction (lying on a flat, the bent end points down or up)"}
"""The oval handle (HOST2_FURNACE_HOOK_OVAL=1 with HOST2_FURNACE_HOOK_HANDLE=1): the same 120 mm sleeve, its section the 28 mm circle between two flats 20 mm apart (the flats
normal to the bend's direction: the body's z).  Why: 12-23, 8 takes of the round handle by hand: the closing fist rolled it by up to 160 deg and skewed the bar by up to 35 mm
over its length; two of the last three boat-out tries were lost to that.  Drawn and colliding as the same prism: 2 x 8 points on the two arcs (inscribed: 0.4 % less area).
Mass: (507.8 - 36) mm2 x 120 mm = 56.6 cm3 of beech = 41 g (the round one 50 g); the hook 194 g."""
ENV_REST = "HOST2_FURNACE_HOOK_REST"   # ("a rest from which the hook does not roll or slide"): 1 = a cradle with two notches; 0, the default: the box as before
CRADLE = {"uprights_from_bend_m": ((0.015, 0.025), (0.520, 0.530)), "width_m": 0.064, "floor_z_m": 0.058, "wall_m": 0.008, "top_z_m": 0.078, "slot_m": 0.014, "mouth_m": 0.0426,
          "material": "steel, as the rod",
          "note": "ESTIMATED: no maker publishes a holder for this hook (tools_rod_specs.HOOK_REST: 'improvised'); UIUC's tube furnace procedure says 'each tube has its own rod, kept in a "
                  "holder' and gives no drawing or size (tools_rod_specs.SOURCES uiuc_procedure). Two uprights, each with a notch for the bar: a slot 14 mm wide with upright walls 8 mm high, its flat floor at the old "
                  "rest's height (58 mm); above the walls the sides slope 40 deg and open to 42.6 mm at 78 mm"}
"""The cradle (HOST2_FURNACE_HOOK_REST=1): instead of the box two uprights stand under the bar, 10 mm thick along it and 64 mm wide, one 15 .. 25 mm from the bent end (the bent
end hangs down beside it), one 520 .. 530 mm from it (20 mm before the handle's shoulder, the handle free beyond it).  The bar of 6 x 6 mm lies on the notches' floors at the
height it has on the box, so the hook's home is the same.  Each notch is a slot 14 mm wide (4 mm of play a side: a bar laid back 0.5 deg off its line is 3 mm off at the first
upright) with upright walls 8 mm high: the lying bar is wholly between them and a push from the side (the opening fingers under the handle drew the bar off the box 5 times
of 15) meets a wall, not a slope.  Above the walls the sides slope 40 deg (steeper than steel slides on steel, 21.8 deg) and bring a bar let go up to 18 mm beside its line
down into the slot.  (First form, never run: the slopes went down to a floor of 7.5 mm, no walls.)  Along its line it is held by the bent end against the first upright (9 mm)
and, with the handle, by the handle's shoulder against the second (20 mm).  The uprights are fixed like the box (no body of their own unless parked)."""
PARK_M = (100.0, 100.0, 0.0)   # 12-23: where the rod and its rest wait while a task does not use the tube (world offset from their place; see build())
STATE: dict = {"stage": None, "report": None}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def wanted(inv) -> bool:
    """Only a task that puts something into / takes something out of the furnace gets the hook."""
    return on() and any(str(u[1]).partition(":")[0] == IID for u in (inv or {}).get("uses") or [] if len(u) > 1)


def line() -> tuple:
    """(the bent end's x, the rod's line y) in the furnace's frame, by the setting HOST2_FURNACE_HOOK_LINE"""
    if os.environ.get(ENV_LINE, "0") != "1":
        return BEND_X_M, LINE_Y_M
    return BEND_X_BACK_M, LINE_Y_BACK_M - (HANDLE_LINE_FRONT_M if handle() else 0.0)


def handle() -> bool:
    """The hook has its handle (HOST2_FURNACE_HOOK_HANDLE=1; only with the hook itself)."""
    return on() and os.environ.get(ENV_HANDLE, "0") == "1"


def oval() -> bool:
    return handle() and os.environ.get(ENV_OVAL, "0") == "1"


def handle_mass() -> float:
    return float(OVAL["mass_kg"] if oval() else HANDLE["mass_kg"])


def oval_ring() -> list:
    """The oval's outline in the body's (y, z), counter-clockwise: two arcs of the handle's circle joined by the two flats (z = +- thickness / 2)."""
    import math

    r, h, n = OVAL["width_m"] / 2, OVAL["thickness_m"] / 2, int(OVAL["arc_points"])
    a = math.asin(h / r)
    right = [(r * math.cos(-a + 2 * a * k / (n - 1)), r * math.sin(-a + 2 * a * k / (n - 1))) for k in range(n)]
    return right + [(-y, -z) for y, z in right]


def com_from_bend(length=LENGTH_M, mass=MASS_KG) -> float:
    """The centre of mass along the bar from the bent end: the bar's own, and with the handle the two together (397 mm for the 670 mm bar)."""
    if not handle():
        return COM_FROM_BEND_M
    return (mass * COM_FROM_BEND_M + handle_mass() * (length - HANDLE["length_m"] / 2)) / (mass + handle_mass())


def cradle() -> bool:
    return on() and os.environ.get(ENV_REST, "0") == "1"


def cradle_parts(rest=REST_M) -> list:
    """[(name, 'box', centre, size) | (name, 'wedge', s0, s1, ring)] of the cradle in the hook's own lying frame: s from the bent end along the bar toward the plain end,
    y across (from the bar's line), z up from the bench.  ring = the wedge's outline in (y, z), counter-clockwise seen from the plain end."""
    C = CRADLE
    w, zf, zt, sl, mo, zw = C["width_m"] / 2, C["floor_z_m"], C["top_z_m"], C["slot_m"] / 2, C["mouth_m"] / 2, C["floor_z_m"] + C["wall_m"]
    out = []
    for k, (s0, s1) in enumerate(C["uprights_from_bend_m"]):
        out.append((f"upright_{k}", "box", ((s0 + s1) / 2, 0.0, zf / 2), (s1 - s0, 2 * w, zf)))
        out.append((f"cheek_{k}_a", "wedge", s0, s1, ((sl, zf), (w, zf), (w, zt), (mo, zt), (sl, zw))))
        out.append((f"cheek_{k}_b", "wedge", s0, s1, ((-sl, zf), (-sl, zw), (-mo, zt), (-w, zt), (-w, zf))))
    return out


def layout(length=LENGTH_M, rest=REST_M) -> dict:
    """Furnace frame, m: the bent end's point on the bar's axis, the plain end, the rest's centre, the height of the bar's axis over the bench.  With the handle the rest
    stands under the new centre of mass (further toward the plain end), so that the hook lies on it as before and the handle hangs free beside it."""
    z = rest[2] + BAR_M / 2 + 0.0005
    bx, ly = line()
    bend = (bx, ly, z)
    inside = COM_INSIDE_REST_HANDLE_M if handle() else COM_INSIDE_REST_M
    return {"bend": bend, "plain": (bx - length, ly, z), "rest": (bend[0] - com_from_bend(length) - inside + rest[0] / 2, ly + REST_BEHIND_LINE_M, rest[2] / 2), "axis_z": z}


def _spec():
    try:
        from matterix_tasks.chemlab_embodied.assets import tools_rod_specs as RS

        h, r = RS.HOOK, RS.HOOK_REST
        return float(h["length_m"]), float(h["rod_d_m"]), float(h["hook_len_m"]), float(h["mass_kg"]), tuple(float(c) for c in r["size_m"])
    except Exception:  # noqa: BLE001 - a build without the rod's file: the same numbers from here
        return LENGTH_M, BAR_M, BEND_M, MASS_KG, REST_M


def _frame(stage, inner):
    """(origin, ex, ey) of the furnace's base_link in the world, as the stage has it (an instrument does not move after the room has placed it)."""
    from pxr import Gf, UsdGeom

    root = inner if isinstance(inner, str) else str(inner.env.scene[IID].cfg.prim_path).replace("env_.*", "env_0")
    prim = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
    if not prim.IsValid():
        prim = stage.GetPrimAtPath(root)
    M = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    o = np.array(M.Transform(Gf.Vec3d(0, 0, 0)), float)
    ex = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    ex[2] = 0.0
    ex /= np.linalg.norm(ex)
    return o, ex, np.array([-ex[1], ex[0], 0.0])


def _cube(stage, path, centre, size, colour, material):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    b = UsdGeom.Cube.Define(stage, path)
    b.CreateSizeAttr(1.0)
    b.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in centre]))
    b.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
    b.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    px = PhysxSchema.PhysxCollisionAPI.Apply(b.GetPrim())
    px.CreateContactOffsetAttr(0.002)
    px.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _prism(stage, path, x0, x1, radius, sides, colour, material):
    """A prism along the body's x from x0 to x1, `sides` flat sides, the same mesh drawn and colliding (its convex hull is itself)."""
    import math

    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    ring = [(radius * math.cos(2 * math.pi * (k + 0.5) / sides), radius * math.sin(2 * math.pi * (k + 0.5) / sides)) for k in range(sides)]
    pts = [Gf.Vec3f(float(x0), y, z) for y, z in ring] + [Gf.Vec3f(float(x1), y, z) for y, z in ring]
    counts, idx = [], []
    for k in range(sides):                                                               # the sides, seen from outside
        a, b = k, (k + 1) % sides
        counts.append(4)
        idx += [a, b, b + sides, a + sides]
    counts += [sides, sides]
    idx += list(range(sides - 1, -1, -1)) + list(range(sides, 2 * sides))                # the two ends
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr([Gf.Vec3f(float(x0), -radius, -radius), Gf.Vec3f(float(x1), radius, radius)])
    m.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    px = PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim())
    px.CreateContactOffsetAttr(0.002)
    px.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _wedge(stage, path, x0, x1, ring, colour, material):
    """A convex prism along the parent's x from x0 to x1 with the outline `ring` in (y, z): the same mesh drawn and colliding (its convex hull is itself)."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    n = len(ring)
    pts = [Gf.Vec3f(float(x0), float(y), float(z)) for y, z in ring] + [Gf.Vec3f(float(x1), float(y), float(z)) for y, z in ring]
    counts, idx = [], []
    for k in range(n):
        a, b = k, (k + 1) % n
        counts.append(4)
        idx += [a, b, b + n, a + n]
    counts += [n, n]
    idx += list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(counts)
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    ys, zs = [p[0] for p in ring], [p[1] for p in ring]
    m.CreateExtentAttr([Gf.Vec3f(float(min(x0, x1)), float(min(ys)), float(min(zs))), Gf.Vec3f(float(max(x0, x1)), float(max(ys)), float(max(zs)))])
    m.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    px = PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim())
    px.CreateContactOffsetAttr(0.002)
    px.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def handle_radius() -> float:
    """The prism's corner radius: its cross-section has the area of the handle's circle."""
    import math

    n = HANDLE["sides"]
    return (HANDLE["diameter_m"] / 2) * math.sqrt(math.pi / (n / 2 * math.sin(2 * math.pi / n)))


def author(stage, o, ex, ey, parked=False) -> dict:
    """The rest and the hook on the stage, at the furnace as it stands (world frame).  Only on a stage that has neither."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    length, bar, bend, mass, rest = _spec()
    L = layout(length, rest)

    def W(p):
        return o + p[0] * ex + p[1] * ey + np.array([0.0, 0.0, p[2]])
    off = np.array(PARK_M if parked else (0.0, 0.0, 0.0))
    UsdGeom.Xform.Define(stage, ROOT)
    mat = UsdShade.Material.Define(stage, ROOT + "/steel")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(FRICTION[0])
    pm.CreateDynamicFrictionAttr(FRICTION[1])
    pm.CreateRestitutionAttr(0.0)
    r = UsdGeom.Xform.Define(stage, ROOT + "/rest")
    r.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in W(L["rest"]) + off]))
    r.AddRotateZOp().Set(float(np.degrees(np.arctan2(ex[1], ex[0]))))
    if parked:                                                                           # a body that is only ever placed, never pushed: it can be set where a task needs it
        UsdPhysics.RigidBodyAPI.Apply(r.GetPrim()).CreateKinematicEnabledAttr(True)
    if cradle():                                                                         # two notched uprights under the bar instead of the box
        bx0, by0, bz0 = L["bend"][0] - L["rest"][0], L["bend"][1] - L["rest"][1], -L["rest"][2]      # the bent end's point on the bench, in the rest's frame
        for name, kind, *g in cradle_parts(rest):
            if kind == "box":
                (cs, cy, cz), (ds, dy, dz) = g
                _cube(stage, f"{ROOT}/rest/{name}", (bx0 - cs, by0 + cy, bz0 + cz), (ds, dy, dz), (0.16, 0.17, 0.19), mat)
            else:
                s0, s1, ring = g
                _wedge(stage, f"{ROOT}/rest/{name}", bx0 - s1, bx0 - s0, [(by0 + y, bz0 + z) for y, z in ring], (0.16, 0.17, 0.19), mat)
    else:
        _cube(stage, ROOT + "/rest/box", (0, 0, 0), rest, (0.16, 0.17, 0.19), mat)       # long side along the rod
    h = UsdGeom.Xform.Define(stage, ROOT + "/hook")                                      # frame as the build's: origin at the bent end on the bar's axis, x to the plain end, the bend along -z
    h.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in W(L["bend"]) + off]))
    h.AddRotateZOp().Set(float(np.degrees(np.arctan2(-ex[1], -ex[0]))))
    UsdPhysics.RigidBodyAPI.Apply(h.GetPrim())
    UsdPhysics.MassAPI.Apply(h.GetPrim()).CreateMassAttr(mass)
    pb = PhysxSchema.PhysxRigidBodyAPI.Apply(h.GetPrim())
    pb.CreateSolverPositionIterationCountAttr(16)
    pb.CreateSolverVelocityIterationCountAttr(2)
    pb.CreateMaxDepenetrationVelocityAttr(1.0)
    pb.CreateSleepThresholdAttr(0.0)
    _cube(stage, ROOT + "/hook/rod", (length / 2, 0, 0), (length, bar, bar), (0.78, 0.79, 0.81), mat)
    _cube(stage, ROOT + "/hook/hook", (bar / 2, 0, -bend / 2), (bar, bar, bend), (0.78, 0.79, 0.81), mat)
    extra = {}
    if handle():                                                                         # the handle on the plain end, one body with the bar; each part with its own mass (steel and wood)
        hl, hm = float(HANDLE["length_m"]), handle_mass()
        wood = UsdShade.Material.Define(stage, ROOT + "/wood")
        pw = UsdPhysics.MaterialAPI.Apply(wood.GetPrim())
        pw.CreateStaticFrictionAttr(HANDLE["friction"][0])
        pw.CreateDynamicFrictionAttr(HANDLE["friction"][1])
        pw.CreateRestitutionAttr(0.0)
        if oval():
            _wedge(stage, ROOT + "/hook/handle", length - hl, length, oval_ring(), (0.62, 0.45, 0.27), wood)
        else:
            _prism(stage, ROOT + "/hook/handle", length - hl, length, handle_radius(), int(HANDLE["sides"]), (0.62, 0.45, 0.27), wood)
        for part, kg in (("rod", mass * length / (length + bend)), ("hook", mass * bend / (length + bend)), ("handle", hm)):
            UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(f"{ROOT}/hook/{part}")).CreateMassAttr(float(kg))
        UsdPhysics.MassAPI(h.GetPrim()).GetMassAttr().Set(float(mass + hm))
        extra = {"handle": {"length_m": hl, "diameter_m": float(HANDLE["diameter_m"]), "mass_kg": hm, "material": HANDLE["material"], "from_bend_m": [length - hl, length],
                            "note": HANDLE["note"], **({"oval": {k: OVAL[k] for k in ("width_m", "thickness_m", "note")}} if oval() else {})},
                 "bar_mass_kg": mass, "mass_kg": mass + hm, "com_from_bend_m": round(com_from_bend(length, mass), 4)}
    if cradle():
        extra["cradle"] = dict(CRADLE, parts=len(cradle_parts(rest)))
    return {"length_m": length, "bar_m": bar, "bend_m": bend, "mass_kg": mass, "rest_m": list(rest), "home": [float(v) for v in W(L["bend"])],
            "home_quat_xyzw": _quat_z(float(np.arctan2(-ex[1], -ex[0]))), **extra,
            **({"rest_home": [float(v) for v in W(L["rest"])], "rest_quat_xyzw": _quat_z(float(np.arctan2(ex[1], ex[0])))} if parked else {})}


def build(stage, root) -> dict:
    """In the room's spawn (room/place.py _spawn_room), BEFORE the physics starts: the rod and its rest written into the stage at their waiting place
    (PARK_M away), so that no body is ever added to a running stage (12-23, found by an earlier check: a body added at a task's open was not in the simulator's
    view on a later build of the host, and PhysX read other bodies anew from the stage).  install() sets them at the furnace when a task uses the tube
    and back to the waiting place when it does not.  Only with HOST2_FURNACE_HOOK_LINE=1 (the 12-23 version: the back line and this); else {} and
    install() works as on 12-22.  Never raises: a room must open whatever happens here."""
    if not (on() and os.environ.get(ENV_LINE, "0") == "1"):
        return {}
    try:
        return _build(stage)
    except Exception as exc:  # noqa: BLE001 - said in the room's log, the room opens
        STATE["built"] = None
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _build(stage) -> dict:
    env = stage.GetPrimAtPath("/World/envs/env_0")
    top = next((c for c in (env.GetChildren() if env and env.IsValid() else []) if c.GetName() == IID or c.GetName().endswith("_" + IID)), None)
    if top is None:
        STATE["built"] = None
        return {"skipped": f"no {IID} on the stage at the room's spawn"}
    if stage.GetPrimAtPath(ROOT + "/hook").IsValid():
        return {"skipped": "there already"}
    o, ex, ey = _frame(stage, str(top.GetPath()))
    STATE["built"] = author(stage, o, ex, ey, parked=True)
    STATE["report"], STATE["stage"] = None, stage
    return dict(STATE["built"], made="before the physics, at the waiting place")


def _quat_z(yaw):
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def _view(part="hook"):
    from isaaclab_physx.physics import PhysxManager

    return PhysxManager.get_physics_sim_view().create_rigid_body_view(ROOT + "/" + part)


def _like(t, a, kind):
    """a (numpy) as the view's own array type."""
    if hasattr(t, "cpu"):
        import torch

        return torch.tensor(a, device=t.device)
    if type(t).__module__.startswith("warp"):
        import warp as wp

        return wp.array(a, dtype=kind(wp), device=t.device)
    return a


def put_back() -> bool:
    """The hook on its rest again, at rest."""
    rep = STATE.get("report")
    if not rep:
        return False
    _set(rep, (0.0, 0.0, 0.0))
    return True


def _set(rep, off):
    """the rest (when it is a body of its own) and the rod at their places + off, at rest"""
    for part, pos, quat in (("rest", rep.get("rest_home"), rep.get("rest_quat_xyzw")), ("hook", rep["home"], rep["home_quat_xyzw"])):
        if pos is None:
            continue
        v = _view(part)
        t = v.get_transforms()
        i = _like(t, np.array([0], np.int32), lambda wp: wp.int32)
        v.set_transforms(_like(t, np.array([[pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]] + list(quat)], np.float32), lambda wp: wp.float32), i)
        if part == "hook":
            v.set_velocities(_like(t, np.zeros((1, 6), np.float32), lambda wp: wp.float32), i)


def park() -> bool:
    """The rod and its rest at their waiting place (a task that does not use the tube: the lab as it was built)."""
    rep = STATE.get("built")
    if not rep:
        return False
    _set(rep, PARK_M)
    return True


def pose():
    """(bent end, plain end, tip of the bend) in the world now, None when there is no hook."""
    rep = STATE.get("report")
    if not rep:
        return None
    t = _view().get_transforms()
    x, y, z, qx, qy, qz, qw = (float(c) for c in (t.cpu().numpy() if hasattr(t, "cpu") else np.array(t))[0])
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                  [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                  [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    p = np.array([x, y, z])
    return p, p + R @ np.array([rep["length_m"], 0.0, 0.0]), p + R @ np.array([rep["bar_m"] / 2, 0.0, -rep["bend_m"]])


def hold_tube(inner) -> float:
    """The work tube's slide at 0 and held there (see the head).  -> where it was, m."""
    import torch

    art = inner.env.scene[IID]
    j, dev = list(art.joint_names).index(TUBE_JOINT), inner.env.device
    was, e = float(art.data.joint_pos[0][j]), torch.tensor([0], device=dev)
    with torch.inference_mode():
        art.write_joint_position_limit_to_sim_index(limits=torch.tensor([[[0.0, TUBE_TRAVEL_M]]], device=dev, dtype=torch.float32), joint_ids=[j], env_ids=e)
        if abs(was) > TUBE_TRAVEL_M:
            art.write_joint_position_to_sim_index(position=torch.tensor([[0.0]], device=dev, dtype=torch.float32), joint_ids=[j], env_ids=e)
            art.write_joint_velocity_to_sim_index(velocity=torch.tensor([[0.0]], device=dev, dtype=torch.float32), joint_ids=[j], env_ids=e)
    return was


def install(inner, inv):
    """At the open of a room's task (room/port.py, main thread).  None: nothing to do here."""
    if not wanted(inv):
        STATE["report"] = None
        if on() and STATE.get("built"):
            try:
                return {"parked": park()}
            except Exception as exc:  # noqa: BLE001 - said, not hidden
                return {"park_error": f"{type(exc).__name__}: {exc}"[:200]}
        return None
    if IID not in list(inner.env.scene.keys()):
        STATE["report"] = None
        return {"skipped": f"no {IID} in this scene"}
    import isaaclab.sim as sim_utils

    try:
        tube = {"tube_slide_was_m": round(hold_tube(inner), 4)}
    except Exception as exc:  # noqa: BLE001 - the hook is still worth having
        tube = {"tube_hold_error": f"{type(exc).__name__}: {exc}"[:200]}
    stage = sim_utils.get_current_stage()
    if STATE.get("built") and stage.GetPrimAtPath(ROOT + "/hook").IsValid():               # written before the physics started: set at the furnace
        STATE["report"], STATE["stage"] = STATE["built"], stage
        put_back()
        return dict(STATE["report"], made="set at the furnace from its waiting place", **tube)
    if stage.GetPrimAtPath(ROOT + "/hook").IsValid():
        if STATE.get("report") is None or STATE.get("stage") is not stage:                 # made by an earlier process state: its numbers again, nothing authored twice
            o, ex, ey = _frame(stage, inner)
            length, bar, bend, mass, rest = _spec()
            L = layout(length, rest)
            home = o + L["bend"][0] * ex + L["bend"][1] * ey + np.array([0.0, 0.0, L["bend"][2]])
            STATE["report"] = {"length_m": length, "bar_m": bar, "bend_m": bend, "mass_kg": mass, "rest_m": list(rest), "home": [float(v) for v in home],
                               "home_quat_xyzw": _quat_z(float(np.arctan2(-ex[1], -ex[0])))}
            if stage.GetPrimAtPath(ROOT + "/hook/handle").IsValid():
                STATE["report"].update(handle={"length_m": float(HANDLE["length_m"]), "diameter_m": float(HANDLE["diameter_m"]), "mass_kg": handle_mass(), "material": HANDLE["material"],
                                               "from_bend_m": [length - float(HANDLE["length_m"]), length], "note": HANDLE["note"],
                                               **({"oval": {k: OVAL[k] for k in ("width_m", "thickness_m", "note")}} if oval() else {})}, bar_mass_kg=mass, mass_kg=mass + handle_mass())
        STATE["stage"] = stage
        put_back()
        return dict(STATE["report"], made="put back on its rest", **tube)
    o, ex, ey = _frame(stage, inner)
    STATE["report"], STATE["stage"] = author(stage, o, ex, ey), stage
    return dict(STATE["report"], made="new", **tube)


def facts(fmt, iid=None) -> list:
    """The step's facts about the hook for a step at a slot of the furnace: what it is and where it lies now.  fmt(world point) -> text in the reader's frame."""
    rep = STATE.get("report")
    if not rep or (iid is not None and str(iid) != IID):
        return []
    got = pose()
    if got is None:
        return []
    bend, plain, _tip = got
    lying = abs(float(bend[2] - plain[2])) < 0.02
    hd = rep.get("handle")
    if hd:                                                                               # HOST2_FURNACE_HOOK_HANDLE=1: the handle, and where its middle is now
        mid = plain + (bend - plain) * (hd["length_m"] / 2) / rep["length_m"]
        return [f"A furnace hook is in this lab: a steel rod {1e3 * rep['length_m']:.0f} mm long and {1e3 * rep['bar_m']:.0f} mm thick, {1e3 * rep['bend_m']:.0f} mm of one end bent square; "
                f"the last {1e3 * hd['length_m']:.0f} mm at its plain end are "
                + (f"an oval wooden handle {1e3 * hd['oval']['width_m']:.0f} mm wide and {1e3 * hd['oval']['thickness_m']:.0f} mm thick (two flat sides, across the bent end's direction)"
                   if hd.get("oval") else f"a round wooden handle {1e3 * hd['diameter_m']:.0f} mm thick") + f"; {1e3 * rep['mass_kg']:.0f} g in all. "
                f"Now its plain end is at {fmt(plain)}, the handle's middle at {fmt(mid)}, its bent end at {fmt(bend)}"
                + ("; it lies level" if lying else "") + ". It is no item of the task: nothing checks where it ends."]
    return [f"A furnace hook is in this lab: a steel rod {1e3 * rep['length_m']:.0f} mm long and {1e3 * rep['bar_m']:.0f} mm thick, {1e3 * rep['mass_kg']:.0f} g, "
            f"{1e3 * rep['bend_m']:.0f} mm of one end bent square. Now its plain end is at {fmt(plain)}, its bent end at {fmt(bend)}"
            + ("; it lies level" if lying else "") + ". It is no item of the task: nothing checks where it ends."]
