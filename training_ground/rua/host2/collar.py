"""The threaded collar that holds a sample tube at an analysis port of the gas sorption analyser (12-22; what a person
does with the hands in the real lab is asked of the robot).  Setting HOST2_AUTOSORB_COLLAR=1; default 0 = the asset and every verb list exactly as before.

The real thing (Anton Paar Autosorb 6100; Chemistry-Sim/references/manuals/antonpaar_autosorb6100/quick_guide__dku_autosorb6100_sop_zh, sections 2.6 and
3.2.2.2): the threaded sleeve, the adapter and the O-ring sit on the top of the sample tube, the tube goes up into the port, and the sleeve is then screwed
tight BY HAND ('as tight as the hand can, but not so tight that the O-ring is damaged'); to take a tube out the sleeve is unscrewed first.  The saved manual
and brochure give no thread and no sizes.

What the asset had: analysis_nut_0 .. 2 (a ring 24 mm across and 14 mm high under each port, 24 mm from port to port) welded into the housing, no joint; the
lab held and let go of a tube by itself, and no step asked for the collar.

Here, for each of the three analysis ports:
  * the collar is a body of its own on a revolute joint about the port's axis (analysis_nut_N_joint), a link of the instrument like its guard: the asset's
    own ring (same size, same drawn mesh, same collider), 12 g (an ESTIMATE: an aluminium ring 24 / 13 mm x 14 mm, 2700 kg/m3; the asset's 3.2 g is the
    converter's default density);
  * the joint reads 0 when the collar is tight and counts up as it is unscrewed (right-hand thread, the collar goes UP onto the port: seen from below it
    is tightened clockwise); stops at 0 and at UPPER_TURNS turns.  ESTIMATES, marked as such: a fine thread of 1.5 mm a turn (fittings for a 12 mm stem),
    one turn back from tight frees an O-ring of 2.5 mm cord (LOOSE_TURNS), the thread ends after three turns (the collar stays on the port: it is not
    taken off with the tube as the SOP does, and its 1.5 mm of travel per turn along the thread is not modelled);
  * it turns against FRICTION_NM (thread and O-ring while running, an estimate; a velocity drive with that torque limit, as the gas cage's hinges).  The
    last pull that seals the O-ring is a torque, not an angle: it is not modelled, the judge reads the angle;
  * the hold of the tube does not ask where the collar stands (the lab's own slot rule holds and frees the tube as before) unless HOST2_AUTOSORB_HOLD=1
    (rua/host2/collar_hold.py: a collar under half a turn keeps its tube in the port).

The verbs (rua/host2/labtask/expand.py calls with_collar): before a pick of a tube that hangs at a port the collar of that port is unscrewed to LOOSE_TURNS,
after a place of a tube at a port it is screwed tight (0): one step of the knob pack each (a named turning part of an instrument ends at the asked value;
its facts, judge, tolerance and reward unchanged).  A collar that already stands there is no verb.  The text world has no state for the collar: where it
stands is read from the scene by the judge only; the expander follows what the verbs before asked for (start: tight on a port that holds a tube, as the
lab starts).

The collision body, what is drawn and the parsed description (gestures._urdf: the step's facts, the planner's boxes, the reward) change alike.  Written
when the instrument is spawned, before the physics starts; no file of the build changes.  Lengths in m, asset frame."""
from __future__ import annotations

import math
import os

ENV = "HOST2_AUTOSORB_COLLAR"
IID = "antonpaar_autosorb6100"
NUTS = {0: (-0.239, -0.13, 0.781), 1: (-0.215, -0.13, 0.781), 2: (-0.191, -0.13, 0.781)}       # the asset's own ring middles (model.urdf analysis_nut_N collision)
RADIUS_M, HEIGHT_M, BORE_M = 0.012, 0.014, 0.0065                                                # the asset's ring; the bore of the estimate's mass
MASS_KG = 0.012
INERTIA = (MASS_KG * (3 * (RADIUS_M ** 2 + BORE_M ** 2) + HEIGHT_M ** 2) / 12,) * 2 + (0.5 * MASS_KG * (RADIUS_M ** 2 + BORE_M ** 2),)
LOOSE_TURNS, UPPER_TURNS = 1.0, 3.0
LOOSE_RAD, UPPER_RAD = 2 * math.pi * LOOSE_TURNS, 2 * math.pi * UPPER_TURNS
FRICTION_NM = 0.03
DAMPING_NMS_PER_DEG = 0.02                 # the drive reaches FRICTION_NM at 1.5 deg/s: a friction that holds the collar where it is left
SLOTS = {"tube_1": 0, "tube_2": 1, "tube_3": 2}                                                # the lab's slot of a port -> its collar (slot_analysisN)
SAME_RAD = 0.02                            # nothing to do within this of the goal (the build's own, instrument_ops._door_to)
# value 2 of the switch (not proven yet: see a record of the project): the three stations and the p0 cell as the maker's picture shows them
# (brochure p. 4, lower left): READ from the picture - two stations in front side by side, their collars almost touching, the third behind them, each
# on a slim stem under the head, a small fitting behind; ESTIMATED - every length (collar taken as the asset's 24 mm: 26 mm from port to port, stems
# 15 mm wide), that the third stands behind the middle of the front pair, and the p0 cell behind the third.  All of it stays inside the Dewar's neck
# (the build's open neck, inner r 39 mm: bulbs r 10 mm at most 35.6 mm from its axis) and under the head; heights do not change.
ROW = {"port": {0: (-0.239, -0.13), 1: (-0.215, -0.13), 2: (-0.191, -0.13)}, "p0": (-0.215, -0.103)}             # the asset ("photo_estimate")
CLUSTER = {"port": {0: (-0.228, -0.152), 1: (-0.202, -0.152), 2: (-0.215, -0.1295)}, "p0": (-0.215, -0.1055)}
DEWAR_AXIS, NECK_R_M, BULB_R_M = (-0.215, -0.13), 0.039, 0.010
# value 3 of the switch (the stations as the real instrument has them, measured again).  Sources: the maker's brochure I03IP004EN-A
# (Chemistry-Sim/references/manuals/antonpaar_autosorb6100), the close picture of the analysis stations on p. 4 and the front views on p. 4 and 6; its
# data table: 70.5 cm wide, up to 3 analysis stations, an independent p0 station, a 3-litre Dewar.  No drawing and no figure for the stations is published.
# READ from the close picture (pixels; the stems' flanges on the head give the depth, their ellipses are 0.39 as high as wide): FOUR stems under the head,
# each with a knurled collar with pin holes; one in front, two behind it to the left and to the right, the fourth behind those: a rhombus of two equal
# triangles (seen 18 deg from the left all four stems fall where the picture has them; "two in front" does not place the fourth).  From stem to stem
# 1.13, 1.30 and 1.36 collar diameters (the three pairs), 1.12 as the best common fit: the collars almost touch.  The glass stems in the picture are 0.28
# collar diameters wide.  ESTIMATED: the collar's own size: 20 mm by the front view scaled with the 70.5 cm (blurred, +-2 mm), 27 mm by the close picture
# scaled through the cluster's width; the asset's 24 mm is kept.  With it: 27 to 30 mm from station to station (22 to 34 mm over the collar's whole range);
# built: PITCH3_M = 29 mm (1.2 collars).  NOT WIDER THAN THAT: the real stations stand this close because all cells hang in ONE Dewar neck; a person gets
# between them because the usual cell is thinner than the lab's (Anton Paar type A long cell: stem 9 mm, 312.5 mm long; the lab's cell has a 12 mm stem)
# and because a station without a cell carries its metal plug (the SOP, 2.7), not a neighbour's glass.  Which station is number 1, 2, 3 is not in the
# sources: 1 in front, 2 behind left, 3 behind right, p0 at the back (ESTIMATE).  Centred on the Dewar's axis: bulbs at most 35.1 mm from it (neck 39 mm).
PITCH3_M = 0.029
_H3 = PITCH3_M * math.sqrt(3) / 2
RHOMBUS = {"port": {0: (-0.215, round(-0.13 - _H3, 4)), 1: (round(-0.215 - PITCH3_M / 2, 4), -0.13), 2: (round(-0.215 + PITCH3_M / 2, 4), -0.13)},
           "p0": (-0.215, round(-0.13 + _H3, 4))}
PORT_R_M, STEM_R_M = 0.015, 0.0075         # the asset's port block; the stem of the picture (0.6 collar diameters wide)
NUT_Z, SAMPLE_Z, SLOT_Z, PORT_Z = 0.781, 0.78, 0.768, 0.8
TYPE_KEY, SLOTS_REL = "instrument." + IID, "chemsim_articulated/slots_index.json"
DONE: dict = {}


def on(value=None) -> bool:
    """value: what the simulator of this run was started with (its /rua/health), None = this process's own setting."""
    return str(os.environ.get(ENV, "0") if value is None else value) in ("1", "2", "3")


def cluster(value=None) -> bool:
    """The ports as the maker's picture shows them (value 2: the first reading, value 3: the rhombus) and not the asset's row."""
    return str(os.environ.get(ENV, "0") if value is None else value) in ("2", "3")


def places(value=None) -> dict:
    v = str(os.environ.get(ENV, "0") if value is None else value)
    return RHOMBUS if v == "3" else CLUSTER if v == "2" else ROW


def nuts(value=None) -> dict:
    """{collar: its middle (asset frame)} for the arrangement in use."""
    return {n: (x, y, NUT_Z) for n, (x, y) in places(value)["port"].items()}


def part(n) -> str:
    return f"analysis_nut_{int(n)}"


def joint(n) -> str:
    return part(n) + "_joint"


# ---------------------------------------------------------------- pure (tested without a simulator)
def describe_into(joints, links) -> int:
    """The collars in a parsed description (gestures._urdf's two tables): each a revolute joint on the housing, its ring about its own middle.  -> collars."""
    n_done = 0
    if cluster():
        moved_into(joints, links)
    for n, xyz in nuts().items():
        if part(n) not in links:
            continue
        joints[part(n)] = {"name": joint(n), "type": "revolute", "parent": (joints.get(part(n)) or {}).get("parent", "housing"), "origin": (tuple(xyz), (0.0, 0.0, 0.0)),
                           "axis": (0.0, 0.0, -1.0), "lower": 0.0, "upper": round(UPPER_RAD, 5)}
        links[part(n)] = [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2 * RADIUS_M, 2 * RADIUS_M, HEIGHT_M))]
        n_done += 1
    return n_done


def _at(xy, old) -> bool:
    return abs(xy[0] - old[0]) < 1e-6 and abs(xy[1] - old[1]) < 1e-6


def moved_into(joints, links) -> int:
    """The cluster in a parsed description: the stations' own joints (sample_N: the seat of a tube rides on it), the port blocks as stems, the p0 cell.
    Rows that are not where the asset has them are left alone (a second call changes nothing).  -> rows changed."""
    done, s, CL_ = 0, STEM_R_M / PORT_R_M, places()
    for n, new in CL_["port"].items():
        old, j = ROW["port"][n], joints.get(f"sample_{n}")
        if j and _at(j["origin"][0], old):
            j["origin"] = ((new[0], new[1], j["origin"][0][2]), j["origin"][1])
            done += 1
        rows = links.get(f"analysis_port_{n}") or []
        for i, (xyz, rpy, size) in enumerate(rows):
            if _at(xyz, old):
                rows[i] = ((new[0], new[1], xyz[2]), rpy, (size[0] * s, size[1] * s) + tuple(size[2:]))
                done += 1
    for name in ("p0_port", "p0_tube"):
        rows = links.get(name) or []
        for i, (xyz, rpy, size) in enumerate(rows):
            if _at(xyz, ROW["p0"]):
                rows[i] = ((CL_["p0"][0], CL_["p0"][1], xyz[2]), rpy, size)
                done += 1
    return done


def slot_rows(ent) -> int:
    """The cluster in one entry of the build's slot table (its rows analysis0..2 and p0): where a tube is seated and where the planner looks for it."""
    done = 0
    for r in (ent or {}).get("slots") or []:
        name = str(r.get("name"))
        if name in ("analysis0", "analysis1", "analysis2") and _at(r["pos"], ROW["port"][int(name[-1])]):
            x, y = places()["port"][int(name[-1])]
            r["pos"] = [x, y, r["pos"][2]]
            done += 1
        elif name == "p0" and _at(r["pos"], ROW["p0"]):
            x, y = places()["p0"]
            r["pos"], r["pos_link"] = [x, y, r["pos"][2]], [x, y, r["pos_link"][2]]
            done += 1
    return done


def index() -> dict:
    """The cluster in the build's slot tables of this process, before a scene is planned (as gc_sampler.index: the asset package's table and the
    crosswalk's reader of the same file).  Idempotent; nothing on disk changes."""
    from matterix_assets.equipment import chemsim_slots as CS
    from matterix_tasks.chemlab_embodied import crosswalk as X

    out = {"slots": slot_rows(CS._load(CS.SLOTS_INDEX_PATH).get(TYPE_KEY))}
    if not getattr(X._json, "_host2_collar", False):
        j0 = X._json

        def _json(r, _j0=j0):
            d = _j0(r)
            if r == SLOTS_REL:
                slot_rows(d.get(TYPE_KEY))
            return d

        _json._host2_collar = True
        X._json = _json
        out["crosswalk"] = True
    return out


def describe(iid=IID) -> bool:
    """The repair in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    if links is None:
        return False
    return describe_into(joints, links) == len(NUTS)


def nut_of(place):
    """'antonpaar_autosorb6100:tube_1' -> 0; None: no analysis port of this instrument."""
    a, _, b = str(place or "").partition(":")
    return SLOTS.get(b) if a == IID else None


def gesture(n, to, start=None) -> dict:
    """The step of the knob pack on collar n, in the step index's form (joint = joint name, target = goal value)."""
    return {"kind": "knob", "part": part(n), "key": None, "target": round(float(to), 4), "joint": joint(n), "tol": None,
            "label": part(n).replace("_", " ") + " by hand", "capability": "collar.set", "arguments": {"port": int(n), "angle_rad": round(float(to), 4)},
            **({} if start is None else {"start": round(float(start), 4)}), "asset_gesture": True}


def with_collar(ex, out) -> list:
    """out: the verb specs of one pick / place as the expander made them (the last one is the verb).  -> the same with the collar's step before a pick
    from a port and after a place at one.  ex: the Expander (its _spec numbers the steps; ex.collars {port: angle the steps before left it at})."""
    if not out or out[-1].get("verb_class") not in ("pick", "place"):
        return out
    s = out[-1]
    pick = s["verb_class"] == "pick"
    n = nut_of(s.get("from_place") if pick else s.get("target"))
    if n is None:
        return out
    state = ex.__dict__.setdefault("collars", {})
    cur, to = float(state.get(n, 0.0)), (LOOSE_RAD if pick else 0.0)
    if abs(to - cur) < SAME_RAD:
        return out
    state[n] = to
    c = ex._spec("knob", "instrument", [IID, "before" if pick else "after"], item=part(n), instrument=IID, target=round(to, 4), gesture=gesture(n, to, cur),
                 station=s.get("station"), plan={"capability": "collar.set", "verb": s.get("verb")}, source="hand part", capability="collar.set")
    if pick:                               # asked before the tube is taken: the two steps change numbers
        c["k"], s["k"] = s["k"], c["k"]
        return out[:-1] + [c, s]
    return out + [c]


def _hold_line() -> str:
    """12-23: what the collar does to the tube in its port, when HOST2_AUTOSORB_HOLD is on (rua/host2/collar_hold.py); '' otherwise."""
    from rua.host2 import collar_hold as CH

    return CH.facts_line()


def facts(g) -> list:
    """What the part of a collar step is (facts only; the knob pack's own lines give the joint's reading, its limits, the asked value and the ring's box)."""
    if not isinstance(g, dict) or g.get("capability") != "collar.set":
        return []
    n = int((g.get("arguments") or {}).get("port", 0))
    return [f"{part(n)} is the threaded collar under analysis port {n + 1} of {IID}, the ring that holds a sample tube in the port: {2e3 * RADIUS_M:.0f} mm across, "
            f"{1e3 * HEIGHT_M:.0f} mm high, on the port's vertical axis. Its joint reads 0 when it is screwed tight and counts up as it is unscrewed: a turn that is "
            f"right-handed about [0, 0, -1] (clockwise seen from above) raises the reading, one full turn by {2 * math.pi:.4f} rad. It turns against about "
            f"{FRICTION_NM:g} N m and stays where it is left." + _hold_line() + " " + (
                f"The three ports stand in a cluster: port 1 in front, ports 2 and 3 behind it side by side, {1e3 * PITCH3_M:.0f} mm from each port to the next."
                if places() is RHOMBUS else
                f"The three ports stand in a cluster: ports 1 and 2 in front side by side, {1e3 * abs(CLUSTER['port'][1][0] - CLUSTER['port'][0][0]):.0f} mm apart, "
                f"port 3 behind the middle of the two." if cluster() else f"The three ports stand in a row, {1e3 * abs(NUTS[1][0] - NUTS[0][0]):.0f} mm from one to the next.")]


# ---------------------------------------------------------------- on the stage
def repair(stage, root) -> dict:
    """The three collars of the instrument at root: a body, its collider, its drawn mesh, its joint.  A part that is not found raises."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    base = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
    if not base.IsValid():
        raise RuntimeError(f"collar: no base_link under {root}")
    xc, got = UsdGeom.XformCache(), {}
    for n, (x, y, z) in nuts().items():
        x0, y0, _z0 = NUTS[n]                    # where the asset has the ring
        name = part(n)
        col = stage.GetPrimAtPath(f"{base.GetPath()}/urdf_collision_proxies/{name}__collision_0000")
        vis = stage.GetPrimAtPath(f"{base.GetPath()}/{IID}__{name}")
        if not col.IsValid() or not vis.IsValid():
            raise RuntimeError(f"collar: {name} of {root}: collider {col.IsValid()}, drawn {vis.IsValid()}")
        body = UsdGeom.Xform.Define(stage, f"{base.GetPath()}/{name}")
        body.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        body.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        body.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        m = UsdPhysics.MassAPI.Apply(body.GetPrim())
        m.CreateMassAttr(MASS_KG)
        m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in INERTIA]))
        m.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        # the collider: the asset's own ring, with everything it has, about the body's middle
        stage.DefinePrim(f"{body.GetPath()}/urdf_collision_proxies", col.GetParent().GetTypeName())
        q = stage.DefinePrim(f"{body.GetPath()}/urdf_collision_proxies/{name}__collision_0000", col.GetTypeName())
        for s in col.GetAppliedSchemas():
            q.AddAppliedSchema(s)
        for t in col.GetAttributes():
            if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom()).Set(t.Get())
        for r in col.GetRelationships():
            if r.HasAuthoredTargets():
                q.CreateRelationship(r.GetName()).SetTargets(r.GetTargets())
        for k, v in (col.GetCustomData() or {}).items():
            q.SetCustomDataByKey(k, v)
        c = xc.GetLocalToWorldTransform(col) * xc.GetLocalToWorldTransform(base).GetInverse()
        off = c.ExtractTranslation() - Gf.Vec3d(x0, y0, z)
        if off.GetLength() > 1e-4:
            raise RuntimeError(f"collar: {name} of {root}: the asset's ring is {off} from where it is expected")
        col.SetActive(False)
        # what is drawn: the asset's own mesh, in the body's frame
        faces = meshes = 0
        for p in list(Usd.PrimRange(vis)):
            if not p.IsA(UsdGeom.Mesh):
                continue
            src = UsdGeom.Mesh(p)
            M = xc.GetLocalToWorldTransform(p) * xc.GetLocalToWorldTransform(base).GetInverse()
            pts = [M.Transform(Gf.Vec3d(*[float(v) for v in a])) - Gf.Vec3d(x0, y0, z) for a in src.GetPointsAttr().Get()]
            dst = UsdGeom.Mesh.Define(stage, f"{body.GetPath()}/visual_{meshes}")
            V = Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in a]) for a in pts])
            dst.CreatePointsAttr(V)
            dst.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
            dst.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
            dst.CreateSubdivisionSchemeAttr("none")
            dst.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(V))
            mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            if mat:
                UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)
            faces += len(src.GetFaceVertexCountsAttr().Get())
            meshes += 1
        if not faces:
            raise RuntimeError(f"collar: {name} of {root}: no drawn mesh")
        vis.SetActive(False)
        # the joint: + = unscrewing (about -z of the asset)
        j = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/Physics/{name}_joint")
        j.CreateBody0Rel().SetTargets([base.GetPath()])
        j.CreateBody1Rel().SetTargets([body.GetPath()])
        j.CreateAxisAttr("Z")
        j.CreateLocalPos0Attr(Gf.Vec3f(x, y, z))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot0Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
        j.CreateLocalRot1Attr(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
        j.CreateLowerLimitAttr(0.0)
        j.CreateUpperLimitAttr(float(math.degrees(UPPER_RAD)))
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(0.0)
        d.CreateDampingAttr(DAMPING_NMS_PER_DEG)
        d.CreateMaxForceAttr(FRICTION_NM)
        d.CreateTargetVelocityAttr(0.0)
        got[name] = {"joint": joint(n), "drawn_faces": faces}
    if cluster():
        got["cluster"] = move_ports(stage, root)
    return got


def _shift(prim, new_xy, old_xy, scale=1.0):
    """A drawn Xform whose mesh is written in the base frame: its points about old_xy go to new_xy, scaled across the axis."""
    from pxr import Gf, UsdGeom

    ops = {o.GetOpName(): o for o in UsdGeom.Xformable(prim).GetOrderedXformOps()}
    if "xformOp:translate" not in ops or "xformOp:scale" not in ops:
        raise RuntimeError(f"collar: {prim.GetPath()}: no translate / scale to write")
    ops["xformOp:scale"].Set(Gf.Vec3f(scale, scale, 1.0))
    ops["xformOp:translate"].Set(Gf.Vec3d(new_xy[0] - scale * old_xy[0], new_xy[1] - scale * old_xy[1], 0.0))


def _proxy_to(prim, new_xy):
    """A collision proxy of the base (one xformOp:transform): its middle to new_xy, its height kept."""
    from pxr import Gf, UsdGeom

    op = next((o for o in UsdGeom.Xformable(prim).GetOrderedXformOps() if o.GetOpName() == "xformOp:transform"), None)
    if op is None:
        raise RuntimeError(f"collar: {prim.GetPath()}: no transform to write")
    m = Gf.Matrix4d(op.Get())
    t = m.ExtractTranslation()
    m.SetTranslateOnly(Gf.Vec3d(new_xy[0], new_xy[1], t[2]))
    op.Set(m)


def move_ports(stage, root) -> dict:
    """The cluster on the stage: each station's port block (drawn and collider, as a stem), its own joint and body (sample_N), the p0 cell.  A part
    that is not found raises."""
    from pxr import Gf, UsdGeom

    base, s, done, CL_ = f"{root}/Geometry/base_link", STEM_R_M / PORT_R_M, {}, places()

    def prim(path):
        q = stage.GetPrimAtPath(path)
        if not q.IsValid():
            raise RuntimeError(f"collar: cluster: no {path}")
        return q

    for n, new in CL_["port"].items():
        old = ROW["port"][n]
        _shift(prim(f"{base}/{IID}__analysis_port_{n}"), new, old, s)
        col = prim(f"{base}/urdf_collision_proxies/analysis_port_{n}__collision_0000")
        _proxy_to(col, new)
        col.GetAttribute("radius").Set(STEM_R_M)
        body = prim(f"{base}/sample_{n}")
        t = next(o for o in UsdGeom.Xformable(body).GetOrderedXformOps() if o.GetOpName() == "xformOp:translate")
        t.Set(Gf.Vec3d(new[0], new[1], float(t.Get()[2])))
        j = prim(f"{root}/Physics/sample_{n}_joint").GetAttribute("physics:localPos0")
        j.Set(Gf.Vec3f(new[0], new[1], float(j.Get()[2])))
        done[f"port_{n}"] = [round(v, 4) for v in new]
    for name in ("p0_port", "p0_tube"):
        _shift(prim(f"{base}/{IID}__{name}"), CL_["p0"], ROW["p0"])
        _proxy_to(prim(f"{base}/urdf_collision_proxies/{name}__collision_0000"), CL_["p0"])
    done["p0"] = list(CL_["p0"])
    return done


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1] and not stage.GetPrimAtPath(f"{root}/Physics/{joint(0)}").IsValid():      # (asked of the stage: it can be made anew)
                DONE[str(root)] = repair(stage, str(root))
                describe()
                from rua.host2 import collar_hold as CH

                CH.install()                                # 12-23: HOST2_AUTOSORB_HOLD=1: a tight collar keeps its tube (default 0: nothing)
                print(f"[host2] collar: {IID}: " + ", ".join(f"{k} on {v['joint']}" for k, v in DONE[str(root)].items() if k != "cluster")
                      + (f"; ports as a cluster {DONE[str(root)]['cluster']}" if "cluster" in DONE[str(root)] else ""), flush=True)
