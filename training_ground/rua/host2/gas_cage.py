"""The gate of a gas-store cage as the real one is: two hinged leaves.  Setting HOST2_GAS_CAGE=1; default 0 = the room as shipped.

Lab 5: the gas store (hydrogen cabinet, cylinder stands) stands behind a cage of mesh panels.  The room's builder (showcase_labs/l6/lab5/layout_lab5.py, CAGE:
"Axelent X-Guard Classic mesh panels 2200 mm high ..., double gate 1200 mm") drew the gate's two leaves as tubes without a body and closed the opening with two
fixed collision boxes (sv_gate_3_05, sv_gate_3_61): no joint, nobody gets in, the floor map has no way to the gas cabinet.

The real thing (Axelent X-Guard "double hinge door", axelent.com/products/machine-guarding/x-guard/doors/double-hinge-door: two leaves from the standard panel
range on the posts, "the door leaves can fully open", bail handle as its handle; X-Guard mesh panel: mesh 50 x 30 mm of 3 mm vertical and 2.5 mm horizontal
wires, panel uprights 30 x 20 x 1.25 mm, horizontals 25 x 15 x 1 mm):
  * each leaf hangs on its post and swings outward, into the lab's aisle, until it lies along the fence;
  * a leaf is pulled at its bail handle or pushed at its frame; nothing has to be turned or unlocked (the store's padlock is off during working hours).
Here, for each gate of GATES:
  * the two fixed boxes and the drawn tubes go; each leaf is one rigid body (frame tubes, mesh, bail handle: collision boxes and a drawn mesh of the same
    sizes) on a revolute joint about a vertical line 10 mm in front of its post's outer face, 0 (shut, in the fence line) .. 175 deg (along the fence);
  * mass 8 kg (computed from the tube and wire sizes above, steel 7850 kg/m3: 7.4 kg + handle and hinge halves); hinge friction 0.6 N m (an engineering
    estimate: a leaf stays where it is left and moves under about 1 N at its free edge), as a velocity drive with that torque limit;
  * NOT made: the snap lock between the leaves and the passive leaf's floor bolt (no force rule for a catch here): a shut leaf is held by the hinge friction only;
  * the task has no command for the gate (the lab's text world does not know it), so at the start the leaves stand as a person leaves them while working in
    the store: open, 170 deg, along the fence (COMMON4 "How to repair" 4 b);
  * the room's tables (room/tables.py Room): the gate's two boxes leave the collider list, the open leaves' boxes join it (floor map, planners), and the
    station of the unit behind the gate takes the lab's own nominal standing place in front of it (robot_stations.json nominal_xy; the table had stepped
    out to the aisle in front of the fence, 1.2 m away, because of the fixed gate).

Lab 5, second thing: the task opens "the door" of the hydrogen cabinet, which is its left leaf (the judge reads door_left_joint), and the hydrogen cylinder
(cyl_h2_1, seat G3) stands behind the right leaf, which no step opens: its regulator knob is 0.15 m behind the shut leaf's edge and 60 mm behind its plane.
A person puts the cylinder in use behind the leaf they open.  Here cyl_h2_1 and the capped spare beside it (cyl_h2ar_1, seat G2) change seats (SEATS): 0.30 m
along the cabinet, same cabinet, same restraint row; the cylinder is not piped (its hose goes to the reactor per charge), nothing else moves.

Lab 3 (same setting): the furnace's 10 L argon cylinder (cyl_ar_10l_tf1) stands at the wall behind the south end of the furnace bench, where its gas line comes
down (services gl_F1_mfc_in).  The only floor from which a person turns its valve is the 0.70 m nook between the gas cabinet and the bench end, and the room's
dresser parked the two-cylinder cart there (Dressing/truck_01, 0.67 x 0.62 m, 16 kg, a free body on its wheels): a person rolls it away, this lab has no command
for that.  Here it is parked where the lab has free floor nearest to the cylinder store it serves: at the west end of bench island A1, across the aisle from the
cylinder stands (every wall stretch of the room is taken or a door: measured), handle side to the bench end, 50 mm off it; the aisle keeps
1.85 m.  The cylinder's station stands in the nook, facing the bench end, the cylinder 0.58 m ahead and 0.28 m to the left (the room's table had put it at the
nearest free floor, 1.12 m from the cylinder).  Nothing else moves: the cylinder, its line, the task's items, amounts and grading are as before.
Everything in the room's frame, m.  No robot is named."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_GAS_CAGE"
OPEN_DEG, LIMIT_DEG = 170.0, 175.0
MASS_KG, HINGE_NM = 8.0, 0.6
X_C = -0.040                      # the leaf's middle plane in its own frame (x: out of the cage, y: from the hinge line along the shut leaf, z: up from the floor)
Y0, Y1 = 0.015, 0.570             # the leaf's hinge-side and free edges
Z0, Z1 = 0.100, 2.200             # floor clearance 100 mm, the fence's height
GATES = {
    "lab5": {
        "remove": ("sv_gate_3_05", "sv_gate_3_61"),                 # the fixed boxes (room colliders, /World/L6/Colliders)
        "drawn": ("/L6/Services/geo_safety_yellow",),               # what the room draws of the gate (the whole mesh is the gate's eight frame tubes)
        "look": "/L6/Services/Looks/safety_yellow",                 # RAL 1003, the builder's own material of the gate
        # leaf: (hinge line x, y; side: +1 = the shut leaf runs to +y, -1 = to -y).  Posts: y 2.99 .. 3.05 and 4.19 .. 4.25, outer face x 2.03
        "leaves": {"leaf_l": (2.040, 3.045, 1), "leaf_r": (2.040, 4.195, -1)},
        "out": (1.0, 0.0),                                          # the side the leaves swing to (the lab's aisle)
        "stations": ("gas_cabinet_flammable",),                     # stand at the table's nominal place, behind the gate
    },
}
# a thing parked in the only way to a cylinder: {lab: {"move": {layout item: (its prim under the room, new pose M as the layout writes it)}, "stand": {station: (xy, yaw)}}}
PARKED = {
    "lab3": {
        "move": {"truck_01": ("/L6/Dressing/truck_01", ((0.0, 1.0, 0.0, 2.6144), (-1.0, 0.0, 0.0, 3.30), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))},
        "stand": {"cylinder_wall_f1": ((0.375, 6.55), math.pi / 2)},
    },
}
# an instrument that stands too low for a hand (the Alicat MC bare on the bench: its keys 44 mm, its ports 9 mm above the bench top), on a stand by the two
# 8-32 UNC holes of its base (Alicat's manual: mounting in any position), and the room's DRAWN lines of the task's own gas path out (the task plugs them itself):
# {lab: unit (layout item = its prim under /L6/Instruments), dz, lines (collider name stems; the drawn tubes lie in them), stand boxes (lo, hi) in the room frame}.
# The stand: base plate 60 x 110 x 10, a 38.1 mm square column (80/20 15-series "1515" profile) 234 mm, top plate 30 x 95 x 6 with the two screws; the plates' sizes
# are ours (shop-made parts).  It belongs to the lab-3 group of this switch.
RAISED = {
    "lab3": {
        "unit": "alicat_mc_1slpm_rev6_01", "dz": 0.250, "lines": ("sv_gl_F1_mfc_in", "sv_gl_F1_mfc_tf1"), "look": "/L6/Services/Looks/stainless",
        "stand": (((0.8365, 6.9705, 0.900), (0.8965, 7.0805, 0.910)), ((0.84745, 7.00645, 0.910), (0.88555, 7.04455, 1.144)), ((0.8515, 6.9780, 1.144), (0.8815, 7.0730, 1.150))),
    },
}
# HOST2_ALICAT_FIX=1 (default 0; its other half: rua/host2/key_repairs.py): a real product under the Alicat in place of the shop-made stand: a laboratory jack,
# Atom Scientific 167-EA-003 "Lab Jack, Stainless Steel, Aluminium Top, 150mm x 150mm, Up to 25Kg" (atomscientific.com/product/
# lab-jack-stainless-steel-aluminium-top-150mm-x-150mm-up-to-25kg: top plate 150 x 150 mm anodised aluminium, frame stainless steel, closed height 60 mm, max
# height 275 mm, max load 25 kg, weight 1.4 kg), set to 250 mm: the instrument stands exactly where the stand held it.  From the product page: plate size,
# heights, materials.  Ours (the page has no drawing): plates 4 mm thick, two scissor stages of flat bars 16 x 3 mm that spread 70 mm at this height, a screw of
# 8 mm with a 30 mm knob.  Its front edge is 5 mm before the instrument's face, its side 1.5 mm clear of the bench grommet, the knob points along the bench.
STAND_ENV = "HOST2_ALICAT_FIX"
JACK = {"lab3": {"centre": (0.8105, 7.0505), "z0": 0.900, "plate_m": 0.150, "plate_t": 0.004, "spread_m": 0.070, "bar": (0.016, 0.003), "screw_m": 0.008, "knob": (0.030, 0.030)}}


def jack_on() -> bool:
    return os.environ.get(STAND_ENV, "0").strip() not in ("", "0")


def _bar(A, B, w, t) -> list:
    """A flat bar from A to B in a plane x = const, half width w, half thickness t: its 8 corners in _mesh's order."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = (B - A) / np.linalg.norm(B - A)
    n = np.array([0.0, -d[2], d[1]])
    return [tuple((P + (2 * i - 1) * np.array([t, 0.0, 0.0]) + (2 * k - 1) * w * n).tolist()) for i in (0, 1) for P in (A, B) for k in (0, 1)]


def jack_parts(lab: str, dz: float) -> dict:
    """The jack at height dz: {collision: boxes (lo, hi), drawn: boxes, bars: 8-corner bars (the scissor legs)}; room frame."""
    j = JACK[lab]
    (cx, cy), z0, a, t, s = j["centre"], j["z0"], j["plate_m"] / 2, j["plate_t"], j["spread_m"] / 2
    (bw, bt), r, (kd, kl) = j["bar"], j["screw_m"] / 2, j["knob"]
    z1 = z0 + dz
    zm = 0.5 * (z0 + z1)
    base, top = ((cx - a, cy - a, z0), (cx + a, cy + a, z0 + t)), ((cx - a, cy - a, z1 - t), (cx + a, cy + a, z1))
    xs = (cx - a + 0.010, cx + a - 0.010)                                                        # the two scissor planes
    sides = [((x - 0.004, cy - s - bw / 2, z0 + t), (x + 0.004, cy + s + bw / 2, z1 - t)) for x in xs]
    ye = cy + a + 0.010
    screw, knob = ((cx - r, cy - s, zm - r), (cx + r, ye, zm + r)), ((cx - kd / 2, ye, zm - kd / 2), (cx + kd / 2, ye + kl, zm + kd / 2))
    axles = [((xs[0], y - r, zm - r), (xs[1], y + r, zm + r)) for y in (cy - s, cy + s)]
    bars = [_bar((x + off, cy - sg * s, za), (x + off, cy + sg * s, zb), bw / 2, bt / 2)
            for x in xs for za, zb in ((z0 + t, zm), (zm, z1 - t)) for sg, off in ((1, -0.002), (-1, 0.002))]
    return {"collision": (base, top, sides[0], sides[1], ((cx - kd / 2, cy - s, zm - kd / 2), (cx + kd / 2, ye + kl, zm + kd / 2))),
            "drawn": [base, top, screw, knob] + axles, "bars": bars}


RAISED["lab3"]["jack"] = jack_parts("lab3", RAISED["lab3"]["dz"])


def _stand(k) -> tuple:
    """The collision boxes of what holds the raised instrument: the jack (HOST2_ALICAT_FIX) or the shop-made stand."""
    return tuple(k["jack"]["collision"]) if jack_on() and k.get("jack") else tuple(k["stand"])


LINE_PAD_M = 0.006                # a drawn tube and its fittings round its collider box (the boxes are 6 mm square round the tube's middle line)
# two cylinders of one cabinet that change seats: {lab: ((layout item, layout item), ...)}; their prims are /World/L6/Labware/<item>
SEATS = {"lab5": (("cyl_h2_1", "cyl_h2ar_1"),)}
STATE: dict = {}


def on(lab=None) -> bool:
    """The switch: 1 = every lab named in the tables above, 0 / unset = none (the labs exactly as they were), else the labs named (lab5 or lab3,lab5)."""
    v = os.environ.get(ENV, "0").strip()
    if v in ("", "0", "1") or lab is None:
        return v not in ("", "0")
    return str(lab if isinstance(lab, str) else (lab or {}).get("lab")) in [x.strip() for x in v.split(",")]


def gate_of(lab) -> dict | None:
    return GATES.get(str((lab or {}).get("lab"))) if on(lab) else None


def parked_of(lab) -> dict | None:
    return PARKED.get(str((lab or {}).get("lab"))) if on(lab) else None


def raised_of(lab) -> dict | None:
    return RAISED.get(str((lab or {}).get("lab"))) if on(lab) else None


def _line(k, name) -> bool:
    return any(str(name).startswith(s + "_s") for s in k["lines"])


def _raise(room) -> dict | None:
    """The raised instrument in the room's tables: its layout pose, the stage pose the room hands out (the build's copy is put there), the lines' colliders out, the stand in."""
    k = raised_of(room.lab)
    if k is None:
        return None
    it = room.items[k["unit"]]
    it["M_table"] = [list(r) for r in it["M"]]
    it["M"] = [list(r) for r in it["M"]]
    it["M"][2][3] = float(it["M"][2][3]) + k["dz"]
    out = [c["name"] for c in room.colliders if _line(k, c.get("name"))]
    like = next((c for c in room.colliders if _line(k, c.get("name"))), {})
    room.colliders = [c for c in room.colliders if not _line(k, c.get("name"))]
    lo = [min(b[0][i] for b in _stand(k)) for i in range(3)]
    hi = [max(b[1][i] for b in _stand(k)) for i in range(3)]
    room.colliders.append(dict(like, name="gas_cage_mfc_stand", lo=lo, hi=hi))
    orig, path = room.stage_poses, f"/World/L6/Instruments/{k['unit']}"

    def stage_poses(paths, _o=orig, _p=path, _dz=k["dz"]):
        res = _o(paths)
        if res.get(_p) is not None:
            (x, y, z), q = res[_p]
            res[_p] = ((x, y, z + _dz), q)
        return res
    room.stage_poses = stage_poses
    return {"unit": k["unit"], "dz": k["dz"], "lines_out": out}


def _seats(room) -> dict:
    """The seat swaps of the room in its tables: the layout items' places, and the stage poses the room hands out (tables.Room.stage_poses)."""
    done = {}
    for a, b in SEATS.get(str(room.lab.get("lab")), ()) if on(room.lab) else ():
        A, B = room.items[a], room.items[b]
        pa, pb = [float(A["M"][i][3]) for i in (0, 1)], [float(B["M"][i][3]) for i in (0, 1)]
        for it, q in ((A, pb), (B, pa)):
            it["M_table"] = [list(r) for r in it["M"]]
            it["M"] = [list(r) for r in it["M"]]
            it["M"][0][3], it["M"][1][3] = q
        done[a], done[b] = pb, pa
    if done:
        orig = room.stage_poses

        def stage_poses(paths, _o=orig, _d=dict(done)):
            out = _o(paths)
            for p, v in list(out.items()):
                n = str(p).rsplit("/", 1)[-1]
                if v is not None and n in _d and str(p) == f"/World/L6/Labware/{n}":
                    out[p] = ((_d[n][0], _d[n][1], v[0][2]), v[1])
            return out
        room.stage_poses = stage_poses
    return done


# ---------------------------------------------------------------------------------------------------------------- the leaf, in its own frame
def boxes(side: int) -> dict:
    """{part: [(lo, hi)]} of one leaf in its own frame (shut = the room's axes at the hinge line on the floor); side mirrors y."""
    def b(x0, x1, y0, y1, z0, z1):
        ya, yb = sorted((side * y0, side * y1))
        return (np.array([x0, ya, z0]), np.array([x1, yb, z1]))

    zc = 1.05                                                       # the bail handle's middle height
    return {
        "stiles": [b(X_C - 0.015, X_C + 0.015, Y0, Y0 + 0.020, Z0, Z1), b(X_C - 0.015, X_C + 0.015, Y1 - 0.020, Y1, Z0, Z1)],          # uprights 30 x 20 mm
        "rails": [b(X_C - 0.0125, X_C + 0.0125, Y0 + 0.020, Y1 - 0.020, Z0, Z0 + 0.015), b(X_C - 0.0125, X_C + 0.0125, Y0 + 0.020, Y1 - 0.020, Z1 - 0.015, Z1)],   # 25 x 15 mm
        "mesh": [b(X_C - 0.00275, X_C + 0.00275, Y0 + 0.020, Y1 - 0.020, Z0 + 0.015, Z1 - 0.015)],                                # 3 mm on 2.5 mm wires, welded crosswise
        "handle": [b(X_C + 0.015, X_C + 0.061, Y1 - 0.016, Y1 - 0.004, zc - 0.075, zc - 0.063), b(X_C + 0.015, X_C + 0.061, Y1 - 0.016, Y1 - 0.004, zc + 0.063, zc + 0.075),
                   b(X_C + 0.049, X_C + 0.061, Y1 - 0.016, Y1 - 0.004, zc - 0.063, zc + 0.063)],                                  # bail handle: 150 mm, 12 mm bar, 34 mm of room behind it
    }


def wires(side: int) -> list:
    """The drawn mesh's wires as boxes: 3 mm vertical wires 51.5 mm apart (50 nominal), 2.5 mm horizontal wires 30 mm apart; and three hinge knuckles on the line."""
    out, ya, yb = [], Y0 + 0.020, Y1 - 0.020
    n = int(round((yb - ya) / 0.050))
    for k in range(1, n):
        y = side * (ya + (yb - ya) * k / n)
        out.append((np.array([X_C - 0.003, y - 0.0015, Z0 + 0.015]), np.array([X_C, y + 0.0015, Z1 - 0.015])))
    m = int(round((Z1 - Z0 - 0.030) / 0.030))
    for k in range(1, m):
        z = Z0 + 0.015 + (Z1 - Z0 - 0.030) * k / m
        out.append((np.array([X_C, min(side * ya, side * yb), z - 0.00125]), np.array([X_C + 0.0025, max(side * ya, side * yb), z + 0.00125])))
    for z in (0.35, 1.15, 1.95):
        out.append((np.array([-0.008, -0.008, z - 0.04]), np.array([0.008, 0.008, z + 0.04])))
        out.append((np.array([X_C, min(-0.004, side * (Y0 + 0.004)), z - 0.03]), np.array([0.0, max(0.004, side * (Y0 + 0.004)), z + 0.03])))       # the hinge's strap to the stile
    return out


def angle(side: int, deg: float) -> float:
    """The leaf's turn about +z (rad) at an opening of deg: a leaf that runs to +y swings out (+x) clockwise."""
    return -side * math.radians(deg)


def outline(gate, name, deg=OPEN_DEG):
    """(lo, hi) of a leaf's box in the room at an opening of deg (its frame, mesh and handle)."""
    ax, ay, side = gate["leaves"][name]
    a = angle(side, deg)
    c, s = math.cos(a), math.sin(a)
    P = []
    for lo, hi in (b for part in boxes(side).values() for b in part):
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                P.append((ax + c * x - s * y, ay + s * x + c * y))
    P = np.array(P)
    return np.array([P[:, 0].min(), P[:, 1].min(), Z0]), np.array([P[:, 0].max(), P[:, 1].max(), Z1])


# ---------------------------------------------------------------------------------------------------------------- the room's tables
def room_tables(room) -> dict | None:
    """Called at the end of tables.Room.__init__: the collider list and the stations with the gate as it stands at the start."""
    seats = _seats(room)
    k = parked_of(room.lab)
    if k is not None:
        for n, (_prim, M) in k["move"].items():
            room.items[n]["M_table"] = room.items[n]["M"]
            room.items[n]["M"] = [list(r) for r in M]
        for s, (xy, yaw) in k["stand"].items():
            room.stations[s] = dict(room.stations[s], xy=list(xy), yaw=float(yaw), xy_table=list(room.stations[s]["xy"]), how="gas_cage.py PARKED: stand")
        return {"moved": sorted(k["move"]), "stations": {s: list(v[0]) for s, v in k["stand"].items()}, "raised": _raise(room)}
    g = gate_of(room.lab)
    if g is None:
        return None
    old = [c for c in room.colliders if c.get("name") in g["remove"]]
    room.colliders = [c for c in room.colliders if c.get("name") not in g["remove"]]
    for n in g["leaves"]:
        lo, hi = outline(g, n)
        room.colliders.append(dict(old[0] if old else {}, name=f"gas_cage_{n}", lo=[round(float(v), 4) for v in lo], hi=[round(float(v), 4) for v in hi]))
    moved = {}
    for s in g["stations"]:
        st = room.stations.get(s)
        if st and st.get("nominal_xy") and "stand" not in (st.get("how") or ""):
            room.stations[s] = dict(st, xy=list(st["nominal_xy"]), xy_table=list(st["xy"]), how="nominal (gas_cage.py: the cage's gate stands open)")
            moved[s] = room.stations[s]["xy"]
    return {"removed": [c["name"] for c in old], "stations": moved, "seats": seats}


# ---------------------------------------------------------------------------------------------------------------- on the stage
def _mesh(stage, path, bxs, look, colour=(0.93, 0.70, 0.04), bars=()):
    from pxr import Gf, UsdGeom, UsdShade, Vt

    pts, cnt, idx = [], [], []
    F = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    for lo, hi in bxs:
        o = len(pts)
        pts += [Gf.Vec3f(float((lo, hi)[i][0]), float((lo, hi)[j][1]), float((lo, hi)[k][2])) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        for f in F:
            cnt.append(4)
            idx += [o + v for v in f]
    for b in bars:                                                                               # 8 corners each, in the boxes' corner order
        o = len(pts)
        pts += [Gf.Vec3f(*[float(c) for c in v]) for v in b]
        for f in F:
            cnt.append(4)
            idx += [o + v for v in f]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(pts)))
    m.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*colour)]))
    lk = stage.GetPrimAtPath(look)
    if lk and lk.IsValid():
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(UsdShade.Material(lk))
    return m.GetPrim()


def _box_prim(stage, path, lo, hi):
    from pxr import Gf, UsdGeom, UsdPhysics

    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    c.CreatePurposeAttr("guide")
    c.CreateVisibilityAttr("invisible")
    d, m = np.asarray(hi, float) - np.asarray(lo, float), 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
    c.AddTransformOp().Set(Gf.Matrix4d(float(d[0]), 0, 0, 0, 0, float(d[1]), 0, 0, 0, 0, float(d[2]), 0, float(m[0]), float(m[1]), float(m[2]), 1))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def _raise_stage(stage, root: str, k) -> dict:
    """The raised instrument on the stage: the lines' collider boxes off, the drawn tubes that lie in them cut out of the room's service meshes, the room's own copy
    of the instrument (when the build hosts none) up, the stand (fixed boxes and their picture) under it."""
    from pxr import Gf, Usd, UsdGeom, Vt

    cols = [p for p in stage.GetPrimAtPath(f"{root}/L6/Colliders").GetChildren() if _line(k, p.GetName())]
    if not cols:
        raise RuntimeError(f"gas cage: no collider of the lines {k['lines']} under {root}")
    xc, bc = UsdGeom.XformCache(), UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
    bx = []
    for p in cols:
        r = bc.ComputeWorldBound(p).ComputeAlignedRange()
        bx.append((np.array(r.GetMin(), float) - LINE_PAD_M, np.array(r.GetMax(), float) + LINE_PAD_M))
        p.SetActive(False)
    cut = {}
    for m in stage.GetPrimAtPath(f"{root}/L6/Services").GetChildren():
        if not m.IsA(UsdGeom.Mesh) or not m.IsActive():
            continue
        g = UsdGeom.Mesh(m)
        pts = g.GetPointsAttr().Get()
        if not pts:
            continue
        M = np.array(xc.GetLocalToWorldTransform(m), float)
        P = np.asarray(pts, float) @ M[:3, :3] + M[3, :3]
        inside = np.zeros(len(P), bool)
        for lo, hi in bx:
            inside |= np.all((P >= lo) & (P <= hi), axis=1)
        if not inside.any():
            continue
        cnt, idx = np.asarray(g.GetFaceVertexCountsAttr().Get(), int), np.asarray(g.GetFaceVertexIndicesAttr().Get(), int)
        ends = np.cumsum(cnt)
        keep = np.array([not inside[idx[e - c:e]].all() for c, e in zip(cnt, ends)], bool)
        if keep.all():
            continue
        g.GetFaceVertexCountsAttr().Set(Vt.IntArray([int(c) for c in cnt[keep]]))
        g.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for c, e, kp in zip(cnt, ends, keep) if kp for i in idx[e - c:e]]))
        cut[m.GetName()] = int((~keep).sum())
    own = stage.GetPrimAtPath(f"{root}/L6/Instruments/{k['unit']}")
    lifted = False
    if own and own.IsValid() and own.IsActive():
        ops = UsdGeom.Xformable(own).GetOrderedXformOps()
        if len(ops) == 1 and ops[0].GetOpName() == "xformOp:transform":
            A = Gf.Matrix4d(ops[0].Get())
            A.SetTranslateOnly(A.ExtractTranslation() + Gf.Vec3d(0.0, 0.0, k["dz"]))
            ops[0].Set(A)
            lifted = True
    top = f"{root}/GasCage"
    UsdGeom.Xform.Define(stage, top)
    UsdGeom.Xform.Define(stage, f"{top}/mfc_stand")
    jk = k.get("jack") if jack_on() else None
    for i, (lo, hi) in enumerate(_stand(k)):
        _box_prim(stage, f"{top}/mfc_stand/part__collision_{i}", lo, hi)
    _mesh(stage, f"{top}/mfc_stand/drawn", [(np.array(lo, float), np.array(hi, float)) for lo, hi in (jk["drawn"] if jk else k["stand"])], root + k["look"],
          colour=(0.75, 0.76, 0.78), bars=(jk["bars"] if jk else ()))
    return dict({"unit": k["unit"], "dz": k["dz"], "colliders_off": len(cols), "faces_cut": cut, "own_copy_lifted": lifted, "stand_boxes": len(_stand(k))},
                **({"stand": "jack"} if jk else {}))


def build(stage, root: str, lab=None) -> dict | None:
    """The gate's leaves on the live stage, before the physics starts.  root = the room's prim in the env.  -> what was made, None without a gate."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    if lab is None:
        from rua.host2 import room as _ROOM

        lab = _ROOM.active()
    k = parked_of(lab)
    if k is not None and root:
        done = {}
        for n, (prim, M) in k["move"].items():
            p = stage.GetPrimAtPath(root + prim)
            ops = UsdGeom.Xformable(p).GetOrderedXformOps() if p and p.IsValid() else []
            if len(ops) != 1 or ops[0].GetOpName() != "xformOp:transform":
                raise RuntimeError(f"gas cage: {root + prim}: not one transform op ({[o.GetOpName() for o in ops]})")
            A = np.array(M, float).T                                  # the layout writes columns, USD rows
            ops[0].Set(Gf.Matrix4d(*[float(v) for v in A.reshape(-1)]))
            done[n] = [round(float(v), 4) for v in np.array(M, float)[:3, 3]]
        r = raised_of(lab)
        STATE[root] = {"parked": lab.get("lab"), "moved_to": done, "raised": None if r is None or stage.GetPrimAtPath(f"{root}/GasCage/mfc_stand").IsValid() else _raise_stage(stage, root, r)}
        print(f"[host2] gas cage: {STATE[root]}", flush=True)
        return STATE[root]
    g = gate_of(lab)
    if g is None or not root:
        return None
    top = f"{root}/GasCage"                                         # beside /L6, not under it: the room's own runtime rules count its own bodies only
    if stage.GetPrimAtPath(top).IsValid():
        return STATE.get(root)
    off, missing = [], []
    for n in g["remove"]:
        p = stage.GetPrimAtPath(f"{root}/L6/Colliders/{n}")
        (off if p and p.IsValid() else missing).append(n)
        if p and p.IsValid():
            p.SetActive(False)
    for d in g["drawn"]:
        p = stage.GetPrimAtPath(root + d)
        (off if p and p.IsValid() else missing).append(d)
        if p and p.IsValid():
            p.SetActive(False)
    if missing:
        raise RuntimeError(f"gas cage: not found under {root}: {missing}")
    UsdGeom.Xform.Define(stage, top)
    W = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root))          # the room in the world (the hinge's world side)
    made = {}
    for name, (ax, ay, side) in g["leaves"].items():
        a = angle(side, OPEN_DEG)
        leaf = UsdGeom.Xform.Define(stage, f"{top}/{name}")
        leaf.AddTranslateOp().Set(Gf.Vec3d(ax, ay, 0.0))
        leaf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)))
        lp = leaf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(lp)
        UsdPhysics.MassAPI.Apply(lp).CreateMassAttr(MASS_KG)
        lp.CreateAttribute("physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool).Set(False)
        bx = boxes(side)
        n = 0
        for part, bl in bx.items():
            for i, (lo, hi) in enumerate(bl):
                c = UsdGeom.Cube.Define(stage, f"{top}/{name}/{part}__collision_{i}")
                c.CreateSizeAttr(1.0)
                c.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
                c.CreatePurposeAttr("guide")
                c.CreateVisibilityAttr("invisible")
                d, m = hi - lo, 0.5 * (lo + hi)
                c.AddTransformOp().Set(Gf.Matrix4d(float(d[0]), 0, 0, 0, 0, float(d[1]), 0, 0, 0, 0, float(d[2]), 0, float(m[0]), float(m[1]), float(m[2]), 1))
                UsdPhysics.CollisionAPI.Apply(c.GetPrim())
                n += 1
        drawn = bx["stiles"] + bx["rails"] + bx["handle"] + wires(side)
        _mesh(stage, f"{top}/{name}/drawn", drawn, root + g["look"])
        j = UsdPhysics.RevoluteJoint.Define(stage, f"{top}/hinge_{name}")
        j.CreateBody1Rel().SetTargets([lp.GetPath()])
        j.CreateAxisAttr("Z")
        p0 = W.Transform(Gf.Vec3d(ax, ay, 0.0))
        q0 = W.ExtractRotationQuat()
        j.CreateLocalPos0Attr(Gf.Vec3f(float(p0[0]), float(p0[1]), float(p0[2])))
        j.CreateLocalRot0Attr(Gf.Quatf(float(q0.GetReal()), *[float(v) for v in q0.GetImaginary()]))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        lim = sorted((0.0, math.degrees(angle(side, LIMIT_DEG))))
        j.CreateLowerLimitAttr(lim[0])
        j.CreateUpperLimitAttr(lim[1])
        dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")                    # hinge friction: a velocity drive to rest, torque limit HINGE_NM
        dr.CreateTypeAttr("force")
        dr.CreateStiffnessAttr(0.0)
        dr.CreateDampingAttr(1.0)
        dr.CreateTargetVelocityAttr(0.0)
        dr.CreateMaxForceAttr(HINGE_NM)
        made[name] = {"collision_boxes": n, "drawn_boxes": len(drawn), "open_deg": OPEN_DEG, "limits_deg": lim, "hinge_xy": (ax, ay)}
    STATE[root] = {"gate": lab.get("lab"), "off": off, "leaves": made, "mass_kg": MASS_KG, "hinge_friction_nm": HINGE_NM}
    print(f"[host2] gas cage: {STATE[root]}", flush=True)
    return STATE[root]


def leaf_angles(stage, root: str) -> dict:
    """{leaf: opening in deg} read from the stage's prims (a check's read-out)."""
    from pxr import UsdGeom

    out, xc = {}, UsdGeom.XformCache()
    Wi = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(root)).GetInverse()
    for g in GATES.values():
        for name, (_ax, _ay, side) in g["leaves"].items():
            p = stage.GetPrimAtPath(f"{root}/GasCage/{name}")
            if p and p.IsValid():
                M = xc.GetLocalToWorldTransform(p) * Wi
                out[name] = round(-side * math.degrees(math.atan2(M[0][1], M[0][0])), 2)
    return out
