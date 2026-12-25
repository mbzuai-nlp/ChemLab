"""Three instrument lids made as the real ones are, as the lab is built (12-22; what a person can do and the lab
forbids is a fault of the lab).  One setting each, default 0 = the asset as shipped.

HOST2_FTIR_LID=1    jasco_ftir4700, the sample compartment lid.  The asset's lid is a flat plate that lies flush between the housing's side blocks and
    on the compartment's front wall; its "handle" is a block inside the plate's own thickness: no finger gets hold of it.  The real lid is an L: its
    top runs over the front edge and down the front as a band, and under the band's middle the front wall has a finger scoop (photograph of the
    FT/IR-4600 / 4700 on page 1 of the maker's brochure LFT1309, "FT/IR-4000/6000 Series"; the saved operating manual only says "open the sample
    chamber lid").  No drawing with sizes is saved: the sizes below are ESTIMATES, scaled from that photograph by the asset's compartment width
    (228 mm): band 33 mm high, scoop 70 mm wide and 35 mm high; its depth (18 mm) is a guess.
    Here: the lid's handle box becomes the band (227 x 21 x 33 mm, where the top of the front wall was), the front wall ends under it, and the
    scoop is taken out of the wall below its middle.  Hinge and stops stay.
    Weight: the build's own tables give the lid 1.35 kg (phys1214_partmass: every drawn face of the link taken as a 3 mm plastic wall,
    0.43 m2, "assumed") and a holding friction of 1.25 x that weight's torque (phys1214_gravity: 2.67 N m, "assumed"): 13 N at the band for a
    hand.  No maker's number for the lid's weight or its hinge is saved or was found.  The lid's outside is 0.22 m2 (232 x 357 x 50 mm), the
    table counts its faces about twice: ESTIMATE 0.60 kg (3 mm ABS shell open below 0.45 kg, liner and band 0.10 kg, fittings 0.05 kg).  Here:
    that mass in both tables of this process, everything else of the rows by the same ratio (the build's rule unchanged: the smallest friction
    that holds the lid anywhere with a quarter to spare): 0.95 N m of weight, 1.19 N m of friction, about 6 N at the band.
HOST2_DR6000_LID=1  hach_dr6000, the cell compartment cover.  The asset hinges it at the back; the real cover SLIDES back under the rear deck, pushed
    at the raised rib near its front edge (user manual DOC022.53.90367: Figure 1 item 2 the shut cover with its rib, Figure 3 the open compartment:
    the cover stands pushed back, its rib at the opening's far side; "Open the cell compartment").  Here: the joint (name kept: lid_hinge) slides
    along the cover's own slope, 0 .. 0.150 m (ESTIMATE: the cell slot is free by 21 mm and the cover ends 17 mm inside the housing's back; in
    Figure 3 only the strip with the rib still shows, under the rear deck's edge), and the text world's angle (0 .. pi/2, lid.set_angle) is that
    travel: joint = angle * 0.150 / (pi/2), in the build's mirror row and in the hand's verb.  The pushed-back cover lies in a pocket UNDER the rear
    deck: the deck is hollow there in three steps that follow the cover's slope (2 mm of air over it, 6 to 15 mm of deck above), the rear
    wall's top is notched for the cover's end, and the two hinge blocks with their barrels (the asset's hinge hardware, in the cover's way) are gone.
HOST2_TURBISCAN_LID=1  microtrac_turbiscanlab, the measuring well's cover.  The asset's "lid" is the screw cap of its built-in sample vial (it rides on
    the vial, lifts 30 mm; 13 mm knob); the build switches the built-in vial off because the lab has vials of its own, and the cap goes with it: the
    text world's lid is a joint with nothing on it, neither drawn nor solid.  And a cover that lifts 30 mm straight up would stand over the well
    while the vial has to go in.  The real one (maker's data sheet "TURBISCAN LAB Stabilitaetsanalysator", pictures on pages 1 and 2): a flat black
    top plate with the round well, the cover a flat shutter moved sideways by an upright knurled knob; with the well open the knob stands at the
    well's left rim, and at its right rim the plate has a short slot.  No drawing with sizes is saved: ESTIMATES from those pictures (body width as
    the asset's 0.26 m): knob 16 mm across and 20 mm high, way 70 mm (the asset's well is 54 mm across; the open cover's knob then stands 8 mm clear of a finger beside the vial).  How the shutter is guided inside
    the plate does not show: here it lies ON the plate (3 mm thick, 62 mm across), the knob near its right edge.
    Here: the cap's top disc becomes the cover and its knob the real knob (both drawn and solid again), the vial's cap ring, seal, label and barcode
    stay off; the joint (name kept: lid_joint) is carried by the housing, not by the vial lift, and slides 0 .. 0.070 m to the left; the text
    world's lift (0 .. 0.03 m, lid.set) is that travel: joint = lift * 0.070 / 0.03, in the build's mirror row and in the hand's verb.

The collision boxes, what is drawn and the parsed description (gestures._urdf: the step's facts, the judge's grip, the reward) change together.  Written
before the physics starts; no file of the build or of the asset library changes.  Everything is given in the frame of the part it belongs to, m."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.host2 import turbiscan_mouth as TM      # HOST2_TURBISCAN_MOUTH, default 0: the well's mouth as wide as in the maker's picture
from rua.host2.door_repairs import _box_in, _put, cut_rows, left_over

ENVS = {"jasco_ftir4700": "HOST2_FTIR_LID", "hach_dr6000": "HOST2_DR6000_LID", "microtrac_turbiscanlab": "HOST2_TURBISCAN_LID"}
TRAVEL = 0.150                       # hach_dr6000: the cover's way, m
TRAVEL_WIDE = 0.165                  # the same with HOST2_DR6000_WIDE=1
WIDE_WORD = "hach_dr6000:wide"       # .. in setting(): the driver expands the task with the simulator's own way
TRAVEL_FAR, SHORTER = 0.176, 0.013   # HOST2_DR6000_WIDE=2: the way, and how much shorter the cover is at its rear end, m
FAR_WORD = "hach_dr6000:far"
WELL_WAY = 0.070                     # microtrac_turbiscanlab: the cover's way, m
SLOPE = 0.085                        # hach_dr6000: the cover's plate rises that much to the back (the asset's own rpy), rad
REPAIRS = {
    "jasco_ftir4700": {
        # the lid's hold: (link, the prim of the lid's frame, centre, size) of the box that link becomes
        "hold": ("lid_handle", "Geometry/base_link/joint_sample_lid_link", (0.0, -0.359, -0.04425), (0.227, 0.021, 0.0335)),
        # (link, the prim of its frame, lo, hi of what is taken out): the wall's top where the band is now, then the scoop
        "cuts": (("sample_chamber", "Geometry/base_link", (-0.115, -0.3105, 0.219), (0.115, -0.2875, 0.252)),
                 ("sample_chamber", "Geometry/base_link", (-0.035, -0.3150, 0.184), (0.035, -0.2915, 0.2195))),
        # joint: (its link in the build's tables, the link's mass in kg)
        "weight": {"joint_sample_lid": ("/Geometry/base_link/joint_sample_lid_link", 0.60)},
    },
    "hach_dr6000": {
        # joint: (its child link, the way's direction in the joint's frame, travel)
        "slide": {"lid_hinge": ("lid_hinge_link", (0.0, math.cos(SLOPE), math.sin(SLOPE)), TRAVEL)},
        # the text world's value of it -> the joint: (runtime capability, factor)
        "scale": {"lid_hinge": ("lid.set_angle", TRAVEL / (math.pi / 2))},
        # the pocket of the pushed-back cover: the rear deck in three steps along the cover's slope, then the rear wall's top
        "cuts": (("top_panel", "Geometry/base_link", (-0.215, 0.049, 0.176), (0.005, 0.105, 0.1916)),
                 ("top_panel", "Geometry/base_link", (-0.215, 0.105, 0.176), (0.005, 0.160, 0.1963)),
                 ("top_panel", "Geometry/base_link", (-0.215, 0.160, 0.176), (0.005, 0.2155, 0.2010)),
                 ("chassis", "Geometry/base_link", (-0.215, 0.193, 0.179), (0.005, 0.2155, 0.191))),
        "gone": ("lid_hardware",),           # the hinge that is no hinge any more
    },
    "microtrac_turbiscanlab": {
        # parts of the moving link that the build has switched off, on again as (centre, radius, height) in the link's frame; "gone": its other parts
        "cover": {"at": "Geometry/base_link/sample_cell/lid", "parts": {"lid_top": ((0.0, 0.0, 0.012), 0.031, 0.003), "lid_grip": ((0.022, 0.0, 0.0235), 0.008, 0.020)},
                  "gone": ("lid", "cap_seal", "lid_label_face", "lid_label", "barcode")},
        # joint: (its child link, the joint whose first body carries it now, that body's link, the joint's place on it)
        "base": {"lid_joint": ("lid", "sample_cell_joint", "housing", (0.0, -0.008, 0.2295))},
        "slide": {"lid_joint": ("lid", (-1.0, 0.0, 0.0), WELL_WAY)},
        "scale": {"lid_joint": ("lid.set", WELL_WAY / 0.03)},
    },
}
# HOST2_DR6000_WIDE=1 (default 0; only with HOST2_DR6000_LID=1): the cover goes back 0.165 m instead of 0.150.  Pushed back 0.150 its front edge stands 22 mm behind
# the middle of the cell; in Figure 3 of the user manual it stands 62 to 69 mm behind the middle of the cell adapter (measured in the picture, scaled by the opening's width).
# Placing the cuvette, the index finger met that edge on the way down: of 18 tries (run3 + run4) 0 let it go in the cell.  With the hand as it holds a cuvette (28 to 38 mm over its
# foot, pitch 15) the foot comes down to 30 to 45 mm over its seat at 0.150, 9 to 30 at 0.158, 0 to 6 at 0.165 (offline, the hand against the room's own shapes).
# 0.165 is what the asset's housing takes: the cover then ends 2 mm inside the housing's back, in a notch through the rear wall's top.
WIDER = {
    "slide": {"lid_hinge": ("lid_hinge_link", (0.0, math.cos(SLOPE), math.sin(SLOPE)), TRAVEL_WIDE)},
    "scale": {"lid_hinge": ("lid.set_angle", TRAVEL_WIDE / (math.pi / 2))},
    "cuts": REPAIRS["hach_dr6000"]["cuts"][:2] + (("top_panel", "Geometry/base_link", (-0.215, 0.160, 0.176), (0.005, 0.2310, 0.2025)),
                                                  ("chassis", "Geometry/base_link", (-0.215, 0.193, 0.179), (0.005, 0.2310, 0.2025))),
}
# HOST2_DR6000_WIDE=2: 0.176 m.  run5, rounds 1 to 8: 1 of 7 cuvettes put into the cell; in 5 of 7 the root of the index finger met the edge of the pushed-back cover at 0.165 m
# (x 0.634, 36 mm behind the cell's middle) with the foot 20 to 30 mm over its seat, where the check had called the hand clear (it lets 4 mm of overlap pass).  The housing takes no more
# than 0.165 m of the cover as long as the asset draws it; shut, it reaches 15 mm under the rear deck.  13 mm shorter there it still ends 2 mm under the deck, and goes back
# 11 mm further: the edge 47 mm behind the cell's middle, still nearer than in Figure 3 (62 to 69).  The cuts are those of 1: the rear end stands where it stood.
FARTHER = dict(WIDER, slide={"lid_hinge": ("lid_hinge_link", (0.0, math.cos(SLOPE), math.sin(SLOPE)), TRAVEL_FAR)}, scale={"lid_hinge": ("lid.set_angle", TRAVEL_FAR / (math.pi / 2))},
               short={"sample_lid": ("Geometry/base_link/lid_hinge_link", (0.0, math.cos(SLOPE), math.sin(SLOPE)), -SHORTER)})      # part: (frame, along, where it ends now; it ended at 0)
WEIGHT_ROWS = ("load", "friction", "dynamic", "damping", "joint_inertia", "hand_at_edge_N", "torque_at_lower", "torque_at_upper")
DONE: dict = {}                      # prim path of the asset -> what was written


def on(iid=None, value=None) -> bool:
    """One instrument's setting; without a name: any of them.  value: what the simulator of this run was started with (its /rua/health
    "lids", see setting()); None = this process's own settings."""
    if iid is None:
        return any(on(k, value) for k in ENVS)
    if value is not None:
        return str(iid) in str(value).split(",")
    return os.environ.get(ENVS.get(str(iid), ""), "0") == "1"


def wide(value=None) -> bool:
    """HOST2_DR6000_WIDE: the photometer's cover has the longer way.  value: as in on()."""
    if value is not None:
        return WIDE_WORD in str(value).split(",")
    return on("hach_dr6000") and os.environ.get("HOST2_DR6000_WIDE", "0") == "1"


def far(value=None) -> bool:
    """HOST2_DR6000_WIDE=2: the longest way, with the shorter cover.  value: as in on()."""
    if value is not None:
        return FAR_WORD in str(value).split(",")
    return on("hach_dr6000") and os.environ.get("HOST2_DR6000_WIDE", "0") == "2"


def repair_of(iid, value=None) -> dict:
    """An instrument's changes as this run has them."""
    if iid == TM.IID and TM.on(value):
        r = REPAIRS[iid]
        return dict(r, cover=dict(r["cover"], parts=TM.COVER), slide={"lid_joint": ("lid", (-1.0, 0.0, 0.0), TM.WAY)}, scale={"lid_joint": ("lid.set", TM.WAY / 0.03)}, mouth=True)
    if iid == "hach_dr6000" and far(value):
        return dict(REPAIRS[iid], **FARTHER)
    return dict(REPAIRS[iid], **WIDER) if iid == "hach_dr6000" and wide(value) else REPAIRS[iid]


def setting() -> str:
    """The lids that are on in this process, as the simulator tells its driver (the driver expands the task the same way)."""
    return ",".join(sorted([k for k in ENVS if on(k)] + ([WIDE_WORD] if wide() else [FAR_WORD] if far() else []) + ([TM.WORD] if TM.on() else [])))


# ---------------------------------------------------------------- what the other layers read
def hand_parts(table, value=None) -> dict:
    """The rows of labtask/expand.HAND_PARTS a repair changes (the part slides now, by the text world's value times a factor); {} when off."""
    out = {}
    for iid in REPAIRS:
        for joint, (cap, k) in (repair_of(iid, value).get("scale") or {}).items():
            if on(iid, value) and (iid, cap) in table:
                row = dict(table[(iid, cap)], kind="slide", scale=k)
                if "open" in row["goal"]:                                     # a yes / no argument: its two ends are joint values
                    row["goal"] = dict(row["goal"], open=row["goal"]["open"] * k, shut=row["goal"]["shut"] * k)
                out[(iid, cap)] = row
    return out


def index() -> dict:
    """The build's mirror rows of this process (runtime value <-> joint), before a scene is planned: {instrument: {joint: factor}}."""
    from matterix.managers.semantics.primitive_semantics.chemsim import joint_coupling as JC

    out = {}
    for iid in REPAIRS:
        for joint, (_cap, k) in (repair_of(iid).get("scale") or {}).items():
            for row in JC.BRIDGE_JOINT_TEMPLATES.get(f"instrument.{iid}", []) if on(iid) else []:
                if row.get("joint") == joint:
                    row["scale"] = k
                    out.setdefault(iid, {})[joint] = round(k, 6)
    for iid, rows in weigh().items():                       # and a lid's own weight, in the build's table of parts held by friction
        out.setdefault(iid, {}).update({f"{joint} weight": v for joint, v in rows.items()})
    return out


def weigh() -> dict:
    """A lid's own weight in the build's two tables of this process (phys1214_partmass: mass, inertia; phys1214_gravity: the friction that holds
    it), before a scene is planned: the new mass, and every number that follows from the mass by the same ratio.  The rows' rules stay the build's.
    -> {instrument: {joint: the rows' new numbers}}."""
    from matterix_tasks.chemlab_embodied import phys1214_gravity as PG
    from matterix_tasks.chemlab_embodied import phys1214_partmass as PM

    out = {}
    for iid, r in REPAIRS.items():
        for joint, (link, mass) in (r.get("weight") or {}).items() if on(iid) else ():
            row = PG.table().get(f"instrument.{iid}", {}).get("joints", {}).get(joint)
            part = PM.table().get(f"instrument.{iid}", {}).get("links", {}).get(link)
            if row is None or part is None or row.get("element") != "friction":
                raise RuntimeError(f"lid repair: {iid} {joint}: no friction row / no mass row in the build's tables")
            if "host2_lid_holds" not in row:
                k = float(mass) / float(part["mass_kg"])
                row["host2_lid_holds"] = {"mass_kg": part["mass_kg"], **{f: row.get(f) for f in WEIGHT_ROWS}}
                for f in WEIGHT_ROWS:
                    if isinstance(row.get(f), (int, float)):
                        row[f] = round(float(row[f]) * k, 5)
                row["mass_kg"] = float(mass)
                part.update(mass_kg=float(mass), inertia_diag=[round(float(v) * k, 8) for v in part["inertia_diag"]])
            out.setdefault(iid, {})[joint] = {"mass_kg": part["mass_kg"], **{f: row[f] for f in ("load", "friction", "damping", "joint_inertia", "hand_at_edge_N")}}
    return out


def describe(iid) -> bool:
    """The repair in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    if links is None:
        return False
    r = repair_of(iid)
    if r.get("mouth"):
        TM.describe(links)
    if "hold" in r:
        link, _at, c, size = r["hold"]
        links[link] = [(tuple(c), (0.0, 0.0, 0.0), tuple(size))]
    for link, _prim, lo, hi in r.get("cuts", ()):
        links[link] = cut_rows(links[link], lo, hi)
    for link, (_at, along, end) in (r.get("short") or {}).items():
        links[link] = [shorter_row(row, np.asarray(along, float), end) for row in links[link]]
    c = r.get("cover") or {}
    for link, (centre, radius, height) in (c.get("parts") or {}).items():
        links[link] = [(tuple(centre), (0.0, 0.0, 0.0), (2 * radius, 2 * radius, height))]
    for link in tuple(c.get("gone", ())) + tuple(r.get("gone", ())):
        if link in links:
            links[link] = []
    for joint, (child, _of, parent, at) in (r.get("base") or {}).items():
        joints[child].update(parent=parent, origin=(tuple(at), (0.0, 0.0, 0.0)))
    for joint, (child, way, travel) in (r.get("slide") or {}).items():
        joints[child].update(type="prismatic", axis=tuple(float(v) for v in way), lower=0.0, upper=float(travel))
    return True


def shorter_row(row, along, end):
    """A box of the description (centre, rpy, size) whose y axis runs along ``along``, cut off at ``end`` along it."""
    (c, rpy, size), h = row, 0.5 * float(row[2][1])
    s = float(np.dot(c, along))
    if s + h <= end:
        return row
    hi = max(end, s - h)
    return (tuple(np.asarray(c, float) + (0.5 * (s - h + hi) - s) * along), rpy, (size[0], hi - (s - h), size[2]))


# ---------------------------------------------------------------- on the stage
def shorten(stage, root, iid, link, at, along, end) -> tuple:
    """A part of the instrument cut off at ``end`` along the axis ``along`` (frame ``at``): its collision boxes, whose y edge runs along it, and what is drawn (corners beyond the cut are
    drawn back to it).  -> (boxes, corners moved)."""
    from pxr import Gf, Usd, UsdGeom

    frame, u, n = stage.GetPrimAtPath(f"{root}/{at}"), np.asarray(along, float), 0
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if not (p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_")):
            continue
        xc = UsdGeom.XformCache()
        w = xc.GetLocalToWorldTransform(frame).GetInverse()
        M, parent, size = np.array(xc.GetLocalToWorldTransform(p) * w), xc.GetLocalToWorldTransform(p.GetParent()) * w, float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0)
        e = M[1, :3] * size                                  # the box's y edge
        L = float(np.linalg.norm(e))
        if abs(float(np.dot(e, u))) < 0.9999 * L:
            raise RuntimeError(f"lid repair: {p.GetPath()} does not run along the way")
        s = float(np.dot(M[3, :3], u))
        if s + 0.5 * L <= end:
            continue
        lo = s - 0.5 * L
        M[3, :3] += (0.5 * (lo + end) - s) * u
        M[1, :3] *= (end - lo) / L
        x = UsdGeom.Xformable(p)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(Gf.Matrix4d(*[[float(v) for v in r] for r in M]) * parent.GetInverse())
        n += 1
    moved = 0
    for p in _mesh_of(stage, root, iid, link):
        P, back = _points_in(p, frame)
        s = P @ u
        k = s > end
        if k.any():
            P[k] -= (s[k] - end)[:, None] * u
            _write(p, back, P)
            moved += int(k.sum())
    return n, moved


def _mesh_of(stage, root, iid, link):
    from pxr import Usd, UsdGeom

    return [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Mesh) and p.GetName() in (link, f"{iid}__{link}")]


def _points_in(prim, frame):
    """The mesh's corners in the frame prim's axes, and the matrix frame -> the mesh's own axes."""
    from pxr import Gf, UsdGeom

    xc = UsdGeom.XformCache()
    M = xc.GetLocalToWorldTransform(prim) * xc.GetLocalToWorldTransform(frame).GetInverse()
    P = np.array([list(M.Transform(Gf.Vec3d(*[float(c) for c in p]))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
    return P, M.GetInverse()


def _write(prim, back, P, counts=None, idx=None):
    from pxr import Gf, UsdGeom, Vt

    m = UsdGeom.Mesh(prim)
    V = Vt.Vec3fArray([Gf.Vec3f(*[float(c) for c in back.Transform(Gf.Vec3d(*[float(c) for c in v]))]) for v in P])
    m.GetPointsAttr().Set(V)
    if counts is not None:
        m.GetFaceVertexCountsAttr().Set(Vt.IntArray([int(c) for c in counts]))
        m.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for i in idx]))
    m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(V))


def fit_mesh(prim, frame, lo, hi) -> int:
    """A drawn box (bevels and all) stretched onto lo..hi.  -> 1, 0: nothing there."""
    P, back = _points_in(prim, frame)
    if not len(P):
        return 0
    a, b = P.min(0), P.max(0)
    _write(prim, back, np.asarray(lo, float) + (P - a) / np.maximum(b - a, 1e-9) * (np.asarray(hi, float) - np.asarray(lo, float)))
    return 1


def _plain_box(p, q):
    """Six faces of the box p..q, looking outwards: (24 corners, counts, indices)."""
    pts = []
    for k in range(3):
        u, w = (k + 1) % 3, (k + 2) % 3
        for s in (0, 1):
            for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)) if s else ((0, 0), (0, 1), (1, 1), (1, 0)):
                v = np.zeros(3)
                v[k], v[u], v[w] = (p, q)[s][k], (p, q)[x][u], (p, q)[y][w]
                pts.append(v)
    return pts, [4] * 6, list(range(24))


def cut_mesh_parts(prim, frame, cuts) -> int:
    """A drawn part of several boxes in one mesh (each with its own corners) without the boxes ``cuts`` [(lo, hi)]: the boxes that meet one become
    plain boxes (their small bevels go), the others stay as they are; the faces' material groups follow.  All cuts of a part in one go: the plain
    boxes of a first cut share their corners and would not be told apart again.  -> boxes made, 0: not met."""
    from pxr import UsdGeom, Vt

    P, back = _points_in(prim, frame)
    m = UsdGeom.Mesh(prim)
    counts, idx = list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
    key, rep = {}, list(range(len(P)))                      # corners at one place are one corner
    for i, p in enumerate(P):
        rep[i] = key.setdefault(tuple(np.round(p, 5)), i)

    def find(i):
        while rep[i] != i:
            rep[i] = rep[rep[i]]
            i = rep[i]
        return i
    faces, at = [], 0
    for c in counts:
        f = idx[at:at + c]
        at += c
        faces.append(f)
        for j in f[1:]:
            a, b = find(f[0]), find(j)
            if a != b:
                rep[b] = a
    part = [find(f[0]) for f in faces]
    made, new = 0, {}
    for g in sorted(set(part)):
        Q = P[[i for i in range(len(P)) if find(i) == g]]
        a, b = Q.min(0), Q.max(0)
        d = np.minimum(np.abs(Q - a), np.abs(Q - b))
        if float(d.min(1).max()) > 0.006:                   # not a box that stands straight in this frame (its bevels: up to 6 mm)
            continue
        boxes = [(a, b)]
        for lo, hi in cuts:
            boxes = [x for bx in boxes for x in left_over(bx[0], bx[1], np.asarray(lo, float), np.asarray(hi, float))]
        if len(boxes) == 1 and np.allclose(boxes[0][0], a) and np.allclose(boxes[0][1], b):
            continue
        new[g] = boxes
        made += len(boxes)
    if not new:
        return 0
    subs = [(s, set(int(i) for i in s.GetIndicesAttr().Get())) for s in UsdGeom.Subset.GetAllGeomSubsets(m)]
    owner = {g: next((k for k, (_s, ix) in enumerate(subs) if any(i in ix for i, pg in enumerate(part) if pg == g)), None) for g in new}
    outP, outC, outI, groups = [], [], [], [[] for _ in subs]
    keep = {}
    for n, f in enumerate(faces):
        if part[n] in new:
            continue
        for k, (_s, ix) in enumerate(subs):
            if n in ix:
                groups[k].append(len(outC))
        outC.append(len(f))
        for i in f:
            if i not in keep:
                keep[i] = len(outP)
                outP.append(P[i])
            outI.append(keep[i])
    for g, boxes in new.items():
        for p, q in boxes:
            pts, c, ii = _plain_box(p, q)
            if owner[g] is not None:
                groups[owner[g]] += list(range(len(outC), len(outC) + len(c)))
            outI += [len(outP) + i for i in ii]
            outC += c
            outP += pts
    _write(prim, back, np.array(outP), outC, outI)
    for k, (s, _ix) in enumerate(subs):
        s.GetIndicesAttr().Set(Vt.IntArray(groups[k]))
    return made


def cut_cubes(stage, prim, frame, cuts) -> int:
    """A collision cube without the boxes ``cuts`` [(lo, hi)], all in one go: the prim becomes the largest box that stays, the others are made beside
    it (names <cube>_lh<i>) with everything else it has; nothing stays: the prim is switched off.  -> boxes that stay, 0: not met or turned."""
    from pxr import UsdGeom

    b, parent = _box_in(prim, frame)
    if b is None:
        return 0
    boxes = [(np.asarray(b[0], float), np.asarray(b[1], float))]
    for lo, hi in cuts:
        boxes = [x for bx in boxes for x in left_over(bx[0], bx[1], np.asarray(lo, float), np.asarray(hi, float))]
    if len(boxes) == 1 and np.allclose(boxes[0][0], b[0]) and np.allclose(boxes[0][1], b[1]):
        return 0
    if not boxes:
        prim.SetActive(False)
        return 1
    boxes.sort(key=lambda x: -float(np.prod(x[1] - x[0])))
    size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    for i, (a, e) in enumerate(boxes[1:], 1):
        q = UsdGeom.Cube.Define(stage, prim.GetParent().GetPath().AppendChild(f"{prim.GetName()}_lh{i}")).GetPrim()
        for sch in prim.GetAppliedSchemas():
            q.AddAppliedSchema(sch)
        for t in prim.GetAttributes():
            if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom()).Set(t.Get())
        for rel in prim.GetRelationships():
            if rel.HasAuthoredTargets():
                q.CreateRelationship(rel.GetName()).SetTargets(rel.GetTargets())
        _put(q, a, e, parent, size)
    _put(prim, *boxes[0], parent, size)
    return len(boxes)


def slide_joint(stage, root, joint, way, travel) -> dict:
    """A hinge of the spawned copy becomes a slide along ``way`` (joint frame as the asset has it: both bodies' axes), 0 .. travel."""
    from pxr import Gf, Usd, UsdPhysics

    prims = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == joint and (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint))]
    if len(prims) != 1:
        raise RuntimeError(f"lid repair: {len(prims)} joints named {joint} under {root}")
    p = prims[0]
    r0, r1 = p.GetAttribute("physics:localRot0").Get(), p.GetAttribute("physics:localRot1").Get()
    was = p.GetTypeName()
    if was == "PhysicsRevoluteJoint" and (abs(r0.GetReal() - r1.GetReal()) > 1e-6 or (Gf.Vec3f(r0.GetImaginary()) - Gf.Vec3f(r1.GetImaginary())).GetLength() > 1e-6):
        raise RuntimeError(f"lid repair: {joint}: the two bodies' frames are turned against each other; not handled")
    q = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*[float(c) for c in way])).GetQuat()
    qf = Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(c) for c in q.GetImaginary()]))
    p.SetTypeName("PhysicsPrismaticJoint")
    j = UsdPhysics.PrismaticJoint(p)
    j.CreateAxisAttr().Set("X")
    p.GetAttribute("physics:localRot0").Set(qf)
    p.GetAttribute("physics:localRot1").Set(qf)
    j.CreateLowerLimitAttr().Set(0.0)
    j.CreateUpperLimitAttr().Set(float(travel))
    old = UsdPhysics.DriveAPI.Get(p, "angular")
    d = UsdPhysics.DriveAPI.Apply(p, "linear")
    for name, mk in (("stiffness", d.CreateStiffnessAttr), ("damping", d.CreateDampingAttr), ("type", d.CreateTypeAttr), ("maxForce", d.CreateMaxForceAttr)):
        a = p.GetAttribute(f"drive:angular:physics:{name}") if old else None
        if a and a.HasAuthoredValue():
            mk().Set(a.Get())
    if p.HasAPI(UsdPhysics.DriveAPI, "angular"):
        p.RemoveAPI(UsdPhysics.DriveAPI, "angular")
    return {"was": was, "axis": [round(float(c), 4) for c in way], "travel_m": float(travel)}


def cover_part(stage, root, iid, at, link, centre, radius, height) -> dict:
    """A round part the build has switched off: on again, its collision cylinder and what is drawn brought to centre / radius / height (frame: ``at``)."""
    from pxr import Gf, Usd, UsdGeom

    frame = stage.GetPrimAtPath(f"{root}/{at}")
    col, vis = stage.GetPrimAtPath(f"{root}/{at}/urdf_collision_proxies/{link}__collision_0000"), stage.GetPrimAtPath(f"{root}/{at}/{iid}__{link}")
    if not (frame and col and vis) or col.GetTypeName() != "Cylinder":
        raise RuntimeError(f"lid repair: {link} of {root}: no collision cylinder / drawn part where the build has them")
    col.SetActive(True)
    vis.SetActive(True)
    cyl = UsdGeom.Cylinder(col)
    if cyl.GetAxisAttr().Get() != "Z":
        raise RuntimeError(f"lid repair: {link} of {root}: the cylinder does not stand along z")
    cyl.GetRadiusAttr().Set(float(radius))
    cyl.GetHeightAttr().Set(float(height))
    UsdGeom.Xformable(col).MakeMatrixXform().Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(*[float(v) for v in centre])))
    xf = UsdGeom.Xformable(vis)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeRelativeBound(vis, frame).ComputeAlignedRange()
    lo0, hi0 = np.array(box.GetMin(), float), np.array(box.GetMax(), float)
    lo, hi = np.asarray(centre, float) - (radius, radius, 0.5 * height), np.asarray(centre, float) + (radius, radius, 0.5 * height)
    if np.any(hi0 - lo0 < 1e-6):
        raise RuntimeError(f"lid repair: {link} of {root}: nothing is drawn under {vis.GetPath()}")
    k = (hi - lo) / (hi0 - lo0)
    m = Gf.Matrix4d(1.0)
    for i in range(3):
        m[i, i] = float(k[i])
        m[3, i] = float(lo[i] - k[i] * lo0[i])
    xf.MakeMatrixXform().Set(xf.GetLocalTransformation() * m)                 # (the drawn part's own place first, then the fit, both in the link's frame)
    return {"was": [[round(float(v), 4) for v in lo0], [round(float(v), 4) for v in hi0]], "radius": radius, "height": height}


def base_joint(stage, root, joint, of, at) -> str:
    """A joint of the spawned copy is carried by the first body of the joint ``of`` from now on, at ``at`` in that body's frame."""
    from pxr import Gf, Usd

    named = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() in (joint, of) and p.HasRelationship("physics:body0")}
    if set(named) != {joint, of}:
        raise RuntimeError(f"lid repair: joints {joint} / {of} under {root}: found {sorted(named)}")
    body = named[of].GetRelationship("physics:body0").GetTargets()
    named[joint].GetRelationship("physics:body0").SetTargets(body)
    named[joint].GetAttribute("physics:localPos0").Set(Gf.Vec3f(*[float(v) for v in at]))
    return str(body[0]).rsplit("/", 1)[-1]


def repair(stage, root, iid) -> dict:
    """An instrument's changes on the stage.  A part that is not found raises: the build's own report names it."""
    from pxr import Usd, UsdGeom

    r, got = repair_of(iid), {}
    if r.get("mouth"):
        got["mouth"] = TM.repair(stage, root)
    if "hold" in r:
        link, at, c, size = r["hold"]
        frame = stage.GetPrimAtPath(f"{root}/{at}")
        lo, hi = np.asarray(c, float) - 0.5 * np.asarray(size, float), np.asarray(c, float) + 0.5 * np.asarray(size, float)
        cubes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_")]
        meshes = _mesh_of(stage, root, iid, link)
        if len(cubes) != 1 or len(meshes) != 1:
            raise RuntimeError(f"lid repair: {link} of {root}: {len(cubes)} collision boxes, {len(meshes)} drawn parts (one of each expected)")
        _b, parent = _box_in(cubes[0], frame)
        _put(cubes[0], lo, hi, parent, float(UsdGeom.Cube(cubes[0]).GetSizeAttr().Get() or 1.0))
        got[link] = ("hold", fit_mesh(meshes[0], frame, lo, hi))
    for link, at in dict.fromkeys((c[0], c[1]) for c in r.get("cuts", ())):      # a link's cuts together, in what is solid and in what is drawn
        frame, cuts = stage.GetPrimAtPath(f"{root}/{at}"), [(c[2], c[3]) for c in r["cuts"] if c[0] == link]
        cubes = sum(cut_cubes(stage, p, frame, cuts) for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))) if p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_"))
        drawn = sum(cut_mesh_parts(p, frame, cuts) for p in _mesh_of(stage, root, iid, link))
        if not cubes or not drawn:
            raise RuntimeError(f"lid repair: {link} of {root}: {cubes} collision boxes, {drawn} drawn boxes after the cuts")
        got[f"{link} cuts"] = (cubes, drawn)
    for link, (at, along, end) in (r.get("short") or {}).items():
        got[f"{link} shorter"] = shorten(stage, root, iid, link, at, along, end)
        if not all(got[f"{link} shorter"]):
            raise RuntimeError(f"lid repair: {link} of {root}: {got[link + ' shorter']} boxes and corners cut off")
    c = r.get("cover") or {}
    for link, (centre, radius, height) in (c.get("parts") or {}).items():
        got[link] = cover_part(stage, root, iid, c["at"], link, centre, radius, height)
    for link in r.get("gone", ()):
        off = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName().startswith(link + "__collision_")] + _mesh_of(stage, root, iid, link)
        if not off:
            raise RuntimeError(f"lid repair: {link} of {root}: nothing to take away")
        for p in off:
            p.SetActive(False)
        got[link + " gone"] = len(off)
    for joint, (_child, of, _link, at) in (r.get("base") or {}).items():
        got[joint + " carried by"] = base_joint(stage, root, joint, of, at)
    for joint, (_child, way, travel) in (r.get("slide") or {}).items():
        got[joint] = slide_joint(stage, root, joint, way, travel)
    return got


class RepairPart:
    """host2's entry in the build's part list: before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid in REPAIRS:
                prim = stage.GetPrimAtPath(root)
                if on(iid) and iid in str(root).rsplit("/", 1)[-1] and not prim.GetCustomDataByKey("host2_lid_holds"):      # (asked of the stage: it can be made anew)
                    DONE[str(root)] = repair(stage, str(root), iid)
                    prim.SetCustomDataByKey("host2_lid_holds", iid)
                    describe(iid)
                    print(f"[host2] lid repair: {iid}: {DONE[str(root)]}", flush=True)
