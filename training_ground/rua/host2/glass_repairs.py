"""Glassware holders made as the real ones are, as the lab is built.  Setting HOST2_GLASS_REPAIR=1; default 0 = the assets as shipped.

1. Cytiva NanoAssemblr Ignite (cytiva_nanoassemblrignite), the two tube clips of the sample arm.  The asset has two CLOSED rings (inner r 8.8 mm, 9.5 mm high) that a
   15 mL tube can only enter from above, and the seated tube shows 7 mm over the ring: a hand has nothing to hold on the way down, and a tube let go above the ring falls
   through it.  The real sample arm has two plastic spring clips that are OPEN to the front: the tube is held by its body, pressed into the clip from the front and then
   pushed down 'as low as possible ... the threads of the tubes should sit directly above the plastic clips' (operating instructions NIN1134 AA p. 96 step 7 and its
   photograph: both tubes hang free below the clip, the whole thread stands over it).  Here: each ring loses its front half (the three front plates go, the two side
   plates end at the tube's middle), so the clip is a saddle open to the front, 17.6 mm wide for the 17 mm tube.  A spring clip wraps more than half the tube and its arms
   give way while the tube goes in; rigid arms cannot, so they end at the middle and the HOLD stays what the lab already has (the tube seated within the slot's own
   tolerance is taken by the sample arm's fixed joint, ignite_tubes.py).  Seat height, slot points, masses and the joint are unchanged.
2. Radleys Mya 4 (radleys_mya4), the reflux insert of a zone that holds a flask with a reflux tube.  The Reflux Head's slot is open to the front and 32 mm wide; the
   reflux insert is a separate U-shaped part with a knob that is pushed into the slot from the front and narrows it to 25 mm round the 24 mm tube (manual issue 16
   p. 21 figure 'Reflux Insert', p. 35 'all of the reflux inserts are inserted and fully seated', p. 69 'Angle the glassware as you place it into the insert').  In the
   asset the four inserts are welded into the head, so a reflux tube (connecting cap r 19 mm under the head) can neither leave its flask nor be put on it.  Here
   (COMMON4 4b: the part stands as a person leaves it while the glassware is handled; the text world has no command for it): the insert of the zones named in
   HOST2_GLASS_MYA4_ZONES (default '3': the zone the lab's flask stands in) is taken out of its slot and lies on top of the head beside it.  It stays a part of the
   instrument's body there (no joint: the asset has the inserts in one body with the head; a loose part needs the asset rebuilt).

The collision boxes, what is drawn and the parsed description (gestures._urdf: the step's facts, the planner's boxes, the reward) change alike.  Written before the
physics starts; no file of the build changes.  Lengths in m, in the frame named."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_GLASS_REPAIR"
IGNITE, MYA4 = "cytiva_nanoassemblrignite", "radleys_mya4"
CLIP = {"link": "sample_arm", "at": "Geometry/base_link/sample_arm", "mesh": "cytiva_nanoassemblrignite__sample_arm",
        "rings": ((-0.02, 0.0), (0.02, 0.0)),            # the two ring axes in the link's frame (waste, sample); the front is -y
        "r_mid": 0.0096, "r_in": 0.0088, "r_out": 0.0104, "plate": (0.0016, 0.0087018, 0.0095)}
ASIDE = {3: (0.142, 0.030, 0.398), 1: (-0.142, 0.030, 0.398), 2: (0.0, 0.030, 0.398), 4: (0.142, 0.060, 0.398)}
"""Mya 4: where the insert of zone N lies when it is out, asset frame (its own origin: the middle of its underside): on the flat top of the head (z 0.398), clear of
the gas outlets (y -0.022) and of the coolant connectors (y >= 0.078)."""
SEAT = {1: (-0.213, -0.062, 0.362), 2: (-0.071, -0.062, 0.362), 3: (0.071, -0.062, 0.362), 4: (0.213, -0.062, 0.362)}
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def gives_on() -> bool:
    """HOST2_GLASS_CLIP_GIVES=1 (default 0): the Ignite's clip gives a tube to the fingers that grip it (`gives` below).  Its own switch: no hand has
    taken a tube out with it yet and no reference answer has run with it."""
    return os.environ.get("HOST2_GLASS_CLIP_GIVES", "0") == "1"


def zones() -> tuple:
    return tuple(int(z) for z in os.environ.get("HOST2_GLASS_MYA4_ZONES", "3").replace(",", " ").split() if z in ("1", "2", "3", "4"))


# ---------------------------------------------------------------- pure (tested without a simulator)
def ring_of(c, tol=0.0012):
    """Which ring a plate with its middle at c (link frame) belongs to: the ring's index, None when it is no ring plate."""
    for i, (x, y) in enumerate(CLIP["rings"]):
        if abs(float(np.hypot(c[0] - x, c[1] - y)) - CLIP["r_mid"]) < tol and abs(c[2]) < 0.001:
            return i
    return None


def clip_rows(rows) -> list:
    """The sample arm's rows [(xyz, rpy, size)] with both rings opened to the front."""
    out = []
    for xyz, rpy, size in rows:
        if ring_of(xyz) is None or not np.allclose(size, CLIP["plate"], atol=1e-5):
            out.append((xyz, rpy, size))
        elif xyz[1] < -0.002:                               # a front plate
            continue
        elif abs(xyz[1]) <= 0.002:                          # a side plate: its rear half stays
            out.append(((xyz[0], 0.25 * size[1], xyz[2]), rpy, (size[0], 0.5 * size[1], size[2])))
        else:
            out.append((xyz, rpy, size))
    return out


def open_mesh(P, I):
    """The drawn sample arm (points P in the link frame, triangles I) without the rings' front halves, the cut ends closed.  -> (P, I, faces taken out)."""
    P, I = np.asarray(P, float), np.asarray(I, int).reshape(-1, 3)
    c = P[I].mean(1)
    front = (c[:, 1] < -1e-6) & (P[I][:, :, 1].max(1) < 1e-5)
    keep, caps = I[~front], []
    for cx, _cy in CLIP["rings"]:
        for s in (-1.0, 1.0):
            m = (np.abs(P[:, 1]) < 1e-5) & (np.abs(P[:, 0] - (cx + s * CLIP["r_mid"])) < 0.002)
            ids = np.nonzero(m)[0]
            if len(ids) < 3:
                continue
            q = P[ids]
            a = np.arctan2(q[:, 2] - q[:, 2].mean(), q[:, 0] - q[:, 0].mean())      # counter-clockwise in (x, z): the face looks to -y
            ids = ids[np.argsort(a)]
            caps += [(ids[0], ids[k], ids[k + 1]) for k in range(1, len(ids) - 1)]
    return P, (np.vstack([keep, np.array(caps, int)]) if caps else keep), int(front.sum())


def describe(iid) -> bool:
    """The repair in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    if links is None:
        return False
    if iid == IGNITE:
        links[CLIP["link"]] = clip_rows(links[CLIP["link"]])
    elif iid == MYA4:
        for z in zones():
            j = joints.get(f"reflux_insert_{z}")
            if j is not None and np.allclose(j["origin"][0], SEAT[z], atol=1e-4):
                j["origin"] = (ASIDE[z], j["origin"][1])
    return True


# ---------------------------------------------------------------- on the stage
def _rel(xc, prim, frame):
    return np.array(xc.GetLocalToWorldTransform(prim) * xc.GetLocalToWorldTransform(frame).GetInverse())


def repair_ignite(stage, root) -> dict:
    from pxr import Usd, UsdGeom, Vt, Gf

    from rua.host2 import door_repairs as DR

    frame = stage.GetPrimAtPath(f"{root}/{CLIP['at']}")
    xc, gone, cut, drawn = UsdGeom.XformCache(), 0, 0, 0
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if p.IsA(UsdGeom.Cube) and p.GetName().startswith(CLIP["link"] + "__collision_"):
            c = _rel(xc, p, frame)[3, :3]
            if ring_of(c) is None:
                continue
            if c[1] < -0.002:
                p.SetActive(False)
                gone += 1
            elif abs(c[1]) <= 0.002:
                cut += 1 if DR.cut_cube(stage, p, frame, (-1.0, -1.0, -1.0), (1.0, 0.0, 1.0)) else 0
        elif p.IsA(UsdGeom.Mesh) and p.GetName() == CLIP["mesh"]:
            m = UsdGeom.Mesh(p)
            M = _rel(xc, p, frame)
            P0 = np.array(m.GetPointsAttr().Get(), float)
            if set(m.GetFaceVertexCountsAttr().Get()) != {3}:
                raise RuntimeError(f"glass repair: {p.GetPath()} is not a triangle mesh")
            _P, I, n = open_mesh(P0 @ M[:3, :3] + M[3, :3], np.array(m.GetFaceVertexIndicesAttr().Get()))
            m.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(I)))
            m.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(v) for v in I.reshape(-1)]))
            m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in q]) for q in P0])))
            drawn += n
    if gone != 6 or cut != 4 or not drawn:
        raise RuntimeError(f"glass repair: clips of {root}: {gone} plates taken out (6), {cut} cut (4), {drawn} drawn faces taken out")
    return {"plates_out": gone, "plates_cut": cut, "drawn_faces_out": drawn}


def repair_mya4(stage, root) -> dict:
    from pxr import Gf, Usd, UsdGeom

    got, top = {}, stage.GetPrimAtPath(root)
    xc = UsdGeom.XformCache()
    for z in zones():
        d_asset = Gf.Vec3d(*[float(a - b) for a, b in zip(ASIDE[z], SEAT[z])])
        n = 0
        for p in list(Usd.PrimRange(top)):
            name = p.GetName()
            vis = name == f"reflux_insert_{z}" and p.IsA(UsdGeom.Xform) and not p.IsA(UsdGeom.Mesh)
            col = name.startswith(f"reflux_insert_{z}__collision_")
            if not (vis or col):
                continue
            par = xc.GetLocalToWorldTransform(p.GetParent()) * xc.GetLocalToWorldTransform(top).GetInverse()       # parent -> asset
            d = par.GetInverse().TransformDir(d_asset)
            x = UsdGeom.Xformable(p)
            ops = {o.GetOpName(): o for o in x.GetOrderedXformOps()}
            if "xformOp:translate" in ops:
                ops["xformOp:translate"].Set(type(ops["xformOp:translate"].Get())(*[float(a + b) for a, b in zip(ops["xformOp:translate"].Get(), d)]))
            elif "xformOp:transform" in ops:
                m = Gf.Matrix4d(ops["xformOp:transform"].Get())
                m.SetTranslateOnly(m.ExtractTranslation() + d)
                ops["xformOp:transform"].Set(m)
            else:
                raise RuntimeError(f"glass repair: {p.GetPath()} has no translate / transform op")
            n += 1
        if n == 0:                                                # this lab's Mya 4 carries no insert in that zone (lab 1 gc_monitored_ester): nothing to move
            got[f"insert_{z}"] = 0
            continue
        if n < 2:
            raise RuntimeError(f"glass repair: reflux insert {z} of {root}: {n} prims found")
        got[f"insert_{z}"] = n
    return got


# ---------------------------------------------------------------- how high the tubes hang in the clips
def seat_mm() -> float:
    """HOST2_IGNITE_SEAT_MM (default 0 = as it was): the two tubes hang this much higher in the sample arm's clips.  The maker's text (NIN1134 AA
    p. 96 step 7): 'the threads of the tubes should sit directly above the plastic clips'; the thread of a 15 mL tube is about 13 mm high and the photograph there
    agrees with 12 to 14 mm (upstream.md).  The build has 7 mm (ignite_tubes.py: 'ASSUMPTION'; measured in the lab 8.5).  5 = 13.5 mm of tube over the clip: finger ends get hold of it."""
    try:
        return max(0.0, min(10.0, float(os.environ.get("HOST2_IGNITE_SEAT_MM", "0") or 0)))
    except ValueError:
        return 0.0


def index() -> list:
    """The slots `sample` / `waste` of the slot tables of this process raised by seat_mm(), before a scene is planned; once.  The targets, the hold's joint, the
    judge, the helper and the facts all read these tables."""
    from matterix_assets.equipment import chemsim_slots as CS
    from matterix_tasks.chemlab_embodied import crosswalk as X, ignite_tubes as IT

    done, seen = [], set()
    for d in (X._json("chemsim_articulated/slots_index.json"), CS._load(CS.SLOTS_INDEX_PATH)):
        for r in ((d.get(IT.ASSET) or {}).get("slots") or []):
            if r.get("_n140_mouth") and id(r) not in seen and not r.get("_host2_seat"):
                seen.add(id(r))
                for k in ("pos", "pos_link"):
                    if k in r:
                        r[k] = [r[k][0], r[k][1], round(float(r[k][2]) + seat_mm() / 1000.0, 6)]
                r["_host2_seat"] = True
                done.append((r["name"], r["pos"][2]))
    return done


# ---------------------------------------------------------------- the clip's hold and a hand
def gives(follow, name, held: bool, grips) -> bool:
    """Whether the lab's hold of `name` counts it as taken by a hand.  The build asks 'held' = thumb and a finger on it AND nothing else carrying it;
    a tube in the Ignite's spring clip touches the clip while the fingers close on it, so that hold never let go to a hand (the tube stayed, the
    fingers slid off).  A real spring clip gives the tube to the fingers that grip it: for a tube held in one of the two clips 'gripped' (thumb and
    one more finger press on it, the body's own grip rule) lets the hold go, and it stays let go while those fingers grip.  Nothing else changes:
    a tube nobody grips is caught by the clip as before, and the step's judge still wants the tube in the hand, off the clip."""
    if held:
        return True
    mine = follow.__dict__.setdefault("_glass_given", set())
    if name not in grips:
        mine.discard(name)
        return False
    if name in mine:
        return True
    j = follow.joints.get(name)
    if j and j.get("on"):
        s = follow.slots[j["slot"]]
        if s.get("iid") == IGNITE and s.get("link") == CLIP["link"]:
            mine.add(name)
            return True
    return False


def clip_release() -> bool:
    """`gives` put before the build's hold rule (OccupantFollow._held), once per process."""
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    C = OF.OccupantFollow
    if getattr(C._held, "_glass", False):
        return False
    orig = C._held

    def _held(self, name, _o=orig):
        h = bool(_o(self, name))
        g = getattr(self.ex, "hand_grips", None)
        if h or g is None:
            return h
        try:
            return gives(self, name, h, g())
        except Exception:  # noqa: BLE001 - the build's answer stands
            return h

    _held._glass = True
    C._held = _held
    return True


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            leaf, top = str(root).rsplit("/", 1)[-1], stage.GetPrimAtPath(str(root))
            for iid, fn in ((IGNITE, repair_ignite), (MYA4, repair_mya4)):
                if iid == MYA4 and not zones():                     # lab 1 left exactly as it is
                    continue
                if iid in leaf and not top.GetAttribute("host2:glass_repair").IsValid():
                    DONE[str(root)] = fn(stage, str(root))
                    from pxr import Sdf

                    top.CreateAttribute("host2:glass_repair", Sdf.ValueTypeNames.Bool, True).Set(True)       # (asked of the stage: it can be made anew)
                    describe(iid)
                    if iid == IGNITE and gives_on():
                        clip_release()
                    print(f"[host2] glass repair: {iid}: {DONE[str(root)]}", flush=True)
