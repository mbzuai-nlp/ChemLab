"""The benchtop diffractometer's sample stage with the plate going in lengthwise.  Setting HOST2_XRD_STAGE=1; default 0 = the asset as shipped.

rigaku_miniflex600 (in the lab: rigaku_miniflex600_external_cooling), link sample_holder.  As shipped the 50 x 35 x 2 mm plate lies ACROSS the slide-in channel:
50 mm between two rails 52 mm apart, its ends under two lips, 35 mm along the insertion, and 9 mm of it in front of the rails (the slot's own note: "dims assumed").
What a hand has to hold then is a strip 9 mm deep, or the two ends 50 mm apart with the rails 1 mm beside them: this body's finger is 26 mm wide and its
thumb-and-index shape opens 50.6 mm; 12-23 by hand: the two-ends grip was taken 4 of 13 times and lost in 2 of 2 walks, the grip across the 35 mm cannot go in
(the far finger would stand where the back stop is).

The saved quick guide (the university's simple manual in Japanese, page 3, step (3) with its drawing and photographs) shows the maker's plate with the sample well
toward one end and a hole at the other, and says: set the holder at the place of the photograph and push it in toward the back until it clicks.  The well end
goes in, the other end stays out in the fingers.  Here: the same parts turned to that: the plate goes in LENGTHWISE, 35 mm between rails 37 mm apart (1 mm a
side, as shipped), its long edges under the lips (1 mm above it, as shipped), its middle on the stage's axis where the slot has it with the back stop 0.5 mm
behind its far end, and the rails begin 8 mm behind that middle, so 33 mm of the plate stay in front of them for the fingers (a finger is 26 mm wide and this body's thumb end
lies 35 mm along the plate's edge: 12-23 by hand, with 27 mm the thumb met the rail 15 mm before the stop).  The floor is 26 mm wide, so that fingertips beside
the plate's long edges go down past it, and as long as the plate, so that a plate let go before the stop lies flat.  TO CHECK AGAINST THE REAL STAGE: how far the plate goes in and the clip's sizes (not published).

Changed alike: the collision boxes on the stage, the parsed description (gestures._urdf: facts, planner) and the slot's turn in the build's slot tables of this
process (the plate's own long axis is its x; the lab's own placing and every target read the slot's frame).  The slot's point, its tolerances, masses, joints
and every file of the build stay.  What is drawn for this link is a round drum that shows none of these parts, before and after.  Link frame: x across, y in, z up, m."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_XRD_STAGE"
IID = "rigaku_miniflex600"
ASSET = "instrument.rigaku_miniflex600_external_cooling"
LINK = "sample_holder"
SLOT = "sample_holder"
PLATE_M = (0.050, 0.035, 0.002)                    # the plate: long, across, thick (labware xrd holder)
PLAY_M, LIP_GAP_M = 0.001, 0.001                   # beside the plate and above it, as shipped
OUT_M = 0.033                                      # of the plate's length in front of the rails
TURN = [0.0, 0.0, 0.7071068, 0.7071068]            # the slot's frame a quarter turn about its own z (x y z w): the plate's long axis along the insertion
NEAR_M = 0.001                                     # (the block under the stage is the one part that stays)
# name: (centre, size) as shipped -> (centre, size) here.  The ramp is a box turned 15 deg about x; its x and y are treated alike.
PARTS = {
    "rail_a": (((-0.0285, 0.01125, -0.0045), (0.005, 0.0395, 0.015)), ((-0.021, 0.018, -0.0045), (0.005, 0.020, 0.015))),
    "rail_b": (((0.0285, 0.01125, -0.0045), (0.005, 0.0395, 0.015)), ((0.021, 0.018, -0.0045), (0.005, 0.020, 0.015))),
    "lip_a": (((-0.024, 0.01125, 0.0025), (0.004, 0.0395, 0.003)), ((-0.017, 0.018, 0.0025), (0.004, 0.020, 0.003))),
    "lip_b": (((0.024, 0.01125, 0.0025), (0.004, 0.0395, 0.003)), ((0.017, 0.018, 0.0025), (0.004, 0.020, 0.003))),
    "stop": (((0.0, 0.0205, -0.0055), (0.062, 0.006, 0.013)), ((0.0, 0.0285, -0.0055), (0.047, 0.006, 0.013))),
    "floor": (((0.0, 0.006, -0.004), (0.048, 0.021, 0.004)), ((0.0, -0.00075, -0.004), (0.026, 0.0525, 0.004))),
    "ramp": (((0.0, -0.005914, -0.004449), (0.048, 0.004, 0.004)), ((0.0, -0.028414, -0.004449), (0.026, 0.004, 0.004))),
}
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def which(centre, new=False) -> str | None:
    """The part whose centre (as shipped; new=True: as it is here) this is, in the link's frame."""
    c = np.array(centre, float)
    for n, (old, here) in PARTS.items():
        if float(np.abs(c - np.array((here if new else old)[0])).max()) <= NEAR_M:
            return n
    return None


def moved_rows(rows) -> tuple:
    """The parsed description's rows ((xyz, rpy, size)) of the link with the parts as they are here: (rows, how many changed)."""
    out, n = [], 0
    for xyz, rpy, size in rows:
        w = which(xyz)
        if w is None:
            out.append((xyz, rpy, size))
            continue
        c, s = PARTS[w][1]
        out.append((tuple(c), rpy, tuple(s)))
        n += 1
    return out, n


def channel(rows) -> dict:
    """What the rows say of the channel, m: free width between the rails, free height under the lips above the floor, where the rails begin and the back
    stop's face along the insertion.  (rails: the two tall boxes beside the axis; lips: the thin ones above the origin; floor: the wide flat one; stop: behind.)"""
    R = [(np.array(c, float), np.array(s, float)) for c, _r, s in rows if abs(float(_r[0])) < 0.01]
    rails = [(c, s) for c, s in R if abs(c[0]) > 0.015 and s[2] >= 0.012 and s[0] <= 0.006]
    lips = [(c, s) for c, s in R if abs(c[0]) > 0.012 and s[2] <= 0.004 and c[2] > 0.0]
    floor = max((float(c[2] + s[2] / 2) for c, s in R if abs(c[0]) < 1e-6 and s[2] <= 0.005 and c[2] < 0.0), default=None)
    stop = min((float(c[1] - s[1] / 2) for c, s in R if abs(c[0]) < 1e-6 and s[0] >= 0.04 and s[1] <= 0.007 and s[2] >= 0.01), default=None)
    return {"width": round(min(abs(c[0]) - s[0] / 2 for c, s in rails) * 2, 4), "under_lips": round(min(c[2] - s[2] / 2 for c, s in lips) - floor, 4),
            "lip_gap": round(min(abs(c[0]) - s[0] / 2 for c, s in lips) * 2, 4), "rails_from": round(min(c[1] - s[1] / 2 for c, s in rails), 4),
            "stop_at": round(stop, 4), "floor_top": round(floor, 4), "floor_width": round(max(s[0] for c, s in R if abs(c[0]) < 1e-6 and s[2] <= 0.005 and c[2] < 0.0 and s[1] > 0.01), 4)}


def describe() -> int:
    """The change in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike); idempotent."""
    from matterix_tasks.chemlab_embodied import gestures as G

    n = 0
    for iid in (IID + "_external_cooling", IID):
        _joints, links = G._urdf(iid)
        if links is None or LINK not in links:
            continue
        rows, k = moved_rows(links[LINK])
        links[LINK] = rows
        n += k
    return n


def turn_slot(table) -> bool:
    """The slot's frame a quarter turn about its own z in one slot table (a dict asset key -> {slots: [...]}); False when it is turned already or not there."""
    ent = table.get(ASSET) if isinstance(table, dict) else None
    for s in (ent or {}).get("slots") or []:
        if s.get("name") == SLOT:
            if [round(float(v), 4) for v in s.get("rot_link") or ()] == [round(v, 4) for v in TURN]:
                return False
            s["rot_link"], s["rot"] = list(TURN), list(TURN)
            return True
    return False


def index() -> dict:
    """The slot's turn in the build's slot tables of this process, before a scene is planned (as gc_sampler.index: the asset package's table and the
    crosswalk's reader of the same file).  Idempotent; nothing on disk changes."""
    from matterix_assets.equipment import chemsim_slots as CS
    from matterix_tasks.chemlab_embodied import crosswalk as X

    rel = "chemsim_articulated/slots_index.json"
    out = {"slots": turn_slot(CS._load(CS.SLOTS_INDEX_PATH))}
    if not getattr(X._json, "_host2_xrd_stage", False):
        j0 = X._json

        def _json(r, _j0=j0):
            d = _j0(r)
            if r == rel:
                turn_slot(d)
            return d

        _json._host2_xrd_stage = True
        for k, v in vars(j0).items():                      # (the marks of the overlays that wrapped the reader before this one)
            setattr(_json, k, v)
        X._json = _json
        out["crosswalk"] = True
    out["clip"] = clip_gives()
    return out


# ---------------------------------------------------------------- the stage's hold and a hand
def clip_gives() -> bool:
    """The stage holds a plate that lies in it with a fixed joint (the build's OccupantFollow: the plate rides with the stage's turn).  The build lets that
    joint go for 'held' = thumb and a finger on the item AND nothing else carrying it, and for a touch of its own old gripper's boxes; a plate in the channel
    lies on the channel's floor while the fingers close on its edges, so neither is ever true for a hand: measured 12-23, fingers on its two edges with 4 N
    each, 0.0 mm of 36 mm pulled, 4 of 4 times (joint eb_occ_joint_23 on), and on the way in the joint came on under the gripping fingers 9 mm before the
    stop (19 N on the held plate).  A person's fingers take the plate out of the real clip.  So, for this stage only and as glass_repairs.gives does for the
    Ignite's clip: while a hand grips the plate by the body's own grip rule (thumb and one more finger press on it), the stage's joint is let go and no new one
    is made; a plate nobody grips is held as before.  Once per process; True when put in now."""
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    C = OF.OccupantFollow
    if getattr(C._held, "_host2_xrd_stage", False):
        return False
    held0, on0 = C._held, C._joint_on

    def mine(follow, k) -> bool:
        s = follow.slots[k]
        return IID in str(s.get("iid") or "") and s.get("link") == LINK

    def grips(follow):
        g = getattr(follow.ex, "hand_grips", None)
        try:
            return g() if g is not None else ()
        except Exception:  # noqa: BLE001 - the build's answer stands
            return ()

    def _held(self, name, _o=held0):
        if bool(_o(self, name)):
            return True
        j = self.joints.get(name)
        return bool(j and j.get("on") and mine(self, j["slot"]) and name in grips(self))

    def _joint_on(self, k, name, why, pose=None, _o=on0):
        if mine(self, k) and (name in grips(self) or clip_waits(self.ex, name)):
            return None
        return _o(self, k, name, why, pose)

    for new, old in ((_held, held0), (_joint_on, on0)):
        for k_, v in vars(old).items():                    # (the marks of the repairs that wrapped these before this one)
            setattr(new, k_, v)
        new._host2_xrd_stage = True
    C._held, C._joint_on = _held, _joint_on
    return True


def clip_waits(inner, name) -> bool:
    """(HOST2_CLIP_SEATS=1, default 0 = as it was): the clip takes a plate that is IN it (in_clip, the judge's own rule), not one that lies somewhere on the stage.  The build's joint goes on
    for a plate at rest within 10 mm of its seat, wherever it is: let go 8 mm short it was welded there, and a finger that pushed it home met a fixed joint (only a grip of thumb and finger lets it go).
    A real plate lies loose on the stage's floor between the rails until it is pushed under the clip."""
    if os.environ.get("HOST2_CLIP_SEATS", "0") != "1":
        return False
    try:
        c = in_clip(inner, name, {"instrument": IID, "slot": "sample"})
    except Exception:  # noqa: BLE001 - not readable: the build's answer stands
        return False
    return c is not None and not c["in_clip"]


# ---------------------------------------------------------------- "placed" at this stage = in its clip
CLIP_TILT_DEG = 3.0                                # flat: this far from the stage's own plane at most
CLIP_SHORT_M = 0.003                               # its far end at most this far short of the back stop
CLIP_UP_M = LIP_GAP_M                              # under the lips: its base no higher over the floor than the lips leave
CLIP_ACROSS_M = PLAY_M + 0.0005                    # between the rails (their play, and half a millimetre for the reading)
STOP_GAP_M = 0.0005                                # seated, the plate ends this far before the stop (PARTS: the stop's face 25.5 mm behind the seat)


def is_stage(to) -> bool:
    return isinstance(to, dict) and IID in str(to.get("instrument") or "") and to.get("slot") == "sample"


def _np(v):
    v = v.torch if hasattr(v, "torch") else v
    return np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, float)


def _R(q):
    x, y, z, w = (float(c) for c in q)                 # (x, y, z, w), as the build has them
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def clip_numbers(link_p, link_q, item_p, item_q, base_offset_m: float) -> dict:
    """Where the plate lies against the stage's clip, from the two poses (world, quaternions x y z w): short_mm of the back stop (its far end), across_mm from
    the channel's middle, up_mm of its base over the channel's floor, tilt_deg from the stage's plane; in_clip: flat, under the lips, at most 3 mm short."""
    Rl, Ri = _R(link_q), _R(item_q)
    base = np.asarray(item_p, float) - Ri[:, 2] * float(base_offset_m)
    rel = Rl.T @ (base - np.asarray(link_p, float))
    short = STOP_GAP_M - float(rel[1])
    up = float(rel[2]) + PLATE_M[2]                    # the floor's top is one plate's thickness under the link's origin (PARTS: floor top z -2 mm)
    tilt = float(np.degrees(np.arccos(max(-1.0, min(1.0, float(Rl[:, 2] @ Ri[:, 2]))))))
    ok = tilt <= CLIP_TILT_DEG and -0.001 <= short <= CLIP_SHORT_M and abs(float(rel[0])) <= CLIP_ACROSS_M and -0.0006 <= up <= CLIP_UP_M
    return {"in_clip": bool(ok), "short_mm": round(short * 1e3, 1), "across_mm": round(float(rel[0]) * 1e3, 1), "up_mm": round(up * 1e3, 1), "tilt_deg": round(tilt, 1)}


def in_clip(inner, n, want) -> dict | None:
    """For the place's judge (rua/skills/place/judge.py): None when this is not the stage or the setting is off; else clip_numbers of item n as it lies now."""
    if not on() or not is_stage(want):
        return None
    from matterix_tasks.chemlab_embodied import crosswalk as X

    e = int(getattr(inner, "env_index", 0))
    sc = inner.env.scene
    art = sc[next(k for k in sc.keys() if IID in k and "grasp" not in k and "place" not in k)]
    i = list(art.body_names).index(LINK)
    lp = _np(art.data.body_link_pose_w)[e, i]
    o = sc[n]
    spec = X.asset_spec(inner.scene.assets[n]) if n in getattr(inner.scene, "assets", {}) else {}
    return clip_numbers(lp[:3], lp[3:7], _np(o.data.root_link_pos_w)[e], _np(o.data.root_link_quat_w)[e], float(spec.get("base_offset_m") or 0.0))


def channel_yaw(inner) -> float:
    """World yaw with which the plate's long side (its own x) lies along the channel (the stage link's y), as the stage stands now."""
    import math

    e = int(getattr(inner, "env_index", 0))
    sc = inner.env.scene
    art = sc[next(k for k in sc.keys() if IID in k and "grasp" not in k and "place" not in k)]
    R = _R(_np(art.data.body_link_pose_w)[e, list(art.body_names).index(LINK)][3:7])
    return float(math.atan2(R[1, 1], R[0, 1]))


def install(inner) -> dict:
    """At a room's open (room/port.py), setting on: the lab's own placing lays the plate lengthwise too.  The build stands every item at world yaw 0 unless its
    kind says otherwise (scene_builder.rest_yaw), and the helper, the reference answers and the starts write the plate with that: measured 12-23 05:30 in cuo's
    answer with the lengthwise stage, 'joint on: xrd_holder_1 .. along 4.0 mm, tilt 13.3 deg' = across, lying on the two lips.  Here the scene's rest_yaw for
    a plate at this stage is the channel's direction; everything else as the build has it.  Wrapped again when another part's restore has dropped it."""
    scene = inner.scene
    if getattr(scene.rest_yaw, "_host2_xrd_stage", False):
        return {"rest_yaw": "already"}
    yaw0 = scene.rest_yaw

    def rest_yaw(cid, t=None, _o=yaw0):
        try:
            k = str(getattr(t, "key", "") or "")
            if t is not None and str(cid).startswith("xrd_holder") and IID in k and k.endswith(":sample"):
                return channel_yaw(inner)
        except Exception:  # noqa: BLE001 - the build's answer stands
            pass
        return _o(cid, t)

    rest_yaw._host2_xrd_stage = True
    scene.rest_yaw = rest_yaw
    return {"rest_yaw": "a plate at the stage: the channel's direction", "now_deg": round(float(np.degrees(channel_yaw(inner))), 1)}


def rule_lines(cid, to) -> list:
    """The same rule in the place step's words (rua/skills/place/facts.py)."""
    if not on() or not is_stage(to):
        return []
    return [f"At this stage {cid} counts as placed only when it sits in the stage's clip: flat (within {CLIP_TILT_DEG:.0f} deg of the stage), its long edges under the "
            f"two lips, and its far end at most {CLIP_SHORT_M * 1e3:.0f} mm short of the back stop (the line [target] says how it lies to them once it is there)."]


NEAR_MM = (60.0, 40.0)                             # further from its place than this (sideways, in height) the clip is not spoken of


def now_word(inner, n, to, side_mm, up_mm) -> str | None:
    """For the live [target] line: how the plate lies to the clip, by the judge's own numbers (in_clip); None: another place, the setting off, or not near it.
    the start facts promised a "read-out" of these numbers that no text ever showed, and the line said only "20 mm sideways .. its place", within the 40 mm the same facts
    give: run3's 4 tries let the plate go 19.6 mm short of the stop, 3 called done() on that line ("within the 40 mm tolerance"), all MISPLACED."""
    if abs(float(side_mm)) > NEAR_MM[0] or abs(float(up_mm)) > NEAR_MM[1]:
        return None
    c = in_clip(inner, n, to)
    from rua.skills import _stage_turn as ST              # (HOST2_STAGE_TURN=1 only): how far its long side is turned off the channel
    return None if c is None else clip_words(c) + (ST.skew_word(inner, n) if ST.on() and not c["in_clip"] else "")


def clip_words(c) -> str:
    """Pure: clip_numbers' answer in words, each number with its limit."""
    if c["in_clip"]:
        return "it sits in the clip there"
    off = []
    if not -1.0 <= c["short_mm"] <= 1e3 * CLIP_SHORT_M:
        off.append(f"its far end is {abs(c['short_mm']):.1f} mm {'short of' if c['short_mm'] > 0 else 'past'} the back stop" + (f" ({1e3 * CLIP_SHORT_M:.0f} at most)" if c["short_mm"] > 0 else ""))
    if abs(c["across_mm"]) > 1e3 * CLIP_ACROSS_M:
        off.append(f"it lies {abs(c['across_mm']):.1f} mm beside the middle between the two lips ({1e3 * CLIP_ACROSS_M:.1f} at most)")
    if not -0.6 <= c["up_mm"] <= 1e3 * CLIP_UP_M:
        off.append(f"its base is {abs(c['up_mm']):.1f} mm {'over' if c['up_mm'] > 0 else 'under'} the clip's floor" + (f" ({1e3 * CLIP_UP_M:.0f} at most)" if c["up_mm"] > 0 else ""))
    if c["tilt_deg"] > CLIP_TILT_DEG:
        off.append(f"it is {c['tilt_deg']:.1f} deg off the clip's plane ({CLIP_TILT_DEG:.0f} at most)")
    return "it does not sit in the clip there" + (": " + ", ".join(off) if off else "")


# ---------------------------------------------------------------- on the stage
def repair(stage, root) -> dict:
    """The parts on the stage: {'shapes': collision shapes changed}.  Each is the build's own shape (a proxy cube), moved and stretched as a whole in the
    link's frame.  'already' when the stage has them so; a part that is not found raises: the build's own report names it."""
    from pxr import Gf, Usd, UsdGeom

    frame = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == LINK and p.IsA(UsdGeom.Xformable) and not p.IsA(UsdGeom.Gprim)), None)
    if frame is None:
        raise RuntimeError(f"xrd stage: no part '{LINK}' under {root}")
    done, here = [], []
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if p.IsA(UsdGeom.Gprim) and p.GetName().startswith(LINK + "__collision_"):
            xc = UsdGeom.XformCache()
            F = xc.GetLocalToWorldTransform(frame).GetInverse()
            M, par = xc.GetLocalToWorldTransform(p) * F, xc.GetLocalToWorldTransform(p.GetParent()) * F
            c = np.array(M.ExtractTranslation())
            w = which(c)
            if w is None:
                here += [which(c, new=True)] if which(c, new=True) else []
                continue
            (c0, s0), (c1, s1) = PARTS[w]
            k = [float(b) / float(a) for a, b in zip(s0, s1)]
            M = M * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*[-float(v) for v in c])) * Gf.Matrix4d().SetScale(Gf.Vec3d(*k)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*[float(v) for v in c1]))
            x = UsdGeom.Xformable(p)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(M * par.GetInverse())
            done.append(w)
    if not done and sorted(here) == sorted(PARTS):
        return {"shapes": 0, "already": True}                  # (asked of the stage: it can be made anew)
    if sorted(done) != sorted(PARTS):
        raise RuntimeError(f"xrd stage: {root}: parts changed {sorted(done)}, wanted {sorted(PARTS)}")
    return {"shapes": len(done)}


class StagePart:
    """host2's entry in the build's part list: before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = repair(stage, str(root))
                n = describe()
                print(f"[host2] xrd stage: {root}: the plate goes in lengthwise ({int(OUT_M * 1e3)} mm of it stay in front of the rails): {DONE[str(root)]}, description rows {n}", flush=True)
