"""HOST2_RIDERS_ALONG=1 (default 0 = as before): what sits in a part goes along when the helper sets that part.

The helper sets a door, a slide or a turning block at once (assist.set_door) and only then puts the body down, trying further back as long as something near it has moved (assist.stand).
What sits in the part's own places (a syringe in the pump's turning block, the spray dryer's collection vessel under its slide) had moved with the part: it was taken for touched by the
body in all five tries, written back to where the part had carried it away from, and the robot was left 0.2 m further back than its place (14 of 14 such parts in the whole answers of
12-23: an earlier version, an earlier version, an earlier version's spray task).  The vessel once came off its port that way: 58 degrees askew, the slide stuck at 34 of 50 mm, the next walk judged as a knock (k 105 of 176).
After a try of the model's own the snapshot from before it did the same: what the part carries was written back to its old place in the room.

The cartridge in the turning block fell out of its place at the first setting: the build's joint at that slot lets go when it is 30 mm out (71 mm here), and nothing took it again.

With 1, when the stretch sets a part (with HOST2_DOORS_FIRST=1, the part before the body):
  the body goes to its farthest place first, the scene is put back as it stood when the verb opened, the part is set, and what hangs on it by a fixed joint (a port's, or the build's at a
  slot that moves with its part) is set along with it in the same instant.  Else the joint is out by the part's whole way: the vessel, 50 mm out, was flung about under its cover until it was
  stuck there (2 of 3 openings, one of them with the body 0.2 m away).  What a slot's own rule holds is moved by the slot.  When all is still, these things are not "moved": neither the
  body's doing nor to be put back.  Everything else near the body is looked at as before."""
from __future__ import annotations

import math
import os

ENV, STILL_S, LOOKS = "HOST2_RIDERS_ALONG", 0.05, 8       # looked at every STILL_S seconds, at most so many times


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _fixed(inner) -> dict:
    """{body: {iid, _body: index of the link}} of all that hangs on an instrument's link by a fixed joint now: a port's own (skills_mount: a Luer cone, the vessel's nut) and the build's
    joint at a slot that moves with its part (occupant_follow: the cartridge in the turning block, the cuvette in the cell)."""
    mj, occ = inner.__dict__.get("_mount_joints"), getattr(inner, "_occ", None)
    out = {n: {"iid": j["iid"], "_body": j["_body"]} for n, j in (getattr(mj, "on", None) or {}).items() if j.get("_body") is not None}
    for n, j in (getattr(occ, "joints", None) or {}).items():
        if j.get("on"):
            s = occ.slots[j["slot"]]
            out[n] = {"iid": s["iid"], "_body": s["body"]}
    return out


def held_by(inner, units) -> set:
    """The bodies that a place of these instruments holds now (the lab's own slots; a port's fixed joint), and their caps."""
    e, out = int(getattr(inner, "env_index", 0)), set()
    preds = getattr(getattr(inner.env, "semantic_manager", None), "full_semantic_predicates", None) or {}
    for key, pr in list(preds.items()):
        if key.endswith("/SlotAttach") and key.split("/")[0] in units:
            for i, n in enumerate(list(getattr(pr, "object_names", None) or [])):
                if int(pr.attached[e, i]) >= 0:
                    out.add(n)
    out |= {n for n, j in _fixed(inner).items() if j["iid"] in units}
    return out | {f"{n}_cap" for n in out}


def step_back(port, station, snap, own_items=()) -> None:
    """The body at the farthest of the places it may stand at, so that the part can move; then the scene as it stood when the verb opened."""
    from . import assist as A

    SC, inner = port.SC, port._inner()
    ad, st = SC.STATE["adapter"], SC.stations(inner).get(station)
    if st is None:
        return
    backs = A.STANDOFF_M
    if os.environ.get("HOST2_SET_INTO", "0") == "1":
        backs = A._free_backs(port, st, backs, 0.0)[0]
    if backs:
        o0 = [float(c) for c in SC.env_origin(inner)]
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], 0.0, ad.v_default + backs[-1], st["facing_yaw"], st["direction_xy"])
        port.body[2], inner.station = station, station
        ad.place(port.body[0], x, y, o0[2], st["facing_yaw"], station)
        inner.hold(2 * float(inner.dt))
    A.put_back(port, snap, own_items=own_items)


def _link(inner, j) -> list:
    """The pose (x y z, qx qy qz qw) of the link a fixed joint holds its thing on."""
    from . import assist as A

    return [float(c) for c in A._t(inner.env.scene[j["iid"]].data.body_link_pose_w)[int(getattr(inner, "env_index", 0)), int(j["_body"])]]


def joined(inner) -> dict:
    """{body: (its joint, the joint's link now)}, before a part is written."""
    return {n: (j, _link(inner, j)) for n, j in _fixed(inner).items()}


def set_along(inner, was) -> list:
    """What a fixed joint holds, set where its link stands now (the joint never sees a gap).  -> the bodies set."""
    from . import assist as A

    e, done = int(getattr(inner, "env_index", 0)), []
    o0 = [float(c) for c in inner.env.scene.env_origins[e]]
    write = (inner.__dict__.get("_room_bores") or {}).get("write0") or A._god()[0]._write_pose      # the plain write: the room's own takes a place this near to the port for the port and does nothing
    for n, (j, l0) in was.items():
        l1 = _link(inner, j)
        if math.dist(l0[:3], l1[:3]) < 1e-5 and A._angle_deg(l0[3:], l1[3:]) < 0.01:
            continue
        for m in (n, f"{n}_cap"):
            if m in inner.env.scene.rigid_objects.keys():
                p = [float(c) for c in A._t(inner.env.scene[m].data.root_link_pose_w)[e]]
                to, q = A.goes_along(l1[:3], l1[3:], l0[:3], l0[3:], p[:3], p[3:])
                write(inner, m, tuple(to[i] - o0[i] for i in range(3)), tuple(q))
                done.append(m)
    return done


def go_along(port, doors, was=None) -> dict:
    """The parts have just been written (was: joined() from before): hold until what these instruments' places hold is still.  -> {body: [mm, deg]} of what the parts took along."""
    from . import assist as A

    inner = port._inner()
    names = held_by(inner, {d["unit"] for d in doors.values() if d.get("ok")})
    e, sc = int(getattr(inner, "env_index", 0)), inner.env.scene
    names = [n for n in names if n in sc.rigid_objects.keys()]

    def poses():
        return {n: [float(c) for c in A._t(sc[n].data.root_link_pose_w)[e]] for n in names}

    p0 = last = poses()
    set_along(inner, was or {})
    for _ in range(LOOKS if names else 0):
        inner.hold(STILL_S)
        now = poses()
        still = all(math.dist(now[n][:3], last[n][:3]) < 2e-4 and A._angle_deg(now[n][3:], last[n][3:]) < 0.2 for n in names)
        last = now
        if still:
            break
    out = {n: [round(math.dist(p0[n][:3], last[n][:3]) * 1e3, 1), round(A._angle_deg(p0[n][3:], last[n][3:]), 1)] for n in names}
    return {n: v for n, v in out.items() if v[0] > A.POS_TOL_M * 1e3 or v[1] > A.ROT_TOL_DEG}


def without(snap, riders):
    """The snapshot of the verb's opening without what the parts took along: it stands where it belongs now."""
    return snap if not snap or not riders else {**snap, "poses": {n: p for n, p in snap["poses"].items() if n not in riders}}
