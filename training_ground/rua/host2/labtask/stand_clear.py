"""Where the robot stands when a verb on a door or on a gas cylinder's valve or regulator begins (12-22; setting HOST2_STAND_CLEAR: "1" on, "0" off, not set = on
where walks are placed, HOST2_WALK_PLACE=1, i.e. training and its exams, off where the robot is driven to its station).

The automatic walk stops 6 cm from the middle of the station's front line, whatever comes next.  In front of a cupboard, a fridge or the GC oven that is
inside the swing of the door: measured on the ester task, the leaf meets the robot's body after 8 .. 42 % of its way (oven 4 % when it is to be shut), so nobody
could bring such a door to its asked place without driving the robot first, and in 100 tries of the training nobody did; and the grip of an open door is
0.58 .. 0.68 m to the side, where a hand gets in few orientations only.  With the setting on, a door verb begins with the body on the same line
  - beside the place where the grip (or free edge) is now: at most SIDE_M to its side, no further along the line than that needs,
  - for a door that is to be opened: with its free edge at most ROUND_M beyond the robot's middle on the side away from the hinge, where a hand gets round it,
  - as far back as the part's whole way needs to be free of the body (steps of 5 cm, the first that is enough), with 15 cm more in front of what leans with the trunk,
  - for a door that a push takes to its asked place (one that stands open and is to be shut): on the side the push has to come from, where there is such a place - free floor,
    clear of the door's way, the leaf within a hand's reach from there to the asked place (in 20 tries at shutting a cupboard the hand met the leaf from its inner side
    and pressed it open),
placed like the walk itself and with the hands waiting as after a walk; a valve verb with the body along the line as far as one hand needs to reach the wheel.  The
verb after it begins at the walk's own place again when the body stands further back than a walk ever stops, or beside it because it was put there for the door or
the valve.  Only the place where the body stands: nothing is said of how the thing is worked, and the robot may be driven in the verb as before.

before_verb(port, row) -> what was done ({} = nothing).  A body with something in its hands is left where it stands."""
from __future__ import annotations

import functools
import json
import math
import os
import types
from pathlib import Path

SETTING = "HOST2_STAND_CLEAR"
SHAPES = "HOST2_STAND_SHAPES"                               # 1: where the walking map calls such a proven place taken, the lab's real shapes are asked (_shapes_free); 0: the map alone
SHAPES_M = 0.005                                            # and this much room between them (a placed walk ends within 2 mm; at lab 4's fridge the body's low camera has 10 mm to the freezer)
WIDER = "HOST2_SHUT_WIDER"                                  # 1: the proven place at which a door is shut was found with the leaf at about 90 deg; one that stands wider has its grip further to the side
WIDER_M, WIDER_TO_M, WIDER_MOST_M = 0.43, 0.41, 0.10         # than an arm takes it: grip beyond the first to the side: the body goes along until it is at the second, by the third at most
WIDER_SPARE_M = 0.010                                       # and only so far that the better hand still reaches this far past the grip of the SHUT leaf
DOORS = "HOST2_DOOR_STANDS"                                 # 1: a door that is to be opened, and that this body's hand has opened in the lab, stands in front of the body as it stood then (proven)
BACKS = tuple(round(0.05 * i, 2) for i in range(0, 15))      # m further back than the walk's own standoff, tried in this order
SIDE_M = 0.40                                                # the grip no further to the side than this (beyond it the arms reach in few orientations: rua/bodies/*/reach_table.json, y 0.45 ..)
ROUND_M = 0.10                                               # a door to be opened: its free edge no further than this beyond the robot's middle, on the side away from its hinge: only from there
                                                             # a hand gets round the edge to the inner side (12-22: the oven's, 0.34 m to the right: refused from 0.00, done from -0.35)
FAR_M = 0.20                                                 # further back than the walk's largest step (host_side.WALK_BACK_M): the next verb starts at the station again
BESIDE_M = 0.10                                              # put further along the line than this for a door or a valve: the same
SPARE_M = 0.02                                               # a wheel's middle is this much inside the reach
_BESIDE: dict = {}                                           # station -> how far along its line the body was put here


def on() -> bool:
    v = os.environ.get(SETTING, "")
    return v == "1" if v else os.environ.get("HOST2_WALK_PLACE", "0") == "1"


def _where(port, st) -> tuple:
    """The body now against the walk's own place at the station: (m to its left, m further back, turned by rad)."""
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    x, y, yaw = ad.base_xy_yaw(bs)
    f = float(st["facing_yaw"])
    x0, y0 = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], 0.0, ad.v_default, f, st["direction_xy"])
    dx, dy = x - x0, y - y0
    return -dx * math.sin(f) + dy * math.cos(f), -(dx * math.cos(f) + dy * math.sin(f)), (yaw - f + math.pi) % (2 * math.pi) - math.pi


def before_verb(port, row) -> dict:
    if not on() or getattr(port, "Q", None) is None or not getattr(port, "body", None) or row.get("verb_class") == "base":
        return {}

    def job():
        import torch

        with torch.inference_mode():
            return _before(port, row)
    try:
        return port.Q.submit(job, timeout=600.0) or {}
    except Exception as exc:  # noqa: BLE001 - the verb begins where the robot stands
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def carried(inner, names) -> list:
    """Those of the things two fingers press on that go with the hand.  A hand left on the instrument it worked last holds nothing (12-22: the oven was to be opened
    right after it was shut, a thumb and a finger still lay on the instrument, and the body stayed 0.36 m back with its arm in the way)."""
    objs = getattr(getattr(getattr(inner, "env", None), "scene", None), "rigid_objects", None)
    return list(names) if objs is None else [n for n in names if n in objs.keys()]


def _before(port, row) -> dict:
    from . import assist as AS

    inner = port._inner()
    station = row.get("station") or port.body[2]
    st = port.SC.stations(inner).get(station)
    if st is None:
        return {}
    if port.body[2] == station:                          # a place a hand gets to only from elsewhere on the line (rua/bodies/<body>/stands.json)
        from . import stands as SD

        r = SD.begin(port, row, station, st)
        if r is not None:
            return r
        from . import start_reach as SRE               # HOST2_START_REACH: a pipetting or a pour begins where one hand reaches all its points

        r = SRE.begin(port, row, station, st)
        if r is not None:
            return r
    if carried(inner, AS.hands_hold(port)) and not (row.get("verb_class") == "door" and held_door()):
        if row.get("verb_class") not in ("door", "valve", "regulator") and abs(_BESIDE.get(station, 0.0)) > BESIDE_M and port.body[2] == station and abs(_where(port, st)[0]) > BESIDE_M:
            return stand_at(port, station, st, 0.0, None, {"why": "the verb before it ended away from the place where a walk stops"})
        put = _HELD_AT.pop(station, None) if row.get("verb_class") not in ("door", "valve", "regulator") else None      # HOST2_HELD_DOOR_STAND: a door verb with a full hand has set the body back;
        if put and port.body[2] == station and put[1] > FAR_M and all(abs(a - b) < 0.03 for a, b in zip(_where(port, st), put)):      # what comes next with that thing begins at the walk's own place again
            return stand_at(port, station, st, 0.0, None, {"why": "the verb before it ended away from the place where a walk stops", "was": [round(c, 3) for c in put]})
        return {}
    if row.get("verb_class") == "door":
        return _door(port, row, station, st)
    if row.get("verb_class") in ("valve", "regulator"):
        return _valve(port, row, station, st)
    left, back, _turn = _where(port, st)
    beside = _BESIDE.pop(station, 0.0)
    if port.body[2] != station or (back <= FAR_M and not (abs(beside) > BESIDE_M and abs(left) > BESIDE_M)):
        return {}
    return _stand(port, station, st, 0.0, None, {"why": "the verb before it ended away from the place where a walk stops", "was": [round(left, 3), round(back, 3)]})


def _reach(ad, bs, inner):
    """points in the robot's axes -> which of them a hand gets to (palm sideways or down), by the body's reach table."""
    import numpy as np

    from rua.skills import _facts as AF

    tab = AF.reach_table(types.SimpleNamespace(ad=ad, spec=ad.spec, inner=inner))
    if tab is None or "max_x_m" not in tab:
        return None
    Z, Y = np.asarray(tab["z_m"], float), np.asarray(tab["y_own_side_m"], float)
    M = np.maximum(*[np.array([[0.0 if v is None else v for v in r] for r in tab["max_x_m"][k]], float) for k in ("side", "palm_down")])

    def ok(p):
        i = np.clip(np.searchsorted(Z, p[:, 2]) - 1, 0, len(Z) - 2)
        i = np.where(np.abs(Z[i + 1] - p[:, 2]) < np.abs(Z[i] - p[:, 2]), i + 1, i)
        best = np.full(len(p), -9.0)
        for sg in (1.0, -1.0):
            y = sg * p[:, 1]
            j = np.clip(np.searchsorted(Y, y) - 1, 0, len(Y) - 2)
            w = np.clip((y - Y[j]) / (Y[j + 1] - Y[j]), 0.0, 1.0)
            r = (1.0 - w) * M[i, j] + w * M[i, j + 1]
            best = np.maximum(best, np.where((y < Y[0] - 0.05) | (y > Y[-1] + 0.05), -9.0, r))
        return (best >= p[:, 0]) & (p[:, 2] > Z[0]) & (p[:, 2] < Z[-1])
    return ok


def _floor(port, st, f, x0, y0):
    """(m to the left, m back) of the walk's own place -> is the floor free for the body there (the room's walking map), or None without a room."""
    try:
        _room, occ = port.SC.room_nav()
        fp, inner = port.SC.body_footprint(), port._inner()
    except Exception:  # noqa: BLE001 - no room: a single bench in an empty hall
        return lambda to, b: True
    if fp is None:
        return lambda to, b: True
    return lambda to, b: occ.box_free(port.SC.to_room_xy(inner, (x0 - math.sin(f) * to - math.cos(f) * b, y0 + math.cos(f) * to - math.sin(f) * b)), f, fp, 0.02)


def _shapes_free(port, x, y, f, beside=None) -> bool:
    """Would the body, as it holds itself now, stand free of the lab's things at (x, y) facing f?  Asked for a proven place only: the walking map draws each thing as one upright box
    round everything it has and the body as a rectangle; between lab 4's freezer and the fridge from which that place was proven these two overlap by 0.13 m, the real shapes do not.
    First what stands in the body's rectangle there (beside: and this much round it, m: an arm may stand out of the rectangle: 12-23, lab 4's fridge door met by a wrist 2 cm outside it); then each of these things is held, as a box, against the body's own shapes where the body is now (moved by the same way back)."""
    import numpy as np

    from rua.host2.room import nav as N

    _shapes_free.met = []
    try:
        import carb
        from omni.physx import get_physx_interface, get_physx_scene_query_interface
        from pxr import Usd, UsdGeom

        from isaaclab.sim.utils.stage import get_current_stage
        from rua.skills.door import swing as SW

        ad, o, q = port.SC.STATE["adapter"], np.asarray([float(v) for v in port.SC.env_origin(port._inner())]), get_physx_scene_query_interface()
        fp, own = port.SC.body_footprint(), str(ad.body_path(port.body[0])).rstrip("/") + "/"
        if fp is None:
            return False
        there, here, near = np.array([x + o[0], y + o[1], 0.0]), ad.base_xy_yaw(port.body[0]), {}
        turn = lambda a: np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])  # noqa: E731

        def ask(c, R, half, take):
            got = []

            def rep(h):
                if str(h.collision).startswith(own) == (take == "body"):
                    got.append((str(h.collision), str(h.rigid_body)))
                return True
            a, b, c_, w = SW.mat_quat(R)
            q.overlap_box(carb.Float3(*[float(v) for v in half]), carb.Float3(*[float(v) for v in c]), carb.Float4(float(a), float(b), float(c_), float(w)), rep, False)
            return got
        mid = there + turn(f) @ np.array([0.5 * (fp[0] + fp[1]), 0.5 * (fp[2] + fp[3]), 0.5 * (N.Z_HI + N.Z_LO)])
        by = SHAPES_M if beside is None else float(beside)
        near = ask(mid, turn(f), (0.5 * (fp[1] - fp[0]) + by, 0.5 * (fp[3] - fp[2]) + by, 0.5 * (N.Z_HI - N.Z_LO)), "things")
        st, back = get_current_stage(), turn(float(here[2]) - f)
        boxes, xc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"]), UsdGeom.XformCache()
        for path, body in sorted(set(near)):
            p, b = st.GetPrimAtPath(path), st.GetPrimAtPath(body)
            r, M = boxes.ComputeUntransformedBound(p).ComputeAlignedRange(), np.array(xc.GetLocalToWorldTransform(p), float)
            if b and b.IsValid():                                # a body stands where the physics has it, not where the stage was built
                now = get_physx_interface().get_rigidbody_transformation(body)
                if now.get("ret_val"):
                    B = np.array(xc.GetLocalToWorldTransform(b), float)
                    B[:3, :3] /= np.linalg.norm(B[:3, :3], axis=1, keepdims=True)
                    P = np.eye(4)
                    P[:3, :3], P[3, :3] = _q2R(now["rotation"]).T, [float(v) for v in now["position"]]
                    M = M @ np.linalg.inv(B) @ P
            lo, hi, size = np.array(r.GetMin(), float), np.array(r.GetMax(), float), np.linalg.norm(M[:3, :3], axis=1)
            c, R = np.append(0.5 * (lo + hi), 1.0) @ M, (M[:3, :3] / size[:, None]).T
            c = np.array([float(here[0]), float(here[1]), 0.0]) + back @ (c[:3] - there)
            got = ask(c, back @ R, 0.5 * (hi - lo) * size + SHAPES_M, "body")
            if got and _shapes_free.again is not None and not _shapes_free.again(path, set(got), there, f, here, SHAPES_M):      # start_reach.py drawn_meets
                got = []
            if got:
                _shapes_free.met.append([path, got[0][0]])
        return not _shapes_free.met
    except Exception as exc:  # noqa: BLE001 - no simulator to ask: the map's word stands
        _shapes_free.met = [repr(exc)[:200]]
        return False


_shapes_free.again = None                                    # a second look at a thing whose one box is met: (path, own shapes met, place, facing, the body now, room m) -> is it met


def _room_there(port, x, y, f) -> bool:
    """_shapes_free with the arms as the walk to that place carries them (assist.stand: tucked first, then set down; the hands come up there as far as there is room: ready_pose).
    Not free: the hands as they were for the rule that follows."""
    from . import assist as AS

    with AS._Hold(port):
        AS._walk_pose(port)
        if _shapes_free(port, x, y, f):
            return True
        AS.ready_pose(port)
    return False


def _q2R(q):
    import numpy as np

    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _door(port, row, station, st) -> dict:
    import numpy as np

    from rua.host2.labtask import scene_port as SP
    from rua.skills.door import swing as SW
    from rua.skills._facts import hinge_off
    from rua.skills.door.facts import free_edge

    inner, g = port._inner(), row.get("gesture") or {}
    iid, joint, goal = row.get("instrument"), g.get("joint"), g.get("target")
    if iid and not joint:                                # a storage door names no joint (room/port.py session): the first one of that part
        art = port._articulation(iid)
        joint = next((j for j in (art[0].joint_names if art is not None else ()) if str(g.get("part") or "door") in j), None)
    v = inner.attach_gestures().runner.joint_value(iid, joint) if iid and joint else None
    part = SW.load(inner, iid, joint, lambda: SP.facts_context(port, row, None)) if v is not None and goal is not None else None
    if part is None or part.slide:
        return {}
    v, goal = float(v), float(goal)
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    o0 = np.asarray([float(c) for c in port.SC.env_origin(inner)])
    left, back, turn = _where(port, st)
    if port.body[2] != station or abs(turn) > math.radians(2.0):
        r = _stand(port, station, st, 0.0, None, {})      # not on the line, or turned: from the walk's own place
        if r.get("why_not"):
            return r
        left, back, turn = _where(port, st)
    f = float(st["facing_yaw"])
    ahead, side = np.array([math.cos(f), math.sin(f), 0.0]), np.array([-math.sin(f), math.cos(f), 0.0])
    x, y, _yaw = ad.base_xy_yaw(bs)
    grip = part.boxes(v)[grip_index(part)]
    y_a = float((grip[0] + o0 - np.array([x, y, 0.0])) @ side) + left      # the grip to the left of the walk's own place
    to = math.copysign(max(0.0, abs(y_a) - SIDE_M), y_a)                 # how far to the left the body goes
    hits = SW.body_hits(types.SimpleNamespace(ad=ad, bs=bs, _o0=lambda: o0))
    share, at, what = SW.free_way(part, v, goal, hits)
    if share is None:
        return {}
    lean = SW.leaning(hits, x - o0[0], y - o0[1], under=getattr(ad, "LEGS_M", None))      # SW.LOW_M is a chassis' height; legs go up to the hips and do not lean

    def off(b):                                          # the part moved = the body moved the other way
        return ahead * (b - back) - side * (to - left)
    known = proven(getattr(ad, "name", None), "open" if (goal - v) * part.opening(v) > 0.0 else "shut", (iid, g.get("part") or "door")) if stands_on() else None
    if known is not None:
        h_ = np.asarray(part.point, float) + o0 - np.array([x, y, 0.0])
        t_, b_ = to_bring((float(h_ @ ahead), float(h_ @ side)), known, left, back)
        wide = wider(y_a - t_) if (goal - v) * part.opening(v) <= 0.0 and os.environ.get(WIDER, "0") == "1" else 0.0
        ok = _reach(ad, bs, inner) if wide else None
        if ok is not None:
            there = SW.free_way(part, v, goal, hits, ahead * (b_ - back) - side * (t_ - left))[0]
            shut = np.asarray(part.boxes(goal)[grip_index(part)][0], float) + o0 - np.array([x, y, 0.0])
            shut = np.array([float(shut @ ahead), float(shut @ side), float(shut[2])])
            for w, db in wider_ways(wide):
                if (bool(ok((shut + np.array([b_ + db - back + WIDER_SPARE_M, left - t_ - w, 0.0]))[None])[0])
                        and SW.free_way(part, v, goal, hits, ahead * (b_ + db - back) - side * (t_ + w - left))[0] >= there
                        and _floor(port, st, f, x + math.sin(f) * left + math.cos(f) * back, y - math.cos(f) * left + math.sin(f) * back)(t_ + w, b_ + db)):
                    t_, b_ = t_ + w, b_ + db
                    break
        if abs(t_ - left) < 0.03 and abs(b_ - back) < 0.03:
            return {}
        x0, y0 = x + math.sin(f) * left + math.cos(f) * back, y - math.cos(f) * left + math.sin(f) * back
        if _floor(port, st, f, x0, y0)(t_, b_) or os.environ.get(SHAPES, "0") == "1" and _room_there(port, x0 - math.sin(f) * t_ - math.cos(f) * b_ - float(o0[0]), y0 + math.cos(f) * t_ - math.sin(f) * b_ - float(o0[1]), f):
            r = _stand(port, station, st, t_, (round(b_, 3),), {"as_opened_before": True, "free_before": round(share, 3), "met": what, "was": [round(left, 3), round(back, 3)]})
            if not r.get("why_not"):
                return dict(r, free_now=round(SW.free_way(part, v, goal, hits)[0], 3))
    pick, floor = None, None
    if abs(float(part.axis[2])) > 0.9:                   # it swings about the vertical: from which side it is pushed depends on where the robot stands
        floor = _floor(port, st, f, x + math.sin(f) * left + math.cos(f) * back, y - math.cos(f) * left + math.sin(f) * back)
        R, base = np.stack([ahead, side, np.array([0.0, 0.0, 1.0])]), np.array([x, y, 0.0]) - o0 * np.array([1.0, 1.0, 0.0])
        reach = _reach(ad, bs, inner)
        xy = (getattr(ad, "READY_XY_M", None) or ((0.22, 0.25),))[0]
        z = (getattr(ad, "READY_Z_M", None) or (1.15,))[0]
        if reach is not None:
            tos = tuple(round(y_a + 0.05 * i, 3) for i in range(-16, 17))
            n = 0
            for t_, b_ in SW.pushing_side(part, v, goal, lambda p, t, b: (np.asarray(p) - base) @ R.T + np.array([b - back, left - t, 0.0]), lambda q: np.asarray(q) @ R.T,
                                          [(xy[0], xy[1], z), (xy[0], -xy[1], z)], reach, tos, BACKS, **({"wait": SW.WAIT_TRUE_M} if hinge_off(inner, iid, joint).any() else {})):
                shift = ahead * (b_ - back) - side * (t_ - left)
                if not floor(t_, b_):
                    continue
                n += 1
                if SW.free_way(part, v, goal, hits, shift)[0] >= 1.0:
                    pick = (t_, b_)
                    break
                if n > 60:
                    break
    if pick is not None:
        to = pick[0]
    b = pick[1] if pick is not None else SW.stand_back(part, v, goal, hits, lean, off, BACKS)[0]
    if pick is None and floor is not None and (goal - v) * part.opening(v) > 0.0:       # to be opened: a hand has to get round the free edge
        for t_ in round_the_edge(*(float((np.asarray(q, float) + o0 - np.array([x, y, 0.0])) @ side) + left for q in (free_edge(part, v), part.point)), to):
            to, b_ = t_, SW.stand_back(part, v, goal, hits, lean, lambda b, t=t_: ahead * (b - back) - side * (t - left), BACKS)[0]
            if b_ is not None and floor(t_, b_):
                b = b_
                break
        else:
            to = math.copysign(max(0.0, abs(y_a) - SIDE_M), y_a)
    info = {**({"pushes_from": "this side"} if pick is not None else {}), "free_before": round(share, 3), "met": what, "met_at": None if at is None else round(float(at), 3), "was": [round(left, 3), round(back, 3)]}
    if share >= 1.0 and abs(to - left) < 0.03 and (abs(b - back) < 0.03 or (pick is None and back <= FAR_M and SW.free_way(part, v, goal, lean, off(back - SW.LEAN_M))[0] >= 1.0)):
        return {}
    r = _stand(port, station, st, to, tuple(round(b + d, 3) for d in (0.0, 0.05, 0.10)), info)
    r["free_now"] = round(SW.free_way(part, v, goal, hits)[0], 3)
    return r


def round_the_edge(edge, hinge, to) -> list:
    """How far to the left the body goes for a door that is to be opened, the best first: its free edge at most ROUND_M beyond the robot's middle, on the side away from
    the hinge; nearer to the old place where the floor is not free.  (m to the left: the edge, the hinge, the place without this rule.)"""
    s = 1.0 if hinge >= edge else -1.0
    far = (to - edge) * s                                # how far the edge is beyond the robot's middle
    if far <= ROUND_M:
        return []
    return [round(to - s * (far - ROUND_M) * q, 3) for q in (1.0, 0.75, 0.5, 0.25)]


def grip_index(part) -> int:
    """The piece of the part a hand goes to: the box farthest out from the leaf's plane that is not the leaf (a bar), else the leaf."""
    import numpy as np

    if getattr(part, "grip_i", None) is not None:        # (HOST2_FITS_SHUT=2, rua/skills/door/shutfits.py mark): the piece the start text calls its grip
        return part.grip_i
    B = part.boxes(part.v0)
    big = max(range(len(B)), key=lambda i: float(np.prod(B[i][2])))
    c, R, h = B[big]
    k = int(np.argmin(h))
    off = [(abs(float((b[0] - c) @ R[:, k])) - h[k], i) for i, b in enumerate(B) if i != big]
    off = [(d, i) for d, i in off if d > 0.02]
    return max(off)[1] if off else big


def proven(body, way="open", door=None):
    """{"unit:part": [x, y] of the hinge in the robot's axes} from where this body's hand has opened that door (rua/bodies/<body>/door_stands.json; no file: none).
    12-23: way "shut": the same for a door that is to be shut (the file's table "shut"; none named = the rule below, as before).
    the file's "by_switch": {"HOST2_...": {"open": {..}, "with": "HOST2_.."}}: rows that stand in place of the others' while that switch (and the one it goes with) is 1.
    door=(unit, part): that one's place or None.  The rows' "door" of a cupboard with two leaves is its left leaf, which the two-verb form (leaves.py, HOST2_RIGHT_LEAF) calls "door_left"."""
    p = Path(__file__).resolve().parents[2] / "bodies" / str(body) / "door_stands.json"
    d = _stands_file(p, p.stat().st_mtime_ns) if p.is_file() else {}
    rows = dict(d.get(way) or {})
    for sw, more in (d.get("by_switch") or {}).items():
        if all(os.environ.get(n, "0") == "1" for n in (sw, more.get("with") or sw)):
            rows.update(more.get(way) or {})
    out = {k: tuple(float(c) for c in e["hinge"]) for k, e in rows.items()}
    if door is None:
        return out
    return out.get(f"{door[0]}:{door[1]}") or (out.get(f"{door[0]}:door") if door[1] == "door_left" else None)


@functools.lru_cache(maxsize=None)
def _stands_file(p, _stamp) -> dict:
    return json.loads(p.read_text())


def to_bring(now, want, left, back) -> tuple:
    """What is at `now` ([ahead, to the left] of the body, which stands `left` / `back` from the walk's own place) comes to `want` -> (left, back) of the body then: further to the left, a thing is further
    to its right; further back, a thing is further ahead."""
    return left + now[1] - want[1], back + want[0] - now[0]


def wider(y) -> float:
    """HOST2_SHUT_WIDER=1: the grip of a leaf that is to be shut lies y m to the body's left at its proven place -> how far to the left the body goes from there (0: it stays).  run5 and run6, closings of doors that began at
    95 deg or wider: 10 of 14 done against 246 of 249 of those under 95 (the rigaku's not counted); the hold that takes the leaf round (fingers forward, palm toward it) has no joints beyond 0.44 m."""
    return 0.0 if abs(y) <= WIDER_M else math.copysign(min(abs(y) - WIDER_TO_M, WIDER_MOST_M), y)


def stands_on() -> bool:
    return os.environ.get(DOORS, "0") == "1"


def _valve(port, row, station, st) -> dict:
    import numpy as np

    from matterix_tasks.chemlab_embodied import scene_more as SMO
    from rua.skills import _facts as AF

    inner = port._inner()
    sc, cid = inner.scene, (row.get("args") or [row.get("item")])[0]
    asset = (getattr(sc, "cylinders", {}) or {}).get(cid, (None,))[0]
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    tab = AF.reach_table(types.SimpleNamespace(ad=ad, spec=ad.spec, inner=inner))
    left, back, turn = _where(port, st)
    if asset is None or tab is None or abs(turn) > math.radians(2.0) or port.body[2] != station:
        return {}
    o, yaw = sc.cylinder_pose(cid)
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(o, float) + np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(SMO.cylinder_parts(asset)["handwheel" if row.get("verb_class") == "valve" else "knob"], float)
    a = [float(q) for q in ad.to_action(bs, p + np.asarray([float(q) for q in port.SC.env_origin(inner)]))]

    def spare(d):                                       # reach of the better hand past the wheel with the body d further to the left, at the walk's own standoff
        r = [AF.reach_x(tab, k, sg * (a[1] - (d - left)), a[2]) for k in ("side", "palm_down") for sg in (1.0, -1.0)]
        return max([v for v in r if v is not None] or [-9.0]) - (a[0] - back)
    if spare(left) >= SPARE_M and back <= FAR_M:
        return {}
    ways = sorted((round(0.05 * i, 2) for i in range(-14, 15)), key=abs)
    to = next((d for d in ways if spare(d) >= SPARE_M), None)
    if to is None:
        to = max(ways, key=lambda d: (round(spare(d), 3), -abs(d)))
    if abs(to - left) < 0.03 and back <= FAR_M:
        return {}
    return _stand(port, station, st, to, None, {"reach_past_it_before": round(spare(left), 3), "reach_past_it_now": round(spare(to), 3), "was": [round(left, 3), round(back, 3)]})


def _stand(port, station, st, left, backs, info) -> dict:
    from . import assist as AS

    f, d = float(st["facing_yaw"]), st["direction_xy"]
    u = left * (-math.sin(f) * float(d[0]) + math.cos(f) * float(d[1]))      # the station's line runs along direction_xy
    if held_door() and carried(port._inner(), AS.hands_hold(port)):
        for b in backs or (0.0,):
            r = stand_at(port, station, st, u, float(port.SC.STATE["adapter"].v_default) + b, info)
            if not r.get("why_not"):
                _HELD_AT[station] = (left, b)
                break
        return r
    with AS._Hold(port):
        b = AS.stand(port, station, **({"backs": backs} if backs else {}), u=u)
        r = AS.ready_pose(port) if b.get("ok") else {}
    if b.get("ok"):
        _BESIDE[station] = left
    return dict(info, u_m=round(u, 3), back_m=b.get("back_m"), arrival=r.get("arrival"), **({} if b.get("ok") else {"why_not": b.get("why_not")}))


_HELD_AT = {}                   # station -> (to the left, back) of the walk's own place, where a door verb with a full hand has set the body


def held_door() -> bool:
    """HOST2_HELD_DOOR_STAND=1 (default 0): a door verb that begins with a thing in a hand begins at the place where the same verb begins with empty hands; the thing goes with the body as on every walk
    (stand_at).  run5 and run6: with a thing in a hand 56 of 71 door verbs done, with none 1406 of 1466; the X-ray instrument's door asked open: 4 of 13 with the plate in the right hand, from where the walk stops,
    and 8 of 8 with empty hands, from 0.13 m along the line and 0.25 m further back."""
    return os.environ.get("HOST2_HELD_DOOR_STAND", "0") == "1"


def stand_at(port, station, st, u, v, info) -> dict:
    """The body at (u, v) of the station's line, upright, the hands as after a walk; what a hand holds goes with it as on every walk.  v None: the walk's own distance.
    Lost on the way: set into the hand once more by the helper's own hand-over (assist.give), so that the verb does not begin without its item."""
    from . import assist as AS, stands as SD

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    f, d = float(st["facing_yaw"]), st["direction_xy"]
    left = u * (-math.sin(f) * float(d[0]) + math.cos(f) * float(d[1]))
    v = float(ad.v_default) if v is None else float(v)
    was = _where(port, st)
    out = dict(info, u_m=round(u, 3), v_m=round(v, 3), was=[round(was[0], 3), round(was[1], 3)])
    with AS._Hold(port):
        had = carried(inner, AS.hands_hold(port))
        if not had:
            b = AS.stand(port, station, backs=tuple(round(v - float(ad.v_default) + q, 3) for q in (0.0, 0.05, 0.10)), u=u)
            out["back_m"] = b.get("back_m")
        elif math.hypot(was[0] - left, was[1] - (v - float(ad.v_default))) <= SD.NEAR_M and abs(was[2]) < math.radians(2.0):
            b = {"ok": True}
        else:
            AS._walk_pose(port)
            bs.walk_whole = True
            try:
                o = ad.act(bs, {"control": "base", "station": station, "u_m": u, "v_m": v})["outcome"]
            finally:
                bs.walk_whole = False
            b = {"ok": o.get("status") == "reached", "why_not": (o.get("message") or o.get("reason") or "")[:160]}
            port.body[2] = station
        r = AS.ready_pose(port)
        lost = [n for n in had if n not in AS.hands_hold(port)]
        for n in lost:
            item = next((c for c, m in (getattr(inner.scene, "containers", None) or {}).items() if m == n), n)
            out.setdefault("again", []).append({"item": item, **{k: q for k, q in AS.give(port, item).items() if k in ("ok", "hand", "grip", "why_not")}})
    if b.get("ok"):
        _BESIDE[station] = left
    return dict(out, arrival=r.get("arrival"), **({"held": had} if had else {}), **({} if b.get("ok") else {"why_not": b.get("why_not")}))


def wider_ways(wide) -> list:
    """[(how far along, how far back)] tried for it: all of it, then less."""
    return [(wide * c, db) for c in (1.0, 0.75, 0.5, 0.25) for db in (0.0, 0.02)]
