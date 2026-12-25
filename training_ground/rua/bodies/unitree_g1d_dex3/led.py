"""HOST2_TURN_LED: the plan of a turn, led to a joint solution of its far end.  The plain plan (session._plan) goes from each point to the nearest joints of the next one: arm, column and
waist have five joints more than a pose needs, so where the waist happens to stand when the hand closes decides where that plan runs into a joint's end (a cabinet's bar, the same stand: 44 or 90 deg).  Here
the joints of the arc's end are looked for first, with the waist at several places, and the way is planned toward them; the hand's own way is the same arc.  Of the ways found the one counts that goes
furthest before the turning arm meets the body's own other arm (that hangs where it hangs: a hand pulled across the front met it at 58 of 90 deg); the room is not looked at, as in the plain plan."""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import numpy as np

from .leafway import PARTS, ROOM_M

SHARES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)          # ends looked at, as shares of the arc asked for, the furthest first
WAIST_RAD = (0.0, -0.8, 0.8, -1.6, 1.6)          # where the waist's turn starts from in the search for the end's joints
CLEAR_M = 0.005                                  # spheres of the two arms this far apart are clear of each other (they bulge out 1.5 .. 4 mm)
ROUNDS, BEYOND = 80, 0.06                        # rounds of the search from each start (200 in the reach check: the same ends were found with 80); the first look is this share of the arc past the plain plan's end
APART_RAD, TRIES, TRIES_WHOLE = 0.2, 3, 12                        # two solutions are different ones when a joint differs by this; so many of them, the nearest to the joints now first, are planned toward; for the whole arc and nine tenths of it all that were found (standards cabinet, right hand: 56 deg with 3; the whole 89 with 12, by the way to nine tenths carried on; + 1 s)


def on() -> bool:
    return os.environ.get("HOST2_TURN_LED", "0") == "1"


@functools.lru_cache(maxsize=1)
def _spheres() -> dict:
    with open(Path(__file__).resolve().parent / "model" / "spheres.json") as f:
        return {k: np.array(v, float) for k, v in json.load(f)["links"].items() if k.split("_")[0] in ("left", "right") and "shoulder" not in k}


def _near(a, b, room=CLEAR_M) -> bool:
    """Is a ball of a (x, y, z, r) nearer than room to one of b?"""
    d2 = (a[:, :3] ** 2).sum(1)[:, None] + (b[:, :3] ** 2).sum(1)[None] - 2.0 * a[:, :3] @ b[:, :3].T
    return bool((d2 < (a[:, 3, None] + b[None, :, 3] + room) ** 2).any())


OWN = ("torso_link", "head_link", "AGV_link", "LZ_ot_Link", "Pitching_Link", "Yaw_Link")


@functools.lru_cache(maxsize=1)
def _own() -> dict:
    with open(Path(__file__).resolve().parent / "model" / "spheres.json") as f:
        return {k: np.array(v, float) for k, v in json.load(f)["links"].items() if k in OWN}


def own_free(ses, sides, joints, Q, q0=None, leaf=None, per=0.0) -> tuple:
    """12-23 (a kept hand's thumb met the trunk, 30 N, with the base turned away; a hand on a cabinet's bar met the head, 132 N): (how many points of the way come before a HAND of these sides, palm and
    fingers, meets the robot's own trunk, head or chassis; the part met).  A part that a hand touches already at the first point does not count.  Not the forearm: this build filters elbow and wrist against
    trunk and head (they pass through each other, 6 to 17 mm on the way of a cupboard door that went to 89 deg), so it cannot be stopped there.  leaf (leafway.Leaf): what goes round with the hand is
    looked at against head and trunk too, per = the share of the turn from one point of the way to the next."""
    if not len(Q):
        return 0, None
    own, arm = _own(), {k: v for k, v in _spheres().items() if k.split("_")[0] in sides and "hand" in k}
    q0, skip, touch = q0 or ses.qdict(ses.tgt), None, set()
    for i, x in enumerate(Q):
        T, _ = ses.K.fk(dict(q0, **{n: float(v) for n, v in zip(joints, x)}), [*arm, *own])
        put = lambda d, k: np.hstack([d[k][:, :3] @ T[k][0].T + T[k][1], d[k][:, 3:]])          # noqa: E731
        a = np.vstack([put(arm, k) for k in arm])
        put_ = {k: put(own, k) for k in own}
        met = [k for k, b in put_.items() if _near(a, b)]
        if skip is None:
            skip = set(met)
        met = [k for k in met if k not in skip]
        if met:
            return i, "head" if met[0] == "head_link" else "torso" if met[0] == "torso_link" else "chassis"
        for k in PARTS if leaf is not None else ():
            b = put_[k]
            if leaf.gap(i * per, b[:, :3], b[:, 3]) < ROOM_M:
                if not i:
                    touch.add(k)
                elif k not in touch:
                    return i, ("head" if k == "head_link" else "torso") + " with the leaf it moves"
    return len(Q), None


def meets(ses, side, joints, q0, Q, two=False, leaf=None, per=0.0) -> tuple:
    """(how many points of the way come before the turning hand meets the robot itself, what of it is met): its other arm (elbow to fingertips on both sides), its head, trunk or chassis.  All of them and
    None when it does not, or when they touch already at the first.  two: the other arm goes along and holds something: that arm is not looked at.
    leaf, per: own_free."""
    n, part = own_free(ses, [side], joints, Q, q0, leaf, per)
    if not two and (k := _other_free(ses, side, joints, q0, Q[:n])) < n:
        return k, f"{'right' if side == 'left' else 'left'} arm"
    return n, part


def _other_free(ses, side, joints, q0, Q) -> int:
    sp = _spheres()
    mine, its = [[k for k in sp if k.startswith(s)] for s in (side, "right" if side == "left" else "left")]
    for i, x in enumerate(Q):
        T, _ = ses.K.fk(dict(q0, **{n: float(v) for n, v in zip(joints, x)}), mine + its)
        a, b = ([np.hstack([sp[k][:, :3] @ T[k][0].T + T[k][1], sp[k][:, 3:]]) for k in ks] for ks in (mine, its))
        a, b = np.vstack(a), np.vstack(b)
        if _near(a, b):
            return i if i else len(Q)
    return len(Q)


def path(ses, tasks, joints, q0, ref, m, have=0.0, make=None, leaf=None):
    """(Q, share, part) as session._plan gives them, or (None, have, None) when no led plan gets further than `have`.  A way ends where the hand would meet the robot itself; part: what it would meet there.  tasks: [the turning hand's, a kept one ..]; ref(task, s): the pose at share s; m: planned points of the
    whole arc; make(task, p, R): a task whose goal is that pose."""
    side, best, bq, end, two = tasks[0].side, have, None, None, len(tasks) > 1
    waist = [n for n in ses.torso if "torso" in n] or list(ses.torso[-1:])
    seeds = [None] + [dict(sd, **{waist[-1]: w}) for w in WAIST_RAD for sd in ses._seeds({side})[:1] + ses._elbow_seeds({side})[:1]]

    def solutions(s1, enough=99) -> list:
        goals, sols = [make(t, *ref(t, s1)) for t in tasks], []
        for sd in seeds:
            ok, q, _pe, _re = ses._ik_model(goals, joints, dict(q0, **(sd or {})), iters=ROUNDS)
            if ok and all(max(abs(q[n] - u[n]) for n in joints) > APART_RAD for u in sols):
                sols.append(q)
                if len(sols) >= enough:
                    break
        return sols

    if have + BEYOND < 1.0 and not solutions(have + BEYOND, 1):           # the joints have nothing a little further on either: the plain plan went as far as there is
        return None, have, None
    for share in SHARES:
        j = int(round(share * m))
        if j < 2 or j / m <= best + 0.5 / m:
            continue
        s1 = j / m
        sols = solutions(s1)
        for q in sorted(sols, key=lambda q: sum((q[n] - q0[n]) ** 2 for n in joints))[:TRIES if share < 0.9 else TRIES_WHOLE]:
            Q, s = ses._plan(tasks, joints, q0, lambda t, z: ref(t, z * s1), q_goal=q, m=j)
            if s >= 1.0 and j < m:                                  # and on from there as far as it goes
                Q2, s2 = ses._plan(tasks, joints, dict(q0, **{n: float(v) for n, v in zip(joints, Q[-1])}), lambda t, z: ref(t, s1 + z * (1.0 - s1)), m=m - j)
                Q = np.vstack([Q, Q2[1:]]) if len(Q2) > 1 else Q
            if (len(Q) - 1) / m <= best + 1e-9:
                continue
            n, part = meets(ses, side, joints, q0, Q, two, leaf, 1.0 / m)
            if (n - 1) / m > best + 1e-9:
                best, bq, end = (n - 1) / m, Q[:n], part
            if best >= s1 - 1e-9:
                return bq, best, end
    return bq, best, end


def remember(ses, side, axis, c, ang, plan) -> None:
    """12-23 (a standards cabinet: "allow 87 deg", asked for 87: "allow 85", nothing moved): the led plan that a refusal names its angle from, kept for the next turn."""
    ses._led_told = dict(side=side, axis=np.array(axis, float), c=np.array(c, float), ang=float(ang), p=ses.hand_pose(side)[0], tgt=ses.tgt.copy(), plan=plan)


def recall(ses, side, task, axis, c, ang):
    """The plan kept, cut to this turn, when it is the same turn from the same place and asks for no more than was told; else None.  It serves once."""
    from .session import OTHER

    k = ses.__dict__.pop("_led_told", None)
    if k is None or k["side"] != side or float(np.abs(k["axis"] - axis).max()) > 1e-4 or k["ang"] * ang <= 0:
        return None
    if float(np.linalg.norm(k["c"] - c)) > 1e-3 or float(np.linalg.norm(k["p"] - ses.hand_pose(side)[0])) > 3e-3 or float(np.abs(k["tgt"] - ses.tgt).max()) > 2e-3:
        return None
    Q, share, joints, tasks = k["plan"]
    end = (len(Q) - 1) * (ang / k["ang"]) / max(share, 1e-9)          # the point of the plan kept at which this turn ends
    if len(Q) < 2 or end > len(Q) - 1 + 0.1:
        return None
    at = np.linspace(0.0, min(end, len(Q) - 1), max(2, int(np.ceil(end)) + 1))
    Q = np.array(Q, float)
    return np.stack([np.interp(at, np.arange(len(Q)), Q[:, j]) for j in range(Q.shape[1])], axis=1), 1.0, joints, [task] + ([ses._keep_task(OTHER[side])] if len(tasks) > 1 else [])


def told_more(ses, side, task, axis, c, ang, told, now) -> tuple | None:
    """(HOST2_HELD_ASKED).  now: the share of this turn the plans made for it have; told: the plan kept when the closing was told how far the turn goes (bodies.goes_now), from this same place.  That plan as
    (Q, share, joints, tasks) where it goes further, else None.  The ends looked at are shares of the angle asked, so the same hold had 59 deg when 67 were asked and 44 when 69 were (rigaku's door, by hand)."""
    from .session import OTHER

    if not told or not told.get("asked") or told["side"] != side or float(np.abs(told["axis"] - axis).max()) > 1e-4 or told["ang"] * ang <= 0:
        return None
    if float(np.linalg.norm(told["c"] - c)) > 1e-3 or float(np.linalg.norm(told["p"] - ses.hand_pose(side)[0])) > 3e-3 or float(np.abs(told["tgt"] - ses.tgt).max()) > 2e-3:
        return None
    Q, share, joints, tasks = told["plan"]
    s = share * told["ang"] / ang
    return None if s <= now + 1e-3 or s > 1.0 + 1e-9 else (Q, min(1.0, s), joints, [task] + ([ses._keep_task(OTHER[side])] if len(tasks) > 1 else []))


def longer(ses, side, task, ref, m, now, swing=False, q0=None, leaf=None) -> tuple:
    """now = (Q, share, joints, tasks) as the turn control planned it (m: points of the whole arc) -> (Q, share, joints, tasks, part): the same, or a led plan that goes further.  swing: the hand goes round a
    line apart from it (a door's bar about its hinge): a way that meets the robot itself counts as far as that, and ends there (part: what it would meet: a hand went into the head with 132 N).
    q0: from these joints, the other hand empty (what a start text asks); None: from the joints now.  leaf: what goes round with the hand (leafway.Leaf)."""
    from .session import OTHER, _Task

    Q, have, joints, _tasks = now
    other, here, part = OTHER[side], q0 is None, None
    q0 = ses.qdict(ses.tgt) if here else q0
    held = here and ses.gripped(other)
    if swing and len(Q) > 1:
        n, part = meets(ses, side, joints, q0, Q, bool(held), leaf, have / (len(Q) - 1))
        if part is not None:
            have, now = have * (n - 1) / (len(Q) - 1), (Q[:n], have * (n - 1) / (len(Q) - 1), joints, _tasks)
    if have >= 1.0:
        return (*now, None)
    two = [task] + ([ses._keep_task(other)] if held else [])
    js = ses.torso + list(ses.arm[side]) + (list(ses.arm[other]) if held else [])
    Q2, s2, end = path(ses, two, js, q0, lambda t, s: ref(t, s) if t is task else t.ref(s), m, have=have, make=lambda t, p, R: _Task(t.side, t.local, t.p0, t.R0, p, R), leaf=leaf)
    return (*now, part) if Q2 is None else (Q2, s2, js, two, end)


def again(ses, side, plan, leaf=None) -> tuple:
    """(Q, share, joints, tasks, part): a way of the turn found elsewhere (the turn_room.py, which looks at elbow, head and trunk against the room and leaves the hand out), ended where the hand itself would
    meet the robot; part: what it would meet there."""
    Q, share, joints, tasks = plan
    if len(Q) < 2:
        return (*plan, None)
    n, part = meets(ses, side, joints, ses.qdict(ses.tgt), Q, len(tasks) > 1, leaf, share / (len(Q) - 1))
    return (*plan, None) if part is None else (Q[:n], share * (n - 1) / (len(Q) - 1), joints, tasks, part)
