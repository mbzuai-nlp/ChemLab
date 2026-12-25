"""The arms and the torso come in before the base moves: what around.fold does with HOST2_COME_IN=1; 0 = fold as it was.

Why: of 1259 base moves inside hand verbs of the training of 22 Dec 204 were refused because the arms or the torso did not come in,
and nothing of it was a rule of the lab:
  * 58 times "no carry pose for the hand with the orientation it has now".  In 55 of them the hand was level and the TORSO leaned 15 .. 83 deg and was turned: the
    arm was asked beside the chassis with the torso still leaning, the torso was set upright after it.  And a torso set upright alone tips what the hand holds by
    the lean.  Now the torso and the arm of a hand that holds something come in as one motion: the hand keeps its orientation all the way (turned about the
    vertical only, when the arm has no place for it as it points: what it holds stays as upright as it is), the torso is upright at its end.
  * 124 times the arm, the head or the torso met what the robot stands in front of (a shelf, a sash, a door leaf) on the way in.  A person steps back first.  Now
    the robot does: straight back as it stands, the arms where they are, as far as they need to be clear and only as far as that way is free (looked at with the
    finder's picture: every link and what the hands hold against the room as it stands now; the contact rule holds while it drives).
Nothing is carried through anything: what is not free is not driven, and the refusal says what is in the way.  No name of a thing or a place is known here."""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import spec as S

ENV = "HOST2_COME_IN"
ENV_LOOKS = "HOST2_COME_IN_LOOKS"           # the most ways come_in looks at before it answers with the best of them; 0 = every one, as before
TURNS_DEG = (0, 20, -20, 45, -45, 70, -70, 90, -90, 135, -135, 180)      # about the vertical, as bodies.G1D.WALK_TURNS_DEG (a walk the driver makes)
BACK_MAX_M, BACK_STEP_M = 0.60, 0.015       # ours: how far straight back it is looked at, and in which steps
BACK_CLEAR_M = 0.06                         # ours: that far from everything the arms have room to come in
BACK_LEAST_M = 0.06                         # ours: less than this is no step back
BACK_SPARE_M = 0.015                        # ours: kept from the first thing in the way behind
NEARLY = 0.9                                # ours: this much of the hand's way solved: the rest is a swing of the joints, looked at as such
TILT_MORE_DEG = 15.0                        # as around.TILT_FREE_DEG: a held thing may lean this much more on the way than where it is
UPPER = ("shoulder", "elbow", "wrist", "hand", "head", "torso", "held")      # what must be clear before the arms come in (the chassis stands on the floor)
IN_THE_WAY = ("in_the_way", "goal_inside", "contact", "no_progress")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def most_looks() -> int:
    try:
        return max(0, int(os.environ.get(ENV_LOOKS) or 0))
    except ValueError:
        return 0


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def leans(ses, tol) -> bool:
    q = ses.qdict()
    return any(abs(math.degrees(q[n])) > tol for n in (S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT))


def places(ses, side, q_up, R0, z0, elbows=False):
    """The places beside the chassis front where this hand can be with the torso upright (q_up), nearest turn about the vertical first:
    [(turn, point, palm rotation, arm angles)], all solved at once; checked on the session's own model.  elbows: with other places of the elbow too."""
    from rua.bodies._twohand.around import Moving

    joints = list(ses.arm[side])
    ids = [ses.J[n] for n in joints]
    sy = 1.0 if side == "left" else -1.0
    h = sum(float(q_up[n]) for n in S.COLUMN_JOINTS)
    zs = [float(np.clip(z0 - h, *S.CARRY_Z_RANGE_M)), *S.CARRY_Z_TRY_M]
    from . import kin as KM

    mv = Moving({"root": KM.ROOT, "kids": ses.K.kids}, q_up, joints, ses.lo[ids], ses.hi[ids])
    goals = [(t, np.array([x, sy * y, z + h]), rz(t) @ R0) for t in TURNS_DEG for y in S.CARRY_Y_TRY_M for z in zs for x in S.CARRY_X_TRY_M]
    starts = [[float(q_up[n]) for n in joints], list(S.TUCKED_ARM_RAD[side])] + [[sd.get(n, q_up[n]) for n in joints] for sd in ses._seeds({side}) + (ses._elbow_seeds({side}) if elbows else [])]
    P = np.array([ses.RAc.T @ (p - ses.pAc) for _t, p, _R in goals])
    Rg = np.array([ses.RAc.T @ R for _t, _p, R in goals])
    best = {}
    for x0 in starts:
        todo = [i for i in range(len(goals)) if i not in best]
        if not todo:
            break
        X, ok = mv.solve(np.tile(np.asarray(x0, float), (len(todo), 1)), [(ses.palm[side], ses.grasp_local)], [(P[todo], Rg[todo])], np.ones(len(joints)), iters=60,
                         nom=np.tile(np.asarray(S.TUCKED_ARM_RAD[side], float), (len(todo), 1)))
        for i, x, good in zip(todo, X, ok):
            if good and ses._clear_model({**q_up, **dict(zip(joints, map(float, x)))}, side) <= S.ARMS_CLEAR_MARGIN_M:
                best[i] = x
    return [(*goals[i], {n: float(v) for n, v in zip(joints, best[i])}) for i in sorted(best)]


def come_in(ses, sides, elbows=False) -> dict:
    """The torso upright and the arms of these hands (they hold something) at their carry places, one motion, each hand's orientation kept."""
    from . import around as AW
    from .session import SIDES, _Task

    q0 = ses.qdict(ses.tgt)
    waist = [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    up = dict(q0, **{n: 0.0 for n in waist})
    lean, turn = (math.degrees(ses.q[ses.J[n]]) for n in waist)
    now = {s: ses.hand_pose(s) for s in sides}
    found = {}
    for s in sides:
        found[s] = places(ses, s, up, now[s][1], now[s][0][2], elbows)
        if not found[s] and not elbows:
            return come_in(ses, sides, True)
        if not found[s]:
            return ses._refuse("tuck", "IK_UNREACHABLE", f"no carry pose for the {s} hand: with the torso upright and the hand as it is, or turned about the vertical, no point beside the "
                               "chassis front has a joint solution that keeps the arm inside the chassis outline")
    arms = [n for s in sides for n in ses.arm[s]]
    joints = waist + arms
    x0 = np.array([q0[n] for n in joints])

    def ways():
        """(tasks, joint path, how far the hands go, the places) in the order they are wanted: the hand on a straight line, or round the robot's middle with the
        torso; the torso coming up evenly, early or late with it.  Each hand turns evenly about the vertical alone: what it holds leans as it does here."""
        for pick in _picks(found, sides, -turn):
            tasks = [_Task(s, ses.grasp_local, *now[s], pick[s][1], pick[s][2]) for s in sides]
            goal = {n: v for s in sides for n, v in pick[s][3].items()}
            m = max(12, int(math.ceil(max(abs(q0[n]) for n in waist) / 0.05)), *(int(math.ceil(max(t.dist / S.PLAN_STEP_M, math.degrees(t.ang) / S.PLAN_STEP_DEG))) for t in tasks))
            for round_, pw in ((False, 1.0), (True, 1.0), (False, 0.6), (True, 0.6), (False, 1.7)):
                ramp = lambda u, pw=pw: {n: q0[n] * (1.0 - u ** pw) for n in waist}  # noqa: E731
                ref = lambda t, u, r=round_: (_round(t.p0, t.p1, u) if r else t.p0 + u * (t.p1 - t.p0), rz(u * pick[t.side][0]) @ t.R0)  # noqa: E731
                Q, ok = ses._plan(tasks, arms, dict(q0), ref, q_goal=goal, torso_at=ramp, m=m)
                if ok < 1.0:
                    continue
                full = np.array([[ramp(i / m)[n] for n in waist] + list(r) for i, r in enumerate(Q)])
                q = dict(up, **{n: float(v) for n, v in zip(arms, Q[-1])})
                if all(ses._clear_model(q, s) <= S.ARMS_CLEAR_MARGIN_M for s in sides):
                    yield tasks, full, max(sum(float(np.linalg.norm(ref(t, (i + 1) / 20)[0] - ref(t, i / 20)[0])) for i in range(20)) for t in tasks), pick
            # the torso finds its own way up while the hand goes (much leaning, much turned), then every joint to its end
            end = np.array([0.0, 0.0] + [goal[n] for n in arms])
            for round_ in (False, True):
                ref = lambda t, u, r=round_: (_round(t.p0, t.p1, u) if r else t.p0 + u * (t.p1 - t.p0), rz(u * pick[t.side][0]) @ t.R0)  # noqa: E731
                Q, ok = ses._plan(tasks, joints, dict(q0), ref, q_goal={**goal, **{n: 0.0 for n in waist}}, m=m)
                if ok < NEARLY:
                    continue
                k = max(2, int(math.ceil(float(np.abs(end - Q[-1]).max()) / 0.1)))
                full = np.concatenate([Q, Q[-1] + (end - Q[-1]) * (np.arange(1, k + 1) / k)[:, None]])
                if all(_tilt(ses, dict(q0), joints, full, s) <= TILT_MORE_DEG for s in sides):
                    yield tasks, full, max(t.dist for t in tasks), pick
            # no line for the hand: the joints straight to the place, when what is held stays as upright as it is
            full = np.array([x0 + (np.array([0.0, 0.0] + [goal[n] for n in arms]) - x0) * i / m for i in range(m + 1)])
            if all(_tilt(ses, dict(q0), joints, full, s) <= TILT_MORE_DEG for s in sides):
                yield tasks, full, max(t.dist for t in tasks), pick

    way = first = None
    most = most_looks()                                      # 12 turns x up to 8 lines, each a whole search, twice in a fold: 460 s once for a true refusal (slot 65)
    for n, (tasks, Q, far, pick) in enumerate(ways()):
        if most and n >= most:                               # counted, not timed: a busy machine must not change what is said
            break
        w = AW.look(ses, tasks, joints, q0, Q, ses._held_speed(sides), fixed=True)
        good = w is None or (w.Q is not None and not w.goals)
        if first is None or good or AW.shut(first[4]) and not AW.shut(w):
            first = (tasks, Q, far, pick, w)
        if good:
            way = first
            break
    if first is None and not elbows:                         # once more with other places of the elbow at the end
        return come_in(ses, sides, True)
    if first is None:
        return ses._refuse("tuck", "IK_UNREACHABLE", f"the torso (lean {lean:.0f} deg, turn {turn:.0f} deg) and the {' and '.join(sides)} arm have no way to the carry pose that keeps what is held "
                           "as upright as it is")
    tasks, Q, far, pick, w = way or first
    if way is None and getattr(ses, "only_free", False):
        return AW.tell(ses._refuse("tuck", "IN_THE_WAY", "the torso and the arm have no free way in"), w)
    if way is None and AW.shut(w):                           # no free way in: not begun
        return AW.tell(ses._outcome("tuck", "stopped", 0, "in_the_way", f"the torso and the {' and '.join(sides)} arm stay where they are"), w)
    speed = ses._held_speed(sides)
    cum = ses._timing(tasks, joints, Q, speed, min_total=far / (speed[0] * ses.dt))
    if w is not None and w.Q is not None:
        Q, cum, joints = w.Q, w.cum, list(w.joints)
    ids = [ses.J[n] for n in joints]
    end = np.array(Q[-1])
    tol = np.array([math.radians(S.POSTURE_ANGLE_TOL_DEG) if n in waist else S.TUCK_JOINT_TOL_RAD for n in joints])
    st = {"ok": 0}

    def tick(k, s_):
        if s_ >= 1.0:
            st["ok"] = st["ok"] + 1 if bool(np.all(np.abs(ses.q[ids] - end) < tol)) else 0
            if st["ok"] >= S.MOVE_SETTLE_STEPS:
                return ("reached", None, "")
        return None

    out = ses._servo("tuck", [], joints, int(cum[-1]) + S.PATH_ACCEL_STEPS + 240, watch=SIDES, path=Q, straight=False, n_path=cum, on_tick=tick)
    turned = {s: pick[s][0] for s in sides if pick[s][0]}
    if turned:
        out["hand_turned_deg"] = turned
    return AW.tell(out, w)


def _picks(found, sides, along):
    """{side: place} one after the other: for each turn about the vertical the first place that has it; as it points now first, then turned as the torso turns
    back (along, deg), then the smallest turn."""
    first = {s: {} for s in sides}
    for s in sides:
        for f in found[s]:
            first[s].setdefault(f[0], f)
    for t in sorted(TURNS_DEG, key=lambda t: (t != 0, abs(_wrap(t - along)) > 25.0, abs(t))):
        if all(t in first[s] for s in sides):
            yield {s: first[s][t] for s in sides}
    if len(sides) > 1:                                      # two hands, each with its own turn
        yield {s: found[s][0] for s in sides}


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _round(p0, p1, u):
    """A point on the way from p0 to p1 round the robot's middle: angle, distance and height change evenly."""
    a0, a1 = (math.atan2(p[1], p[0]) for p in (p0, p1))
    r0, r1 = (math.hypot(p[0], p[1]) for p in (p0, p1))
    a, r = a0 + u * (a1 - a0), r0 + u * (r1 - r0)
    return np.array([r * math.cos(a), r * math.sin(a), p0[2] + u * (p1[2] - p0[2])])


def _tilt(ses, q, joints, Q, side) -> float:
    """How much further the hand leans from the vertical on a joint path than at its start (deg)."""
    a0, most = None, 0.0
    for r in np.concatenate([Q[:1], Q[1:], 0.5 * (Q[1:] + Q[:-1])]):            # at the points and half way between them
        q.update({n: float(v) for n, v in zip(joints, r)})
        R = ses._model_pose(q, side, ses.grasp_local)[1]
        a0 = R.T @ np.array([0.0, 0.0, 1.0]) if a0 is None else a0
        most = max(most, math.degrees(math.acos(max(-1.0, min(1.0, float((R @ a0)[2]))))))
    return most


def sweep(ses):
    """The robot as it stands now, moved straight back in steps against the finder's picture of the room.
    -> (distances (k), free up to there (k) bool, how near the arms, the head, the torso and what is held are to anything (k) m, what is in the way first or None)."""
    from . import around as AW
    from . import kin as KM

    f = AW.finder(ses)
    held = {s: ses.gripped(s) for s in ("left", "right")}
    hold = {s: [ses.objects[o] for o in (h, h + "_cap", *ses.fitted(h), *AW.jaws(h)) if o in ses.objects and (o != h + "_cap" or AW._cap_sits(ses, h))] for s, h in held.items() if h}
    back = {"name": "_back", "type": "prismatic", "child": KM.ROOT, "xyz": np.zeros(3), "R0": np.eye(3), "axis": np.array([-1.0, 0.0, 0.0])}
    d = np.arange(0.0, BACK_MAX_M + 1e-9, BACK_STEP_M)
    b0 = f.b
    f.b = dict(b0, tree={"root": "_room", "kids": dict(ses.K.kids, _room=[back])}, limits=dict(b0["limits"], _back=(0.0, BACK_MAX_M)))
    try:
        f.unseen = ()
        q = dict(ses.qdict(), _back=0.0)
        mv, sc = f.picture(["_back"], q, (ses.root_R, ses.root_p), hold, {s: AW._world(ses, s) for s in hold}, None, d[:, None])
        D = sc.pairs(d[:, None], far=0.10)
        t = f._free_table(sc, D[0])
        ride = sc.rides[None] | sc.ghost | sc.own[None]                    # parts of the body: they move along
        bad = (D < t[None]) & ~ride[None]
        free = np.cumsum(bad.any((1, 2))) == 0
        up = np.array([any(w in l for w in UPPER) for l in sc.links])
        near = np.where(ride[None], 1.0, D)[:, up].min((1, 2)) if up.any() else np.ones(len(d))
        what = None
        if not free.all():
            k = int(np.argmin(free))
            l, p = np.argwhere(bad[k])[0]
            what = (AW.plain(sc.links[l]), f.thing(sc, p))
    finally:
        f.b = b0
    return d, free, near, what


def how_far(d, free, near) -> float:
    """The shortest way back after which the arms have room, else as far as it is free; 0 = no use."""
    if near[0] >= BACK_CLEAR_M:
        return 0.0
    k = np.nonzero(free & (near >= BACK_CLEAR_M))[0]
    if len(k):
        return float(max(d[k[0]], BACK_LEAST_M)) if free[d <= max(d[k[0]], BACK_LEAST_M) + 1e-9].all() else 0.0
    m = float(d[free][-1]) - (0.0 if free.all() else BACK_SPARE_M)
    return m if m >= BACK_LEAST_M else 0.0


def step_back(ses, floor=None) -> dict | None:
    """Straight back with the arms where they are, as far as they need and as the way is free.  floor(xy in the world) -> may the chassis stand there.
    None: no step (nothing gained, not free, or a hand grips a fixed thing, which would come along)."""
    if any(ses.on_fixed(s) for s in ("left", "right")):
        return None
    try:
        d, free, near, what = sweep(ses)
    except Exception as e:  # noqa: BLE001 - the picture must never cost a motion
        ses.log(f"comein: {type(e).__name__}: {e}")
        return None
    f = np.array([math.cos(ses.yaw), math.sin(ses.yaw)])
    if floor is not None:
        there = np.array([k == 0 or bool(floor(ses.root_p[:2] - x * f)) for k, x in enumerate(d)])
        free = free & (np.cumsum(~there) == 0)
    m = how_far(d, free, near)
    if m <= 0.0:
        return {"back_m": 0.0, "behind": what} if what else None
    x0 = ses.root_p[:2].copy()
    o = ses._drive([x0 - m * f], ses.yaw)
    return {"back_m": round(float(np.linalg.norm(ses.root_p[:2] - x0)), 3), "steps": o["steps"], "status": o["status"], "reason": o.get("reason"), "message": o.get("message")}


def _in(ses, tol) -> tuple:
    """Everything in, once.  -> (steps, what was said, the outcome that ended it)."""
    steps, said, o = 0, [], {"status": "reached"}

    def did(name, o):
        nonlocal steps
        steps += o["steps"]
        said.append(f"{name} {o['status']}" + (f" ({o.get('reason')}: {o['message']})" if o["status"] != "reached" else ""))
        return o

    gl, gr = ses.gripped("left"), ses.gripped("right")
    out = lambda s: ses._clear_model(ses.qdict(), s) > S.ARMS_CLEAR_MARGIN_M  # noqa: E731
    if gl and gl == gr:
        return (0, [], o) if ses.arms_clear() else (steps, said, did("tuck", ses._do_tuck({"hand": "both"})))
    held = [s for s, g in (("left", gl), ("right", gr)) if g]
    for s in ("left", "right"):                              # an empty arm first: it goes to angles, whatever the torso does
        if s not in held and out(s):
            o = did("tuck", ses._do_tuck({"hand": s}))
            if o["status"] != "reached":
                return steps, said, o
    if held and leans(ses, tol):
        o = did("torso upright and arm in", come_in(ses, held))
    else:
        for s in held:
            if out(s):
                o = ses._do_tuck({"hand": s})
                o = did("tuck", come_in(ses, [s]) if o.get("reason") == "IK_UNREACHABLE" and not o["steps"] else o)
                if o["status"] != "reached":
                    return steps, said, o
        if leans(ses, tol):
            o = did("torso upright", ses._do_posture({"lean_deg": 0.0, "turn_deg": 0.0, "keep_hands": False}))
    if o["status"] == "reached" and not ses.arms_clear():     # an arm put in beside a leaning torso came out again with it
        for s in ("left", "right"):
            if s not in held and out(s):
                o = did("tuck", ses._do_tuck({"hand": s}))
                if o["status"] != "reached":
                    break
    return steps, said, o


def fold(ses, tol, floor=None):
    """around.fold with HOST2_COME_IN=1: the same answer, None when nothing had to be done."""
    if ses.arms_clear() and not leans(ses, tol):
        return None
    t0 = time.time()
    ses.only_free = True
    try:
        steps, said, o = _in(ses, tol)
    finally:
        ses.only_free = False
    if o["status"] != "reached" and str(o.get("reason")).lower() in IN_THE_WAY:
        b = step_back(ses, floor)
        if b and b["back_m"] > 0.0:
            steps += b["steps"]
            said = [f"went {b['back_m']:.2f} m straight back first ({b['status']}{': ' + str(b['message']) if b['status'] != 'reached' else ''})"]
        else:
            steps += (b or {}).get("steps") or 0                 # a step back that was tried and stopped at once has no "behind" (KeyError, twice in run2: the room was opened anew)
            said = ([] if not b else [f"no way straight back: {b['behind'][0]} would meet {b['behind'][1]}"] if b.get("behind") else
                    [f"the way straight back ended at once ({b.get('status')}{': ' + str(b['message']) if b.get('message') else ''})"])
        k, more, o = _in(ses, tol)
        steps, said = steps + k, said + more
    ses.folded = {"steps": steps, "done": bool(ses.arms_clear()) and o["status"] == "reached", "message": "; ".join(said), "outcome": o, "wall_s": round(time.time() - t0, 2)}
    ses.last_fold = ses.folded                               # (the base's own look at the arms a moment later sets ses.folded to None: nothing left to do)
    return ses.folded
