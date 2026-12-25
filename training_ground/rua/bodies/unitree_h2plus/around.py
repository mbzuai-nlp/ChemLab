"""The H2 Plus's side of the way finder (rua/bodies/_twohand/around.py): what the finder must know of this body, and the calls of its session
(session.py: _run_move, _c_tuck, _c_posture; the base brings the arms in with _fold).  Made after the G1-D's side (unitree_g1d_dex3/around.py, "planner"), whose
words for what was found (tell) are used as they are.  Switch HOST2_MOVE_AROUND=1; off, or path='straight', or push_n: nothing here runs.
Not looked at: a posture that changes the pelvis height or leans from the hips (the finder's root is the pelvis): it goes as before, its contact rule stops it."""
from __future__ import annotations

import functools
import json
import math
import os
import time

import numpy as np

from rua.bodies._twohand import around as AR
from rua.bodies._twohand import freed as FG
from rua.bodies._twohand.around import blocked, shut  # noqa: F401 - session.py, comein.py: a fold with no free way is not begun
from rua.bodies._twohand.worldcontact import hands_collide
from rua.bodies.unitree_g1d_dex3.around import KEYS, tell  # noqa: F401 - the outcome's fields and sentence are the same for every body

from .._twohand import contract as C
from . import spec as S

on = AR.on
LEVER_M = (0.77, 0.73, 0.52, 0.50, 0.26, 0.29, 0.26)         # how far the arm's parts reach from each of its joints' axes (URDF, to the fingertips)
NEAR_BODY = ("shoulder", "torso", "head", "pelvis", "waist")  # links that always lie near the body itself
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_GOES_ON_RAD = 0.08                                    # a finger joint this far from its target, in a hand that holds nothing: it is on its way there
RAMP_STEPS = 15                                              # control steps in which a way comes up to its speed and slows down at its end (0.3 s, as the G1-D's)
MIRROR = {"left": (1.0,) * 7, "right": (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)}      # the right arm's joint angles of the mirrored pose (checked on the URDF: within 4 mm)
# left arm: places of the elbow tried for other arm poses with the hand at the same place (12-22: together they solve all 42 of 189 usual hand poses this arm reaches standing upright)
ARM_SEEDS = ((-0.02, 0.65, 0.06, 0.6, 1.03, -0.39, 0.45), (-1.05, 0.58, -1.24, 0.12, -1.2, -0.15, 1.04), (-1.18, 1.12, -2.11, 0.91, -2.44, -0.58, -0.51),
             (-0.51, 0.34, -0.2, -0.13, -0.07, 0.18, -0.78), (0.08, -0.52, -0.3, -0.51, 0.6, 0.51, -0.04), (-1.24, 0.28, -0.67, 1.33, -0.55, -0.58, -0.81),
             (0.34, 1.52, 0.18, -0.17, 0.05, 0.07, 0.14), (-2.2, 0.84, -2.62, 0.11, -1.14, 0.22, -0.78))


def body_of(M) -> dict:
    """The finder's body from this body's URDF model (model/kin.py Model)."""
    kids = {}
    for child, r in M.joint_of.items():
        kids.setdefault(r["parent"], []).append({"name": r["name"], "type": r["type"], "child": child, "xyz": r["xyz"], "R0": r["R"], "axis": r.get("axis", np.zeros(3))})
    arms = {s: [f"{s}_{j}_joint" for j in S.ARM_JOINTS] for s in C.HANDS}
    torso = list(S.WAIST_JOINTS)
    every = torso + arms["left"] + arms["right"]
    rate = {n: math.radians(S.POSTURE_W_DEGS if n in torso else S.TUCK_W_DEGS) for n in every}
    lever = {n: 1.0 for n in torso}
    for s in arms:
        lever.update(dict(zip(arms[s], LEVER_M)))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "spheres.json")) as f:
        spheres = {k: np.array(v, float) for k, v in json.load(f)["links"].items()}
    return {"tree": {"root": M.root, "kids": kids}, "spheres": spheres, "solid": solid if hands_collide(S.HANDS_COLLIDE) else None, "limits": {n: M.limits[n] for n in every}, "rate": rate, "lever": lever, "arms": arms, "torso": torso,
            "palms": {s: (S.PALM_LINK.format(side=s), tuple(S.GRASP_POINT[s])) for s in arms}, "shoulder": {s: f"{s}_shoulder_pitch_link" for s in arms},
            "cost": {n: S.IK_WAIST_COST for n in torso}, "seeds": [{n: v * m for s in arms for n, v, m in zip(arms[s], sd, MIRROR[s])} for sd in ARM_SEEDS],
            "near_body": NEAR_BODY, "torso_spread": {n: 0.20 if "yaw" in n else 0.10 for n in torso}}


@functools.lru_cache(maxsize=None)          # asked for every pair of links at every look: 150 of its 230 ms
def solid(a, b) -> bool:
    """Do these two links of the body meet in the simulator (spec.HANDS_COLLIDE; the pairs of rua/host2/bodies.py H2Plus.solid)?"""
    from rua.host2.bodies import H2Plus

    return bool(H2Plus.solid(a, b) or H2Plus.solid(b, a))


def finder(ses):
    """The session's finder, made at the first use (the stage is walked once; host2 does it while the task opens: warm)."""
    f = getattr(ses, "_finder", None)
    if f is None:
        from rua.bodies._twohand.roomshapes import RoomShapes

        box = {}

        def room():
            if "r" not in box:
                import omni.usd

                box["r"] = RoomShapes(omni.usd.get_context().get_stage(), ses.prim_path)
            return box["r"]
        f = ses._finder = AR.Finder(body_of(ses.M), room, name=ses._name, log=ses.log)
    return f


def part_name(link: str) -> str:
    """A link of this body as a part of a hand or an arm (its vendor names say little: right_hand_C_MC is the palm, right_index_PP a piece of the index finger)."""
    side, _, rest = link.partition("_")
    if side not in C.HANDS:
        return link.replace("_link", "")
    if rest.startswith("hand"):
        return f"{side}_hand_palm"
    f = rest.split("_")[0]
    return f"{side}_hand_{f}" if f in FINGERS else link.replace("_elbow_link", "_forearm").replace("_link", "")


# ---------------------------------------------------------------------------------------------------------------- what the session asks
def qdict(ses, q=None) -> dict:
    q = ses.q if q is None else q
    return {n: float(q[ses.idx[n]]) for n in ses.rnames}


def root_w(ses):
    from .session import quat_R

    b = ses.pose[ses.bidx["pelvis"]]
    return quat_R(b[3:7]), np.asarray(b[:3], float)


def palm_w(ses, side):
    from .session import quat_R

    b = ses.pose[ses.bidx[S.PALM_LINK.format(side=side)]]
    return quat_R(b[3:7]), np.asarray(b[:3], float)


def _cap_sits(ses, name) -> bool:
    """The screw cap of a held vessel is on it: its middle within 20 mm of the vessel's axis (as on the G1-D: a cap lying beside an open bottle is not held with it)."""
    try:
        (pa, Ra), (pc, _R) = ses._obj_pose_b(name), ses._obj_pose_b(name + "_cap")
        d = Ra.T @ (pc - pa)
        return bool(np.hypot(d[0], d[1]) < 0.02)
    except Exception:  # noqa: BLE001 - no pose of one of them
        return True


def goals_of(ses, tasks, joints, q_end):
    """[(side, point, palm rotation)] of the tasks' ends in the pelvis frame; a hand whose turn is free ends as the path has it."""
    from .session import R_REF

    Rp, pb, out = ses._pelvis_R(), ses._pelvis_b(), []
    qe = ses.q_cmd.copy()
    qe[[ses.idx[n] for n in joints]] = q_end
    for t in tasks:
        p, H = t.ref(1.0)
        R = ses._hand_model(t.side, qe, t.pt)[1] if H is None else H @ R_REF
        out.append((t.side, Rp.T @ (np.asarray(p, float) - pb), Rp.T @ R))
    return out


def look(ses, tasks, joints, q0, Q, speed, fixed=False, exact=False):
    """What the finder says about the joint path Q (k + 1, n; from q0, the session's joint targets) to the tasks' ends: None = free (or the finder is off), else a Way.
    fixed: its end is the arm pose itself; exact: it ends at the goal or goes as before."""
    if not on() or ses.go_straight or ses.push_level:
        return None
    try:
        held = {s: ses.gripped[s] for s in C.HANDS}
        hold = {s: [ses.objects[o][1] for o in (h, h + "_cap", *ses.fitted(h)) if o in ses.objects and (o != h + "_cap" or _cap_sits(ses, h))] for s, h in held.items() if h}
        q = qdict(ses)                                       # the parts that stand still as measured (fingers closed on something), the moving ones as commanded
        q.update({n: float(q0[ses.idx[n]]) for n in joints})
        q_to = {n: float(ses.q_cmd[ses.idx[n]]) for s in C.HANDS if not held[s] for n in ses.fing[s] if abs(float(ses.q_cmd[ses.idx[n]]) - q[n]) > FINGER_GOES_ON_RAD}
        go = [t for t in tasks if t.moving] or list(tasks)
        idle = [s for s in C.HANDS if not held[s] and all(t.side != s for t in tasks)] if any(n in joints for n in S.WAIST_JOINTS) and not fixed else []
        finder(ses).unseen = _unseen(ses, held)
        ask = lambda q_, to_: finder(ses).way(list(joints), q_, np.asarray(Q, float), goals_of(ses, go, joints, Q[-1]), root_w(ses), held=hold, palm_w={s: palm_w(ses, s) for s in hold}, speed=speed,  # noqa: E731
                                              dt=S.CONTROL_DT_S, keep=len(go) < len(tasks), both=bool(held["left"]) and held["left"] == held["right"], fixed=fixed, idle=idle[0] if idle else None,
                                              exact=exact, q_to=to_, asks=AR.asked(ses))
        w = FG.again(finder(ses).b, ask(q, q_to), q, q_to, held, ask)          # (HOST2_FREED_GOAL)
          # a door or lid gives way only where the open step asks for it
        if w is not None:
            for d in (w.info, w.info.get("goal_inside") or {}):
                if d.get("part"):
                    d["part"] = part_name(d["part"])
            if w.info.get("way_parts"):                          # (HOST2_WAY_PART)
                w.info["way_parts"] = [part_name(p) for p in w.info["way_parts"]]
            for k in ("in_the_way", "went_around"):
                if w.info.get(k) and k == "in_the_way" and w.info.get("way_parts"):          # what is left out as a double takes its part with it
                    w.info[k], w.info["way_parts"] = AR.once([part_name(n) if n.split("_")[0] in C.HANDS or n in ("torso", "head_yaw", "head_pitch", "pelvis") else n for n in w.info[k]], w.info["way_parts"])
                elif w.info.get(k):
                    w.info[k] = list(dict.fromkeys(part_name(n) if n.split("_")[0] in C.HANDS or n in ("torso", "head_yaw", "head_pitch", "pelvis") else n for n in w.info[k]))
        return w
    except Exception as e:  # noqa: BLE001 - the finder must never cost a motion: say it in the log, go as before
        import traceback

        ses.log(f"around: {type(e).__name__}: {e} " + traceback.format_exc()[-600:].replace("\n", " | "))
        ses.around_error = f"{type(e).__name__}: {e}"
        return None


class Along:
    """A way as the control loop runs it: at(s) = the joint angles at the share s of its time (up to speed and down again in RAMP_STEPS), n = the control steps it takes."""

    def __init__(self, w):
        self.joints, self.Q, self.cum = list(w.joints), np.asarray(w.Q, float), np.asarray(w.cum, float)
        self.n0 = max(1.0, float(self.cum[-1]))
        self.acc = min(float(RAMP_STEPS), self.n0)
        self.n = max(1, int(math.ceil(self.n0 + self.acc)))

    def at(self, s):
        if s >= 1.0 or len(self.Q) < 2:
            return self.Q[-1].copy()
        a, n0, k = self.acc, self.n0, max(0.0, s) * (self.n0 + self.acc)
        tau = 0.5 * k * k / a if k < a else k - a / 2 if k <= n0 else n0 - 0.5 * (n0 + a - k) ** 2 / a
        x = float(np.interp(tau, self.cum, np.arange(len(self.cum))))
        i = min(int(x), len(self.Q) - 2)
        return self.Q[i] + (x - i) * (self.Q[i + 1] - self.Q[i])


def follow(ses, tasks, w):
    """-> (Along, tasks): each moving hand's reference is where the way has it on this body's model; at its end the goal, or for a way that ends short of it the place it ends."""
    from .session import R_REF, Task

    a = Along(w)
    ids = [ses.idx[n] for n in a.joints]
    q, Rp, pb = ses.q_cmd.copy(), ses._pelvis_R(), ses._pelvis_b()
    end = {s: (pb + Rp @ p, Rp @ R @ R_REF.T) for s, p, R in (w.goals or ())}

    def ref_of(t):
        p1, H1 = end.get(t.side) or t.ref(1.0)

        def ref(s):
            if s >= 1.0:
                return p1, H1
            q[ids] = a.at(s)
            p, R, _js = ses._hand_model(t.side, q, t.pt)
            return p, (None if H1 is None else R @ R_REF.T)
        return ref
    return a, [Task(t.side, t.pt, ref_of(t)) if t.moving else t for t in tasks]


def tuck_way(ses, side, plan):
    """An arm's planned way to its carry pose (session._tuck_plan: the joint angles of its legs), looked at as one path: None = free (or the finder is off), else a Way."""
    if not on() or ses.go_straight or plan.get("Q") is None or len(plan["Q"]) < 2:
        return None
    from .session import R_REF, Task

    joints, Q = plan["dofs"], np.asarray(plan["Q"], float)
    q = ses.q_cmd.copy()
    q[[ses.idx[n] for n in joints]] = Q[-1]
    p, R, _js = ses._hand_model(side, q, S.GRASP_POINT[side])
    v, w = (S.HELD_V_MS, S.HELD_W_DEGS) if ses.gripped[side] else (S.FREE_V_MS, S.FREE_W_DEGS)
    return look(ses, [Task(side, S.GRASP_POINT[side], lambda s: (p, R @ R_REF.T))] + plan.get("keep", []), joints, ses.q_cmd, Q, (v, w), fixed=True)


def posture_way(ses, w0, w1):
    """A turn or lean of the waist whose hands go with it (the head under a sash, an arm beside a bottle), looked at like a tuck.  -> None: free, or nothing found: as it is;
    else the Way (its joints: the waist's that move; never faster than the posture's own rate)."""
    joints = [j for j in w0 if abs(w1[j] - w0[j]) > 1e-6]
    if not on() or ses.go_straight or not joints:
        return None
    from .session import R_REF, Task

    Q = np.array([[w0[j] + u * (w1[j] - w0[j]) for j in joints] for u in np.linspace(0.0, 1.0, 25)])
    q = ses.q_cmd.copy()
    q[[ses.idx[n] for n in joints]] = Q[-1]
    p, R, _js = ses._hand_model("left", q, S.GRASP_POINT["left"])
    held = any(ses.gripped[s] for s in C.HANDS)
    w = look(ses, [Task("left", S.GRASP_POINT["left"], lambda s: (p, R @ R_REF.T))], joints, ses.q_cmd, Q, (S.HELD_V_MS, S.HELD_W_DEGS) if held else (S.FREE_V_MS, S.FREE_W_DEGS), fixed=True)
    if w is not None and w.Q is not None:
        need = np.max(np.abs(np.diff(w.Q, axis=0)), axis=1) / (math.radians(S.POSTURE_W_DEGS) * S.CONTROL_DT_S)
        w.cum = np.concatenate([[0.0], np.cumsum(np.maximum(np.diff(w.cum), need))])
    return w


def warm(ses):
    """While a task opens: the room is read and the kernels are loaded here, not in the first motion."""
    if not on():
        return None
    from .session import Task

    t0, joints = time.time(), ses.arm["left"]
    x = [float(ses.q_cmd[ses.idx[n]]) for n in joints]
    p, H = ses._hand_meas("left")[0], None
    look(ses, [Task("left", S.GRASP_POINT["left"], lambda s: (p, H))], joints, ses.q_cmd, np.array([x, x]), (S.FREE_V_MS, S.FREE_W_DEGS))
    ses.log(f"around: the room read for the arms' ways, {finder(ses)._room().info}, {time.time() - t0:.1f} s")
    return round(time.time() - t0, 1)


def swing(ses, tasks, dofs, speed):
    """12-22: the solve along the straight line found no arm pose at the goal, but the arm has one with its elbow somewhere else: the joints straight there, as a Way (its info empty:
    nothing stood in the way).  None: there is none, or more than this one hand has a task.  (On the G1-D: _go's elbow seeds and its joint swing.)"""
    from .session import R_REF

    if not on() or ses.go_straight or ses.push_level or len(tasks) != 1 or tasks[0].ref(1.0)[1] is None:
        return None
    t, joints = tasks[0], list(dofs)
    p, H = t.ref(1.0)
    q1 = arm_at(ses, t.side, p, H @ R_REF, joints)
    if q1 is None:
        return None
    a, b = ses.q_cmd[[ses.idx[n] for n in joints]], np.array([q1[n] for n in joints])
    return joints_way(ses, joints, np.array([a, b]), goals_of(ses, tasks, joints, b), speed, bool(ses.gripped[t.side]))


def joints_way(ses, joints, Q, goals, speed, held):
    """A joint path as a Way: its points at most 0.1 rad apart, due as the hand's speed and the joints' rates allow."""
    P = [Q[0]]
    for a, b in zip(Q[:-1], Q[1:]):
        m = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / 0.1)))
        P += [a + (b - a) * (i + 1) / m for i in range(m)]
    P = np.array(P)
    cum, _length, _line = finder(ses)._due(moving(ses, joints), P, goals, joints, held, speed, S.CONTROL_DT_S)
    return AR.Way({}, P, cum, None, joints)


# ---------------------------------------------------------------------------------------------------------------- questions of the scene (rua/host2/bodies.py)
HAND_WORDS = ("hand", "wrist", "elbow") + FINGERS


def room_at(ses, q, station):
    """How far joint set q is from what stands there (rooms_at of one), or None."""
    r = rooms_at(ses, [q], station)
    return None if r is None else r[0]


def _unseen(ses, held) -> tuple:
    """The glass fitted on a held flask (a reflux tube) goes with the hand and the finder does not look at it (its balls are coarser than the room it has beside the rails of the head's
    slot); the contact rule feels what the glass meets (unitree_g1d_dex3/around.py)."""
    return tuple(ses.objects[x][1] for h in held.values() if h for x in ses.fitted(h) if x in ses.objects)


def rooms_at(ses, qs, station, back_m=0.0, side=None):
    """For joint sets that differ in the arms only, each: Standing upright at the station's own walking place (station None: as the body stands now) with the joints q: how far the arms and what the hands hold are from the nearest
    thing there (m; below 0: inside it), the hands and what they hold also from the body.  back_m: this much before that place, on the straight way in.  side: only this arm, with what its
    hand holds.  None: the finder is off, or it cannot say."""
    st = (getattr(ses, "stations", None) or {}).get(station) if station else None
    if (station and st is None) or not on():
        return None
    try:
        from .session import Rz

        f, xy = float(ses.base[2]), np.array(ses.base[:2], float)
        if st is not None:
            f = float(st["facing_yaw"])
            xy = np.array(st["origin_xy"], float) - (S.BASE_V_DEFAULT_M + S.FOOT_X_M[1] + back_m) * np.array([math.cos(f), math.sin(f)])
        root = (Rz(f) @ ses._pelvis_R(), np.array([xy[0], xy[1], 0.0]) + Rz(f) @ ses._pelvis_b())
        hold = {s: [ses.objects[o][1] for o in (h, h + "_cap", *ses.fitted(h)) if o in ses.objects and (o != h + "_cap" or _cap_sits(ses, h))] for s, h in ses.gripped.items() if h}
        finder(ses).unseen = _unseen(ses, ses.gripped)
        joints = [*ses.arm["left"], *ses.arm["right"]]
        _mv, sc = finder(ses).picture(joints, qdict(ses, qs[0]), root, held=hold, palm_w={s: palm_w(ses, s) for s in hold})
        D = sc.pairs(np.array([[float(q[ses.idx[n]]) for n in joints] for q in qs]), far=0.10)
        hand = np.array([l.startswith("held ") or any(w in l for w in HAND_WORDS) for l in sc.links])
        if side is not None:
            mine = np.array([l.startswith(side + "_") or (l.startswith("held ") and bool(ses.gripped[side])) for l in sc.links])
            D[:, ~mine] = 0.10
        return [float(min(d[:, ~sc.own].min(initial=0.10), d[hand[:, None] & sc.own[None] & ~sc.ghost].min(initial=0.10))) for d in D]
    except Exception as e:  # noqa: BLE001 - as look(): it must never cost a motion
        ses.log(f"around: room_at {type(e).__name__}: {e}")
        return None


def moving(ses, joints):
    f = finder(ses)
    lim = f.b["limits"]
    return AR.Moving(f.b["tree"], qdict(ses, ses.q_cmd), joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])


def arm_at(ses, hand, xyz, R_palm, joints=None):
    """The joints (default: waist and this arm) that bring this hand's grasp point to xyz with the palm rotation R_palm (action frame), nothing in the way counted, also with other
    places of the elbow: {joint: angle}, the nearest to the arm as it is; None: there is no such pose."""
    f = finder(ses)
    joints = list(joints or list(ses.waist) + list(ses.arm[hand]))
    q, mv = qdict(ses, ses.q_cmd), moving(ses, joints)
    x0 = [q[n] for n in joints]
    X0 = np.array([x0] + [[sd.get(n, 0.0 if n in ses.waist else q[n]) for n in joints] for sd in f.b["seeds"]])
    Rp, pb = ses._pelvis_R(), ses._pelvis_b()
    g = (np.tile(Rp.T @ (np.asarray(xyz, float) - pb), (len(X0), 1)), np.tile(Rp.T @ np.asarray(R_palm, float), (len(X0), 1, 1)))
    X, ok = mv.solve(X0, [f.b["palms"][hand]], [g], [S.IK_WAIST_COST if n in ses.waist else 1.0 for n in joints], iters=80, null=0.05)
    if not ok.any():
        return None
    k = np.nonzero(ok)[0]
    best = k[int(np.argmin(np.abs(X[k] - np.array(x0)).sum(1)))]
    return dict(zip(joints, [float(v) for v in X[best]]))
