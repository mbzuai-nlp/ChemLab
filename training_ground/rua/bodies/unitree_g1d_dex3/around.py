"""The G1-D's side of the way finder (rua/bodies/_twohand/around.py, 12-22 "planner"): what the finder must know of this body, and the
calls of the session (session.py: _go, _tuck_one, _do_base).  Switch HOST2_MOVE_AROUND=1; off, or path='straight', or push_n: nothing here runs."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from rua.bodies._twohand import around as AR
from rua.bodies._twohand.around import blocked, shut  # noqa: F401 - session.py, comein.py: a fold with no free way is not begun
from rua.bodies._twohand import freed as FG
from rua.bodies._twohand import held_solid as HS
from rua.bodies._twohand.worldcontact import hands_collide, solid_pair

from . import pair_held as PH
from . import spec as S

on = AR.on
LEVER_M = (0.62, 0.62, 0.45, 0.42, 0.24, 0.22, 0.19)         # how far the arm's parts reach from each of its joints' axes (URDF, to the fingertips)
NEAR_BODY = ("shoulder", "torso", "head", "logo", "Pitching", "Yaw", "LZ", "Lidar", "Camera")     # links that always lie near the body itself
FINGER_GOES_ON_RAD = 0.08                                    # a finger joint this far from its target, in a hand that holds nothing: it is on its way there
UPRIGHT_DEG = 1.5                                            # base: a torso leaning or turned by more than this is set upright before the robot moves
KEYS = ("in_the_way", "goal_inside", "went_around", "extra_m", "plan_ms", "plan_note", "other_hand_off_mm", "way_parts")


# HOST2_WIDE_POSES: the trunk's settings that are looked over where no arm posture is clear with those near the start's: column (m a stage), lean and turn (rad)
TORSO_WIDE = ((tuple(S.COLUMN_JOINTS), tuple(S.COLUMN_STAGE_M * i / 4 for i in range(5))), ((S.WAIST_PITCH_JOINT,), (0.0, 0.2, 0.4, 0.6, 0.8)), ((S.WAIST_YAW_JOINT,), tuple(-1.6 + 0.4 * i for i in range(9))))


def body_of(K, root) -> dict:
    arms = {s: [f"{s}_{x}" for x in S.ARM_JOINT_SUFFIXES] for s in ("left", "right")}
    torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    every = torso + arms["left"] + arms["right"]
    rate = {n: S.JOINT_PATH_RATE_RADS for n in every}
    rate.update({n: S.COLUMN_STAGE_SPEED_MS for n in S.COLUMN_JOINTS})
    rate.update({S.WAIST_PITCH_JOINT: S.IK_WAIST_RATE_RADS, S.WAIST_YAW_JOINT: S.IK_WAIST_RATE_RADS})
    lever = {n: 1.0 for n in torso}
    for s in arms:
        lever.update(dict(zip(arms[s], LEVER_M)))
    mir = {"left": (1.0,) * 7, "right": (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "spheres.json")) as f:
        spheres = {k: np.array(v, float) for k, v in json.load(f)["links"].items()}
    return HS.fit({"tree": {"root": root, "kids": K.kids}, "spheres": spheres, "limits": {n: (K.joints[n]["lo"], K.joints[n]["hi"]) for n in every},
            "rate": rate, "lever": lever, "arms": arms, "torso": torso, "palms": {s: (f"{s}_hand_palm_link", (S.GRASP_X_M, 0.0, 0.0)) for s in arms},
            "shoulder": {s: f"{s}_shoulder_pitch_link" for s in arms}, "cost": {**{n: S.IK_TORSO_COST["column"] for n in S.COLUMN_JOINTS}, S.WAIST_PITCH_JOINT: S.IK_TORSO_COST["waist_pitch"], S.WAIST_YAW_JOINT: S.IK_TORSO_COST["waist_yaw"]},
            "seeds": [{n: v * m for s in arms for n, v, m in zip(arms[s], sd, mir[s])} for sd in S.REGRIP_ARM_SEEDS],
            "solid": solid_pair if hands_collide(S.HANDS_COLLIDE) else None,      # 12-22: the two arms are solid for each other (HOST2_HANDS_COLLIDE): each is in the other's way
            "near_body": NEAR_BODY, "torso_wide": TORSO_WIDE, "torso_spread": {**{n: 0.04 for n in S.COLUMN_JOINTS}, S.WAIST_PITCH_JOINT: 0.10, S.WAIST_YAW_JOINT: 0.20}})                          # HS: HOST2_HELD_SOLID (a held thing goes round the body)


def finder(ses):
    """The session's finder, made at the first use (the stage is walked once, about 6 s; host2 does it while the task opens: warm)."""
    f = getattr(ses, "_finder", None)
    if f is None:
        from rua.bodies._twohand.roomshapes import RoomShapes

        from . import kin as KM

        box = {}

        def room():
            if "r" not in box:
                import omni.usd

                box["r"] = RoomShapes(omni.usd.get_context().get_stage(), ses.robot.cfg.prim_path)
            return box["r"]
        from rua.host2 import shut_part as SP

        f = ses._finder = AR.Finder(body_of(ses.K, KM.ROOT), room, name=SP.namer(ses._name), log=ses.log)              # HOST2_SHUT_PART: a shut door by its own name
        f.stands = lambda joints, x: ses.model_margin({**ses.qdict(), **{n: float(v) for n, v in zip(joints, x)}}) >= S.BALANCE_MARGIN_M      # (asked by the wide look alone)
    return f


def warm(ses):
    """While a task opens: the room is read and the kernels are loaded here, not in the first motion."""
    if not on():
        return None
    t0, side = time.time(), "left"
    joints, q = ses.arm[side], ses.qdict()
    p, R = ses.hand_pose(side)
    x = [float(q[n]) for n in joints]
    finder(ses).way(joints, q, np.array([x, x]), [(side, ses.RAc.T @ (p - ses.pAc), ses.RAc.T @ R)], (ses.root_R, ses.root_p), limit_s=0.3)
    ses.log(f"around: the room read for the arm's ways, {finder(ses)._room().info}, {time.time() - t0:.1f} s")
    return round(time.time() - t0, 1)


def _world(ses, side):
    """(R, p) of a palm link in the world, the simulator's own."""
    from . import kin as KM

    b = ses.bp[ses.B[ses.palm[side]]]
    return KM.quat_to_mat(b[3:7]), np.asarray(b[:3], float)


def _cap_sits(ses, name) -> bool:
    """12-22: the screw cap of a held vessel is on it (its middle within 20 mm of the vessel's axis).  A cap that lay on the bench beside an open
    bottle was taken as held with it (and with it the pads between the two): no pour and no set-down of an open bottle found a free goal."""
    try:
        from . import kin as KM
        from .session import _np

        t = np.asarray(_np(ses.rv_obj.get_transforms()), float).reshape(-1, 7)[ses._rperm]
        a, c = t[ses.obj_names.index(name)], t[ses.obj_names.index(name + "_cap")]
        d = KM.quat_to_mat(a[3:7]).T @ (c[:3] - a[:3])
        return bool(np.hypot(d[0], d[1]) < 0.02)
    except Exception:  # noqa: BLE001 - no pose of one of them: as before
        return True


def jaws(h) -> list:
    """HOST2_TONGS_ALONG=1: the vessel in the closed jaws of the held tongs h goes with the hand: every look for a way takes it along.  Without it the arm that came in for a drive swung the
    crucible against the wall of the furnace's chamber (calcination k 17, by hand 15:08 and 15:22, by the model 14:47), and the move after the drive swept it along the furnace's side: tongs lost."""
    from rua.host2 import scene as SC
    from rua.host2.room import carry as CY

    return CY.in_jaws([h], SC.STATE.get("inner"))


def look(ses, tasks, joints, q0, Q, speed, fixed=False, exact=False):
    """What the finder says about the joint path Q (from q0, the session's joint targets) to the tasks' goals: None = free, else a Way.
    exact: it ends at the goal or goes as before (a press's stroke starts there), never at a clear place near it."""
    if not on() or getattr(ses, "go_straight", False) or ses.push_level:
        return None
    try:
        held = {s: PH.of(ses, s) for s in ("left", "right")}                                     # HOST2_PAIR_HELD: a closed vessel between the thumb on its glass and a finger on its cap too
        hold = {s: [ses.objects[o] for o in (h, h + "_cap", *ses.fitted(h), *jaws(h)) if o in ses.objects and (o != h + "_cap" or _cap_sits(ses, h))] for s, h in held.items() if h}
        q = ses.qdict()                                      # the parts that stand still as measured (fingers closed on something), the moving ones as commanded
        q.update({n: float(q0[n]) for n in joints})
        qt = ses.qdict(ses.tgt)                              # fingers of an empty hand that something holds back: they go on when the hand comes away
        q_to = {n: float(v) for n, v in qt.items() if "_hand_" in n and not held[n.split("_")[0]] and abs(v - q[n]) > FINGER_GOES_ON_RAD}
        go = [t for t in tasks if t.dist > 1e-6 or t.ang > 1e-6] or tasks
        goals = [(t.side, ses.RAc.T @ (t.p1 - ses.pAc), ses.RAc.T @ t.R1) for t in go]
        keep = len(go) < len(tasks)
        idle = [s for s in ("left", "right") if not held[s] and all(t.side != s for t in tasks)] if any(n in joints for n in S.COLUMN_JOINTS) and not fixed else []
        # the glass fitted on a held flask (a reflux tube) goes with the hand and the finder does not look at it: its balls are coarser than the 0.8 mm
        # it has beside the rails of the head's slot (ways round the head were led into the head); the contact rule feels what the glass meets
        f = finder(ses)
        f.unseen = tuple(ses.objects[x] for h in held.values() if h for x in ses.fitted(h) if x in ses.objects)
        ask = lambda q_, to_: f.way(joints, q_, Q, goals, (ses.root_R, ses.root_p), held=hold, palm_w={s: _world(ses, s) for s in hold}, speed=speed, dt=ses.dt,  # noqa: E731
                                    keep=keep, both=bool(held["left"]) and held["left"] == held["right"], fixed=fixed, idle=idle[0] if idle else None, exact=exact, q_to=to_, asks=AR.asked(ses))
        return FG.again(f.b, ask(q, q_to), q, q_to, held, ask)       # (HOST2_FREED_GOAL)
    except Exception as e:  # noqa: BLE001 - the finder must never cost a motion: say it in the log, go as before
        import traceback

        ses.log(f"around: {type(e).__name__}: {e} " + traceback.format_exc()[-600:].replace("\n", " | "))
        ses.around_error = f"{type(e).__name__}: {e}"
        return None


def steps(max_steps, w) -> int:
    """The step cap of a motion that goes around: the caller's, or what the way takes when that is more."""
    return max(int(max_steps), int(w.cum[-1]) + S.PATH_ACCEL_STEPS + 2 * S.NO_PROGRESS_STEPS)


def ends(ses, tasks, w):
    """The tasks of a way that ends short of its goal (the goal is inside something fixed): the same hands, sent to where the way ends."""
    if not w.goals:
        return tasks
    from .session import _Task

    to = {s: (ses.pAc + ses.RAc @ p, ses.RAc @ R) for s, p, R in w.goals}
    return [_Task(t.side, t.local, t.p0, t.R0, *to[t.side]) if t.side in to else t for t in tasks]


def tell(out, w):
    """The finder's finding in the outcome: fields and one sentence of fact.  A way that ended short of its goal is 'stopped', not 'reached': reason
    goal_inside (at the goal a part would be inside something fixed) or in_the_way (no way to the goal was found)."""
    if w is None:
        return out
    i = w.info
    for k in KEYS:
        if i.get(k) is not None:
            out[k] = i[k]
    s = ""
    g = i.get("goal_inside")
    if g:
        s = f"at the goal the {plain(g['part'])} would be {g['depth_mm']} mm inside {g['thing']}"
    short = bool(w.goals) and out["status"] == "reached"
    if short:
        out.update(status="stopped", reason="goal_inside" if g else "in_the_way", message="")
        s += "; it stopped clear of it" if g else ""
    if i.get("went_around"):
        s = f"went around {', '.join(i['went_around'][:3])} (+{i['extra_m']:.2f} m)" + ("; " + s if s else "")
    elif i.get("leans_deg"):
        s = f"on the way what the hand holds leaned by up to {i['leans_deg']} deg; no way that keeps it as upright as here and there was found" + ("; " + s if s else "")
    elif not g and i["in_the_way"]:
        from rua.skills import _narrow_no as NN              # (HOST2_NARROW_NO)
        s = f"in the way: {', '.join(i['in_the_way'][:3])}; {NN.no_way(i.get('plan_ms'))}" + ("; it stopped clear of it" if short else "")
    if s and (out["status"] != "reached" or i.get("went_around") or i.get("leans_deg")):
        out["message"] = (out["message"] + "; " if out.get("message") else "") + s
    if i.get("note"):
        out["plan_note"] = i["note"]
    return out


def plain(link) -> str:
    return link.replace("_link", "").replace("_", " ")


def tuck_way(ses, side, joints, held, choice, tucked, lift, qa, line):
    """The tuck's usual way as the model has it, looked at as one path from where the arm is to its last angles: None = free (or the finder is
    off), else a Way.  choice: (carry point, arm angles) of a hand that holds something; qa: the angles after the lift; line: the session's
    straight-line solver (q from, point, rotation, q goal) -> (task, Q, share solved)."""
    if not on() or getattr(ses, "go_straight", False):
        return None
    from .session import _Task

    q0 = ses.qdict(ses.tgt)
    x = lambda q: np.array([[float(q[n]) for n in joints]])  # noqa: E731
    P = [x(q0)] + ([x(qa)] if lift > 0 else [])
    _p, R = ses.hand_pose(side)
    if held:
        end = choice[1]
        _t, Q, ok = line(qa, choice[0], R, end)
        P.append(Q if ok >= 1.0 else x(end))
        P.append(x(end))
    else:
        end, qt = tucked, dict(qa)
        qt.update(tucked)
        pt, Rt, _a, _b = ses._model_pose(qt, side, ses.grasp_local)
        level, z1 = ses.level_hand(side), ses.hand_pose(side)[0][2] + lift
        for zw in (z1, pt[2] + S.TUCK_ABOVE_M, pt[2] + S.TUCK_ABOVE_M / 2):
            W = np.array([pt[0], pt[1], max(zw, pt[2] + 0.02)])
            _t, up, ok = line(qt, W, level, None)
            if ok >= 1.0:
                _t, Q, ok = line(qa, W, level, dict(zip(joints, [float(v) for v in up[-1]])))
                P += [Q] if ok >= 1.0 else []
                P.append(up[::-1])
                break
        P.append(x(tucked))
    qe = dict(qa)
    qe.update({n: float(end[n]) for n in joints})
    pa, Ra, _a, _b = ses._model_pose(q0, side, ses.grasp_local)
    pe, Re, _a, _b = ses._model_pose(qe, side, ses.grasp_local)
    return look(ses, [_Task(side, ses.grasp_local, pa, Ra, pe, Re)], joints, q0, np.concatenate(P), ses._held_speed([side]), fixed=True)


def swing_way(ses, side, joints, tucked):
    """the other plain way of an empty hand's tuck, its joints straight to the tucked angles, looked at the same way."""
    from .session import _Task

    q0 = ses.qdict(ses.tgt)
    a, b = (np.array([float(q[n]) for n in joints]) for q in (q0, tucked))
    (pa, Ra, *_a), (pe, Re, *_b) = (ses._model_pose(q, side, ses.grasp_local) for q in (q0, {**q0, **tucked}))
    m = max(2, int(math.ceil(float(np.abs(b - a).max()) / 0.1)))
    return look(ses, [_Task(side, ses.grasp_local, pa, Ra, pe, Re)], joints, q0, np.array([a + (b - a) * i / m for i in range(m + 1)]), ses._held_speed([side]), fixed=True)


def posture_way(ses, goal, rate, ramp):
    """A posture whose hands go with the torso (the head under a sash, an arm beside a bottle): its ramp looked at like a tuck.  -> None: free, or
    nothing found: as it is; else the Way (its joints: goal's; never faster than the posture's own rates)."""
    if not on() or getattr(ses, "go_straight", False):
        return None
    from .session import _Task

    joints = list(goal)
    q0 = ses.qdict(ses.tgt)
    m = 24
    Q = np.array([[r[n] for n in joints] for r in (ramp(k / m) for k in range(m + 1))])
    qe = dict(q0)
    qe.update({n: float(v) for n, v in zip(joints, Q[-1])})
    (pa, Ra, *_a), (pe, Re, *_b) = (ses._model_pose(q, "left", ses.grasp_local) for q in (q0, qe))
    w = look(ses, [_Task("left", ses.grasp_local, pa, Ra, pe, Re)], joints, q0, Q, ses._held_speed([s for s in ("left", "right") if ses.gripped(s)] or ["left"]), fixed=True)
    if w is not None and w.Q is not None:
        need = np.max(np.abs(np.diff(w.Q, axis=0)) / (np.array([rate[n] for n in joints]) * ses.dt), axis=1)
        w.cum = np.concatenate([[0.0], np.cumsum(np.maximum(np.diff(w.cum), need))])
    return w


def leaning(ses) -> str:
    """How the torso leans and is turned, in words; '' when it is upright."""
    q = ses.qdict()
    a, b = (math.degrees(q[n]) for n in (S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT))
    return f"lean {a:.0f} deg, turn {b:.0f} deg" if max(abs(a), abs(b)) > UPRIGHT_DEG else ""


def fold(ses, floor=None):
    """The arms to the carry pose and the torso upright, before the base moves (what `tuck` and `posture` do).
    -> None when nothing had to be done or the finder is off, else {"steps", "done", "message"}; the session keeps the last one (ses.folded).
    HOST2_COME_IN=1: comein.fold (the torso and a full hand come in together; shut in, the robot first goes straight back).
    floor(xy in the world) -> may the chassis stand there (the room's floor map; None: the contact rule alone)."""
    ses.folded = None
    from . import comein as CI

    if CI.on() and on():
        ses.floor = floor or getattr(ses, "floor", None)
        return CI.fold(ses, UPRIGHT_DEG, ses.floor)
    q = ses.qdict() if on() else {}
    leans = any(abs(math.degrees(q[n])) > UPRIGHT_DEG for n in (S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT)) if q else False        # the head goes ahead of the chassis
    if not on() or (ses.arms_clear() and not leans):
        return None
    steps, said, o, p = 0, [], {"status": "reached"}, {"status": "reached"}
    if not ses.arms_clear():
        out = [s for s in ("left", "right") if ses._clear_model(ses.qdict(), s) > S.ARMS_CLEAR_MARGIN_M] or ["left", "right"]
        o = ses._do_tuck({"hand": "both" if len(out) == 2 else out[0]})
        steps += o["steps"]
        said.append(f"tuck {o['status']}" + (f" ({o.get('reason')}: {o['message']})" if o["status"] != "reached" else ""))
    if (leans or not ses.arms_clear()) and o["status"] == "reached":           # the arms are in, the torso leans or is turned
        p = ses._do_posture({"lean_deg": 0.0, "turn_deg": 0.0, "keep_hands": False})
        steps += p["steps"]
        said.append(f"torso upright {p['status']}" + (f" ({p.get('reason')}: {p['message']})" if p["status"] != "reached" else ""))
    ses.folded = {"steps": steps, "done": bool(ses.arms_clear()) and p["status"] == "reached", "message": "; ".join(said), "outcome": o}
    return ses.folded
