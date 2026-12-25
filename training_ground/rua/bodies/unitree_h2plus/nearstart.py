"""Near starts, the H2 Plus's side (when and why: rua/host2/labtask/nearstart.py, heldstart.py): where a hand is when a later stage of a verb begins, and a posture that
puts it there without touching anything.  The search itself (postures over turns and places, the way out, the room to turn, the check of the balance) is the G1-D's file
(rua/bodies/unitree_g1d_dex3/nearstart.py), loaded once more with this body's finder, hand shapes and model in place of its own; written out here is only what differs: the names
of the links, the pads, the poses at caps and keys, and setting the joints.  Parts and tools: near.json, from this body's own solutions by hand."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import types

import numpy as np

from rua.bodies._twohand import around as AR
from rua.bodies._twohand.worldcontact import hands_collide
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import nearstart as OTHER

from . import around as MINE
from . import spec as S
from .session import R_REF, Rz, Session, euler_H

SIDES = ("left", "right")
FINGERS = S.FINGERS
DEEP_M = AR.GOAL_DEEP_M


class View:
    """The session with the names the shared search asks for (joints by name, forward kinematics of single links, the palm's axes in the hand frame, the balance of a joint set)."""

    def __init__(self, ses):
        self.__dict__["ses"] = getattr(ses, "ses", ses) if isinstance(ses, View) else ses

    def __getattr__(self, n):
        return getattr(self.ses, n)

    M = {s: R_REF for s in SIDES}
    palm = {s: S.PALM_LINK.format(side=s) for s in SIDES}
    K = property(lambda self: types.SimpleNamespace(fk=self.fk))

    def qdict(self, q=None):
        return MINE.qdict(self.ses, q)

    def fk(self, q, links=None):
        return {l: (R[0], p[0]) for l, (R, p) in self.ses.M.fk(q, links).items()}, None

    def model_margin(self, q, loads=False):
        x = self.ses.q.copy()
        for n, v in q.items():
            if n in self.ses.idx:
                x[self.ses.idx[n]] = v
        return self.ses._margin(self.ses._com_model(x))


def shape_q(side, shape, s) -> dict:
    return Session.shape_goal(None, side, shape, s)


def of_hand(side, link) -> bool:
    """Is it a link or a joint of this hand (the palm and the fingers)?"""
    return link.startswith(f"{side}_") and link[len(side) + 1:].split("_")[0] in ("hand", *FINGERS)


def _pads(ses, side, fingers, shape=None) -> tuple:
    """(width between the thumb's pad and the faced finger's, their middle in the palm link's frame) at finger angles, by the URDF model."""
    table = S.SHAPE_PADS.get(shape) or S.PAD_IN_DP
    faced = [f for f in (S.OPPOSING.get(shape) or ("index", "middle")) if f in table]
    T, _ = View(ses).fk({**View(ses).qdict(), **fingers}, [View.palm[side]] + [f"{side}_{f}_DP" for f in ("thumb", *faced)])
    at = lambda f: T[f"{side}_{f}_DP"][1] + T[f"{side}_{f}_DP"][0] @ np.array(table[f])   # noqa: E731
    a, b = at("thumb"), sum(at(f) for f in faced) / len(faced)
    R, p = T[View.palm[side]]
    return float(np.linalg.norm(a - b)), R.T @ (0.5 * (a + b) - p)


THUMB_OFF_M = 0.0045         # this body's thumb hardly moves when a grip opens or closes (1 to 4 mm of 20): the open hand stands this much to the thumb's side of the closed grip, so that the thumb is off the thing


def aside(ses, side, shape, joints, pose) -> dict:
    """The thing's pose in the palm's frame with the hand moved by THUMB_OFF_M away from it on the thumb's side."""
    table = S.SHAPE_PADS.get(shape) or S.PAD_IN_DP
    faced = [f for f in (S.OPPOSING.get(shape) or ("index", "middle")) if f in table]
    T, _ = View(ses).fk({**View(ses).qdict(), **joints}, [View.palm[side]] + [f"{side}_{f}_DP" for f in ("thumb", *faced)])
    at = lambda f: T[f"{side}_{f}_DP"][1] + T[f"{side}_{f}_DP"][0] @ np.array(table[f])   # noqa: E731
    d = T[View.palm[side]][0].T @ (sum(at(f) for f in faced) / len(faced) - at("thumb"))
    return dict(pose, p=np.array(pose["p"], float) + THUMB_OFF_M * d / np.linalg.norm(d))


def _in_palm(ses, side, shape, width, R_palm, up) -> tuple:
    """As the G1-D's (the closed finger angles, an upright thing's pose in the palm's frame), the thumb off the thing."""
    fj = shape_q(side, shape, Session.s_of_opening(shape, width))
    _w, mid = _pads(ses, side, fj, shape)
    return fj, aside(ses, side, shape, fj, {"p": mid - R_palm.T @ np.array([0.0, 0.0, up]), "q": KM.mat_to_quat(R_palm.T)})


def clear_of(ses, side, joints_by, item_in_palm, bodies, now, lifts) -> np.ndarray:
    """[lift][opening] how far (m, 0.06 = nothing that near) the hand stays from the thing it is open around, the thing standing in the palm's frame as the grip says, the hand
    `lift` higher along the thing's own axis (as the G1-D's, with this hand's links)."""
    fin = MINE.finder(getattr(ses, "ses", ses))
    b, room = fin.b, fin._room()
    R, t = (np.array(x, float) for x in room.poses())
    wrist = [n for n in b["arms"][side] if "wrist" in n][-1:]
    fj = sorted(n for n in joints_by[0] if of_hand(side, n))
    joints, q = wrist + fj, {**now, **joints_by[0]}
    lim = {**b["limits"], **{n: (-3.2, 3.2) for n in fj}}
    rows = np.nonzero(np.isin(room.body, bodies))[0]
    mv = AR.Moving(b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
    X = np.array([[q[n] for n in wrist] + [j[n] for n in fj] for j in joints_by])
    pp, Rp = (x[0] for x in mv.at(mv.fk(X[:1]), b["palms"][side][0]))
    pi, Ri = np.array(item_in_palm["p"], float), KM.quat_to_mat(item_in_palm["q"])
    links = {l: b["spheres"][l] for l in b["spheres"] if of_hand(side, l) and mv.link.get(l, (-1,))[0] >= 0}
    R0, t0, out = R[bodies[0]].copy(), t[bodies[0]].copy(), []
    for up in lifts:
        R1, t1 = R.copy(), t.copy()
        Rn = Rp @ Ri
        pn = pp + Rp @ pi - Rn @ np.array([0.0, 0.0, up])
        for i in bodies:
            R1[i], t1[i] = Rn @ R0.T @ R[i], pn + Rn @ R0.T @ (t[i] - t0)
        pcs, _mesh = AR.pieces_of(room, rows, R1, t1, np.eye(3), np.zeros(3))
        out.append(AR.Scene(mv, links, [], pcs, [], (np.eye(3), np.zeros(3))).pairs(X, far=0.06).min((1, 2)) if pcs else np.full(len(X), 0.06))
    return np.array(out)


def _self_gap(ses, q, sides) -> float:
    """The nearest an arm (forearm to fingertips) comes to the trunk, the head and the other arm (m)."""
    sp = MINE.finder(getattr(ses, "ses", ses)).b["spheres"]
    T, _ = View(ses).fk(q)

    def balls(names):
        return np.concatenate([np.concatenate([sp[n][:, :3] @ T[n][0].T + T[n][1], sp[n][:, 3:]], 1) for n in names if n in sp and n in T])
    arm = lambda s: [n for n in sp if of_hand(s, n) or (n.startswith(f"{s}_") and ("wrist" in n or "elbow" in n))]   # noqa: E731
    trunk = [n for n in sp if "torso" in n or n.startswith("head")]
    best = 1.0
    for s in sides:
        a, o = balls(arm(s)), balls(trunk + arm("right" if s == "left" else "left"))
        best = min(best, float((np.linalg.norm(a[:, None, :3] - o[None, :, :3], axis=2) - a[:, None, 3] - o[None, :, 3]).min()))
    return best


# ------------------------------------------------------------------------------------------------ the shared search, with this body in it
# A cap between the fingers from above, as this body's hands had it (dev_h2plus/ev/caps: GL45 uncap k 91, recap k 99, 20 ml crimp-screw cap k 7)
CAP_GRIPS = ({"id": "cap_tripod", "shape": "tripod", "pitch": 36.0, "roll": 0.0, "width": (0.026, 0.080)}, {"id": "cap_nip", "shape": "nip", "pitch": 30.0, "roll": 0.0, "width": (0.006, 0.030)})
CAP_HELD = {"uncap": CAP_GRIPS[:1], "recap": ()}     # held already (2 of 2 on the 250 and the 100 ml bottle); small caps not: the nip meets the vial's shoulder (0 of 2, 57 and 73 s of trying);
#                                                    a cap that lies: the fingertips, 10 mm below the pads, meet the bench first (0 of 2 came up with the hand)
CAP_BY_M = 0.004


def ways_back(goal) -> list:
    """The directions a hand can have come from: up, back along itself (this palm link's z runs along the straight fingers), half of each."""
    if goal.get("back"):
        return goal["back"]
    x, up = -next(iter(goal["hands"].values()))["R"][:, 2], np.array([0.0, 0.0, 1.0])
    d = [("up", up)] + ([("back", x), ("up and back", up + x)] if len(goal["hands"]) == 1 else [])
    return [(n, v / np.linalg.norm(v)) for n, v in d if np.linalg.norm(v) > 0.3]


class _Finder:
    """This body's finder with the arms of the walking pose as the first start of a solve: from the arms as another verb left them the low handles had no solution in 10 of 49 tries, with it in none."""

    def __init__(self, ses):
        self.f = MINE.finder(getattr(ses, "ses", ses))
        carry = {f"{s}_{j}_joint": v for s in SIDES for j, v in zip(S.ARM_JOINTS, N.S.TUCKED_ARM_RAD[s])}
        self.b = dict(self.f.b, seeds=[carry, *self.f.b["seeds"]])

    def __getattr__(self, n):
        return getattr(self.f, n)


def _shared():
    p = importlib.util.spec_from_file_location("rua.bodies.unitree_g1d_dex3._nearstart_h2plus", OTHER.__file__)
    m = importlib.util.module_from_spec(p)
    p.loader.exec_module(m)
    m.MINE = types.SimpleNamespace(finder=_Finder)
    m.SM_rot = euler_H
    m.S = types.SimpleNamespace(
        SHAPES={k: {"closed": v["closed"] if v["open"] is not None else None, "aperture": ((0.0, S.APERTURE_TABLE[k][0]),) if k in S.APERTURE_TABLE else None} for k, v in S.SHAPE_Q.items()},
        shape_joint_q=shape_q, aperture_to_t=Session.s_of_opening, COLUMN_JOINTS=(), WAIST_PITCH_JOINT="waist_pitch_joint", WAIST_YAW_JOINT="waist_yaw_joint",
        TUCKED_ARM_RAD={s: [S.CARRY_ARM_RAD[j] * (1.0 if s == "left" or j != "shoulder_roll" else -1.0) for j in S.ARM_JOINTS] for s in SIDES},
        BALANCE_MARGIN_M=S.BALANCE_MARGIN_M, HANDS_COLLIDE=S.HANDS_COLLIDE, OPPOSING=S.OPPOSING)
    m.SEEDS_TORSO = ((None, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.45, 0.7), (0.0, 0.45, -0.7), (0.0, 0.5, 0.0), (0.0, 0.1, 0.5), (0.0, 0.1, -0.5))
    m.SEEDS_HIGH, m.HIGH_M = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, -0.5)), 0.45      # heights here are over the pelvis (the finder's root), about 1 m over the floor
    m.CAP_GRIPS, m.CAP_HELD = CAP_GRIPS, CAP_HELD
    m.CAP_TWO = dict(OTHER.CAP_TWO, width=(1.0, 0.0))        # no start with both hands at a small vial recorded for this body: one hand at its cap
    m._pads, m.clear_of, m._self_gap, m.ways_back, m._in_palm = _pads, clear_of, _self_gap, ways_back, _in_palm
    m.nip_at = lambda *a, **kw: nip_at(*a, **kw)             # (defined further down)
    return m


N = _shared()
nip_value, g_fingers, NIP_THIN_M, GAP_ROOM_M = N.nip_value, N.g_fingers, N.NIP_THIN_M, N.GAP_ROOM_M


def around_item(ses, item_R, item_p, grips, of, **kw):
    return N.around_item(View(ses), item_R, item_p, [dict(g, item_in_palm=aside(ses, g["hand"], g["shape"], g["joints"], g["item_in_palm"])) for g in grips], of, **kw)


def around_cap(ses, *a, **kw):
    kw.setdefault("known", CAP_GRIPS)                      # (the G1-D's stand in that function's defaults)
    out, width = N.around_cap(View(ses), *a, **kw), N.size_of(View(ses), a[2][0])[0]
    for h in (h for g in out for h in g["hands"].values() if h["shape"] == "tripod"):          # closed until the fingers stop it pushes the bottle along: by hand 4 mm less than the cap is wide
        h["close"] = round(2.0 * (width - CAP_BY_M) / S.APERTURE_TABLE["tripod"][0] - 1.0, 4)
    return out


def around_bar(ses, *a, **kw):
    """No held start at a door for this body: it opens doors with a hook behind the bar; the pinch across the bar met it with the index finger alone, 3 of 3 (flammables cabinet)."""
    return []


def nip_at(ses, side, point, yaw_deg, al_deg=0.0, width=0.0118, back=0.0) -> tuple:
    """As the G1-D's: (R, p) of the hand frame (world) that puts the middle between the two pads of a nip, `width` apart and level with each other, at `point`."""
    v, fj = View(ses), shape_q(side, "nip", Session.s_of_opening("nip", width))
    table = S.SHAPE_PADS.get("nip") or S.PAD_IN_DP
    T, _ = v.fk({**v.qdict(), **fj}, [View.palm[side], f"{side}_thumb_DP", f"{side}_index_DP"])
    R0, p0 = T[View.palm[side]]
    a, b = (R_REF @ R0.T @ (T[f"{side}_{f}_DP"][1] + T[f"{side}_{f}_DP"][0] @ np.array(table[f]) - p0) for f in ("thumb", "index"))
    level = math.degrees(math.atan2(b[2] - a[2], b[0] - a[0]))
    R = v.RA @ euler_H(yaw_deg, 0.0, al_deg) @ euler_H(0.0, level, 0.0)
    return R, np.asarray(point, float) - R @ (0.5 * (a + b)) - R[:, 0] * back + R @ R_REF @ np.asarray(S.GRASP_POINT[side], float)


def around_tube(ses, p, axis, width, name, free=("right", "left"), **kw) -> list:
    """As the G1-D's (a thin tube end between the fingertips of an open nip, from the front, the palm down), each hand with its own grasp point.  Not shown by a hand of this body: the held start tries
    its grip itself (heldstart.py), and where it does not hold, the verb begins as before."""
    out = []
    for s in free:
        v = View(ses)
        v.__dict__["grasp_local"] = np.asarray(S.GRASP_POINT[s], float)
        out += N.around_tube(v, p, axis, width, name, free=(s,), **kw)
    return out


def postures(ses, goals, roots, *a, **kw):
    """As the G1-D's.  A pose of near.json may say how high the pelvis stands for it (height_m: the legs bend, the feet stay); it goes with the posture to take_pose."""
    h = (goals[0].get("height_m") if goals else None) or ses.h_cmd
    if ses.hip_cmd > 1e-9 or ses.back_cmd > 1e-9:
        h = ses.h_cmd
    at = {r[0]: r for r in roots}
    out = N.postures(View(ses), goals, [(n, R, p + ses.pelvis_off(h) + np.array([0.0, 0.0, h - ses.h_cmd])) for n, R, p in roots], *a, **kw)
    return [dict(c, root=at[c["root"][0]], **({"height_m": h} if abs(h - ses.h_cmd) > 1e-6 else {})) for c in out]


def at_tool(ses, grips, R, p, turns=(0, 12, -12, 25, -25)) -> list:
    return [dict(k, id=g["id"], turn=t, turn_no=0, tool=g) for g in grips for t in turns
            for k in at_part(ses, dict(g, unit=g["id"], to="taken", search_m=(0.0, 0.005)), (np.asarray(R, float) @ N.rz(np.radians(t)), np.asarray(p, float)))]


def _tip(side) -> np.ndarray:
    """The straight index finger's tip in the palm link's frame (shape point)."""
    T = {}

    def at(M):
        if side not in T:
            fk = M.fk(shape_q(side, "point", 1.0), [View.palm[side], f"{side}_index_fingertip"])
            (R, p), (_r, t) = fk[View.palm[side]], fk[f"{side}_index_fingertip"]
            T[side] = R[0].T @ (t[0] - p[0])
        return T[side]
    return at


_TIP = {s: _tip(s) for s in SIDES}


def before_key(ses, c, n, free=SIDES, off_m=0.03, turns=12) -> list:
    """A straight index finger off_m before a key's face (centre c, outward normal n, world), along the push, at `turns` turns about it."""
    out, n = [], np.asarray(n, float) / np.linalg.norm(n)
    x = np.cross(np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0]), -n)
    x /= np.linalg.norm(x)
    R0 = np.stack([x, np.cross(-n, x), -n], 1)              # the palm link's z is the direction of the straight fingers
    for s in free:
        f, tip = shape_q(s, "point", 1.0), _TIP[s](getattr(ses, "ses", ses).M)
        for a in np.arange(turns) * 2 * np.pi / turns:
            R = KM.rot_axis(-n, a) @ R0
            out.append({"id": f"index_{s}", "turn": round(np.degrees(a)), "back": [("off the key", n)],
                        "hands": {s: {"R": R, "p": np.asarray(c, float) + off_m * n - R @ tip, "shape": "point", "fingers": f}}})
    return out


def s_of_value(shape, value) -> float:
    """How far a shape is closed (0 .. 1) for hand(.., value) as a call has it."""
    if shape not in S.APERTURE_TABLE or value is None:
        return 1.0
    return Session.s_of_opening(shape, 0.5 * (float(value) + 1.0) * S.APERTURE_TABLE[shape][0])


def at_part(ses, e, frame) -> list:
    """The hand as a near.json entry has it; frame: (R, origin) of the action frame in the world with the body at the entry's base."""
    RA, o = frame
    s = e["hand"]
    R = RA @ euler_H(*e["ypr"]) @ R_REF
    shape = "point" if e.get("tip") else e["shape"]
    f = dict(e["fingers"]) if e.get("fingers") else shape_q(s, shape, s_of_value(shape, e.get("value")))
    local = _TIP[s](getattr(ses, "ses", ses).M) if e.get("tip") else np.array(S.GRASP_POINT[s], float)
    b, w = (RA @ (np.array(v, float) / np.linalg.norm(v)) for v in (e["back"], e.get("way") or e["back"]))
    return [{"id": f"{e['unit']} {e['to']}", "turn": 0, "turn_no": i, **({"height_m": e["height_m"]} if e.get("height_m") else {}), "back": [("the way it came", w)], "off_mm": round(d * 1e3),
             "hands": {s: {"R": R, "p": o + RA @ np.array(e["xyz"], float) + d * b - R @ local, "shape": shape, "fingers": f}}} for i, d in enumerate(e["search_m"])]


# ------------------------------------------------------------------------------------------------ setting it
def palm(ses, side, q=None) -> tuple:
    """(R, p) of a palm link in the world, by the model, at the joints q (all of them, in the session's order; None: as they are)."""
    p, R = ses._hand_model(side, ses.q if q is None else q, np.zeros(3))[:2]
    return ses.RA @ R, ses.RA @ p + ses.oA


def upper(ses) -> list:
    """The joints above the hips: waist, arms, fingers."""
    return [*ses.waist, *(n for s in SIDES for n in (*ses.arm[s], *ses.fing[s]))]


def take_pose(ses, cand, level, q0=None, tgt0=None, steps=1, bring=None) -> None:
    """The posture set in one step (like a placed walk), the drives at the same angles, the fingers in their shape.  q0, tgt0, bring: as the G1-D's."""
    import torch as t

    goal = cand["q2" if level == "near2" else "q1"]
    q, tgt = ses.q.copy(), ses.q_cmd.copy()
    if q0 is not None:
        for n in upper(ses):
            q[ses.idx[n]], tgt[ses.idx[n]] = q0[ses.idx[n]], tgt0[ses.idx[n]]
    for n in cand["names"]:
        q[ses.idx[n]] = tgt[ses.idx[n]] = goal[n]
    if cand.get("height_m"):
        h, legs = ses._legs_at(cand["height_m"], 0.0, 0.0)
        for n, v in [*zip([ses.names[i] for i in ses.hold_ids], ses._hold_q(h=h)), *((n, v) for s in SIDES for n, v in zip(ses.leg[s], legs[s]))]:
            q[ses.idx[n]] = tgt[ses.idx[n]] = float(v)
    ses.robot.write_joint_state_to_sim_index(position=t.tensor(q[None], dtype=t.float32), velocity=t.zeros(1, len(ses.names)))
    ses.tgt = tgt
    if bring is not None:
        bring({s: palm(ses, s, q) for s in SIDES})
    for s, h in cand["goal"]["hands"].items():
        ses.hand[s] = {"shape": h["shape"], "value": None}
    ses._step(steps)


def frame_of(ses, side, h) -> tuple:
    """(R, p) of the hand frame (what a move places, world) for a goal's palm pose."""
    return h["R"] @ R_REF.T, h["p"] + h["R"] @ np.asarray(S.GRASP_POINT[side], float)


def fits(ses, side, R, p, fingers=None, root=None, held=False) -> str:
    """'' when the hand, its fingers as they are now (fingers: at these angles; root: the body at another place, (label, R, p)), would stand clear with its frame at (R, p) (world)
    and the joints get it there; else what is wrong.  What the hand holds and the fingers are not counted (as the G1-D's)."""
    ok, q = _joints_for(ses, side, R, p, root, ses.q_cmd.copy())
    return _clear_at(ses, side, q, root, fingers, held=held) if ok else "out of reach"


def through(ses, side, first, poses, root=None, held=False) -> tuple:
    """(what is wrong or '', at which of the poses) for a hand that goes over `first` (it need not fit) through the poses, each from the joints of the one before; arm and trunk must stand
    clear too (as the G1-D's; heldpour.py)."""
    q = ses.q_cmd.copy()
    ok, q1 = _joints_for(ses, side, *first, root, q)
    q = q1 if ok else q
    for i, (R, p) in enumerate(poses):
        ok, q1 = _joints_for(ses, side, R, p, root, q)
        why = _clear_at(ses, side, q1, root, arm=True, held=held) if ok else "out of reach"
        if why:
            return why, i
        q = q1
    return "", len(poses)


class _At:
    """The session as it would be with these joints: what regrip.py's arc asks for."""

    def __init__(self, ses, q):
        self.ses, self.q_cmd = ses, q

    def __getattr__(self, n):
        return getattr(self.ses, n)

    def _hand_meas(self, side, pt=None):
        return self.ses._hand_model(side, self.q_cmd, S.GRASP_POINT[side] if pt is None else pt)[:2]


def wound(ses, side, c, sign=-1.0, at=None, most_deg=150.0) -> float:
    """How far (deg) the arm alone turns this hand about the upright axis through c (world) in one go; sign -1: clockwise from above, the way a cap goes on: the arc that this body's own
    turn finds (regrip.py; the elbow may swing over first), from the joints as they are, or (at = (R, p), a place of the hand's frame) from those that bring it there.  Nothing moves.
    (as the G1-D's; HOST2_HELD_WIND asks for it.)"""
    from .regrip import _Arc

    q = ses.q_cmd.copy()
    if at is not None:
        ok, q = _joints_for(ses, side, *at, None, q)
        if not ok:
            return 0.0
    arc = _Arc(_At(ses, q), side, ses.RA.T @ np.array([0.0, 0.0, 1.0]), ses.RA.T @ (np.asarray(c, float) - ses.oA))
    lo, hi, _path = arc.best(sign, math.radians(most_deg))
    return math.degrees(float(hi if sign > 0 else -lo))


def _joints_for(ses, side, R, p, root, q0) -> tuple:
    """(does the hand's frame get to (R, p) (world) from the joints q0, the joints then)"""
    from .session import Task, exp_R, log_R

    at = ses.root_p if root is None else root[2]
    gp, joints = S.GRASP_POINT[side], [*ses.waist, *ses.arm[side]]
    H1, p1 = ses.RA.T @ np.asarray(R, float), ses.RA.T @ (np.asarray(p, float) - (at - ses.root_p) - ses.oA)
    p0, R0 = ses._hand_model(side, q0, gp)[:2]
    H0 = R0 @ R_REF.T
    w = log_R(H1 @ H0.T)
    q, ep, er = ses._plan([Task(side, gp, lambda u: (p0 + u * (p1 - p0), exp_R(u * w) @ H0))], joints, 60, q=q0.copy())
    return ep <= S.IK_PLAN_TOL_M and er <= S.IK_PLAN_TOL_DEG, q


def _clear_at(ses, side, q, root=None, fingers=None, arm=False, held=False) -> str:
    """'' when the palm and the wrist (arm: every link of the arm and the trunk but the fingers) stand clear at the joints q, else what is how deep inside what."""
    at = ses.root_p if root is None else root[2]
    f, joints = MINE.finder(ses), [*ses.waist, *ses.arm[side]]
    q1 = dict(MINE.qdict(ses), **{n: float(q[ses.idx[n]]) for n in joints}, **(fingers or {}))
    from rua.bodies._twohand import heldroom as HR
    mv, sc = f.picture(joints, q1, (ses.root_R, at + ses.pelvis_off(ses.h_cmd)), **(HR.carried(ses, side, MINE) if held else {}))       # held (HOST2_START_HELD): with what the hand holds
    own = [l for l, v in mv.link.items() if v[0] >= 0 and "_hand_" not in l and not _finger(l)] if arm else []
    rows = np.array([l == View.palm[side] or l.startswith(f"{side}_wrist") or l in own for l in sc.links]) | sc.is_held
    D = HR.as_move(sc, sc.pairs([[q1[n] for n in joints]])[0])[rows][:, ~sc.own]
    if not D.size or float(D.min()) >= -DEEP_M:
        return ""
    i, j = np.unravel_index(int(D.argmin()), D.shape)
    try:
        what = f.thing(sc, int(np.nonzero(~sc.own)[0][j]))
    except Exception:  # noqa: BLE001 - a name for the log only
        what = "something"
    return f"{MINE.part_name(sc.links[int(np.nonzero(rows)[0][i])])} {-1e3 * float(D.min()):.0f} mm inside {what}"


def _finger(link) -> bool:
    return any(f in link for f in ("thumb", "index", "middle", "ring", "pinky"))


def touched(ses, held=()) -> list:
    """What the robot touches now: [(link, thing)] (the same limits as ready_pose); held: the things in the hands, not counted."""
    return [(e["link"], "/".join(str(e["other"]).split("/")[-2:])) for e in ses._world_pairs() if (e["force_n"] > 0.2 or e["depth_mm"] > 0.5)
            and not any(e["other"] == ses.objects[h][1] or e["other"].startswith(ses.objects[h][1] + "/") for h in held if h in ses.objects)]


def table() -> dict:
    """near.json: hand poses this body's solutions by hand had, for parts of instruments (doors, handles, valves) and tools."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "near.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


__all__ = ["KM", "around_item", "around_cap", "around_bar", "around_tube", "postures", "at_tool", "at_part", "before_key", "take_pose", "touched", "table", "fits", "frame_of", "palm", "hands_collide"]
