"""Near starts, this body's side (12-22 "nearstart"; when and why: rua/host2/labtask/nearstart.py): where the hand is when a later stage of a verb
begins, and a posture that puts it there without touching anything.  A goal says for one hand (or both) the palm link's pose in the world and the
finger angles; postures() looks for joint angles of arm and torso, over the turns about an upright axis and the places of the wheels it is given,
with the planner's own model of the room (rua/bodies/_twohand/around.py: Moving, Scene).  Setting them and asking the simulator whether something is
touched after all is take_pose() and the caller's business."""
from __future__ import annotations

import itertools
import json
import math
import random
import os
import time

import numpy as np

from rua.bodies._twohand import around as AR, heldroom as HR
from rua.bodies._twohand.worldcontact import hands_collide

from . import around as MINE
from . import kin as KM
from . import spec as S
from .session import hand_rotation as SM_rot

GAP_ITEM_M = 0.0015        # ours: the balls that stand for a finger keep this much from the thing the hand is open around (they reach up to 2 mm over the mesh)
GAP_ROOM_M = 0.004         # ours: and this much from everything else
GAP_TIGHT_M = 0.0005       # ours: and this much where no hand pose has that (the balls reach up to 2 mm over the mesh)
OPEN_M = (0.012, 0.008, 0.005)      # ours: each side of the thing the fingers stand this far off; the smaller ones where neighbours leave no more room
BACK_M = 0.08              # near1: this much further back (the brief: 6 .. 10 cm)
PATH_N = 4                 # points looked at between near1 and near2
SEEDS_TORSO = ((None, 0.0, 0.0), (0.10, 0.28, 0.0), (0.22, 0.52, 0.7), (0.22, 0.52, -0.7), (0.05, 0.60, 0.0), (0.30, 0.10, 0.4), (0.30, 0.10, -0.4))      # (column m, lean rad, turn rad) an IK start has; None: as it stands
SPIN_DEG = 60                   # a cap is gripped where the arm can still turn it this far (closing test 12-22 18:24: 4 and 16 deg were left without this)
SEEDS_HIGH, HIGH_M = ((0.40, 0.0, 0.0), (0.42, 0.0, 0.5), (0.42, 0.0, -0.5), (0.40, 0.3, 0.6), (0.40, 0.3, -0.6)), 1.35      # and these for a goal this high over the floor
SIDES = ("left", "right")


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def upright(R):
    """The turn about the world's vertical a standing thing has (its own lean left out)."""
    return rz(math.atan2(R[1, 0], R[0, 0]))


# ------------------------------------------------------------------------------------------------ the fingers
def _pads(ses, side, fingers, shape=None) -> tuple:
    """(width between the thumb's pad and the faced finger's, their middle in the palm link's frame) at finger angles, by the URDF model."""
    q = {**ses.qdict(), **fingers}
    table = S.SHAPE_PADS.get(shape) or S.PAD_POINTS
    faced = [f for f in (S.OPPOSING.get(shape) or ("index", "middle")) if f in table]
    T, _ = ses.K.fk(q, [ses.palm[side]] + [f"{side}_hand_{table[f][0]}_link" for f in ("thumb", *faced)])
    y = np.array([1.0, 1.0 if side == "left" else -1.0, 1.0])

    def at(f):
        R, p = T[f"{side}_hand_{table[f][0]}_link"]
        return p + R @ (np.array(table[f][1]) * y)
    a, b = at("thumb"), sum(at(f) for f in faced) / len(faced)
    R, p = T[ses.palm[side]]
    return float(np.linalg.norm(a - b)), R.T @ (0.5 * (a + b) - p)


def opened(ses, side, shape, joints, by_m) -> dict:
    """The finger angles of a closed grip with the pads 2 x by_m further apart: along the shape's own way from closed to open (a shape without one: power's)."""
    base = shape if shape in S.SHAPES and S.SHAPES[shape]["closed"] is not None else "power"
    wide = S.shape_joint_q(side, base, 0.0)
    w0, _ = _pads(ses, side, joints, shape)
    best = dict(joints)
    for k in np.linspace(0.0, 1.0, 21):
        q = {n: float(v + k * (wide[n] - v)) for n, v in joints.items() if n in wide}
        best = {**joints, **q}
        if _pads(ses, side, best, shape)[0] >= w0 + 2 * by_m:
            break
    return best


# ------------------------------------------------------------------------------------------------ goals
def clear_of(ses, side, joints_by, item_in_palm, bodies, now, lifts) -> np.ndarray:
    """[lift][opening] how far (m, 0.06 = nothing that near) the hand stays from the thing it is open around, the thing standing in the palm's frame as the
    grip says, the hand `lift` higher along the thing's own axis: no arm and no room needed.  bodies: the room model's rows of the thing (cap and all)."""
    fin = MINE.finder(ses)
    b, room = fin.b, fin._room()
    R, t = (np.array(x, float) for x in room.poses())
    wrist = [n for n in b["arms"][side] if "wrist" in n][-1:]
    fj = sorted(n for n in joints_by[0] if n.startswith(f"{side}_hand_"))
    joints, q = wrist + fj, {**now, **joints_by[0]}
    lim = {**b["limits"], **{n: (-3.2, 3.2) for n in fj}}
    rows = np.nonzero(np.isin(room.body, bodies))[0]
    mv = AR.Moving(b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
    X = np.array([[q[n] for n in wrist] + [j[n] for n in fj] for j in joints_by])
    F = mv.fk(X[:1])
    palm = b["palms"][side][0]
    pp, Rp = (x[0] for x in mv.at(F, palm))
    pi, Ri = np.array(item_in_palm["p"], float), KM.quat_to_mat(item_in_palm["q"])
    links = {l: b["spheres"][l] for l in b["spheres"] if l.startswith(f"{side}_hand_") and mv.link.get(l, (-1,))[0] >= 0}
    R0, t0 = R[bodies[0]].copy(), t[bodies[0]].copy()      # the thing's own frame; its other bodies (the cap) ride on it
    out = []
    for up in lifts:
        R1, t1 = R.copy(), t.copy()
        Rn = Rp @ Ri
        pn = pp + Rp @ pi - Rn @ np.array([0.0, 0.0, up])
        for i in bodies:
            R1[i], t1[i] = Rn @ R0.T @ R[i], pn + Rn @ R0.T @ (t[i] - t0)
        pcs, mesh = AR.pieces_of(room, rows, R1, t1, np.eye(3), np.zeros(3))
        if mesh:                                           # a mesh stands where the room has it: not used for this check
            pcs = pcs or []
        if not pcs:
            out.append(np.full(len(X), 0.06))
            continue
        sc = AR.Scene(mv, links, [], pcs, [], (np.eye(3), np.zeros(3)))
        out.append(sc.pairs(X, far=0.06).min((1, 2)))
    return np.array(out)


LIFTS = (0.0, 0.006, 0.012, 0.018, 0.026, 0.035)


def around_item(ses, item_R, item_p, grips, of, yaws=18, by=OPEN_M, info=None, higher=(0.0,)) -> list:
    """The hand open around a standing item: per recorded grip the widest opening and the narrowest, each with the least lift that keeps the fingers off
    the item (a grip on a bottle's shoulder or under a cap's rim cannot open where it closes), at `yaws` turns about the item's upright axis.
    higher: and these much higher again (a flat thing on a bench: the fingertips reach below the pads)."""
    out, now = [], ses.qdict()
    room = MINE.finder(ses)._room()
    bodies = [i for p in of for i, x in enumerate(room.bodies) if x == p or x.startswith(p + "/")]
    for g in grips:
        pi, Ri = np.array(g["item_in_palm"]["p"], float), KM.quat_to_mat(g["item_in_palm"]["q"])
        F = [opened(ses, g["hand"], g["shape"], g["joints"], b) for b in by]
        D = clear_of(ses, g["hand"], F, g["item_in_palm"], bodies, now, LIFTS) if bodies else np.full((len(LIFTS), len(by)), 0.06)
        use = []
        for k in range(len(by)):
            z = next((i for i in range(len(LIFTS)) if D[i, k] >= GAP_ITEM_M), None)
            if z is not None and (z, k) not in use:
                use.append((z, k))
        if info is not None:
            info.setdefault("clear", {})[g["id"]] = [[round(float(v) * 1e3, 1) for v in r] for r in D]
        for (z, k), more in itertools.product((use[:1] + use[-1:]) if len(use) > 1 else use, higher):
            for a in np.arange(yaws) * 2 * math.pi / yaws:
                Rw, up = upright(item_R) @ rz(a) @ Ri.T, LIFTS[z] + more
                pw = item_p + np.array([0.0, 0.0, up]) - Rw @ pi
                out.append({"id": g["id"], "open_mm": round(by[k] * 1e3), "lift_mm": round(up * 1e3, 1), "turn": round(math.degrees(a)),
                            "hands": {g["hand"]: {"R": Rw, "p": pw, "shape": g["shape"], "fingers": F[k]}}})
    return out


# A cap between the fingers from above, as the hands-on solutions had it (dev_caps/runs: 91, 13, 7, 113): shape, the hand's pitch and roll (right
# hand; left: roll turned round), the pads' middle at the cap's middle; the caps' widths it is for (m)
CAP_GRIPS = ({"id": "cap_pinch", "shape": "pinch", "pitch": 18.4, "roll": 0.0, "width": (0.026, 0.080)}, {"id": "cap_nip", "shape": "nip", "pitch": 21.1, "roll": 10.7, "width": (0.008, 0.032)})
# Held starts (rua/host2/labtask/heldstart.py): grips that are closed before the verb begins.  A GL45 cap was turned off all 450 deg by one hand with the palm to its side, the
# grip point 10 mm above the cap's middle, and on again pinched from above.  up: the pads' middle above the cap's middle (m)
CAP_HELD = {"uncap": ({"id": "cap_side_power", "shape": "power", "pitch": 0.0, "roll": 90.0, "width": (0.040, 0.080), "up": 0.010, "steeper": (0.0,)},) + CAP_GRIPS,
            "recap": ({"id": "cap_top_pinch", "shape": "pinch", "pitch": 0.0, "roll": 0.0, "width": (0.026, 0.080)},) + CAP_GRIPS}
# a 2 ml vial needs both hands: one round the glass (pads this far above its base), the other round the cap, turned against each other
CAP_TWO = {"id": "cap_nip_glass", "width": (0.008, 0.014), "cap": (-15.8, 18.9, 21.2), "glass": (43.2, 13.4, -48.7), "glass_up_m": 0.016}


# Something thin between two fingertips is held firmly when they are asked for an opening this much narrower than it (12-22 caps: 9.5 mm on the 11.8 mm vial and its cap;
# closed "until they stop" the grip was near 1 N and did not last, closed to 5.5 mm the 0.24 g cap tipped over)
NIP_THIN_M, NIP_BY_M = 0.014, 0.0023
LOW_THIN = (0.0023, 0.003, 0.004, 0.0015)   # and a thin cap that lies is only 6 mm high: the pads' middle this far over its middle (by hand 2.3 mm; lower the fingertips scrape the bench), m


# A small cap put on by both hands (rua/host2/labtask/heldpair.py says what for): one holds the glass from the side, the other screws from above.  All numbers are those with
# which an earlier check closed such vials by hand (evidence/k156_series.out, start2_*.json).  Points are the vial's foot in the action frame; hold_up, take_up:
# where the glass is taken, as shares of the height at which the cap sits (30 and 52 of 67 mm); aim_m: the opening for which the hand's place at a cap or from above was found;
# .._by: the tips asked for so much wider / narrower than what is between them; yaws in the order tried, deg.  shown: closed whole by hand with it.
CAP_PAIR = ({"id": "cap_nip_glass_held", "width": (0.015, 0.025), "shown": True, "turner": "right", "holder": "left", "lean_deg": 20.0, "stand": (0.494, -0.160), "before": (0.450, -0.140, 1.112),
             "wait": (-0.10, -0.12, 0.12), "aside": (0.35, 0.20, 1.10), "aside_up": (0.22, 0.32, 1.22), "hold_up": 0.45, "take_up": 0.78, "hold_yaw": -90.0, "hold_al": -165.0, "open_m": 0.0395, "backs": (0.09, 0.08, 0.07), "mid": 0.82,
             "take_yaw": (20.0, 0.0, 40.0), "cap_yaw": (-20.0, 0.0, 20.0), "cap_yaw_low": (40.0, 60.0, 80.0, -40.0, -60.0), "wait_yaw": (0.0, 20.0, 40.0), "screw_yaw": -15.0, "wind_deg": 66.0, "aim_m": 0.0118, "cap_up": 0.0074, "fwd_m": 0.001,
             "wide_by": 0.0111, "loose_by": 0.0069, "light_by": 0.0035, "firm_by": 0.0093, "hold_by": 0.0100},)


def nip_open(width) -> float:
    """The value with which hand(shape="nip") asks for this opening (m); -1 (until the fingers stop) under what the shape can close to."""
    top = S.SHAPES["nip"]["aperture"][0][1]
    return -1.0 if width <= 0.0005 else round(max(-1.0, min(1.0, 2.0 * width / top - 1.0)), 4)


def level_dir(ses, yaw_deg):
    """The level direction a hand with this yaw points to, world."""
    return ses.RA @ rz(math.radians(yaw_deg))[:, 0]


def nip_at(ses, side, point, yaw_deg, al_deg=0.0, width=0.0118, back=0.0) -> tuple:
    """(R, p) of the hand frame (what a move places, world) that puts the middle between the two tips of a nip at `point` (world), the tips `width` apart and level with each other:
    the fingers toward yaw_deg, rolled by al_deg about the line they point along (0: from above; -165: a left hand from the side, its palm nearly up), `back` metres back along them."""
    fj = S.shape_joint_q(side, "nip", S.aperture_to_t("nip", width))
    T, _ = ses.K.fk({**ses.qdict(), **fj}, [ses.palm[side]] + [f"{side}_hand_{S.NIP_POINTS[f][0]}_link" for f in ("thumb", "index")])
    y, M, (R0, p0) = np.array([1.0, 1.0 if side == "left" else -1.0, 1.0]), ses.M[side], T[ses.palm[side]]
    a, b = (M @ R0.T @ (T[f"{side}_hand_{S.NIP_POINTS[f][0]}_link"][1] + T[f"{side}_hand_{S.NIP_POINTS[f][0]}_link"][0] @ (np.array(S.NIP_POINTS[f][1]) * y) - p0) for f in ("thumb", "index"))
    level = math.degrees(math.atan2(b[2] - a[2], b[0] - a[0]))                      # the pitch with which one tip is as high as the other
    R = ses.RA @ SM_rot(yaw_deg, 0.0, al_deg) @ SM_rot(0.0, level, 0.0)
    return R, np.asarray(point, float) - R @ (0.5 * (a + b)) - R[:, 0] * back + R @ M @ np.asarray(ses.grasp_local, float)


TUBE_UP_M, TUBE_OPEN_M = 0.036, (0.030, 0.022)      # a tube end of a gas line: gripped this far from its nut's face (d90), the tips this far apart round it


def around_tube(ses, p, axis, width, name, free=("right", "left"), yaws=(0, 15, -15, 30, -30, 45, -45)) -> list:
    """the fingertips of an open nip on both sides of a thin tube end, as a hand did it from the front, the palm down.  p: the middle of its nut's face,
    axis: from there to its free end (world).  Standing: the fingers toward each yaw; seated in a port: the same hand turned with the tube.  The closing meets the tube where the
    closed tips are (nip_at with the tube's own width), not where the open ones have their middle."""
    z, a = np.array([0.0, 0.0, 1.0]), np.asarray(axis, float) / np.linalg.norm(axis)
    v, c, out = np.cross(z, a), float(z @ a), []
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    D = np.eye(3) + K + K @ K / (1.0 + c) if c > -0.999 else np.diag([1.0, -1.0, -1.0])
    for s, w in itertools.product(free, TUBE_OPEN_M):
        fingers = S.shape_joint_q(s, "nip", S.aperture_to_t("nip", w))
        for y in yaws if s == "right" else [-y for y in yaws]:
            R0, p0 = nip_at(ses, s, TUBE_UP_M * z, y, 0.0, width)
            Rh, ph = D @ R0, np.asarray(p, float) + D @ p0
            Rp = Rh @ ses.M[s]
            out.append({"id": f"{name} {s}", "turn": y, "turn_no": 0, "tube": name, "back": [("the way it came", -Rh[:, 0])],
                        "hands": {s: {"R": Rp, "p": ph - Rp @ np.asarray(ses.grasp_local, float), "shape": "nip", "fingers": fingers}}})
    return out


def nip_value(width) -> float:
    """What closes a nip on something this wide (hand(.., value)): -1 = until the fingers stop."""
    return -1.0 if width > NIP_THIN_M else round(2.0 * (width - NIP_BY_M) / S.SHAPES["nip"]["aperture"][0][1] - 1.0, 4)


def _in_palm(ses, side, shape, width, R_palm, up) -> tuple:
    """(closed finger angles, pose in the palm frame of an upright thing whose axis runs through the pads' middle `up` above its origin)."""
    fj = S.shape_joint_q(side, shape, S.aperture_to_t(shape, width))
    _w, mid = _pads(ses, side, fj, shape)
    return fj, {"p": mid - R_palm.T @ np.array([0.0, 0.0, up]), "q": KM.mat_to_quat(R_palm.T)}


def size_of(ses, path) -> tuple:
    """(width across, middle height) of a thing in its own frame, by its colliders."""
    room = MINE.finder(ses)._room()
    i = [k for k, x in enumerate(room.bodies) if x == path or x.startswith(path + "/")]
    rows = np.nonzero(np.isin(room.body, i))[0]
    lo, hi = (room.centre[rows] - room.half[rows]).min(0), (room.centre[rows] + room.half[rows]).max(0)
    return float(max(hi[0] - lo[0], hi[1] - lo[1])), float(0.5 * (lo[2] + hi[2]))


def around_cap(ses, cap_R, cap_p, of, free=SIDES, glass=None, lies=False, info=None, known=CAP_GRIPS) -> list:
    """The hand open round a cap, on its bottle or where it lies (of: the cap's prim path, then what it sits on).  glass: (R, p) of a small vial the cap is on.
    known: the grips tried, the ones named first are looked at first (turn_no)."""
    width, zc = size_of(ses, of[0])
    grips, nth = [], {}
    for i, c in enumerate(known):
        if not c["width"][0] <= width <= c["width"][1]:
            continue
        for s, more in itertools.product(free, c.get("steeper", (0.0, 14.0))):                      # as by hand, and steeper (into a hood, past a neighbour)
            R0 = SM_rot(0.0, c["pitch"] + more, c["roll"] if s == "right" else -c["roll"]) @ ses.M[s]
            fj, pose = _in_palm(ses, s, c["shape"], width, R0, zc + c.get("up", 0.0))
            grips.append({"id": f"{c['id']}_{s}{'_steep' if more else ''}", "hand": s, "shape": c["shape"], "joints": fj, "item_in_palm": pose})
            nth[grips[-1]["id"]] = i if known is not CAP_GRIPS else 0
    if info is not None:
        info["cap_mm"] = [round(width * 1e3, 1), round(zc * 1e3, 1)]
    one = around_item(ses, cap_R, cap_p, grips, of, yaws=12, info=info, higher=((0.007, 0.013) if known is CAP_GRIPS else LOW_THIN if width <= NIP_THIN_M else (0.002, 0.007, 0.012, 0.017)) if lies else (0.0,))
    if lies and known is not CAP_GRIPS:                    # it is to be closed round it: as low as the bench lets the fingertips
        one = [dict(g, extra=50.0 * 1e-3 * (g["lift_mm"] if width > NIP_THIN_M else 8.0 * abs(g["lift_mm"] - 2.3))) for g in one]
    one = [dict(g, turn_no=nth[g["id"]]) for g in one]
    for h in (h for g in one for h in g["hands"].values() if h["shape"] == "nip"):
        h["close"] = nip_value(width)
    if not lies:                                           # it is to be turned: the arm needs room for that from here
        one = [dict(g, spin=(next(iter(g["hands"])), np.array(cap_p, float))) for g in one]
    if glass is None or not CAP_TWO["width"][0] <= width <= CAP_TWO["width"][1] or len(free) < 2:
        return one
    out, now, room = [], ses.qdict(), MINE.finder(ses)._room()
    bodies = [i for p in of for i, x in enumerate(room.bodies) if x == p or x.startswith(p + "/")]
    for s in free:                                         # s turns the cap, the other holds the glass
        o, m = "left" if s == "right" else "right", 1.0 if s == "right" else -1.0
        part = {}
        for side, (y, pt, r), up, base, name in ((s, CAP_TWO["cap"], zc, cap_p, "cap"), (o, CAP_TWO["glass"], CAP_TWO["glass_up_m"], glass[1], "glass")):
            R0 = SM_rot(m * y, pt, m * r) @ ses.M[side]
            fj, pose = _in_palm(ses, side, "nip", width, R0, up)
            F = [opened(ses, side, "nip", fj, b) for b in OPEN_M]
            order = bodies if name == "cap" else bodies[::-1]
            D = clear_of(ses, side, F, pose, order, now, (0.0, 0.003, 0.006))
            k = next(((z, i) for i in range(len(F)) for z in range(3) if D[z, i] >= GAP_ITEM_M), None)
            if info is not None:
                info.setdefault("clear", {})[f"{name} {side}"] = [[round(float(v) * 1e3, 1) for v in r_] for r_ in D]
            if k is None:
                break
            part[side] = (R0, pose, F[k[1]], base, (0.0, 0.003, 0.006)[k[0]])
        if len(part) < 2:
            continue
        for a in np.arange(24) * 2 * math.pi / 24:
            hands = {}
            for side, (R0, pose, f, base, up) in part.items():
                Rw = rz(a) @ R0
                hands[side] = {"R": Rw, "p": base + np.array([0.0, 0.0, up]) - Rw @ pose["p"], "shape": "nip", "fingers": f, "close": nip_value(width)}
            out.append({"id": f"{CAP_TWO['id']}_{s}", "open_mm": None, "turn": round(math.degrees(a)), "hands": hands, "spin": (s, np.array(cap_p, float))})
    return out + [dict(g, turn_no=1 + g["turn_no"]) for g in one] if out else one


def before_key(ses, c, n, free=SIDES, off_m=0.03, turns=12) -> list:
    """A straight index finger off_m before a key's face (centre c, outward normal n, world), along the push, at `turns` turns about it (session.py _do_press)."""
    out, n = [], np.asarray(n, float) / np.linalg.norm(n)
    for s in free:
        f = {f"{s}_hand_{j}_joint": v * g for j, v, g in zip(S.FINGER_ORDER, S.SHAPES["point"]["open"], S.CURL_SIGN[s])}
        tip = np.array([S.FINGERTIP_X_M, 0.0016 * (1.0 if s == "left" else -1.0), S.FINGER_Z_M])
        z = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y = np.cross(z, -n)
        y /= np.linalg.norm(y)
        R0 = np.stack([-n, y, np.cross(-n, y)], 1)
        for a in np.arange(turns) * 2 * math.pi / turns:
            R = KM.rot_axis(-n, a) @ R0
            out.append({"id": f"index_{s}", "turn": round(math.degrees(a)), "back": [("off the key", n)], "hands": {s: {"R": R, "p": np.asarray(c, float) + off_m * n - R @ tip, "shape": "point", "fingers": f}}})
    return out


def at_part(ses, e, frame) -> list:
    """The hand as a near.json entry has it; frame: (R, origin) of the action frame in the world with the wheels at the entry's base."""
    RA, o = frame
    s, y = e["hand"], 1.0 if e["hand"] == "left" else -1.0
    R = RA @ SM_rot(*e["ypr"]) @ ses.M[s]
    if e.get("fingers"):
        f, shape, local = dict(e["fingers"]), "custom", np.array(ses.grasp_local, float)
    elif e.get("tip"):
        c = list(S.SHAPES["point"]["open"])
        c = [-c[0], c[1], c[2], c[5], c[6], c[3], c[4]] if e["tip"] == "middle" else c
        f, shape = {f"{s}_hand_{j}_joint": v * g for j, v, g in zip(S.FINGER_ORDER, c, S.CURL_SIGN[s])}, "custom" if e["tip"] == "middle" else "point"
        local = np.array([S.FINGERTIP_X_M, 0.0016 * y, S.FINGER_Z_M if e["tip"] == "index" else -S.FINGER_Z_M])
    else:
        f, shape, local = S.shape_joint_q(s, e["shape"], e.get("value", 0.0)), e["shape"], np.array(ses.grasp_local, float)
    b, w = (RA @ (np.array(v, float) / np.linalg.norm(v)) for v in (e["back"], e.get("way") or e["back"]))
    return [{"id": f"{e['unit']} {e['to']}", "turn": 0, "turn_no": i, "back": [("the way it came", w)], "hands": {s: {"R": R, "p": o + RA @ np.array(e["xyz"], float) + d * b - R @ local, "shape": shape, "fingers": f}},
             "off_mm": round(d * 1e3)} for i, d in enumerate(e["search_m"])]


OPEN_LESS = 0.2           # the same grip with the fingers less wide open: at a crowded stand the open thumb met the pipette beside it (lab 4: none free as recorded, 12 so)


def at_tool(ses, grips, R, p, turns=(0, 12, -12, 25, -25, 6, -6, 18, -18, 35, -35)) -> list:
    """The hand open round a tool in its stand (R, p: the tool's pose, world), as by hand, and turned a little about the tool's own upright axis."""
    out = []
    for g, less in [(g, d) for g in grips for d in ((0.0,) if g.get("turns") else (0.0, OPEN_LESS))]:
        e, s, one = dict(g, unit=g["id"], to="taken", search_m=(0.0, 0.005), value=g["value"] + less), g["hand"], None
        for t in g.get("turns") or turns:                          # (a flat blade between two fingertips has one way round)
            for k in at_part(ses, e, (np.asarray(R, float) @ rz(math.radians(t)), np.asarray(p, float))):
                one = k["hands"][s]["fingers"] if one is None else one
                k["hands"][s]["fingers"] = one                       # one and the same fingers for all turns: they are then looked at together
                out.append(dict(k, id=g["id"], turn=t, turn_no=0, tool=g, **({"extra": 0.4} if less else {})))
    return out


# A bar on a door from outside: the palm to the leaf, the fingers across the bar, thumb and fingers past it on both sides (12-22: a gas cabinet's bar pinched like this
# took the leaf along, 10.3 deg for 10 of the hand).  deeper: the pads' middle this far behind the bar's middle, toward the leaf (m)
BAR = {"shape": "pinch", "width": (0.006, 0.045), "by": (0.030, 0.022, 0.014), "deeper": (0.0, -0.004, 0.004, -0.008), "turn_deg": 15}


def around_bar(ses, c, along, n, half, free=SIDES, swing=None) -> list:
    """The hand open round a bar (middle c, long axis `along`, outward normal n of the leaf it is on, world; half: its half sizes along `along`, across, along n).
    swing: (a point on the leaf's upright hinge, +1 / -1 = the way it opens seen from above): only postures from which the arm can follow the leaf for BAR["turn_deg"]."""
    out, n, along = [], np.asarray(n, float) / np.linalg.norm(n), np.asarray(along, float) / np.linalg.norm(along)
    width = 2.0 * float(half[1])
    if not BAR["width"][0] <= width <= BAR["width"][1]:
        return out
    across = np.cross(along, n)
    for s in free:
        fj = S.shape_joint_q(s, BAR["shape"], S.aperture_to_t(BAR["shape"], width))
        _w, mid = _pads(ses, s, fj, BAR["shape"])
        for f in (across, -across):
            Rp = np.stack([f, np.cross(n, f), n], 1) @ ses.M[s]
            for by in BAR["by"]:
                F = opened(ses, s, BAR["shape"], fj, by)
                for deep, off in itertools.product(BAR["deeper"], (0.0, 0.04, -0.04, 0.08, -0.08)):
                    if abs(off) > half[0] - 0.03:
                        continue
                    out.append({"id": f"bar_{s}", "turn": round(math.degrees(math.atan2(f[1], f[0]))), "open_mm": round(by * 1e3), "off_mm": round(off * 1e3), "deep_mm": round(deep * 1e3), "back": [("off the leaf", n)],
                                **({} if swing is None else {"spin": (s, np.asarray(swing[0], float), swing[1], BAR["turn_deg"])}),
                                "hands": {s: {"R": Rp, "p": np.asarray(c, float) + off * along - deep * n - Rp @ mid, "shape": BAR["shape"], "fingers": F}}})
    return out


def ways_back(goal) -> list:
    """The directions a hand can have come from: up, back along itself (the palm link's x), half of each."""
    if goal.get("back"):
        return goal["back"]
    R = next(iter(goal["hands"].values()))["R"]
    x = -R[:, 0]
    up = np.array([0.0, 0.0, 1.0])
    if len(goal["hands"]) > 1:
        return [("up", up)]
    d = [("up", up), ("back", x), ("up and back", up + x)]
    return [(n, v / np.linalg.norm(v)) for n, v in d if np.linalg.norm(v) > 0.3]


# ------------------------------------------------------------------------------------------------ postures
class _Look:
    """The planner's picture for one set of finger angles and one place of the wheels, the thing the hand is open around told apart."""

    def __init__(self, ses, fin, joints, q, root, of, held=None):
        self.mv, self.sc = fin.picture(joints, q, root, **(held or {}))          # held: the thing in the hand goes along (heldroom.carried)
        room = self.sc.room
        own = [i for i, x in enumerate(room.bodies) if any(x == p or x.startswith(p + "/") for p in of)]
        self.item = np.isin(self.sc.of_body, own) if own else np.zeros(len(self.sc.ids), bool)
        self.fin = fin

    def gaps(self, X):
        """(gap to the thing, gap to everything else, what that is) of joint rows X (m, 0.06 = nothing that near)."""
        D = HR.only_inside(self.sc, self.sc.pairs(np.asarray(X, float), far=0.06))
        D = np.where(self.sc.own[None, None, :], 0.06, D)
        a = D[:, :, self.item].min((1, 2)) if self.item.any() else np.full(len(D), 0.06)
        o = np.where(self.item[None, None, :], 0.06, D)
        k = o.reshape(len(o), -1).argmin(1)
        l, t = np.unravel_index(k, o.shape[1:])
        return a, o.reshape(len(o), -1)[np.arange(len(o)), k], [(self.sc.links[i], int(j)) for i, j in zip(l, t)]

    def what(self, pair):
        try:
            return f"{pair[0].replace('_link', '')} - {self.fin.thing(self.sc, pair[1])}"
        except Exception:  # noqa: BLE001 - a name for the log only
            return pair[0]


def _self_gap(ses, q, sides) -> float:
    """The nearest an arm (forearm to fingertips) comes to the trunk, the head and the other arm (m); the simulator collides these only with HOST2_HANDS_COLLIDE."""
    sp = MINE.finder(ses).b["spheres"]
    T, _ = ses.K.fk(q)
    def balls(names):
        rows = [np.concatenate([sp[n][:, :3] @ T[n][0].T + T[n][1], sp[n][:, 3:]], 1) for n in names if n in sp and n in T]
        return np.concatenate(rows)
    best = 1.0
    for s in sides:
        o = "right" if s == "left" else "left"
        arm = balls([n for n in sp if n.startswith(f"{s}_") and ("hand" in n or "wrist" in n or "elbow" in n)])
        rest = balls(["torso_link", "head_link", "logo_link", "LZ_ot_Link", "Pitching_Link"] + [n for n in sp if n.startswith(f"{o}_") and ("hand" in n or "wrist" in n or "elbow" in n)])
        d = np.linalg.norm(arm[:, None, :3] - rest[None, :, :3], axis=2) - arm[:, None, 3] - rest[None, :, 3]
        best = min(best, float(d.min()))
    return best


def parts_of(goals, most=130) -> list:
    """Many goals (a lying cap: 384) in mixed parts, the same ones on every simulator: each part is looked at from all places of the wheels before the next.
    12-22: all of them from the first place alone took the whole time on a crowded machine, and the verb began far for want of the second."""
    k = -(-len(goals) // most)
    if k <= 1:
        return [goals]
    mixed = random.Random(len(goals)).sample(list(goals), len(goals))
    return [mixed[i::k] for i in range(k)]


HAND_SLACK_M = 0.001       # the joints bring the hand to its goal within 0.8 mm: the hand alone is asked for this much less


def hand_alone(ses, goals, root, of, gap_m, info=None) -> list:
    """The goals at which the hand itself (palm, fingers, the last wrist link) has the room it needs.  What stands round a cap stands there from every place of the wheels, so
    this is asked once, before the arm is solved for each place (12-23: every "no free posture" of a recap was a search that ran out of time over poses with the hand in the neighbour)."""
    fin, now, bad, why = MINE.finder(ses), ses.qdict(), set(), {}
    groups = {}
    for k, g in enumerate(goals):
        for s in g["hands"]:
            groups.setdefault((s, id(g["hands"][s]["fingers"])), []).append(k)
    for (s, _f), ks in groups.items():
        joints = list(fin.b["torso"]) + list(fin.b["arms"][s])
        look = _Look(ses, fin, joints, dict(now, **goals[ks[0]]["hands"][s]["fingers"]), (root[1], root[2]), of)
        frame, Rl, pl = look.mv.link[fin.b["palms"][s][0]][:3]
        want = np.where(look.item, GAP_ITEM_M, gap_m) - HAND_SLACK_M
        req = look.sc.req(np.tile(np.where(look.sc.own, -1.0, want), (len(look.sc.links), 1)))
        turns = {}
        for k in ks:
            R = root[1].T @ goals[k]["hands"][s]["R"] @ Rl.T
            turns.setdefault(np.round(R, 5).tobytes(), (R, []))[1].append(k)
        for R, kk in turns.values():
            v = look.sc.clear_at(frame, R, np.array([root[1].T @ (goals[k]["hands"][s]["p"] - root[2]) - R @ pl for k in kk]), req)
            bad |= {k for k, x in zip(kk, v) if x < 0.0}
            for k, x in zip(kk, v):
                why[goals[k].get("id")] = max(why.get(goals[k].get("id"), -99.0), round(1e3 * float(x), 1))
    if info is not None:
        info["hand_fits"] = info.get("hand_fits", 0) + len(goals) - len(bad)
        info["hand_best_mm"] = why
    return [g for k, g in enumerate(goals) if k not in bad]


def postures(ses, goals, roots, of=(), keep=6, limit_s=25.0, info=None, back_m=BACK_M, other=("as it is", "tucked"), way_out=True, gap_m=GAP_ROOM_M) -> list:
    """Free postures for the goals, best first: [{goal, root, q2, q1 (joint angles by name, near2 and near1), back, gap_mm, ...}].
    roots: [(label, R, p)] places of the wheels in the world, in the order they are wanted (the first that serves is taken); of: prim paths of
    the thing the hand is open around."""
    t0, info = time.time(), {} if info is None else info
    fin = MINE.finder(ses)
    info["goals"], info["free"] = info.get("goals", 0) + len(goals), 0
    for k in ("ik", "roots"):
        info.setdefault(k, 0)
    info.setdefault("near", {})
    now, out, info["out_of_time"] = ses.qdict(), [], False
    asked, tight = gap_m, min(gap_m, GAP_TIGHT_M)                         # in a narrow place: less air, as beside a handle; the simulator says whether the hand touches (12-23: std_zn_1000's cap missed 4 mm by 0.7)
    goals = hand_alone(ses, goals, roots[0], of, tight, info) if roots else []
    if goals and gap_m > tight and not hand_alone(ses, goals, roots[0], of, gap_m):
        gap_m = tight                                       # the hand itself has no more anywhere: no use looking on for a place with more
    for part, root in itertools.product(parts_of(goals), roots):
        if time.time() - t0 > limit_s:
            info["out_of_time"] = True
            break
        info["roots"] += 1
        groups = {}
        for g in part:
            groups.setdefault((tuple(sorted(g["hands"])), tuple(id(g["hands"][s]["fingers"]) for s in sorted(g["hands"]))), []).append(g)
        for (sides, _f), gs in groups.items():
            out += _at_root(ses, fin, now, sides, gs, root, of, back_m, other, info, way_out, gap_m, tight)
        if sum(c["air_m"] >= gap_m for c in out) >= keep:
            break
    if any(c["air_m"] >= gap_m for c in out):               # the tight ones serve only where no other is
        out = [c for c in out if c["air_m"] >= gap_m]
    if out and out[0]["air_m"] < asked:
        info["gap_m"] = tight
    out.sort(key=lambda c: c["cost"])
    info.update(free=len(out), s=round(time.time() - t0, 2))
    return out


def _at_root(ses, fin, now, sides, gs, root, of, back_m, other, info, way_out, gap_m, tight=None) -> list:
    """The free postures for goals that share the hands and the finger angles, from one place of the wheels: those with gap_m of air, else those with `tight`."""
    b, lim = fin.b, fin.b["limits"]
    joints = list(b["torso"]) + [n for s in sides for n in b["arms"][s]]
    q = dict(now)
    for s in sides:
        q.update(gs[0]["hands"][s]["fingers"])
    tgt = [(np.array([root[1].T @ (g["hands"][s]["p"] - root[2]) for g in gs]), np.array([root[1].T @ g["hands"][s]["R"] for g in gs])) for s in sides]
    near = np.ones(len(gs), bool)                          # out of an arm's reach from this place: not worth solving
    for P, _R in tgt:
        near &= (np.hypot(P[:, 0], P[:, 1]) < 1.15) & (P[:, 0] > 0.0)
    gs, tgt = [g for g, k in zip(gs, near) if k], [(P[near], R[near]) for P, R in tgt]
    if not gs:
        return []
    mv = AR.Moving(b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
    cost = [b["cost"].get(n, 1.0) for n in joints]
    seeds, arm_seeds = [], [{}] + list(b["seeds"][:3])
    high = float(np.min([P[:, 2].max() for P, _R in tgt])) > HIGH_M
    for i, (h, lean, turn) in enumerate(SEEDS_TORSO + (SEEDS_HIGH if high else ())):
        for a in (arm_seeds if i == 0 else arm_seeds[1:3]):
            x = {n: q[n] for n in joints}
            x.update({n: v for n, v in a.items() if n in x})
            if h is not None:
                x.update({n: h / 2 for n in S.COLUMN_JOINTS})
                x[S.WAIST_PITCH_JOINT], x[S.WAIST_YAW_JOINT] = lean, turn
            seeds.append([x[n] for n in joints])
    k = len(seeds)
    X0 = np.repeat(np.array(seeds)[None], len(gs), 0).reshape(-1, len(joints))
    hands = [(b["palms"][s][0], (0.0, 0.0, 0.0)) for s in sides]
    big = [(np.repeat(P, k, 0), np.repeat(R, k, 0)) for P, R in tgt]
    t0 = time.time()
    X, ok = mv.solve(X0, hands, big, cost, iters=45, null=0.03)      # each start keeps to its own trunk posture as far as the goal lets it
    info["ik"] += int(ok.sum())
    info["ik_s"] = round(info.get("ik_s", 0.0) + time.time() - t0, 2)
    rows = [(gs, i // k, sides, joints, q, X[i], [(P[i], R[i]) for P, R in big], hands, mv, cost) for i in np.nonzero(ok)[0]]
    if not rows:
        return []
    best = {}
    for r in sorted(rows, key=lambda r: _effort(r[5], joints)):
        if sum(np.abs(r[5] - x[5]).max() > 0.15 for x in best.setdefault(r[1], [])) == len(best[r[1]]) < 3:       # the three easiest, different ones of each goal
            best[r[1]].append(r)
    rows = sorted((r for v in best.values() for r in v), key=lambda r: _effort(r[5], joints))[:120]
    spare = []
    for how in other:
        rest, qq = [s for s in SIDES if s not in sides], dict(q)
        if how == "tucked":
            if not rest:
                continue
            qq.update({n: v for s in rest for n, v in zip(b["arms"][s], S.TUCKED_ARM_RAD[s])})
        t0 = time.time()
        look = _Look(ses, fin, joints, qq, (root[1], root[2]), of)
        info["look_s"] = round(info.get("look_s", 0.0) + time.time() - t0, 2)
        a, o, what = look.gaps(np.array([r[5] for r in rows]))
        info["gaps_s"] = round(info.get("gaps_s", 0.0) + time.time() - t0, 2)
        for air in ((gap_m,) if tight in (None, gap_m) else (gap_m, tight)):
            good = np.nonzero((a >= GAP_ITEM_M) & (o >= air))[0]
            if len(good):
                got = _with_way_out(ses, look, [rows[i] for i in good], a[good], o[good], joints, qq, root, how, back_m, info, way_out, gap_m=air)
                if got and air == gap_m:
                    return [dict(c, air_m=air) for c in got]
                spare = spare or [dict(c, air_m=air) for c in got]
        if not len(good):
            i = int(np.argmax(np.minimum(a - GAP_ITEM_M, o - gap_m)))
            info["near"][f"{root[0]} {how} {rows[i][0][rows[i][1]]['id']}" + (f" +{rows[i][0][rows[i][1]]['off_mm']}" if "off_mm" in rows[i][0][rows[i][1]] else "")] = [round(float(a[i]) * 1e3, 1), round(float(o[i]) * 1e3, 1), look.what(what[i]), rows[i][0][rows[i][1]]["turn"]]
    return spare


def _effort(x, joints) -> float:
    """How far a posture is from an easy one: lean, turn and column of the trunk, the arm's bend at the joints' ends."""
    q = dict(zip(joints, x))
    return 1.6 * abs(q.get(S.WAIST_PITCH_JOINT, 0.0)) + 0.8 * abs(q.get(S.WAIST_YAW_JOINT, 0.0)) + 0.5 * abs(sum(q.get(n, 0.0) for n in S.COLUMN_JOINTS)) \
        + 0.12 * float(np.sum(np.abs([v for n, v in q.items() if "wrist" in n or "shoulder_roll" in n or "shoulder_yaw" in n])))


def _with_way_out(ses, look, rows, a, o, joints, q, root, how, back_m, info, way_out=True, most=24, enough=8, gap_m=GAP_ROOM_M) -> list:
    """Of the free postures those that also have a free straight way back (near1 at its end), balance and stay off the body itself.
    A cap that is to be turned (goal "spin"): only postures from which the arm alone can turn the hand SPIN_DEG about the cap's axis."""
    out = []
    room = _turn_room(rows, root)
    if room is not None:
        info["turn_room_deg"] = max(int(room.max()), info.get("turn_room_deg", 0))
        keep = np.nonzero(room >= (rows[0][0][rows[0][1]]["spin"][3:] or (SPIN_DEG,))[0])[0]
        rows, a, o, room = [rows[i] for i in keep], a[keep], o[keep], room[keep]
        if not len(keep):
            return out
    score = np.array([_effort(r[5], joints) - 25.0 * min(0.012, oo) - 15.0 * min(0.006, aa) for r, aa, oo in zip(rows, a, o)])
    if room is not None:
        score = score - 0.3 * np.minimum(room, 120) / 60.0
    score = score + np.array([r[0][r[1]].get("extra", 0.0) for r in rows])
    order = np.argsort(score)[:most]
    left = [(i, d) for i in order for d in ways_back(rows[i][0][rows[i][1]])]
    if not left:
        return out
    mv, hands, cost = rows[0][8], rows[0][7], rows[0][9]
    X = np.array([rows[i][5] for i, _d in left])
    D = np.array([root[1].T @ d[1] for _i, d in left])
    ok, gap = np.ones(len(left), bool), np.array([o[i] for i, _d in left])
    P = [np.array([rows[i][6][h][0] for i, _d in left]) for h in range(len(hands))]
    R = [np.array([rows[i][6][h][1] for i, _d in left]) for h in range(len(hands))]
    for k in range(1, PATH_N + 1):
        live = np.nonzero(ok)[0]
        if not len(live):
            break
        Y, s = look.mv.solve(X[live], hands, [(p[live] + D[live] * back_m * k / PATH_N, r[live]) for p, r in zip(P, R)], cost, iters=25)
        jump = np.abs(Y - X[live]).max(1) < 0.6
        aa, oo, _w = look.gaps(Y)
        fine = s & jump & (aa >= 0.0) & (oo >= gap_m - 0.001)
        gap[live] = np.minimum(gap[live], oo)
        X[live[fine]] = Y[fine]
        ok[live[~fine]] = False
    info["way_out"] = info.get("way_out", 0) + int(ok.sum())
    if not way_out and not ok.any():                       # a place the hand can only leave by moving the thing (behind a handle): near2 alone
        ok[:] = True
        X = np.array([rows[i][5] for i, _d in left])
    seen = set()
    for j in np.nonzero(ok)[0]:
        i, d = left[j]
        if len(out) >= enough:
            break
        if i in seen:                                      # one way out per posture: the first that is free (up before back)
            continue
        seen.add(i)
        g = rows[i][0][rows[i][1]]
        q2, q1 = {**q, **dict(zip(joints, rows[i][5]))}, {**q, **dict(zip(joints, X[j]))}
        m = min(ses.model_margin(q2, loads=False), ses.model_margin(q1, loads=False))
        sg = min(_self_gap(ses, q2, rows[i][2]), _self_gap(ses, q1, rows[i][2]))
        if m < S.BALANCE_MARGIN_M or sg < (-0.007 if len(rows[i][2]) > 1 and not hands_collide(S.HANDS_COLLIDE) else 0.0):          # two hands at one small vial stand close (round models of the links); an earlier check: not when they are solid for each other
            info["body"] = info.get("body", 0) + 1
            info["body_mm"] = max(info.get("body_mm", (-99, -99)), (round(sg * 1e3, 1), round(m * 1e3)))
            continue
        moved = {n: float(v) for n, v in q2.items() if n in joints or n in g_fingers(g) or how == "tucked"}
        out.append({"goal": g, "root": root, "other": how, "back": d[0], "q2": {n: float(v) for n, v in q2.items()}, "q1": {n: float(v) for n, v in q1.items()},
                    "names": sorted(moved), "gap_mm": round(float(gap[j]) * 1e3, 1), "item_gap_mm": round(float(a[i]) * 1e3, 1), "margin_mm": round(m * 1e3), "self_mm": round(sg * 1e3),
                    **({"turn_room_deg": int(room[i])} if room is not None else {}),
                    "cost": round(float(score[i]), 3)})
    return out


def _turn_room(rows, root):
    """How far (deg, counter-clockwise from above, in steps of 15) the arm alone can turn each posture's hand about its cap's axis (a bar's hand about the leaf's hinge, the way
    it opens); None: nothing to turn."""
    spin = [r[0][r[1]].get("spin") for r in rows]
    if not rows or spin[0] is None:
        return None
    sides, joints, mv, hands = rows[0][2], rows[0][3], rows[0][8], rows[0][7]
    h = list(sides).index(spin[0][0])
    fixed = [1e4 if not any(n.startswith(f"{s}_") for s in SIDES) else 1.0 for n in joints]            # the trunk stands still
    c = np.array([root[1].T @ (v[1] - root[2]) for v in spin])
    P = [np.array([r[6][k][0] for r in rows]) for k in range(len(hands))]
    R = [np.array([r[6][k][1] for r in rows]) for k in range(len(hands))]
    X, room, live = np.array([r[5] for r in rows]), np.zeros(len(rows)), np.arange(len(rows))
    for deg in range(15, 121, 15):
        A = rz(math.radians(deg) * (spin[0][2] if len(spin[0]) > 2 else 1.0))
        goal = [(c[live] + (P[k][live] - c[live]) @ A.T, A @ R[k][live]) if k == h else (P[k][live], R[k][live]) for k in range(len(hands))]
        Y, ok = mv.solve(X[live], hands, goal, fixed, iters=30, null=0.02)
        ok = ok & (np.abs(Y - X[live]).max(1) < 0.7)
        live = live[ok]
        if not len(live):
            break
        X[live], room[live] = Y[ok], deg
    return room


def g_fingers(g) -> set:
    return {n for h in g["hands"].values() for n in h["fingers"]}


def palm(ses, side, q=None) -> tuple:
    """(R, p) of a palm link in the world, by the model, at the joints q (all of them, in the session's order; None: as they are)."""
    q = ses.q if q is None else q
    p, R, _T, _F = ses._model_pose({n: float(q[i]) for n, i in ses.J.items()}, side, np.zeros(3))
    return ses.RA @ R, ses.RA @ p + ses.oA


def take_pose(ses, cand, level, q0=None, tgt0=None, steps=1, bring=None) -> None:
    """The posture set in one step (like a placed walk: ready_pose of rua/host2/bodies.py), drives at the same angles, the fingers in their shape.
    q0, tgt0: the joints and targets the posture was made from (a wheels' place taken since then has put the arms elsewhere).
    bring({side: palm pose}): called before the first step, for what a hand holds: it goes with its hand."""
    import torch as t

    J, goal = ses.J, cand["q2" if level == "near2" else "q1"]
    q, tgt = ses.q.copy(), ses.tgt.copy()
    if q0 is not None:
        for n in upper(ses):
            q[J[n]], tgt[J[n]] = q0[J[n]], tgt0[J[n]]
    for n in cand["names"]:
        q[J[n]] = tgt[J[n]] = goal[n]
    ses.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(ses.names)))
    ses.tgt = tgt
    if bring is not None:
        bring({s: palm(ses, s, q) for s in SIDES})
    for s, h in cand["goal"]["hands"].items():
        ses.shape[s] = h["shape"]
    ses._step(steps)


def upper(ses) -> list:
    """The joints above the wheels: trunk, arms, fingers."""
    b = MINE.finder(ses).b
    return list(b["torso"]) + [n for s in SIDES for n in b["arms"][s]] + [n for n in ses.J if "_hand_" in n]


def frame_of(ses, side, h) -> tuple:
    """(R, p) of the hand frame (what a move places, world) for a goal's palm pose."""
    return h["R"] @ ses.M[side].T, h["p"] + h["R"] @ np.asarray(ses.grasp_local, float)


def fits(ses, side, R, p, fingers=None, root=None, held=False) -> str:
    """'' when the hand, its fingers as they are now (fingers: at these angles; root: the wheels at another place, (label, R, p)), would stand clear with its frame at (R, p) (world) and the joints get it there; else what is wrong.  What the
    hand holds is not counted.  (As bodies.HandBody.openings, which knows a few standard openings only.)"""
    ok, q = _joints_for(ses, side, R, p, root, ses.qdict(ses.tgt), iters=100, seeds=ses._seeds({side}), settle=0)
    return _clear_at(ses, side, q, root, fingers, held=held) if ok else "out of reach"


def through(ses, side, first, poses, root=None, held=False) -> tuple:
    """(what is wrong or '', at which of the poses) for a hand that goes over `first` (a pose passed over, it need not fit) through the poses, one after the other, each from the joints of the
    one before as the controls do it; the arm and the trunk must stand clear too, not only the palm and the wrist."""
    q = ses.qdict(ses.tgt)
    ok, q1 = _joints_for(ses, side, *first, root, q, seeds=ses._seeds({side}))
    q = q1 if ok else q
    for i, (R, p) in enumerate(poses):
        ok, q1 = _joints_for(ses, side, R, p, root, q, seeds=ses._seeds({side}) if i == 0 else ())
        why = _clear_at(ses, side, q1, root, arm=True, held=held) if ok else "out of reach"
        if why:
            return why, i
        q = q1
    return "", len(poses)


def wound(ses, side, c, sign=-1.0, at=None, most_deg=150.0) -> float:
    """How far (deg) the arm alone turns this hand about the upright axis through c (world) in one go; sign -1: clockwise from above, the way a cap goes on.  The turn's own arc
    (regrip.py: the elbow may swing over first), from the joints as they are, or (at = (R, p), a place of the hand's frame) from those that bring it there.  Nothing moves."""
    import importlib

    RG, SM = (importlib.import_module(type(ses).__module__.rsplit(".", 1)[0] + "." + m) for m in ("regrip", "session"))
    if not (hasattr(RG, "_Arc") and hasattr(SM, "_Task")):                        # a body whose turn is worked out in another way: not known here, any place is as good as another
        return most_deg
    up, cc = ses.RA.T @ np.array([0.0, 0.0, 1.0]), ses.RA.T @ (np.asarray(c, float) - ses.oA)
    if at is None:
        P0, R0 = ses.hand_pose(side)
        q = ses.qdict(ses.tgt)
    else:
        ok, q = _joints_for(ses, side, *at, None, ses.qdict(ses.tgt), seeds=ses._seeds({side}))
        if not ok:
            return 0.0
        P0, R0 = ses.RA.T @ (np.asarray(at[1], float) - ses.oA), ses.RA.T @ np.asarray(at[0], float) @ ses.M[side]
    arc = RG._Arc(ses, side, SM._Task(side, ses.grasp_local, np.asarray(P0, float), R0, np.asarray(P0, float), R0), up, cc)
    arc.q = dict(q)
    arc.x0 = np.clip(np.array([q[n] for n in arc.joints]), arc.lo, arc.hi)
    return math.degrees(float(max(sign * a for a in arc.best(sign, math.radians(most_deg))[0])))


def _joints_for(ses, side, R, p, root, q0, **kw) -> tuple:
    from . import session as SM

    R1, at = ses.RA.T @ np.asarray(R, float) @ ses.M[side], ses.root_p if root is None else root[2]
    ok, q, _p, _r = ses._ik_model([SM._Task(side, ses.grasp_local, np.zeros(3), R1, ses.RA.T @ (np.asarray(p, float) - (at - ses.root_p) - ses.oA), R1)], ses.torso + ses.arm[side], q0, **kw)
    return ok, dict(q0, **{n: float(q[n]) for n in ses.torso + ses.arm[side]})


def _in_hand(ses, sc, side) -> np.ndarray:
    """Which things of a picture are what this hand holds: it goes along, so where it is now it is in nobody's way (12-23: a short move beside a held spatula was refused every time, "the palm inside" it)."""
    h = ses.gripped(side) if hasattr(ses, "gripped") else None
    paths = [ses.objects[o] for o in ((h, f"{h}_cap", *ses.fitted(h)) if h else ()) if o in ses.objects]
    return np.isin(sc.of_body, [i for i, x in enumerate(sc.room.bodies) if any(x == p or x.startswith(p + "/") for p in paths)]) if paths else np.zeros(len(sc.ids), bool)


def _clear_at(ses, side, q, root=None, fingers=None, arm=False, held=False) -> str:
    """'' when the palm and the wrist (arm: every moving link but the fingers) stand clear at the joints q, else what is how deep inside what.
    held (HOST2_START_HELD): and what the hand holds, by move()'s own rule for it (heldroom.py)."""
    from rua.bodies._twohand.around import GOAL_DEEP_M

    f, joints = MINE.finder(ses), ses.torso + ses.arm[side]
    q1 = dict(ses.qdict(), **{n: float(q[n]) for n in joints}, **(fingers or {}))
    along = HR.carried(ses, side, MINE) if held else {}
    mv, sc = f.picture(joints, q1, (ses.root_R, ses.root_p if root is None else root[2]), **along)
    own = [mv.link[l][0] for l in (f.b["palms"][side][0], f"{side}_wrist_pitch_link", f"{side}_wrist_roll_link") if l in mv.link]
    if arm:
        own += [v[0] for l, v in mv.link.items() if v[0] >= 0 and v[0] not in own and "_hand_" not in l]
    rows = np.isin(sc.lf, own)
    in_the_way = ~(sc.own | _in_hand(ses, sc, side))
    D = HR.as_move(sc, sc.pairs([[q1[n] for n in joints]])[0])[rows][:, in_the_way]              # (rows: what hangs on the palm is among them)
    if not D.size or float(D.min()) >= -GOAL_DEEP_M:
        return ""
    i, j = np.unravel_index(int(D.argmin()), D.shape)
    try:
        what = f.thing(sc, int(np.nonzero(in_the_way)[0][j]))
    except Exception:  # noqa: BLE001 - a name for the log only
        what = "something"
    return f"{sc.links[int(np.nonzero(rows)[0][i])].replace('_link', '')} {-1e3 * float(D.min()):.0f} mm inside {what}"


def nip_clear(ses, side, R, p, width, at=(), root=None) -> str:
    """'' when the hand fits at (R, p) (as fits) AND its fingers, shaped as a nip `width` wide, stand clear of everything but the things they are there for (at: their names); else what is in
    the way.  A cap beside the step of a pad: palm and wrist are clear over it, the index finger is in the pad."""
    from rua.bodies._twohand.around import GOAL_DEEP_M

    ok, q = _joints_for(ses, side, R, p, root, ses.qdict(ses.tgt), iters=100, seeds=ses._seeds({side}), settle=0)
    if not ok:
        return "out of reach"
    why = _clear_at(ses, side, q, root)
    if why:
        return why
    f, joints = MINE.finder(ses), ses.torso + ses.arm[side]
    q1 = dict(ses.qdict(), **{n: float(q[n]) for n in joints}, **S.shape_joint_q(side, "nip", S.aperture_to_t("nip", width)))
    mv, sc = f.picture(joints, q1, (ses.root_R, ses.root_p if root is None else root[2]))
    rows = np.isin(sc.lf, [v[0] for l, v in mv.link.items() if l.startswith(f"{side}_hand_")])
    in_the_way = np.nonzero(~(sc.own | _in_hand(ses, sc, side)))[0]
    D = sc.pairs([[q1[n] for n in joints]])[0][rows][:, in_the_way]
    if not D.size:
        return ""
    deep = D.min(axis=0)
    for j in np.argsort(deep):
        if deep[j] >= -GOAL_DEEP_M:
            break
        what = str(f.thing(sc, int(in_the_way[j])))
        if not any(n in what for n in at):
            return f"a finger {-1e3 * float(deep[j]):.0f} mm inside {what}"
    return ""


def touched(ses, held=()) -> list:
    """What the robot touches now: [(link, thing)] (the same limits as ready_pose)."""
    return [(e["link"], e["other"].rsplit("/", 2)[-1] if e["other"].count("/") else e["other"]) for e in ses._world_pairs(held) if e["force_n"] > 0.2 or e["depth_mm"] > 0.5]


def table() -> dict:
    """near.json: hand poses that hands-on solutions had, for parts of instruments (doors, handles, valves, keys) and caps."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "near.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)
