"""Can the hand have a held thing standing upright at its place, as it holds it or turned about the upright axis?  (12-23; asked by the facts of a place with
HOST2_PLACE_TURN=1: skills/_facts.py hand_at.)  The body answers with move()'s own inverse kinematics and its own look at the room (bodies.py would); nothing moves, no second rule."""
from __future__ import annotations

import math
import os

import numpy as np

TURNS_DEG = (0, 30, -30, 60, -60, 90, -90)      # the hand turned about the upright axis at the place: as it is held now first
FURTHER_DEG = (120, -120, 150, -150, 180)      # asked after these when none of them is clear (HOST2_PLACE_HAND_AT)
FINE_DEG = (15, -15, 45, -45, 75, -75)      # HOST2_PLACE_TURN_FINE: asked between those when none of them is clear: a 50 mL tube on the balance pan is clear for the right hand near -75 deg only


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def upright(u) -> np.ndarray:
    """The smallest turn that brings the direction u upright."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v, c = np.cross(u, [0.0, 0.0, 1.0]), float(u[2])
    if c < -0.999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def hand_goal(p_hand, R_hand, p_item, u_item, goal, turn_deg=0.0):
    """(point, rotation) of the hand with the item it holds standing upright with its foot at goal, turned by turn_deg about the upright axis.  Pure."""
    D = _rz(turn_deg) @ upright(u_item)
    return np.asarray(goal, float) + D @ (np.asarray(p_hand, float) - np.asarray(p_item, float)), D @ np.asarray(R_hand, float)


def ask_body(inner, bs, ad, n, hand, goal_env, turns=TURNS_DEG, every=False, told=None) -> list:
    """[{turn, free, why, part, thing, mm}] for the item n in that hand, its foot to goal_env; stops at the first free one (every: does not).
    told: _as_said.asker() (HOST2_POSE_AS_SAID): free also in the numbers the text prints."""
    e = int(getattr(inner, "env_index", 0))
    o = np.asarray([float(c) for c in inner.env.scene.env_origins[e]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + o), float)      # noqa: E731 - env frame -> action frame
    p, q = inner.pose(n)
    from rua.host2.room.carry import q2R
    from rua.skills import _reward as RW

    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(inner, n) or 0.0)
    a, b = at(foot), at(foot + 0.1 * up)
    ph, Rh = bs.hand_pose(hand)
    out = []
    for t in turns:
        x, R = hand_goal(ph, Rh, a, b - a, at(goal_env), t)
        out.append(dict(ad.would(bs, hand, x, R), turn=t))
        if told is not None:
            from . import _as_said as AS

            out[-1] = AS.again(ad, bs, hand, out[-1], told, t)
        if out[-1]["free"] and not every:
            break
    return out


ABOVE_M = (0.01, 0.02, 0.03, 0.045, 0.06)      # heights over the point at which the hand is asked, held as it is, when it is clear nowhere at the point itself
UP_ASKED = 5     # heights at which one way of an empty hand is put to the refusing check at most (HOST2_WAYS_UP)
ASKED = 6        # poses that stand clear beside the middle are put to move()'s own check this many times at most


def beside(inner, bs, ad, n, hand, goal_env, offs, turns=TURNS_DEG) -> dict | None:
    """(the whole pan, not only its exact middle): no turn is clear with the thing's foot at goal_env: the same turns with its foot off by one of offs ((x, y) or
    (x, y, up) in the action frame; beside it: inside what the judge accepts).  {turn, off, free, why} of the first one that move() would go to, else of the first at which the hand stands clear but to which no way was
    found, else None.  A 1 l jar on the balance's pan: none at the middle, 60 deg and 20 mm nearer to the robot: clear, and so it goes in by hand (75 deg, 22 mm)."""
    if getattr(ad, "stands_clear", None) is None:
        return None
    e = int(getattr(inner, "env_index", 0))
    o = np.asarray([float(c) for c in inner.env.scene.env_origins[e]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + o), float)      # noqa: E731
    from rua.host2.room.carry import q2R
    from rua.skills import _reward as RW

    p, q = inner.pose(n)
    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(inner, n) or 0.0)
    a, b, g = at(foot), at(foot + 0.1 * up), at(goal_env)
    (ph, Rh), asked, kept = bs.hand_pose(hand), 0, None
    for off in offs:
        for t in turns:
            x, R = hand_goal(ph, Rh, a, b - a, g + np.array([*(float(c) for c in off), 0.0])[:3], t)
            if not ad.stands_clear(bs, hand, x, R, (n, f"{n}_cap")):
                continue
            r = dict(ad.would(bs, hand, x, R), turn=t, off=tuple(off))
            asked += 1
            if r["free"]:
                return r
            if r.get("why") == "in_the_way" and kept is None:
                kept = r
            if asked >= ASKED:
                return kept
    return kept


# ------------------------------------------------------------------------------------------------ an empty hand at a thing (HOST2_PICK_TURN)
def loose(sess) -> dict | None:
    """(HOST2_LOOSE_TURN=1; default 0): a put-down whose thing stands in no hand (it was let go beside its place, or the step begins so): the thing, to be asked for as a pick's is; None: not so.
    run6, rounds 1 to 5, a crucible or vial on the balance's floor beside its pan: 0 of 9; every way was refused with "nor in any closing shape with the palm sideways, down or back", asked with the
    fingers forward alone.  With the fingers to the left and the palm down the right hand took it and set it on the pan, 0.3 mm off (by hand, 1 of 1)."""
    import os

    from . import _facts as F
    if (os.environ.get("HOST2_LOOSE_TURN") or "0") in ("0", "") or not pick_turn_on() or sess.step.get("verb_class") != "place":
        return None
    d = F.item(sess, sess.ctx["container"])
    return None if d["held"] or d["tilt"] >= F.LEANS_IN_DEG else d


LOOSE_TURNS_DEG = (0, 60, -60, 90, -90)          # at a put-down 60 and 90 deg only, for the time it takes (7.2 s of processor time instead of 8.2 for both hands)


def turns_for(sess) -> tuple:
    return LOOSE_TURNS_DEG if loose(sess) else TURNS_DEG


def asked_words(turns, last="or") -> str:
    """"30, 60 or 90": the turns that were asked, in degrees; last="": "30, 60, 90"."""
    t = sorted({abs(int(x)) for x in turns if x})
    return ", ".join(map(str, t)) if not last or len(t) < 2 else ", ".join(map(str, t[:-1])) + f" {last} {t[-1]}"


def pick_turn_on() -> bool:
    import os
    return (os.environ.get("HOST2_PICK_TURN") or "0") not in ("0", "")


def ways_in(ad, bs, hand, C, of, p, wide, skip, z_top, shapes_for, turns=TURNS_DEG[1:], fits=None, press=None) -> list | None:
    """How an empty hand turned about the vertical stands clear with its grip point over p (action frame): [(turn, (yaw, pitch, roll), shape, height of the grip point, openings (m))], at the lowest
    height from p up to z_top that is clear.  First the body's quick look at the hand's own links (low_clear) narrows it down, then the check that refuses a move says yes or no
    (openings: the joints, the hand and the wrist behind it).  of(shape): its grip point in this hand's frame.  Nothing moves.  None: the body does not say.
    With the turn 0 first in turns: a way without a turn ends it, the turned ones are not asked then.
    HOST2_WAYS_UP=1 (_near_ways): the quick look can lie more than 4 mm too low; then the refusing check is asked further up, 4 mm at a time, instead of the way being lost.
    fits(shape, turn, height) -> False: there the closing digits meet the cap, not the thing (_near_ways.on_thing): such a way is named only when there is no other.
    press(shape, turn) -> the highest height at which the closing digits both press on the thing, None: such a way is not asked (HOST2_WAYS_PRESS, _press_ways): then from under p up, where need be."""
    from rua.host2 import hand_words as HW

    from . import _near_ways as NW

    slack = 0.006                                    # the quick look wants 2 mm of air, the refusing one lets 4 mm of overlap pass: never narrower than that one
    rows = []
    for t in turns:
        for w, pitch, roll in C.ways_of(hand):
            if w == "pointing down" and t:           # fingers straight down: a yaw there is a turn of the palm, another way
                continue
            R = HW.rot_ypr(float(t), pitch, roll)
            rows += [(t, (t, pitch, roll), k, R) for k in shapes_for(C, wide, HW.rot_ypr(0.0, pitch, roll)) if press is None or press(k, (t, pitch, roll)) is not None]
    if not rows:
        return []
    p = [float(c) for c in p]
    mid = p[2]
    if press is not None:                            # the lowest of the heights at which both press may lie under the middle (a level tip on a 23 mm vial: 7 mm)
        p[2] = max(mid - 0.025, min([mid] + [press(k, y) - 0.004 for _t, y, k, _R in rows]))
    zz = [float(z) for z in np.arange(max(float(z_top), float(p[2])), float(p[2]) - 1e-6, -0.004)]
    if not zz or zz[-1] > float(p[2]) + 1e-6:
        zz.append(float(p[2]))
    low = ad.low_clear(bs, hand, [float(p[0]), float(p[1])], [z + slack for z in zz], [(k, of(k), R) for _t, _w, k, R in rows], wide, skip)
    if low is None:
        return None
    from . import _ways_alone as WA                  # HOST2_WAYS_ALONE: the ways it dropped, looked at by the measure of the refusing check
    low = WA.lows(ad, bs, hand, of, p, zz, rows, low, wide, slack, press)
    up = NW.up_on()

    def asked(fits) -> list | None:
        out = []
        for (t, ypr, k, R), z in zip(rows, low):
            if t and out and out[0][0] == 0:
                break
            if z is None:
                continue
            q = HW.quat(R)
            hh = sorted({round(float(z) - slack, 4), round(min(float(z) - slack + 0.004, zz[0]), 4)})
            if up:
                hh = [x for x in hh + [round(y, 4) for y in reversed(zz) if y > hh[-1] + 1e-3] if fits is None or fits(k, ypr, x) is not False][:UP_ASKED]
            if press is not None:
                lim = press(k, ypr)
                hh = sorted({round(max(x, min(mid, lim)), 4) for x in hh if x <= lim + 5e-4})
            for h in hh:
                at = {k: (HW.shift([float(p[0]), float(p[1]), h], q, of(k), -1.0), HW.rot(q))}
                r = ad.openings(bs, hand, at)
                if r is None:
                    return None
                v = NW.roomy(ad, bs, hand, at, {k: [o for o in r.get(k) or [] if o >= wide + 0.003]})[k]      # openings the thing goes into (and the rest of the robot has room)
                if v:
                    out.append((t, ypr, k, h, v))
                    break
        return out
    out = asked(fits if up else None)
    return out if out or out is None or not up or fits is None else asked(None)


def by_ways(ways, z=None, ad=None, opens=False) -> list:
    """[["yaw_deg 60, pitch_deg 15, roll_deg 0", ["tip at z 1.034"]], ...] (z: heights that are this one are not said).  A shape that is clear only partly open says how far (opens: every shape does)."""
    opens = opens or os.environ.get("HOST2_MOVE_OPEN", "0") == "1"      # move() takes the opening, so every way says its own (first_text.opening_words puts it in the call's words): run5, the hand taken
    by = {}                                                              # 177 mm open to a way named "tip at z 0.924" (a tip opens 51 mm at most): 10 of 97 got there, 77 would have had a thumb or a wrist inside something
    for _t, ypr, k, h, v in ways:
        most = (getattr(ad, "TRIED_MM", None) or {}).get(k)
        w = v.say(k, most) if most and hasattr(v, "say") else ad.open_words(k, v) if most and (opens or 1e3 * max(v) < most[-1] - 0.5) else k      # .say: 12-24 (_neck.Part)
        by.setdefault(tuple(int(round(c)) for c in ypr), []).append(w if z is not None and abs(h - z) < 1e-3 else f"{w} at z {h:.3f}")
    return [[f"yaw_deg {y}, pitch_deg {p}, roll_deg {r}", v] for (y, p, r), v in by.items()]


def apart(ways, asked, z) -> tuple:
    """(ways in another turn, those in the very turn asked for (3 deg) at another height than z, those in it at z): 12-23, 28 of run4's 118 refusals said "turned otherwise .." and named the turn just refused."""
    from rua.host2 import hand_words as HW
    out = ([], [], [])
    for w in ways:
        same = asked is not None and abs(sum(float(a) * float(b) for a, b in zip(HW.quat(HW.rot_ypr(*w[1])), asked))) > math.cos(math.radians(1.5))
        out[0 if not same else 2 if abs(float(w[3]) - z) < 3e-3 else 1].append(w)
    return out


def say_ways(ways, z=None, ad=None) -> str:
    return "; ".join(f"{w}: {', '.join(v)}" for w, v in by_ways(ways, z, ad))


# ------------------------------------------------------------------------------------------------ the same beside its middle (HOST2_PICK_BESIDE)
BESIDE_TURNS = (75, 60, 45, 90)                  # deg about the vertical, the fingers towards the other side; the palm upright
TO_PALM_M, TO_WRIST_M = (0.010, 0.015, 0.020, 0.025, 0.030), (0.0, 0.007, 0.014, 0.021)       # the grip point from the thing's middle: this much towards the palm, this much back along the fingers


def pick_beside_on() -> bool:
    import os
    return (os.environ.get("HOST2_PICK_BESIDE") or "0") not in ("0", "")


def way_beside(ad, bs, hand, C, of, mid, wide, skip, zs, shapes) -> tuple | None:
    """a thing nearly as wide as its opening (a 91 mm bottle on a balance's pan): with the grip point over its middle no hand stands clear, open only a little more than the thing and
    with the grip point a little towards the palm one may.  ((yaw, pitch, roll), shape, openings (m), [x, y, z] of the grip point), or None.  The quick look (low_clear, the thing counted against
    the palm) narrows it down, the check that refuses a move says yes or no.  Nothing moves."""
    from rua.host2 import hand_words as HW

    side, mm = (1.0 if hand == "right" else -1.0), lambda k: tuple(m for m in (int(round(1e3 * wide)) + a for a in (6, 14, 22, 30)) if m <= ad.TRIED_MM[k][-1])
    shapes = [k for k in shapes if len(mm(k)) > 1]
    rows = [((side * t, 0.0, side * 90.0), k, (-b, 0.0, a)) for t in BESIDE_TURNS for a in TO_PALM_M for b in TO_WRIST_M for k in shapes]
    if not rows:
        return None
    left = ASKED
    for z in zs:
        R = [HW.rot_ypr(*ypr) for ypr, _k, _o in rows]
        try:
            low = ad.low_clear(bs, hand, [float(mid[0]), float(mid[1])], [float(z)], [(k, np.asarray(of(k), float) - np.asarray(o), r) for (_y, k, o), r in zip(rows, R)], wide, skip,
                               {k: 1e-3 * mm(k)[1] for k in shapes}, True)
        except TypeError:                                # a body whose quick look does not know a hand part open
            return None
        if low is None:
            return None
        for (ypr, k, o), r, ok in zip(rows, R, low):
            if ok is None:
                continue
            p, q = np.array([float(mid[0]), float(mid[1]), float(z)]) + np.asarray(r, float) @ np.asarray(o), HW.quat(r)
            v = (ad.openings(bs, hand, {k: (HW.shift([float(c) for c in p], q, of(k), -1.0), HW.rot(q))}, {k: mm(k)}) or {}).get(k)
            if v:
                return ypr, k, v, [round(float(c), 3) for c in p]
            left -= 1
            if left <= 0:
                return None
    return None
