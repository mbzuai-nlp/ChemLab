"""HOST2_CAP_FROM_ABOVE=1: a move that carries a loose cap from beside its container onto the container's mouth comes over the mouth first and then down on it.

What was wrong.  The arms go around what stands in their straight way (HOST2_MOVE_AROUND, rua/bodies/_twohand/around.py), but a loose thing that the goal itself touches may be pushed on the way
in, all of it: that is meant for a hand that is sent at a bottle on purpose.  A cap on its mouth touches its container, so the arm took the straight line from the bench to the mouth, the cap against
the container's side, and pushed it over; the outcome said "reached".  In the simulator (copy of an earlier version, acid_2pct, cap in the hand 50 mm over the bench, the hand sent to the very place at which the
cap stands on the thread start): container leaned by 20 deg and cap lost, every time.  In run2's records 28 of the 148 recaps that had the cap in the fingers and failed ended in such a move.
What it does.  Only in a recap, only for a hand that has the step's own loose cap, only when the move would end with the cap over the mouth (its axis within NEAR_M, leaning less than LEAN_DEG, no more
than LOW_M under and HIGH_M over its seat) and it is not over it yet: the hand first goes straight up where it is until the cap is UP_M over the seat's height (when the straight line from here would
still pass the mouth lower than CLEAR_M), then the same move to UP_M over the seat, there the arm goes around the container as around everything else, then the move as asked.  (Without the first
part, std_cu_1000 with its cap 108 mm beside the bottle: the line to 45 mm over the seat met the rim 43 mm before the mouth; the way finder had taken it for free.)  The goal, the turn of the hand, the speed, the contact rule are the asked ones; a goal that is too low ends in contact with the mouth.  A push (push_n) and path='straight' stay as they are.
Depends on the cap and its container only, not on the robot.  0 = as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_CAP_FROM_ABOVE"
UP_M = 0.045              # the cap this far over its seat clears every mouth of the lab (a GL45 mouth reaches 22 mm over the seat, its cap is 27 mm tall)
NEAR_M, LEAN_DEG = 0.025, 25.0
LOW_M, HIGH_M = 0.060, 0.040
CLEAR_M = 0.030           # the cap's lower edge at least this far over the seat where it comes to the mouth
RISE_MIN_M = 0.010
OVER_M = 0.012            # already over the mouth: this near its axis and not under the thread


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _ypr(y, p, r):
    a, b, c = (math.radians(float(v)) for v in (y, p, r))
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], [sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], [-sb, cb * sc, cb * cc]]


def raised(a, hand, cap, seat) -> float | None:
    """Pure.  How much higher (m) the first part of move a ends; None: the move stays as it is.  hand: {"xyz", "quat_xyzw"} now, cap: {"p", "axis"} now, seat: {"p", "axis"} of the container's mouth,
    all in the frame of a["xyz"]."""
    from rua.host2 import hand_words as HW

    if a.get("push_n") or a.get("path") == "straight" or float(seat["axis"][2]) < math.cos(math.radians(20.0)):
        return None
    R0 = HW.rot(hand["quat_xyzw"])
    if R0 is None:
        return None
    R1 = HW.rot(a["quat_xyzw"]) if a.get("quat_xyzw") is not None else _ypr(a["yaw_deg"], a.get("pitch_deg") or 0.0, a.get("roll_deg") or 0.0) if a.get("yaw_deg") is not None else R0
    T = HW.mat(R1, [[R0[j][i] for j in range(3)] for i in range(3)])
    now = [float(c) - float(s) for c, s in zip(cap["p"], seat["p"])]
    d = HW.mul(T, [float(c) - float(g) for c, g in zip(cap["p"], hand["xyz"])])
    end = [float(x) + q - float(s) for x, q, s in zip(a["xyz"], d, seat["p"])]
    if HW.mul(T, cap["axis"])[2] < math.cos(math.radians(LEAN_DEG)) or math.hypot(*end[:2]) > NEAR_M or not -LOW_M <= end[2] <= HIGH_M:
        return None
    if math.hypot(*now[:2]) <= OVER_M and now[2] > -0.008:
        return None
    return UP_M - end[2]


def rise(cap, seat, wide_m) -> float | None:
    """Pure.  How far (m) the hand goes straight up first; None: the straight line from the cap's place to UP_M over the seat passes the mouth high enough (or the cap is that high already)."""
    now = [float(c) - float(s) for c, s in zip(cap["p"], seat["p"])]
    d, near = math.hypot(*now[:2]), float(wide_m) + 0.010            # the cap's edge at the mouth's edge: about one cap's width between the axes
    if UP_M - now[2] < RISE_MIN_M:
        return None
    return None if d > near and UP_M + (now[2] - UP_M) * near / d >= CLEAR_M else UP_M - now[2]


def first(sess, a) -> list | None:
    """The parts of move a of the open recap that come before it, or None."""
    from rua.skills import _facts as F
    from rua.skills.recap.reward import seat

    it = F.item(sess, sess.ctx["container"])
    if it["cap"] is None or F.holder(sess, f"{it['n']}_cap") != a.get("hand"):
        return None
    s, pr = seat(sess.inner, it["n"])
    if bool(pr.on[int(getattr(sess.inner, "env_index", 0))]):
        return None
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(a["hand"]) or {}
    o = F.at(sess, (0.0, 0.0, 0.0))
    way = lambda u: [x - y for x, y in zip(F.at(sess, [float(c) for c in u]), o)]          # noqa: E731 - a direction in the action frame
    cap, mouth = {"p": F.at(sess, [float(c) for c in it["cap"]["p"]]), "axis": way(it["cap"]["axis"])}, {"p": F.at(sess, [float(c) for c in s]), "axis": way(it["axis"])}
    up = raised(a, v, cap, mouth)
    if up is None or up < 0.005:
        return None
    x, dz = [float(c) for c in a["xyz"]], rise(cap, mouth, 2.0 * float(it["cap"]["r"]))
    here = {k: q for k, q in a.items() if k not in ("quat_xyzw", "yaw_deg", "pitch_deg", "roll_deg")}
    h = [float(c) for c in v["xyz"]]
    return ([dict(here, xyz=[h[0], h[1], h[2] + dz])] if dz else []) + [dict(a, xyz=[x[0], x[1], x[2] + up])]


HEARD = ("left_behind", "left_hand", "left_by", "left_on", "not_opened", "slipped", "knocked")      # what a part of the move found out about things: said once, in the part in which it happened


def heard(o, said) -> dict:
    """Pure.  12-25 (HOST2_LEGS_SAID): said, with what the part o found.  (A cap that stayed at its place when the hand rose was found in the first part, and only the last part's answer went out.)"""
    out = dict(said)
    for k in HEARD:
        v, was = o.get(k), out.get(k)
        if v:
            out[k] = {**was, **v} if isinstance(v, dict) and isinstance(was, dict) else was + [x for x in v if x not in was] if isinstance(v, list) and isinstance(was, list) else was or v
    return out


def _all(sess, o, said, start=None) -> dict:
    """the whole move's answer with what its parts found; how far the thing left behind is from where it was as the whole move began is measured now, at the move's end.  said: None = without the setting"""
    if said is None:
        return o
    from rua.host2 import left_behind as LB

    late = said.get("late") or (o.get("left_behind") and not said.get("left_behind") and said.get("parts"))      # the parts before took it along
    o = dict(o, **{k: v for k, v in heard(o, said).items() if k not in ("parts", "late")})
    if o.get("left_behind"):
        o.pop("left_mm", None)
        if start and start["thing"] == o["left_behind"] and (mm := LB.moved_mm(sess, start)) is not None:
            o["left_mm"] = mm
        if late:
            o["left_late"] = True
    return o


def run(sess, a, act):
    """act(a), in parts where first() says so.  A place over the mouth that this arm cannot take: the move as asked, as before."""
    try:
        b = getattr(sess, "_in_body_frame", lambda f: f())(lambda: first(sess, a))
    except Exception:  # noqa: BLE001 - then it is the move that was asked
        b = None
    if b is None:
        return act(a)
    from rua.host2 import left_behind as LB
    o1, n, said, start = {}, 0, {} if LB.legs_on() else None, LB.began(sess, a)
    for k, c in enumerate(b):
        o = act(c)
        n += int(o.get("steps") or 0)
        if o.get("status") == "refused":                      # that place this arm cannot take: on without it
            if k == len(b) - 1:
                return _all(sess, _sum(act(a), n, "not to be had", o1), said, start)
            continue
        if o.get("status") != "reached":
            return _all(sess, _sum(o, n - int(o.get("steps") or 0), "on the way there", o1), said, start)
        o1 = {q: o[q] for q in ("went_around", "extra_m") if o.get(q)} or o1
        if said is not None:
            said = dict(heard(o, said), parts=True, **({"late": True} if o.get("left_behind") and said.get("parts") and not said.get("left_behind") else {}))
    return _all(sess, _sum(act(a), n, "from there down", o1), said, start)


def _sum(o, n, where, o1):
    """the last part's outcome as the outcome of the whole move"""
    o = dict(o, over_mouth=where)
    if o.get("status") != "refused":
        o["steps"] = n + int(o.get("steps") or 0)
        if not o.get("went_around"):
            o.update(o1)
    return o
