"""A loose cap that does not have its top up, and the hand's place with the cap over the mouth for the cap as it REALLY sits in the fingers  (read on the host).

run3, 41 recaps that began with the cap lying somewhere: 1 judged OK.  In 12 of the 15 that had the cap in the fingers and never on the mouth it was on its side or open side up at the end; the text said
"tilted 179 deg" and gave the way to its seat as if it could go on so, and about 10 replies read 180 as "on its side".

HOST2_CAP_UP_SAID=1 (0): in words how the cap is (upper end up: nothing; "open side up"; "on its side, its open side toward [..]"), wherever only the degrees stood; and that it goes on with its open side
    down.  At an uncap also of every cap that is let go (", top up"), and of a cap in the hand how far its lowest point is over what is under it; of a recap's thread the degrees that are still missing
    ("turned 535 of 540 deg closed (5 deg short of closed)").  Not said since 12-24 (a hint, not a state): of a cap that lies open side up, taken from above, that the hand is under it once it is turned over (rua way.py: caps of 58, 46, 42, 20 and 7 mm, 0 grips of 4 shapes and
    12 ways round with room both at the cap as it lies and at the mouth; 5 of 5 recorded starts in their own rooms too).
HOST2_CAP_OVER=1 (0): the place of the hand with the cap over the mouth (HOST2_CAP_HAND_AT names it "turned as now", never looked at, and none for a cap that leans over 60 deg in the hand): the body looks
    whether the hand has room and gets there, and if not, or if the cap lies over, names the nearest turn at which it does, from the cap as it sits (rua/bodies/<body>/held_over.py: a cap is round, so every
    turn about its axis is as good); or that there is none, of how many.  Facts only; asked once while the hand keeps the cap so.
HOST2_CAP_OVER=2: first the place with the hand turned as now is put to the move itself (would(): its own joints and its own look): if the move goes there the line is the one of 0. Only if not: the look of 1,
    the nearest turn at which the hand has room, or none, and then what is in the way with its number.  The balance of lab 1, the 100 mL bottle (ester k 73, 0 of 31): with 0 the line named a place at which the palm
    would be 19 mm inside the balance; no hand has room at that mouth, the bottle does out on the bench.
HOST2_CAP_OVER=3: 2, and both are asked anew once the hand has turned TURNED_DEG since.  Ester k 132, a 2 mL vial: asked with the hand at yaw 20, where it had just taken the cap; the move said no (the
    cap 12 mm "inside" its own vial's mouth), the look said room at 24 of 24 turns, and kept yaw 20.  The hand turned to 100, and the text named "ypr [20, 20, 0]" there, where the hand had room as it was."""
from __future__ import annotations

import importlib
import math
import os

SIDE_DEG, UP_DEG = 60.0, 120.0            # a cap leaning more than this lies on its side; more than that: open side up
LEVEL_DEG = 20.0                          # as _now.CAP_LEAN_MOST: a lean the thread start takes
KEEP_MM, KEEP_DEG = 4.0, 4.0
TURNED_DEG = 10.0                         # value 3: a hand turned this far since is asked about anew
HERE_M = 0.05                             # the hand is still where it was looked at


def up_said() -> bool:
    return os.environ.get("HOST2_CAP_UP_SAID", "0") == "1"


def over_on() -> bool:
    return os.environ.get("HOST2_CAP_OVER", "0") in ("1", "2", "3")


def asks_move() -> bool:
    """HOST2_CAP_OVER=2: "none" only when the move itself has no room with the hand turned as now."""
    return os.environ.get("HOST2_CAP_OVER", "0") in ("2", "3")


def _old(was, R) -> bool:
    """Pure.  HOST2_CAP_OVER=3: what was found for the hand turned otherwise than now (R: its rows)."""
    if os.environ.get("HOST2_CAP_OVER", "0") != "3" or not was.get("asked"):
        return False
    c = 0.5 * (sum(float(a) * float(b) for x, y in zip(was["asked"], R) for a, b in zip(x, y)) - 1.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) > TURNED_DEG


def upright_from() -> float:
    """12-23 (the count, HOST2_CAP_UPRIGHT_FROM, deg; default 20): from this lean on the place over the mouth is named with the cap set upright, below it "turned as now".  5: a cap that leans 5 deg or more on
    the thread start went on in 2 of 107 (run3 and run4), a straighter one in 52 of 175."""
    if asks_move():                                               # value 2 only tells where there is no room: up to LEVEL_DEG the place is named "turned as now", as with 0
        return LEVEL_DEG
    return min(LEVEL_DEG, float(os.environ.get("HOST2_CAP_UPRIGHT_FROM") or LEVEL_DEG))


# ---------------------------------------------------------------------------------------------------------------- how it lies, in words
def tilt_of(axis) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(axis[2])))))


def lies(axis) -> str:
    """Pure.  axis: the way its closed end points (action frame, unit).  '' : its top is up (or it leans less than SIDE_DEG)."""
    from rua.host2 import hand_words as HW
    t = tilt_of(axis)
    if t < SIDE_DEG:
        return ""
    if t >= UP_DEG:
        return "open side up"
    o = [-float(c) for c in axis]
    n = math.hypot(o[0], o[1]) or 1.0
    return f"on its side, its open side toward [{o[0] / n + 0.0:.2f}, {o[1] / n + 0.0:.2f}, 0] ({HW.word([o[0] / n, o[1] / n, 0.0])})"


def short_of(turned, asked) -> str:
    """Pure.  Degrees still missing: what the printed count (_levels.counted) leaves of the printed whole, so that the two add up (an earlier check: "turned 6 of 450 deg closed (445 deg short"
    in 30 of 83 lines).  Never 0."""
    from rua.skills._levels import counted
    a, b = counted(turned, asked).split(" of ")
    d = float(b) - float(a)
    return f"{d:.0f}" if d >= 1.0 else f"{max(0.1, d):.1f}"


def start_words(axis, hand) -> str:
    """Pure.  For the first text, in place of 'Its top points along [0, 0, -1] (tilt 180 deg).'"""
    w = lies(axis)
    if not w:
        return ""
    return f" It {'is held' if hand else 'lies'} {w}. It goes on the mouth only with its open side down."


# ---------------------------------------------------------------------------------------------------------------- the hand's place with the cap over the mouth
def body(sess):
    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.held_over")
    except Exception:  # noqa: BLE001 - a body without one: as before
        return None


def _key(h, p_h, R_h, p, a) -> tuple:
    d = [float(x) - float(y) for x, y in zip(p, p_h)]
    m = lambda v: [sum(float(R_h[j][i]) * float(v[j]) for j in range(3)) for i in range(3)]             # noqa: E731 - as the hand sees it
    return h, [1e3 * c for c in m(d)], m(a)


def _same(a, b) -> bool:
    return a[0] == b[0] and math.dist(a[1], b[1]) <= KEEP_MM and sum(x * y for x, y in zip(a[2], b[2])) >= math.cos(math.radians(KEEP_DEG))


def place(sess, h, n, p, axis, goal) -> dict | None:
    """The hand h that holds the cap n_cap (its point p, its axis; action frame) with that point at goal and the cap's top up:
    {"xyz", "ypr" or None (turned as now)} | {"none": looked at, "room": of these the hand itself had room at, "best": {"lean", "ypr", "higher_mm"}: how nearly top up the hand can turn it there} | None: not to be asked."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    B = body(sess)
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    if B is None or not v.get("quat_xyzw"):
        return None
    x, R = [float(c) for c in F.model_xyz(sess, h)], HW.rot(v["quat_xyzw"])
    level = tilt_of(axis) <= upright_from()
    key, base = _key(h, x, R, p, axis), (tuple(round(float(c), 2) for c in goal), level, n)
    mem = getattr(sess, "reward_mem", None)
    mem = mem if isinstance(mem, dict) else {}
    ask = None
    if asks_move() and tilt_of(axis) <= LEVEL_DEG:                    # value 2: first the move itself, the hand turned as now, once while the hand keeps the cap so (0.3 to 1.5 s); it has room: the line is the one of 0
        ask = mem.get("cap_over_move")
        if ask is None or ask["base"] != base or not _same(ask["key"], key) or _old(ask, R):
            ask = mem["cap_over_move"] = {"base": base, "key": key, "asked": _rows(R), "move": _asked(sess, h, p, goal)}
        ask = ask["move"]
        if _has_room(ask):
            return {"xyz": [round(x[i] + float(goal[i]) - float(p[i]), 3) for i in range(3)], "ypr": None}
    was = mem.get("cap_over")
    if was is None or was["base"] != base or not _same(was["key"], key) or _old(was, R):
        got, of, room = B.look(sess.bs, h, p, axis, goal, _wall_body(sess).paths_of(sess.bs, (f"{n}_cap",)), level)
        if not got and not level and tilt_of(axis) <= LEVEL_DEG:      # nowhere upright: a lean the thread start takes keeps its place, turned as now
            level, (got, of, room) = True, B.look(sess.bs, h, p, axis, goal, _wall_body(sess).paths_of(sess.bs, (f"{n}_cap",)), True)
        # kept: how the hand is turned there, not the turn from now: the hand may have turned since, the cap with it
        was = mem["cap_over"] = {"base": base, "key": key, "asked": _rows(R), "R": None if not got else HW.mat(_rows(_turned(B, got[0][0], axis, level)), R), "of": of, "room": room}
    if was["R"] is None:
        if "best" not in was or math.dist(was.get("best_at") or x, x) > HERE_M:      # how nearly top up this hand can turn it, where it is ("left as now"): anew when it has gone on
            was["best_at"] = x
            r = None if level or not hasattr(B, "over_there") else B.over_there(sess.bs, h, x, axis, _wall_body(sess).paths_of(sess.bs, (f"{n}_cap",)))
            was["best"] = None if r is None else {"lean": round(r[0]), "ypr": _ypr(r[1], R), "higher_mm": round(1e3 * r[2])}
        return {"none": was["of"], "room": was["room"], **({"best": was["best"]} if was["best"] else {}), **({"in": ask} if (ask or {}).get("why") == "goal_inside" else {})}
    D = HW.mat(was["R"], [[R[j][i] for j in range(3)] for i in range(3)])
    at = [float(g) + sum(D[i][j] * (x[j] - float(p[j])) for j in range(3)) for i, g in enumerate(goal)]
    if D[0][0] + D[1][1] + D[2][2] > 1.0 + 2.0 * math.cos(math.radians(2.0)):
        return {"xyz": [round(c, 3) for c in at], "ypr": None}
    return {"xyz": [round(c, 3) for c in at], "ypr": _ypr(was["R"])}


def _has_room(r) -> bool:
    """Pure.  The rule of _cap_down.no_room.  "goes": what the hand or its cap meets there gives way (its own bottle at the thread start: 1384 such moves in run6, 10 refused); "in_the_way": the place is clear, only no way to it
    was found from here."""
    return bool(r.get("free") or r.get("goes") or r.get("why") == "in_the_way")


def _asked(sess, h, p, goal) -> dict:
    """What the move of the hand h, turned as now, to the place with the point p at goal finds (bodies.py would): {} when it cannot be asked."""
    try:
        ph, Rh = sess.bs.hand_pose(h)
        return dict(sess.ad.would(sess.bs, h, [float(a) + float(g) - float(b) for a, g, b in zip(ph, goal, p)], Rh))
    except Exception:  # noqa: BLE001 - a body that cannot be asked: as with 1
        return {}


def _rows(D) -> list:
    return [list(map(float, r)) for r in D]


def _wall_body(sess):
    from rua.skills import _wall as W
    return W.body(sess)


def _ypr(D, R=None) -> list:
    from rua.host2 import hand_words as HW
    D = _rows(D)
    return [round(a) for a in HW.angles(HW.quat(D if R is None else HW.mat(D, R)))]


def _turned(B, turn, axis, level):
    return B.places([0.0] * 3, [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [0.0] * 3, axis, [0.0] * 3, level, (turn,))[0][1]


def none_words(r, h) -> str:
    """Pure."""
    from rua.host2 import one_word as OW
    w = r.get("in")
    return (f"; as it sits in the {h} hand there is no place on the mouth for it, its open side down{', where that mouth is now' if asks_move() else ''}: of {r['none']} turns of that hand about the upright axis "
            + ("the hand has room at none" if not r["room"] else f"the hand has room at {r['room']} and gets to none from where the robot stands")
            + (f"; turned as now the {OW.part_on_host(w['part'])} would be {float(w['mm']):.0f} mm inside {w['thing']}" if w and w.get("part") and w.get("mm") is not None else "")
            + (f"; the nearest to top up found for that hand, its xyz {'left as now' if not r['best']['higher_mm'] else '%d mm higher than now' % r['best']['higher_mm']}: ypr {r['best']['ypr']}, the cap then leans {r['best']['lean']} deg" if r.get("best") else ""))


def hand_at(sess, h, n, c, axis, seat, cfg) -> dict | None:
    """place() for the loose cap c (_facts.item's "cap") of the container n in hand h, over the seat (world) of the container whose axis is axis, thread_start_m above it.  None: the container leans, the body
    is not to be asked, or HOST2_CAP_OVER is 0."""
    from rua.skills import _facts as F
    if not over_on() or float(axis[2]) < math.cos(math.radians(LEVEL_DEG)):
        return None
    o, up = F.at(sess, (0.0, 0.0, 0.0)), float(getattr(cfg, "thread_start_m", 0.005))
    a = [float(x) - float(y) for x, y in zip(F.at(sess, [float(v) for v in c["axis"]]), o)]
    return place(sess, h, n, [float(v) for v in F.at(sess, [float(v) for v in c["p"]])], a, [float(v) for v in F.at(sess, [float(s) + up * float(v) for s, v in zip(seat, axis)])])


# ---------------------------------------------------------------------------------------------------------------- a cap on its side: the hand that takes it so that it can go on
def lying(sess, d) -> dict | None:
    """For a last line that names one full hand pose (d = _facts.item(sess, cid)): the loose cap lies on its side: the hand that has room round it as it lies, gets there, and with that very grip also has the
    cap over the mouth, top up: {"hand", "shape", "xyz" (the grip point: what move() takes), "ypr", "wide_mm", "then": {"xyz", "ypr"} (that hand with the cap on the thread start)}.
    {"none": hands looked at, "room": of these with room at the cap} when there is none.  None: the cap is on, held, upright or open side up (no single grip serves: see the top of this file), its container
    leans, or no grips of this body are known for its size.  Not behind a switch of its own; 1 to 3 s, so kept while the cap lies still."""
    from rua.skills import _facts as F
    from rua.skills.recap.reward import seat

    c, B = d.get("cap"), body(sess)
    if c is None or c["on"] or B is None or not hasattr(B, "take") or F.holder(sess, f"{d['n']}_cap") or float(d["axis"][2]) < math.cos(math.radians(LEVEL_DEG)):
        return None
    a = [float(x) for x in F.way(sess, c["axis"], 4)]
    wide, high = 2.0 * float(c["r"]), float(c["h"])
    if not SIDE_DEG <= tilt_of(a) < UP_DEG or not B.grips_for(wide, high):
        return None
    mid = [0.5 * (float(x) + float(y)) for x, y in zip(F.at(sess, c["lo"]), F.at(sess, c["hi"]))]
    s, pr = seat(sess.inner, d["n"])
    half, p = [float(x) - float(y) for x, y in zip(mid, F.at(sess, [float(v) for v in c["p"]]))], [float(v) for v in F.at(sess, [float(v) for v in s])]
    over = [p[0], p[1], p[2] + float(getattr(pr.cfg, "thread_start_m", 0.005)) + sum(x * y for x, y in zip(half, a))]             # the cap's middle on the thread start, top up
    mem = getattr(sess, "reward_mem", None)
    mem = mem if isinstance(mem, dict) else {}
    key = tuple(round(x, 2) for x in (*mid, *a, *over))
    was = mem.get("cap_lying")
    if was is None or was[0] != key:
        got, n, room = B.take(sess.bs, mid, a, wide, high, over, _wall_body(sess).paths_of(sess.bs, (f"{d['n']}_cap",)))
        was = mem["cap_lying"] = (key, {"none": n, "room": room} if got is None else {
            "hand": got["hand"], "shape": got["shape"], "xyz": [round(float(x), 3) for x in got["grip"]], "ypr": _ypr(got["R"]), "wide_mm": round(1e3 * wide),
            "then": {"xyz": [round(float(x), 3) for x in got["then"]["grip"]], "ypr": _ypr(got["then"]["R"])}})
    return was[1]
