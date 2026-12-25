"""HOST2_TURN_OVER=1 (default 0; needs HOST2_CAP_HAND_AT=1 for the first line, HOST2_TURN_ROOM=1 for the second): how far a hand turns a cap in one grip, told when the
turn of the hand is still to be chosen.  Text only: nothing moves, no judge, no limit is changed.

Why.  How the hand is turned when it brings the cap decides how far the arm can turn it there: told by the state once the cap is on its mouth ("from here the hand can turn 20 deg a grip"), 1,962 grips of run5 and
run6: fingers forward 40 deg in the middle, turned 60 deg to either side 84 to 96.  Under 30 deg at the first turn of a recap 100 of 181 were done, else 408 of 552.  Before the cap is on the mouth no line says so,
and a cap is round: every turn of the hand about its axis brings the same cap.  And turn() with regrip is refused where the arm has under 15 deg for a grip (spec.REGRIP_MIN_STROKE_DEG): written nowhere, the
manual says "under 5 deg: refused"; 227 of 2,838 turns were refused so (run5, run6), 169 of them after the state had told the number.

What is said:
1. a loose cap in a hand of a recap, behind the place that hand takes it to: for that hand turned as now and turned 30 and 60 deg to either side about the upright axis (90 where 60 has no room), the place and how far it turns the cap
   there in one grip (rua/bodies/<body>/turn_over.py; places without room or out of reach are left out);
2. a cap on its thread in a hand with under 30 deg a grip: the same for that hand round the cap where it is, and under the limit that turn() with regrip is refused there;
3. in the manual: that limit."""
from __future__ import annotations

import importlib
import math
import os

ENV, ASKS = "HOST2_TURN_OVER", 4                 # looked at most so often in a step: 2 to 5 s each
NOW_DEG = 5.0                                    # turned as now
TRUNK_SAME = 0.06                                # m or rad: the trunk still stands as it did when it was asked
FEW_DEG = 30.0
MOST_DEG = 100                                   # an arc is followed 105 deg to one side (startreach.MOST_DEG): no number beyond


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def body(sess):
    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.turn_over")
    except Exception:  # noqa: BLE001 - a body without one: nothing is said
        return None


def limit(sess) -> float:
    from rua.skills import _terms as TM
    return float(importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.spec").REGRIP_MIN_STROKE_DEG)


def least(sess, d) -> float:
    """Under so many deg for one grip turn() with regrip is refused now (regrip.least: with HOST2_LAST_DEGREES=1 no more than what is left)."""
    left = float(d["asked"]) - float(d["turned"])
    return min(limit(sess), left) if os.environ.get("HOST2_LAST_DEGREES", "0") == "1" and left > 0.0 else limit(sess)


def ways(sess, h, n, p, axis, goal) -> list | None:
    """[{"turn", "xyz", "ypr", "deg"}] of hand h with the cap n_cap (its point p, its axis; action frame) at goal, the smallest turn from now first; None: not to be asked, or asked often enough.
    Kept while the hold and the trunk are as they were: how the hand is turned THERE, not the turn from now (as _cap_over.place): the hand may have turned since, the cap with it."""
    from rua.host2 import hand_words as HW
    from rua.skills import _cap_over as CO, _facts as F

    B, mem = body(sess), sess.reward_mem
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    if B is None or not v.get("quat_xyzw"):
        return None
    x, R = [float(c) for c in F.model_xyz(sess, h)], HW.rot(v["quat_xyzw"])
    level = CO.tilt_of(axis) <= CO.upright_from()
    key, base, trunk = CO._key(h, x, R, p, axis), (tuple(round(float(c), 2) for c in goal), n), B.trunk(sess.bs)
    m = mem.setdefault("turn_over", {"n": 0, "was": None})
    was, inv = m["was"], [[R[j][i] for j in range(3)] for i in range(3)]
    same = was is not None and was["base"] == base and CO._same(was["key"], key) and max(abs(a - b) for a, b in zip(was["trunk"], trunk)) <= TRUNK_SAME
    if not same or min(_angle(HW.mat(w["there"], inv)) for w in was["ways"]) > NOW_DEG and m["n"] < ASKS:      # (or the hand stands turned as none of those looked at)
        if m["n"] >= ASKS:
            return None
        m["n"] += 1
        got = B.look(sess.bs, h, p, axis, goal, CO._wall_body(sess).paths_of(sess.bs, (f"{n}_cap",)), level)
        has = {g["turn"] for g in got if g["deg"] is not None}
        was = m["was"] = {"base": base, "key": key, "trunk": trunk, "ways": [
            {"there": HW.mat(CO._rows(g["D"]), R), "deg": None if g["deg"] is None else int(g["deg"]), "closes": g.get("closes")} for g in got
            if abs(g["turn"]) < 90 or math.copysign(60, g["turn"]) not in has]}                                # a side whose 60 deg have room is not told twice
    out = []
    for w in was["ways"]:
        if w["deg"] is None:
            continue
        D = HW.mat(w["there"], inv)
        now = _angle(D) <= NOW_DEG
        at = [float(q) + sum(D[i][j] * (x[j] - float(p[j])) for j in range(3)) for i, q in enumerate(goal)]
        out.append({"turn": 0 if now else round(math.degrees(math.atan2(D[1][0], D[0][0]))), "xyz": [round(c, 3) for c in at], "ypr": None if now else CO._ypr(w["there"]), "deg": w["deg"], **({"closes": w["closes"]} if closes_on() and w.get("closes") is not None else {})})
    return sorted(out, key=lambda w: (abs(w["turn"]), -w["turn"]))


def _angle(D) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (D[0][0] + D[1][1] + D[2][2] - 1.0)))))


def add(sess, d) -> None:
    """d["turn_over"]: {"ways": [..], "there": the cap is on its mouth already} and d["turn_least"]: (deg a grip now, the limit) where turn() with regrip is refused as the hand stands."""
    if not on() or d.get("kind") not in ("uncap", "recap") or not d.get("hand"):
        return
    from rua.skills import _cap_over as CO, _facts as F

    h, it = d["hand"], F.item(sess, sess.ctx["container"])
    c, n = it["cap"], it["n"]
    if c is None:
        return
    o = F.at(sess, (0.0, 0.0, 0.0))
    p, a = [float(v) for v in F.at(sess, [float(v) for v in c["p"]])], [float(x) - float(y) for x, y in zip(F.at(sess, [float(v) for v in c["axis"]]), o)]
    if d["on"] or d.get("seated"):
        now = ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("turn_a_grip_deg")
        if now is None or float(now) >= FEW_DEG:
            return
        if float(now) < least(sess, d):
            d["turn_least"] = (float(now), least(sess, d))
        if CO.tilt_of(a) <= CO.LEVEL_DEG and (w := [q for q in ways(sess, h, n, p, a, p) or [] if q["ypr"]]):
            d["turn_over"] = {"there": True, "ways": w}
        return
    if not (d.get("closing") and d.get("hand_at")) or d.get("start_z") is not None:
        return
    from rua.skills.recap.reward import seat
    s, pr = seat(sess.inner, n)
    up = float(getattr(pr.cfg, "thread_start_m", 0.005))
    if float(it["axis"][2]) < 0.94:                                                  # the container leans (as _cap_over.hand_at)
        return
    w = ways(sess, h, n, p, a, [float(v) for v in F.at(sess, [float(q) + up * float(v) for q, v in zip(s, it["axis"])])])
    if w:
        d["turn_over"] = {"there": False, "ways": w}


def _n(deg) -> str:
    return f"{deg}" if deg <= MOST_DEG else f"over {MOST_DEG}"


def closes_on() -> bool:
    """HOST2_TURN_CLOSES=1 (default 0): behind every such number how many of the degrees close the cap from how the hand stands there, before it has to let go (as the state's line)."""
    return os.environ.get("HOST2_TURN_CLOSES", "0") == "1"


def _way(w) -> str:
    from rua.skills._now import xyz
    return ("turned as now" if w["ypr"] is None else f"at {xyz(w['xyz'])}, ypr {w['ypr']}") + (f" {w['deg']} deg" if w["deg"] <= MOST_DEG else f" over {MOST_DEG} deg") + ("" if w.get("closes") is None else f" ({_n(min(w['closes'], w['deg']))} closing, {_n(max(0, w['deg'] - w['closes']))} opening)")


def text(d) -> str:
    s = ""
    if d.get("turn_least"):
        s += f"; a turn() with regrip is refused under {d['turn_least'][1]:.0f} deg a grip, as here"
    if d.get("turn_over"):
        W, h = d["turn_over"]["ways"], d["hand"]
        k = ", in brackets how many of them the closing and how many the opening way from how the hand then stands, before it has to let go" if any(w.get("closes") is not None for w in W) else ""
        s += ((f"; let go and gripped again, in one grip the {h} hand would turn it (the arm's joints, to about 15 deg, as far as it is clear, looked at with the fingers as they are, not opened{k}): " if d["turn_over"]["there"] else
               f"; in one grip the {h} hand would turn it there (the arm's joints, to about 15 deg, as far as it is clear{k}): ") + "; ".join(_way(w) for w in W))
    return s


_THEN = "Refused then: NOT_GRIPPING"


def tool(controls: dict) -> dict:
    """{control: meaning} as the model is shown it (host2/manual.py): the limit of a turn with regrip, once."""
    t = controls.get("turn")
    if not on() or t is None or _THEN not in t:
        return controls
    from rua.bodies.unitree_g1d_dex3.spec import REGRIP_MIN_STROKE_DEG as most      # (the same on both bodies: a test)
    last = ", or under what is left to turn when that is less" if os.environ.get("HOST2_LAST_DEGREES", "0") == "1" else ""
    return dict(controls, turn=t.replace(_THEN, f"{_THEN}, and IK_UNREACHABLE where the arm has under {most:.0f} deg for one grip there{last}", 1))
