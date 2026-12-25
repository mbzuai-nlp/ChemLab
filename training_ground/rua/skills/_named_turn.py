"""HOST2_NAMED_TURN=1 (default 0; needs HOST2_NAMED_ASKED=1, HOST2_PLACE_HAND_AT=1, HOST2_PLACE_TURN=1): the hand's place that the [target] line of a held thing names, and at which the look says the
hand cannot be, is looked for again, with the question the start asks.

Why.  "it stands there once the right hand is at [P], turned as now, but as held now the right wrist would be 20 mm inside mt_xpr204e there": the place P is named and called impossible in one sentence, and the hand is
sent there all the same: run5 rounds 15 to 21 and run6 rounds 1 to 8, 122 of 150 tries, 254 moves, 7 arrived, 80 of the 122 lost (without that remark: 999 of 1,312 moves arrived, 104 of 1,193 tries lost).  In 107 of
the 150 the start had answered for that very hand (_facts.hand_at: turned otherwise, beside the point, over the point), and the answer no longer held: the thing had slipped, the robot or the hand had moved.
Now: hand_at is asked again for the hold as it is, and the line is made from its answer, in the words the line has for it.  Nothing new is said, nothing moves, no judge."""
from __future__ import annotations

import math
import os

ENV, ASKS = "HOST2_NAMED_TURN", 2              # asked again at most twice a verb: 5 to 14 s each where the first turn is not clear
NEAR_M, NEAR_DEG = 0.005, 5.0                  # the same hold at the same place
OWN = ("hand_at", "hand_ypr", "hand_up_mm", "hand_stop", "hand_there", "hand_there_turn", "named_stop", "opens", "fine")      # what _place_hand_at, _let_go and _named_asked wrote


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def keep_side(sess, side) -> None:
    """The start's own answer how far beside its point the thing may stand (_facts.place), for this verb only."""
    sess._place_side = (getattr(sess, "ctx", None), side)


def hold(sess, d) -> dict:
    """How the hand has the thing, and the place as the robot sees it."""
    from rua.skills import _facts as F

    h = d["hand"]
    return dict(h=h, off=[float(a) - float(b) for a, b in zip(d["at"], F.model_xyz(sess, h))], q=[float(c) for c in sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]], at=[float(c) for c in d["place"]["at"]])


def same(a, b) -> bool:
    return bool(a) and a["h"] == b["h"] and math.dist(a["off"], b["off"]) <= NEAR_M and math.dist(a["at"], b["at"]) <= NEAR_M \
        and abs(sum(x * y for x, y in zip(a["q"], b["q"]))) >= math.cos(math.radians(0.5 * NEAR_DEG))


def told(sess):
    """What the [target] line goes by: the answer asked for again, once there is one, else the start's.  ctx["place_turn"] itself stays the start's: the judge of a let-go reads it (host2/let_fall.py)."""
    ctx = getattr(sess, "ctx", None)
    m = (getattr(sess, "reward_mem", None) or {}).get("named_turn") if on() else None
    return m["told"] if m and m["was"] else ctx.get("place_turn") if isinstance(ctx, dict) else None


def no_drop(t):
    """12-24: a height over the place is named only as far as the thing may come down when it is let go there (host2/let_fall.py: farther only for the start's own answer and the start's own hold)."""
    from rua.host2 import let_fall as LF
    if not t or not t.get("stop") or 1e3 * float(t.get("up_m") or 0.0) <= LF.DOWN_MM:
        return t
    w = t["stop"]
    for cut in ("; over its place that hand stands clear", "; it stands clear with the base centre"):          # (_above_not_place.words)
        w = w.split(cut)[0]
    return {**{k: v for k, v in t.items() if k != "up_m"}, "stop": w}


def again(sess, d, tg) -> None:
    p, side, ctx = d.get("place"), getattr(sess, "_place_side", None), getattr(sess, "ctx", None)
    if not on() or not p or not d.get("hand") or not p.get("named_stop") or p.get("axis_seat") or tg is None or side is None or side[0] is not ctx or not isinstance(ctx, dict):
        return
    from rua.skills import _facts as F, _let_go as LG, _named_asked as NA, _now as N

    it, now = F.item(sess, ctx["container"]), hold(sess, d)
    m = sess.reward_mem.setdefault("named_turn", {"n": 0, "was": None, "told": None})
    if F.hand_of(sess, it) != d["hand"] or m["n"] >= ASKS or same(m["was"], now):
        return
    old, start, mine = dict(m), ctx.pop("place_turn", None), {k: p[k] for k in OWN if k in p}
    m["n"] += 1
    try:
        F.hand_at(sess, it, [float(c) for c in tg.rest_w], side[1])                # writes ctx["place_turn"]: a turn (and a spot beside), or what stops the hand and from what height on it is clear
        m.update(was=now, told=no_drop(ctx.get("place_turn")))
    except Exception as exc:  # noqa: BLE001 - the line as it was
        print(f"[rua] named_turn: {exc!r}"[:200], flush=True)
        return
    finally:
        ctx.pop("place_turn", None)
        if start is not None:
            ctx["place_turn"] = start
    try:
        for k in OWN:
            p.pop(k, None)
        N._place_hand_at(sess, d)
        if not (p.get("hand_at") or p.get("hand_stop")):
            raise LookupError("no place came of it")
        if LG.on():
            LG.add(sess, d)
        NA.add(sess, d)
    except Exception as exc:  # noqa: BLE001 - the line as it was
        for k in OWN:
            p.pop(k, None)
        p.update(mine)
        m.update(old, n=old["n"] + 1)
        print(f"[rua] named_turn: {exc!r}"[:200], flush=True)
