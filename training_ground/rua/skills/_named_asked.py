"""HOST2_NAMED_ASKED=1 (default 0): the hand's place that the [target] line of a held thing names ("it stands there once the right hand is at [..], turned as now") is put to the body's own
look before it is said, and what stops the hand there is said with it.

Why.  The facts of the start ask that question (clear_turn, HOST2_PLACE_TURN); the line of every later turn only computes: the place, less the way from the hand to the thing's foot.  Lab 3, run4, rounds 1-15:
75 times a hand was sent to within 4 mm of the point the line named; 10 times the same move answered that a finger or the palm would be 10 to 95 mm inside the instrument there.  By hand the
line named a point for the waste jar on the balance's pan, and the move there said twice "the right hand index 1 would be 5 mm inside mt_xpr204e"; 20 mm nearer to the door it stood clear, and in its place.
Once per named place, hold and stand of the robot (about 1 s, the body's `would`); a point that no way was found to is not a point where the hand cannot be: nothing is said of that."""
from __future__ import annotations

import math
import os

NEAR_M, NEAR_DEG = 0.003, 3.0             # the same question, asked before


def on() -> bool:
    return os.environ.get("HOST2_NAMED_ASKED", "0") == "1"


def add(sess, d) -> None:
    """d["place"]["named_stop"]: what stops the hand at the place that is named (words), only where the hand cannot be."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    p, h = d.get("place"), d.get("hand")
    if not (on() and p and h) or not p.get("hand_at") or p.get("hand_stop"):
        return
    v = sess.ad.observe(sess.bs)["hands"][h] or {}
    now = HW.rot(v["quat_xyzw"])
    new = HW.rot_ypr(*p["hand_ypr"]) if p.get("hand_ypr") else now
    off = HW.offset(F.shape_points(sess), h, v)
    x = [float(a) - sum(new[i][k] * float(off[k]) for k in range(3)) for i, a in enumerate(p["hand_at"])] if off is not None else [float(a) for a in p["hand_at"]]
    frame = [float(c) for c in p.get("at") or p["hand_at"]]                    # the place in the action frame: another stand, another number
    m, q, wide = sess.reward_mem.get("named_asked"), HW.quat(new), float(v.get("opening_m") or 0.0)
    if m and m["h"] == h and math.dist(m["x"], x) <= NEAR_M and math.dist(m["at"], frame) <= NEAR_M and abs(m["wide"] - wide) <= NEAR_M \
            and abs(sum(a * b for a, b in zip(m["q"], q))) >= math.cos(math.radians(0.5 * NEAR_DEG)):
        stop = m["stop"]
    else:
        _pt, palm = sess.bs.hand_pose(h)
        R = HW.mat(HW.mat(new, [list(r) for r in zip(*now)]), [[float(c) for c in r] for r in palm])      # the palm, turned on as the hand is
        from . import _false_no as FN                                              # HOST2_FALSE_NO: "but as held now the held buchner_1 would be 8 mm inside filter_flask_1 there", and the move went there
        r = sess.ad.would(sess.bs, h, x, R)
        goes = FN.on() and r.get("goes") and FN.goes(r, lambda k, own=FN.own_assets(sess): str(k or "").split("/")[0] in own)
        n = F.item(sess, d["name"])["n"] if goes else ""
        stop = None if goes and sess.ad.stands_clear(sess.bs, h, x, R, (n, f"{n}_cap")) else words(r)      # (17:48: at 15 deg the look named the funnel first, and the wrist stood in the pump too)
        sess.reward_mem["named_asked"] = dict(h=h, x=x, at=frame, q=q, wide=wide, stop=stop)
    if stop:
        p["named_stop"] = stop
        p.pop("opens", None)                                                     # how far the fingers open at a point where one of them cannot be


def words(r) -> str | None:
    """What stops the hand there; None: nothing does, or only no way was found from where it is now."""
    from rua.bodies._twohand.worldcontact import said
    from rua.host2 import one_word as OW

    if not r or r.get("free") or r.get("why") not in ("goal_inside", "IK_UNREACHABLE"):
        return None
    if r["why"] == "IK_UNREACHABLE":
        return "that is out of the arm's reach" + (f" by {float(r['mm']):.0f} mm" if r.get("mm") else "")
    r = said(r)
    return f"the {OW.part_on_host(r.get('part') or '')} would be {r.get('mm')} mm inside {r.get('thing')} there{OW.back(r)}"


def text(d) -> str:
    s = (d.get("place") or {}).get("named_stop")
    return f", but as held now {s}" if s else ""
