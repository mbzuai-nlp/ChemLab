"""HOST2_TOOL_HOME=1 (default 0): the way of a spatula back into its stand: whether the hand that holds it has room at the place the line names for it.

"its spoon is 10 mm over that ring once the left hand is at .., turned as now; from there 66 mm straight down the tool is in its place, once the left hand is at ..": that second place was never asked of the
hand.  Run6, rounds 1 to 21, calcination, every scrape read that came as far as the way home: in 38 of 46 the wrist met the tweezers that stand 82 mm behind the spatula, about 40 mm above the named
place, up to 12 times in one try; the hand held the tool palm down, as those tries begin.  Let go there, with the spoon through the ring, the tool mostly fell into its place (34 of those 38 done); five tries were
lost at the stand (up to 29 more turns there), four of them after the wrist had met the tweezers: drawn back up and let go over the ring, or lost out of the hand while it pushed.
Now, when the hand does not stand clear at that place: what of it would be inside what, from how high above the place on it stands clear, and the nearest turn about the upright in which it stands clear
there and over the ring.  By move()'s own look at a place (nothing moves; the way there is not looked for).  Facts only: no judge reads it, the tool may go home in any way."""
from __future__ import annotations

import math
import os
import time

import numpy as np

ENV = "HOST2_TOOL_HOME"
TURNS = (30, -30, 45, -45, 60, -60, 90, -90)               # deg about the upright: a ring takes a spatula at any turn
STEP_MM, ASK_S = 20, 8.0                                   # one look takes .2 to 3 s on a full machine; asked once for a hold and a stand


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def ways(look, up_mm, now=time.monotonic) -> dict | None:
    """look(turn, up): (clear, move()'s answer) with the tool turned so far and so many mm above its place.  None: it stands clear, in the place and over the ring, turned as it is.  Pure but for look."""
    t0, up = now(), float(up_mm)
    ok, w = look(0, 0.0)
    at = "place"
    if ok:
        ok, w = look(0, up)
        at = "over"
    if ok:
        return None
    k = {"at": at, "why": w.get("why"), "part": w.get("part"), "mm": w.get("mm"), "thing": w.get("thing"), "from_mm": None, "turned": None, "all": False}
    if w.get("why") != "goal_inside":
        return k
    for t in TURNS:
        if now() - t0 > ASK_S:
            return k
        if look(t, 0.0)[0] and look(t, up)[0]:
            k["turned"] = t
            break
    else:
        k["all"] = True                                    # every turn was asked
    for z in range(STEP_MM, int(up), STEP_MM) if at == "place" else ():
        if now() - t0 > ASK_S:
            return k
        if look(0, float(z))[0]:
            k["from_mm"] = z
            break
    return k


def room(sess, tu, h, n, tip, work, up) -> dict | None:
    """ways() for the hand h and its place n["hand_at"] in front of the spatula's stand; tip, work, up as _tool_words._into_the_stand has them."""
    from rua.host2 import hand_words as HW, one_word as OW
    from rua.skills import _facts as F
    from rua.skills._clear_turn import hand_goal
    from rua.skills._tool_words import place_only

    r, ask = n.get("ring"), getattr(sess.ad, "would", None)
    if not on() or not r or ask is None or not n.get("hand_at") or getattr(tu, "verb", None) != "scrape":
        return None
    g, q = np.asarray(F.model_xyz(sess, h), float), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
    ph, Rh = (np.asarray(x, float) for x in sess.bs.hand_pose(h))
    a, z = np.asarray(tip, float), np.array([0.0, 0.0, 1.0])
    u = np.asarray([p - c for p, c in zip(F.at(sess, [float(w) + float(v) for w, v in zip(work, up)]), tip)], float)
    home = a + np.asarray(n["way"], float)

    def named(t):
        """the hand as the text names it, reckoned anew each time from where the hand and the tool are now"""
        x, R = hand_goal(g, HW.rot(q), a, u, home, t)
        return {"turn": t, "hand_at": [round(float(c), 3) for c in x], "ypr": [round(float(c)) for c in HW.angles(HW.quat([[float(c) for c in row] for row in R]))]}

    def told(k):
        return dict(k, turned=named(k["turned"])) if k and k["turned"] is not None else k
    # the same hold, stand and place of the wheels are asked once: what is kept is the finding and the turn, never a place
    key = ("tool_home", tu.name, h, sess.bs.station, tuple(round(100.0 * float(c)) for c in sess.bs.root_p[:2]), tuple(round(200.0 * float(c)) for c in Rh.T @ (a - g)), tuple(round(20.0 * float(c)) for c in Rh.ravel()))
    if sess.reward_mem.get("tool_home", (None,))[0] == key:
        return told(sess.reward_mem["tool_home"][1])

    def goal(t, mm):
        if t == 0 and not n.get("hand_ypr"):
            return ph + np.asarray(n["hand_at"], float) - g + 1e-3 * mm * z, Rh
        return hand_goal(ph, Rh, a, u, home + 1e-3 * mm * z, t)

    def look(t, mm):
        with place_only(sess.bs):
            w = ask(sess.bs, h, *goal(t, mm))
        return bool(w.get("free") or w.get("why") == "in_the_way"), w

    k = ways(look, float(r["up_mm"]))
    if k and k.get("part"):
        k["part"] = OW.part_on_host(k["part"])
    sess.reward_mem["tool_home"] = (key, k)
    return told(k)


def words(n, hand) -> str:
    """Behind the ring's line; '' without a finding."""
    k = n.get("home")
    if not k:
        return ""
    if k["why"] != "goal_inside":
        return "; that place is out of the arm's reach" + (f" by {float(k['mm']):.0f} mm" if k.get("mm") else "")
    s = f"; {'over the ring' if k.get('at') == 'over' else 'there'}, turned {'so' if n.get('hand_ypr') else 'as now'}, the {k['part'] or 'arm'} would be {float(k.get('mm') or 0):.0f} mm inside {k.get('thing')}"
    if k.get("from_mm"):
        s += f" (it stands clear {k['from_mm']} mm higher)"
    if k.get("turned"):
        t = k["turned"]
        s += (f"; with the tool turned {abs(t['turn'])} deg about the upright to the {'left' if t['turn'] > 0 else 'right'} the {hand} hand stands clear over the ring and in the tool's place: there at "
              f"[{', '.join(f'{float(c):.3f}' for c in t['hand_at'])}], ypr {t['ypr']}")
    elif k.get("all"):
        s += f"; nor does it stand clear with the tool turned {min(map(abs, TURNS))} to {max(map(abs, TURNS))} deg about the upright to either side"
    return s
