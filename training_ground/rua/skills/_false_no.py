"""(HOST2_FALSE_NO=1, default 0 = the words as before): first messages that said "it does not go" of something the hand does.

Found by hand on 12-24 and by reading:
1. A held thing at its own seat.  Acetanilide k 154, the funnel onto the filter flask: "From here it does not stand clear at that exact point turned about the upright by any other angle".  The hand did it at yaw -10, one of the
   angles asked (30 deg to the right of how it was held): 2 of 2, let go 3 mm over the seat.  What the check met there was not the hand but the funnel itself, "8 mm inside filter_flask_1", the flask it
   stands in at its place.  Now such a turn is asked again a few mm higher, and named with that height (own_seat).
2. The same sentence, where nothing is found: it says of which angles it speaks (looked; rua/host2/first_text.py).
3. A thing too low for a grip point.  Acetanilide k 311, the watch glass beside the hot plate: "in none" for both hands; by hand it was gripped with the pinch open 65 mm.  The quick look wants 2 mm of air all the while the hand
   closes; the check that refuses a move lets 4 mm of overlap pass.  Where the first finds nothing, the second is asked, and the sentence says which of the two speaks (low_open, low_words; called by _low_round.py).
4. Rack: behind "Either hand: .." the line of one hand is about its other turns only; "Left hand: in no shape more than 6 mm below its top" denied the turns just named (OTHER; called by _facts.py).
Facts of the lab's own checks; no judge, no motion."""
from __future__ import annotations

import os

NEAR_M, FALLS_M = 0.005, 0.0035          # let go up to so high it was seen to come down by itself (k 154, 3 mm); higher up nobody has tried
OVER_M = (0.010, 0.030, 0.050)           # the held thing's foot so high over the top of a loose seat before it goes straight down into it
UP_M = (0.003, 0.005, 0.008, 0.010)      # over the seat: by hand 3 mm (k 154, 2 of 2); an instrument's seat takes a thing within 10 mm in height
OTHER = ", in its other turns"


def on() -> bool:
    return os.environ.get("HOST2_FALSE_NO", "0") == "1"


def held_only(rows, bears=lambda thing: True) -> list:
    """The asked turns, the nearest first, at which nothing of the robot is inside anything at the seat, only the thing it holds, and that only inside what bears it there."""
    return [r["turn"] for r in sorted(rows or [], key=lambda r: abs(r["turn"])) if r.get("why") == "goal_inside" and str(r.get("part") or "").startswith("held") and bears(r.get("thing"))]


def own_assets(sess) -> set:
    """The scene's names of what the step's place belongs to (the filter flask, the instrument, the rack); empty: not known."""
    S = getattr(sess.inner, "scene", None)
    try:
        to = dict((sess.ctx.get("plan") or {}).get("to") or {})
        own = {str(v).split(":")[0] for v in to.values()} | {str(S.target(to, sess.ctx["container"]).key).split(":")[0]}
        return own | {S.containers[c] for c in own if c in S.containers}
    except Exception:  # noqa: BLE001
        return set()


def goes(r, own) -> bool:
    """The look counts only the held thing as inside something, and that something is what the place belongs to and stands loose: move() goes there all the same, straight, until it touches."""
    return bool(r and r.get("goes") and str(r.get("part") or "").startswith("held") and own(r.get("thing")))


def bears(sess, d, goal_w):
    """thing -> does it belong to the place: the place's own asset (filter_flask_1), or a fixed holder whose bound has the place in it (ring_icebed_A round ice_bath:A).  A loose thing that lies on the place does
    not (16:20: ICP k 144, a loose cap on the bottle's pad; lying flat it is "clear" from 5 mm up, and the bottle would be let go onto it)."""
    S, own = getattr(sess.inner, "scene", None), own_assets(sess)          # (empty: then only the bound speaks)
    loose = set(getattr(S, "containers", {}).values())

    def of(thing) -> bool:
        k = str(thing or "").split("/")[0]
        if k in own and k != d["n"]:
            return True
        if not k or k in loose or k.endswith("_cap") or k not in getattr(S, "assets", {}):
            return False
        from rua.isaac import checks as CH

        from rua.host2.below_it import turned
        L = CH._local_corners(sess.inner, k)
        if not L:
            return False
        p, q = sess.inner.pose(k)
        W = [[float(a) + b for a, b in zip(p, turned(q, c))] for c in L]
        return all(min(w[i] for w in W) - NEAR_M <= float(goal_w[i]) <= max(w[i] for w in W) + NEAR_M for i in range(3))
    return of


def _reaches(sess, k, goal_w) -> float | None:
    """How far (m) the thing k reaches up over the place goal_w, by its bound as it stands; None: not known."""
    from rua.host2.below_it import turned
    from rua.isaac import checks as CH

    C, (p, q) = CH._local_corners(sess.inner, k), sess.inner.pose(k)
    return max(0.0, max(float(p[2]) + turned(tuple(float(c) for c in q), [float(e) for e in c])[2] for c in C) - float(goal_w[2])) if C else None


def lowest(sess, d, h, goal_w, turns, own) -> dict | None:
    """The lowest of UP_M over the seat and the first of the turns at which move() goes there: nothing is met, or only the held thing by what bears it, and that stands loose ("goes", bodies.py _found: such a move
    goes on straight until it touches).  {"turn", "up_m", "free"} and, over a loose seat, "over_m": from where the way straight down is free (would_go_in), "top_m", "in"; None: there is none.  12-24, 17:35 to 17:45, k 154 in the simulator: the look has the funnel 7 mm inside its flask 3 mm over the seat and 4 mm inside 15 mm
    over it, and the move to 3 mm over it "reached" from over the flask (4 of 4, two of them an earlier check's); in one move from beside it the flask went over (1 of 1), to 20 mm over the seat it met the rim (1 of 1)."""
    from . import _clear_turn as CT, _reward as RW
    from rua.host2.room.carry import q2R

    import numpy as np
    ad, bs, n = sess.ad, sess.bs, d["n"]
    if getattr(ad, "stands_clear", None) is None:
        return None
    o = np.asarray([float(c) for c in sess.inner.env.scene.env_origins[int(getattr(sess.inner, "env_index", 0))]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + o), float)      # noqa: E731
    p, q = sess.inner.pose(n)
    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(sess.inner, n) or 0.0)
    a, b, g, (ph, Rh), asked = at(foot), at(foot + 0.1 * up), at(goal_w), bs.hand_pose(h), 0
    for u in UP_M:
        for t in turns:
            x, R = CT.hand_goal(ph, Rh, a, b - a, g + np.array([0.0, 0.0, u]), t)
            if not ad.stands_clear(bs, h, x, R, (n, f"{n}_cap")):
                continue
            r = ad.would(bs, h, x, R)
            asked += 1
            if r["free"]:
                return {"turn": t, "up_m": u, "free": True}
            if goes(r, own):
                k = str(r.get("thing")).split("/")[0]
                top = _reaches(sess, k, goal_w)
                into = getattr(ad, "would_go_in", None)
                pose = lambda c: CT.hand_goal(ph, Rh, a, b - a, g + np.array([0.0, 0.0, c]), t)[0]      # noqa: E731
                over = next((top + c for c in OVER_M if into(bs, h, pose(top + c), R, x)["free"]), None) if top is not None and into is not None else None
                return {"turn": t, "up_m": u, "free": False, "over_m": over, "top_m": top, "in": k} if over else None
            if asked >= CT.ASKED:
                return None
    return None


def own_seat(sess, d, h, v, goal_w, there_at, xyz_of) -> str | None:
    """hand_at's line for the lowest of UP_M at which move() goes there at one of those turns; None: there is none.  The [target] line is told the same turn and height."""
    from . import _facts as F

    own = bears(sess, d, goal_w)
    turns = held_only(getattr(sess, "_place_rows", None), own)
    r = lowest(sess, d, h, [float(c) for c in goal_w], turns, own) if turns else None
    pose = F.turned_pose(sess, d, h, v, r["turn"]) if r else None
    if pose is None:
        return None
    off = [0.0, 0.0, float(r["up_m"])]
    spot = [float(a) + b for a, b in zip(there_at(sess, goal_w), off)]
    F._turn_told(sess, h, pose[0], off)
    hand = [float(a) + b for a, b in zip(pose[1], spot)]
    way = "" if r["free"] else (f"{r['in']} stands loose and reaches {1e3 * r['top_m']:.0f} mm above that place: with that hand's xyz at {xyz_of([hand[0], hand[1], hand[2] + r['over_m'] - off[2]])} {sess.ctx.get('container') or d['n']} "
                                f"is over it, and from there it goes straight down into it; a move that comes in from beside it meets its rim.")
    return sentence(h, pose[0], off[2], xyz_of(spot), xyz_of(hand), stops=r["free"], way=way)


def sentence(h, ypr, up_m, foot, hand, stops=True, way="") -> str:
    """Its first half as _place_air.sentence has it: rua/host2/first_text.py _place reads both."""
    mm = f"{1e3 * up_m:.0f} mm"
    return (f"It stands upright with the {h} hand at yaw_deg {ypr[0]}, pitch_deg {ypr[1]}, roll_deg {ypr[2]}; turned so, its base centre is {mm} above its place, at {foot}, when that hand's xyz is {hand}. "
            f"{'Lower than that a move stops: it counts what holds it there as in the way.' if stops else way}" + (f" Let go {mm} above its place it comes down by itself." if up_m <= FALLS_M else "")).rstrip().replace("  ", " ")


def looked(s) -> str:
    """first_text's sentence about the turned hand, of the angles that were asked."""
    return s.replace("From here it does not stand clear at that exact point turned about the upright by any other angle (15 deg apart up to 90, then 30) either",
                     "Of the other angles about the upright asked at that exact point (15 deg apart up to 90, then 30) it stands clear at none") \
            .replace("From here it does not stand clear at that exact point turned about the upright by any other angle (30 deg apart) either",
                     "Of the other angles about the upright asked at that exact point (30 deg apart) it stands clear at none") if on() else s


# ------------------------------------------------------------------------------------------------ a thing too low for a grip point (_low_round.py)
def low_open(sess, d, got, turns, wide, more) -> list:
    """[(hand, yaw, pitch, shape, opening in mm)] at which the check that refuses a move lets the open hand stand over the middle of the thing at the lowest height at which the digits meet it.  more: how much wider than the thing."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if not pts or getattr(sess.ad, "openings", None) is None:
        return []
    a, b, out = F.at(sess, d["base"]), F.at(sess, d["top"]), []
    x, y = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    for h in [q for q in ("left", "right") if q in tuple(sess.ad.hands(sess.bs))]:
        for t in turns:
            for p, s, lo, _hi in got:
                R = HW.rot_ypr(float(t), p, 0.0)
                q = HW.quat(R)
                r = sess.ad.openings(sess.bs, h, {s: (HW.shift([x, y, lo], q, C.of_hand(pts[s], h), -1.0), HW.rot(q))}, {s: tuple(sorted(round(1e3 * (wide + m)) for m in more))})
                o = (r or {}).get(s) or []
                if o:
                    out.append((h, t, p, s, round(1e3 * min(o))))                # the narrowest: the furthest from what is beside it (by hand 65 mm for 60 mm of glass)
    return out


def low_words(ways, most) -> str:
    """In place of the two sentences that end "in none"."""
    s = (" Beside it there is no turn asked (yaw_deg 0, 30, 60, 90 to either side) in which a hand is clear with 2 mm of air all the while it closes. Open only, by the check that refuses a move: ")
    for h in ("left", "right"):
        v = {}
        for w, t, p, k, o in ways:
            if w == h:
                v.setdefault(f"fingers forward, palm down, pitch_deg {p:.0f}, {k} open {o:.0f} mm (value {2.0 * o / most[k] - 1.0:.2f})", []).append(str(t))
        s += f"{h} hand: " + ("; ".join(f"{w}: yaw_deg {', '.join(tt)}" for w, tt in v.items()) or "in none") + ("; " if h == "left" else ".")
    return s
