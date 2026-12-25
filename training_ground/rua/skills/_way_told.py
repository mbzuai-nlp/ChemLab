"""(HOST2_WAY_TOLD=1, default 0 = the words as before): a named hold of an empty hand to which there is no way.

Acetanilide k 39, the aniline bottle in the toxics cabinet: "a hand stands clear at: Left hand: yaw_deg 0, pitch_deg 0, roll_deg -90: pinch at z 0.412".  The hand stands clear there, but six moves of three turns ended "in its way:
toxics_cabinet; no way around was found".  The list ends at the first turn that is clear (fingers forward), so no turned hold was asked; by hand it went at yaw 28, pitch 22, palm down.
Rare: of 161 first moves to a named hold in run5 and the rehearsal 2 ended so.
Now each named turn is put to move()'s own search for a way, from where the hand is, its fingers in the hold's shape.  Has none of a hand's holds one, the turned ones are asked too, and those with a way are named; what is left without one
says so.  The search is limited in time and may answer otherwise the next time, so "none" is asked twice.  Facts; no judge, no motion."""
from __future__ import annotations

import os

ASKED = 4          # turns of one hand put to that search at most


def on() -> bool:
    return os.environ.get("HOST2_WAY_TOLD", "0") == "1"


def there(sess, d, h, mid, w) -> bool | None:
    """Does move() find a way for that empty hand to the hold w = (turn, (yaw, pitch, roll), shape, z, openings)?  None: this body does not say."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    ask = getattr(sess.ad, "way_in", None)
    if ask is None:
        return None
    C, pts = F.closing(sess), F.shape_points(sess)
    R = HW.rot_ypr(*(float(a) for a in w[1]))
    xyz = HW.shift([float(mid[0]), float(mid[1]), float(w[3])], HW.quat(R), C.of_hand(pts[w[2]], h), -1.0)
    return any(ask(sess.bs, h, [float(c) for c in xyz], R, w[2], min(w[4])) for _i in (0, 1))


def with_way(sess, d, h, mid, ways, turned) -> list:
    """ways, or in their place the turned ones that have a way when none of them has; sess._no_way[(thing, hand)]: the turns named that have none.  turned(): the same question for the hand turned about the upright."""
    kept = sess.__dict__.setdefault("_no_way", {})
    kept[(d["n"], h)] = set()

    def ask(rows, most):
        first = {}
        for w in rows:
            first.setdefault(tuple(w[1]), w)
        return {y: there(sess, d, h, mid, w) for y, w in list(first.items())[:most]}
    got = ask(ways, ASKED)
    if None in got.values() or any(got.values()):
        kept[(d["n"], h)] = {y for y, ok in got.items() if ok is False}
        return ways
    more = [w for w in turned() or [] if tuple(w[1]) not in got]
    new = {y for y, ok in ask(sorted(more, key=lambda w: abs(w[0])), ASKED).items() if ok}
    if new:
        return [w for w in more if tuple(w[1]) in new]
    kept[(d["n"], h)] = set(got)
    return ways


def said(sess, d, out) -> str:
    """Behind the list of holds out = [(hand, ways named)]."""
    if not on():
        return ""
    kept, s = sess.__dict__.get("_no_way") or {}, ""
    for h, v in out:
        no = [y for y in dict.fromkeys(tuple(w[1]) for w in v) if y in kept.get((d["n"], h), ())]
        if no:
            s += f" From where the {h} hand is now no way was found to " + ("it" if len(no) == len({tuple(w[1]) for w in v}) == 1 else "any of its holds" if len(no) == len({tuple(w[1]) for w in v}) else
                                                                            "its hold with " + " or ".join("yaw_deg {:.0f}, pitch_deg {:.0f}, roll_deg {:.0f}".format(*y) for y in no)) + "."
    return s
