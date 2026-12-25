"""what a hand that closed at a leaf's grip has between its digits, and the room past the leaf's free edge.

HOST2_HELD_ON (default 0).  A pinch on the bar of a cupboard's leaf and a pinch on the bar AND the leaf's edge beside it read nearly the same ("its door_right's grip with the leaf's edge is between
its thumb and its fingers"), and behave otherwise: run4 rounds 1 to 4 and an earlier version's trip, turns of more than 15 deg about the hinge at cabinet leaves: the bar alone went along 21 of 24 times, with the edge or the outer
side in the hand 11 of 49 (it left the hand after 2 to 5 deg); by hand in lab 4 (k 94): 4 deg against 69.  It happens where the leaf beside it stands open: the wide hand reaches past the free edge.
1: the reply of the closing says which digit is on what and how wide the grip itself is (the opening of the hand stands before it); the start text of a leaf to be opened says how far the free edge is from
the grip when a digit fits past it, and how wide a hand round the grip reaches past it.  Measured facts; nothing the hand does changes.  Knows no body: a digit is what facts.digit calls one."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_HELD_ON"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
TOUCH_N = 0.3
FREE_MM = (25, 50, 100)                # a digit is some 20 mm thick: less room than the first of these past the edge is none
OFF_M = 0.005                          # the room is looked at from this far past the edge
SHUT_RAD = math.radians(5.0)           # past the edge of a leaf that stands open there is always room: said of a shut one only


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def name_of(link) -> str | None:
    return next((d for d in DIGITS if d in str(link)), None)


def piece(met) -> str:
    """facts.met's words -> 'grip' | 'edge' | 'outer side' | 'inner side' | ''."""
    s = str(met or "").split(" (")[0]
    return "grip" if s.endswith("'s grip") else next((p for p in ("edge", "outer side", "inner side") if f", {p}" in s), "")


def _and(w) -> str:
    w = list(w)
    return ", ".join(w[:-1]) + " and " + w[-1] if len(w) > 1 else w[0]


def words(on_, wide_mm) -> str:
    """on_: {digit: {pieces it presses on}}.  ': the grip alone' | ': the thumb is on the leaf's edge, index and middle are on the grip, which itself is 16 mm wide' | '' (one side only, or no grip)."""
    on_ = {d: p for d, p in on_.items() if p - {""}}
    if "thumb" not in on_ or len(on_) < 2 or not any("grip" in p for p in on_.values()):
        return ""
    if all(p == {"grip"} for p in on_.values()):
        return ": the grip alone"
    say = {}
    for d in sorted(on_, key=DIGITS.index):
        say.setdefault(_and(["the grip"] * ("grip" in on_[d]) + [f"the leaf's {p}" for p in ("edge", "outer side", "inner side") if p in on_[d]]), []).append("the thumb" if d == "thumb" else d)
    return ": " + ", ".join(f"{_and(ds)} {'is' if len(ds) == 1 else 'are'} on {p}" for p, ds in say.items()) + (f"; the grip itself is {wide_mm:.0f} mm wide" if wide_mm else "")


def wide(box, line) -> float:
    """How wide (mm) the grip is between the thumb and the fingers: the side of its box nearest that line, its long side left out (by hand 20:21: along the line itself, askew with the thumb on
    the leaf's edge, a bar of 16 x 16 mm read 22)."""
    _c, R, h = box
    u, R = np.asarray(line, float), np.asarray(R, float)
    return 2e3 * float(h[max((i for i in range(3) if i != int(np.argmax(h))), key=lambda i: abs(float(R[:, i] @ u)))])


def add(sess, m, out, r) -> dict:
    """The reply of a closing with the grip between the digits (facts.after_call): r["between_on"], and "the fingers touch .." without what is said there."""
    if not on() or "grip" not in str(r.get("between")):
        return r
    from rua.skills import _reward as RW
    from rua.skills.door import facts as DF
    from rua.skills.door import swing as SW

    P, _unit, _name, v, _goal = m
    root, links = RW.part_links(sess.inner, {"mem": sess.reward_mem, "lookups": RW._lookups(sess)}, sess.step["instrument"], sess.step["gesture"]["joint"])
    by, at = {}, {"thumb": [], "finger": []}
    for c in RW.touches_of(sess)():
        d = name_of(c.get("link"))
        if d is None or c.get("hand") != out.get("hand") or c.get("at") is None or float(c.get("n") or 0.0) < TOUCH_N or not SW.on_part(c.get("prim"), root, links):
            continue
        by.setdefault(d, set()).add(piece(DF.touched(sess, c.get("prim"), c["at"], m)))
        at["thumb" if d == "thumb" else "finger"].append(np.asarray(c["at"], float))
    w = None
    if at["thumb"] and at["finger"] and getattr(sess, "_swing_grip", (None,))[0] is not None:
        g, B = P.move(sess._swing_grip[0], v - P.v0), P.boxes(v)
        w = wide(min(B, key=lambda b: float(np.linalg.norm(b[0] - g))), np.mean(at["finger"], axis=0) - np.mean(at["thumb"], axis=0))
    s = words(by, w)
    if not s:
        return r
    told = {p for ps in by.values() for p in ps}
    left = "; ".join(x for x in str(r.get("fingers_on") or "").split("; ") if x and piece(x) not in told)
    r = {k: x for k, x in r.items() if k != "fingers_on"}
    return dict(r, between_on=s, **({"fingers_on": left} if left else {}))


# ------------------------------------------------------------------------------------------------ the start text
def edge_at(g) -> dict | None:
    """{"from_mm": the free edge from the grip's middle, "p": the edge at the grip's height, "to": the way past it, "n": the leaf's normal, "t": half its thickness}; None: no bar with room behind it on a shut, hinged leaf."""
    L, b = g.get("leaf"), g.get("grip")
    if g.get("type") != "revolute" or not L or not b or g.get("point") is None or not (g.get("gap") or 0.0) > 0.005 or abs(float(g.get("v") or 0.0)) > SHUT_RAD:
        return None
    a, c, X, h = np.asarray(g["axis"], float), np.asarray(L["c"], float), [np.asarray(x, float) for x in L["ax"]], [float(x) for x in L["h"]]
    k = int(np.argmin(h))
    i = min((j for j in range(3) if j != k), key=lambda j: abs(float(X[j] @ a)))
    u = X[i] * (1.0 if float((c - np.asarray(g["point"], float)) @ X[i]) >= 0 else -1.0)
    d = h[i] - float((np.asarray(b["c"], float) - c) @ u)
    if not 0.0 < d < 0.5 * h[i]:                       # the grip stands in the leaf's middle or on its hinge side: no hand on it is near the edge
        return None
    z = X[3 - i - k]
    return {"from_mm": 1e3 * d, "p": c + u * h[i] + z * float((np.asarray(b["c"], float) - c) @ z), "to": u, "n": X[k], "z": z, "t": h[k]}


def beside(sess) -> str | None:
    """The other leaf of the same unit that stands open now, by its name."""
    from rua.skills.door import facts as DF
    mine = str(sess.step["gesture"].get("part") or sess.step["gesture"].get("joint") or "")
    for name, j, _P in DF.others(sess):
        v = sess.inner.attach_gestures().runner.joint_value(sess.step["instrument"], j)
        if "door" in name and "door" in mine and v is not None and abs(float(v)) > SHUT_RAD:
            return name
    return None


def line(sess, g, room=None) -> str | None:
    """'The leaf's free edge is 40 mm beside the grip's middle, past it 100 mm or more are free (door_left beside it stands open): a hand round the grip that is open wider than 80 mm reaches past that edge.'"""
    if not on():
        return None
    e = edge_at(g)
    if e is None:
        return None
    free = [mm for mm in FREE_MM if (room or _room)(sess, e, 1e-3 * mm)]
    if FREE_MM[0] not in free:
        return None
    nb = beside(sess)
    return (f"The leaf's free edge is {e['from_mm']:.0f} mm beside the grip's middle, past it {max(free)} mm or more are free" + (f" ({nb} beside it stands open)" if nb else "")
            + f": a hand round the grip that is open wider than {2 * e['from_mm']:.0f} mm reaches past that edge.")


def _room(sess, e, deep) -> bool:
    """Is a box past the edge free: `deep` along the way past it, the leaf's thickness, 60 mm high at the grip's height?  The robot does not count."""
    import carb
    from omni.physx import get_physx_scene_query_interface

    from rua.skills.door import swing as SW
    met = []

    def rep(hit):
        p = str(hit.rigid_body or hit.collision)
        if "/Articulations_robot" not in p:
            met.append(p)
        return True
    x, y, z, w = SW.mat_quat(np.stack([e["to"], e["n"], np.cross(e["to"], e["n"])], axis=1))
    c = np.asarray(e["p"], float) + e["to"] * (OFF_M + 0.5 * deep) + np.asarray(sess._o0(), float)
    get_physx_scene_query_interface().overlap_box(carb.Float3(0.5 * deep, float(e["t"]), 0.03), carb.Float3(*[float(q) for q in c]), carb.Float4(x, y, z, w), rep, False)
    return not met
