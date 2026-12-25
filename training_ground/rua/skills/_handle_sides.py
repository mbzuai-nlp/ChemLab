"""HOST2_HANDLE_SIDES=1 (default 0 = no word): which way the flat sides of a pipette's handle look, and with which turns of a hand a closed pinch lies flat on them.

The collision shape of every pipette's handle is an upright box, 30 x 26 mm, and a stand's tools hang in it turned by 30 deg from one to the next.  The facts named the box's size and never its
turn, so the 27B took nearly every 10 mL pipette with the fingers straight forward.  Its own grips of the 10 mL pipettes in run5 and run6 (107 with the palm sideways), by the angle between the
line on which thumb and fingers press and the nearest side's normal: 0 to 9 deg: the tip gave way by 5 mm (the middle of 3 grips), 10 to 19 deg: 14 mm (80), 20 to 29 deg: 84 mm (7), 30 to
45 deg: 53 mm (17).  By hand, 12-24: 30 deg beside, the box turned 30 deg in the pinch on the way out of the stand and fell out; flat on it, it stood upright through the same way.

Facts only: the sides' directions, and per hand the ypr at which the pinch is flat on them.  No word on which one to take."""
from __future__ import annotations

import functools
import importlib
import math
import os

import numpy as np


# HOST2_HANDLE_SIDES=2: the same with the line as the pads stand when they have closed on the handle.  Pressing, the thumb bends back further than the fingers' tips: 31 takes of the 10 mL
# pipette in the room: 14.9 deg beside the fingers' direction (14.1 to 19.0; the model of the free fingers: 17.7).  With value 1 the pinch closed 4 to 5 deg aslant at the turn told as square.
PRESSED_LINE_DEG = {"unitree_g1d_dex3": 14.9}


def on() -> bool:
    return os.environ.get("HOST2_HANDLE_SIDES", "0") in ("1", "2", "3")


def sure() -> bool:
    """HOST2_HANDLE_SIDES=3: "there it does not" only when the look that refuses a move says so too, and of a place that is free whether move() finds a way to it.
    Lab 1's hood, ester k 14 and 26: the text said of the right hand's -15 deg "there it does not" (value 1: "at none of them"); by hand it took the pipette there, 7 mm of give, and put it back; it named
    the left hand's 45 deg, and that hand found no way in between the pipettes.  openings() solves ONE posture of arm and trunk (as _opens_sure.py found for another line)."""
    return os.environ.get("HOST2_HANDLE_SIDES", "0") == "3"


@functools.lru_cache(maxsize=None)
def press_line(body, wide_mm) -> float | None:
    """The line from the thumb's pad to the fingers' pads in a pinch closed on something wide_mm thick: deg from the fingers' direction (left hand, palm to the right; + = to the left).  The body's own
    finger model (closing._pad).  None: a body without one."""
    try:
        C = importlib.import_module(f"rua.bodies.{body}.closing")
        S = C.S
        best = None
        for t in np.linspace(0.0, 0.8, 41):
            pads = S.SHAPE_PADS.get("pinch", S.PAD_POINTS) if hasattr(S, "PAD_POINTS") else S.PAD_IN_DP
            f = [C._pad("pinch", float(t), x) for x in (S.OPPOSING.get("pinch") or ("index", "middle")) if x in pads]
            d = sum(np.asarray(v, float) for v in f) / len(f) - np.asarray(C._pad("pinch", float(t), "thumb"), float)
            e = abs(1e3 * float(np.linalg.norm(d)) - wide_mm)
            if best is None or e < best[0]:
                best = (e, d)
        v = C._rot(0.0, -90.0) @ best[1]
        return round(math.degrees(math.atan2(float(v[1]), float(v[0]))), 1) if best[0] < 5.0 and math.hypot(float(v[0]), float(v[1])) > 1e-3 else None
    except Exception:  # noqa: BLE001 - a fact, never the end of a verb's opening
        return None


def box_of(tool_):
    """(width in its x, width in its y) in mm of a handle that is an upright box, else None"""
    p = (tool_.spec.get("parts") or {}).get("handle")
    return None if p is None or p[0] == "cyl" else (1e3 * float(p[2][0]), 1e3 * float(p[2][1]))


def flat_yaws(face_deg, line_deg) -> list:
    """The yaws within 90 deg of straight ahead at which a line line_deg beside the fingers' direction lies along the normal of a box's side (its sides look along face_deg + every 90 deg)."""
    y = [((face_deg + 90.0 * k - line_deg + 180.0) % 360.0) - 180.0 for k in range(4)]
    return sorted(round(v) for v in y if abs(v) <= 90.5)


def words(body, box, face_deg, free=None) -> str:
    """free(hand, yaw, roll) -> True: the arm gets the hand to the held place with that turn and the robot stands clear there (or its openings in words); False: not; None: not to be told."""
    c, s = math.cos(math.radians(face_deg)), math.sin(math.radians(face_deg))
    d = lambda x, y: f"[{x + 0.0:.2f}, {y + 0.0:.2f}]"                     # noqa: E731
    out = f"The handle is a box; seen from above its {box[0]:.0f} mm run along {d(c, s)}, its {box[1]:.0f} mm along {d(-s, c)} (x, y)"
    ln = press_line(body, 28.0)
    if ln is not None and os.environ.get("HOST2_HANDLE_SIDES", "0") in ("2", "3"):
        ln = PRESSED_LINE_DEG.get(body, ln)
    if ln is None:
        return out + "."
    turns = [(h, y, roll, w) for h, sg, roll, w in (("right", -1.0, 90, "right hand, palm left"), ("left", 1.0, -90, "left hand, palm right")) for y in flat_yaws(face_deg, sg * ln)]
    ok = [None if free is None else free(h, y, roll) for h, y, roll, _w in turns]
    say = {"right": "(right hand, palm left)", "left": "(left hand, palm right)"}

    def name(k):                                                            # "ypr [-14, 0, 90] or ypr [76, 0, 90] (right hand, palm left), ypr [41, 0, -90] (left hand, palm right)"
        wide = lambda v: f", {v.removesuffix(NO_WAY)}" if isinstance(v, str) else ""      # noqa: E731
        kind = lambda v: None if v is None else "no way" if isinstance(v, str) and v.endswith(NO_WAY) else bool(v)      # noqa: E731
        at = {h_: [f"ypr [{y}, 0, {roll}]{wide(v)}" for (h, y, roll, _w), v in zip(turns, ok) if h == h_ and kind(v) == k and (kind(v) is None) == (k is None)] for h_ in say}
        return ", ".join(f"{' or '.join(v)} {say[h]}" for h, v in at.items() if v)
    off = {h_: min(abs(y) for h, y, _r, _w in turns if h == h_) for h_ in say}      # flat_yaws names each side's turn within 90 deg of straight ahead: the smallest is how far straight fingers are beside it
    out += ". With the fingers level a closed pinch presses square on two opposite sides of it at these turns: "
    if all(v is None for v in ok):
        out += name(None)
    else:
        out += "; ".join(([f"{name(True)}: there the hand gets to the held place from where the robot stands, and the robot stands clear"] if name(True) else [])
                         + ([f"{name('no way')}: there the hand and the robot stand clear, but in one move from where the hand is now no way to it was found"] if name("no way") else [])
                         + ([f"{name(False)}: there it does not"] if (name(True) or name("no way")) and name(False) else [f"{name(False)}: at none of them does the hand get to the held place with the robot clear"] if name(False) else [])
                         + ([f"{name(None)}: not looked at"] if name(None) else []))
    return (out + f". At other yaws it presses aslant (fingers straight ahead: right hand {off['right']} deg, left hand {off['left']} deg), and the box can turn between the fingers.")


NO_WAY = " / no way"                     # (what free() says of such a place ends so)


def way_to(sess, hand, xyz, R, opens) -> bool:
    """Does move() find a way of this hand, open so in a pinch, from where it is to that place?  Asked at each of these openings until one has a way; True as well where the body does not say."""
    try:
        said = [sess.ad.stands_so(sess.bs, hand, xyz, R, "pinch", float(m), way=True) for m in sorted(opens)[:2]]
    except Exception:  # noqa: BLE001 - a body without that look
        return True
    return any(s.get("way", True) and s.get("room") for s in said) or not any(s.get("room") for s in said)


def free_at(sess, p_w):
    """The free(hand, yaw, roll) of words(): the body's own check of the whole robot with that hand's pinch open round p_w (bodies.HandBody.openings)."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or "pinch" not in pts or not hasattr(sess.ad, "openings"):
        return None
    p = F.at(sess, p_w)

    def free(hand, yaw, roll):
        q = HW.quat(HW.rot_ypr(yaw, 0.0, roll))
        at_ = {"pinch": (HW.shift(p, q, C.of_hand(pts["pinch"], hand), -1.0), HW.rot(q))}
        o = sess.ad.openings(sess.bs, hand, at_, whole=True)
        if sure():
            from rua.skills import _opens_sure as OS
            o = OS.look(sess.ad, sess.bs, hand, at_, o)
            if o is not None and o.get("pinch"):
                return said_open(sess.ad, o["pinch"]) + ("" if way_to(sess, hand, *at_["pinch"], o["pinch"]) else NO_WAY)
        return None if o is None else said_open(sess.ad, o["pinch"]) if o.get("pinch") else False
    return free


def said_open(ad, v) -> str:
    """'pinch open 40 to 55 mm (value -0.37 to -0.13)' of openings in m, as the line "Openings at which .." says them (HOST2_OPEN_GAPS: those between that touch are left out)."""
    return ad.open_words("pinch", v) if hasattr(ad, "open_words") else "pinch open " + ", ".join(f"{1e3 * x:.0f}" for x in v) + " mm"


def _tool(sess, tu):
    """(box, the direction its first sides look, deg in the action frame) of an upright tool, else None"""
    from rua.skills import _facts as F
    box = box_of(tu.tool)
    if box is None:
        return None
    _p, R = sess.inner._tool_pose(tu.name)
    if float(R[2][2]) < 0.98:
        return None
    x = F.way(sess, [float(R[i][0]) for i in range(3)], 3)
    return box, math.degrees(math.atan2(x[1], x[0]))


def line(sess, tu, grip_w=None) -> str | None:
    """The fact for a tool that stands upright in its stand; grip_w: its held place (env frame)."""
    from rua.skills import _terms as TM
    from rua.skills import _facts as F
    from rua.skills._now import FAR_M
    t = _tool(sess, tu)
    near = grip_w is not None and max(abs(float(c)) for c in F.at(sess, grip_w)[:2]) <= FAR_M      # farther than a move goes: "there the hand does not get" would read as a word on the turn (12.6 m)
    return None if t is None else words(TM.body_of(sess), *t, free_at(sess, grip_w) if near else None)


def beside_flat(sess, tu, hand) -> float | None:
    """How many deg the line between the hand's thumb pad and finger pads, as they are now, is beside the nearest side's normal of the handle; None: not at the handle, or not to be told."""
    from rua.skills import _facts as F
    try:
        t = _tool(sess, tu)
        th, fi = (np.asarray(sess.bs._pad(hand, x), float) for x in ("thumb", "index"))
        lo = float(F.at(sess, tu.tool_now()[1])[2])
        c, s = (tu.tool.spec["parts"]["handle"][k] for k in (1, 2))
        if t is None or not lo + float(c[2]) - 0.5 * float(s[2]) - 0.005 <= float(th[2]) <= lo + float(c[2]) + 0.5 * float(s[2]) + 0.005:
            return None
        d = fi - th
        return None if math.hypot(d[0], d[1]) < 0.01 else abs(((math.degrees(math.atan2(d[1], d[0])) - t[1] + 45.0) % 90.0) - 45.0)
    except Exception:  # noqa: BLE001
        return None
