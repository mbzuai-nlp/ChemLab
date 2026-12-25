"""two switches about the ways of holding the hand that are named to an empty hand.

HOST2_WAYS_BODY=1 (default 0): a named way is one in which the whole robot has room.  "Turned otherwise, its grip point there, it stands clear with .." and "turned about the vertical it does" looked at
the hand and its wrist alone.  Standing at the standards cabinet (shelf at z 0.36, the next shelf 0.29 m over the bottles) the only way named was "fingers down, palm back": there the head is 31 mm inside
the cabinet, and the policy went to it four times in both tries of run4's first round (lab 2, k 7).  Of run3's moves to a named place in a named turn about one in ten ended at the arm, the head or the
trunk.  Now each named way is asked once more with the body's own look at a move's goal (bodies.stands_so: the joints and every link; no way there is looked for); one that has no room is not named.

HOST2_PICK_TURN_NEAR=1 (default 0): a standing thing with something beside it nearer than a finger's room: the first message says how a hand does stand clear at it.  The heights of the facts' line are those
of a hand with nothing beside it ("walls and things beside it not counted").  run3, all labs: a pick of a freely standing thing with less than 45 mm on its left or right was done 39 of 77 times, with
more 365 of 459.  The ways are _facts.turned_in's (_clear_turn.ways_in): first those without a turn about the vertical, else the turned ones."""
from __future__ import annotations

import contextlib
import os

BODY, NEAR, NEAR_M = "HOST2_WAYS_BODY", "HOST2_PICK_TURN_NEAR", 0.045          # an open finger beside a thing: 20 mm thick, 15 to 20 mm off its wall (labtask/cap_spot.ALL_ROUND_M)


def body_on() -> bool:
    return (os.environ.get(BODY) or "0") not in ("0", "")


def near_on() -> bool:
    return (os.environ.get(NEAR) or "0") not in ("0", "")


def up_on() -> bool:
    """HOST2_WAYS_UP=1 (default 0): the ways named to an empty hand at a pick are looked for further up than the quick look's own height (_clear_turn.ways_in), and those whose closing thumb and
    finger meet a wide bottle itself are named before those that close on its cap.
    Lab 2's zinc standard in the cabinet (k 7): three ways were named, all of the right hand turned 30 deg; by hand 0 of 6 took the bottle, thumb on the bottle and fingers on the cap each
    time, and run5's closings so were held in 0 of 13.  Not named was the hand straight on, pitch 15, pinch at z 0.435: clear from there to 0.487, but the quick look said 0.427 and only 0.427 and 0.431
    were asked.  By hand 5 of 5; the other two now named for the right hand 1 of 1 each; run4's policy took it so."""
    return (os.environ.get("HOST2_WAYS_UP") or "0") not in ("0", "")


def on_thing(sess, d, C, hand):
    """f(shape, (yaw, pitch, roll), height of the grip point) -> True: the closing thumb and a finger both meet the bottle under its cap, False: one side meets the cap first, None: not known
    (bodies/<body>/parts_met.py, checked on 619 closings: _glass_or_cap).  None instead of f: no pick of a capped thing wider than 32 mm, or a body that does not say."""
    import importlib

    from . import _facts as F, _glass_or_cap as GC

    cap = d.get("cap")
    if not up_on() or not cap or not cap["on"] or 2e3 * float(d["r"]) <= GC.WIDE_MM or (getattr(sess, "step", None) or {}).get("verb_class") != "pick":
        return None
    try:
        PM = importlib.import_module(C.__name__.rpartition(".")[0] + ".parts_met")
    except ImportError:
        return None
    foot, lo, top = (F.at(sess, p)[2] for p in (d["base"], cap["lo"], cap["hi"]))
    mm = lambda z: int(round(1e3 * (z - foot)))  # noqa: E731
    from . import _shoulder as SH                                                 # HOST2_CAP_SHOULDER: with the bottle's real outline; palm down: also 5 mm beside and 3 mm higher or lower
    ol = SH.outline(sess, d, mm(lo))

    def f(shape, ypr, z, told=False):
        if shape not in GC.SHAPES or abs(float(ypr[1]) - 45.0) < 1.0:                # the hand 45 deg down: right in 10 of 15 only
            return None
        up = tuple(round(float(x), 3) for x in C.up_in_hand(float(ypr[1]), float(ypr[2]) if hand == "left" else -float(ypr[2])))
        g = PM.both_on_glass(shape, up, round(1e3 * float(d["r"]), 1), round(1e3 * float(cap["r"]), 1), mm(lo), mm(top), mm(z), mm(z), *((ol,) if ol else ()))
        ok = g[1 if ol and abs(float(ypr[2])) < 45.0 else 0][0]
        return "may" if told and not ok and g[0][0] else ok                      # at the place itself both sides meet the bottle, 5 mm beside it one ends on the cap (4 of 5 such closings: both on the bottle)
    return f


def of_hand(part, hand) -> bool:
    """A link of this hand itself: openings() has said that it stands clear."""
    return str(part or "").startswith(f"{hand}_hand_")


class Few:
    """HOST2_FALLEN_FEW: the looks "has the whole robot room there" may end in "no" so many times in one search; after that nothing is asked any more and cut is True: who searches then knows
    that not everything was asked.  A count and no clock: the same place gives the same words, however busy the machine is.  Only within `with noes(n)`; elsewhere all is asked, as before."""

    def __init__(self, n):
        self.left, self.cut, self.asked = int(n), False, 0


_FEW: list = []


@contextlib.contextmanager
def noes(n):
    """n <= 0: no limit"""
    f = Few(n if n > 0 else 10 ** 9)
    _FEW.append(f)
    try:
        yield f
    finally:
        _FEW.pop()


def counted(ask) -> bool:
    """ask() -> has it room; False without asking once the search it belongs to (noes()) has had its number of "no"."""
    f = _FEW[-1] if _FEW else None
    if f is None:
        return ask()
    if f.left <= 0:
        f.cut = True
        return False
    f.asked += 1
    ok = ask()
    f.left -= not ok
    return ok


def has_room(ad, bs, hand, xyz, R, shape, open_m) -> bool:
    """Whether arm, waist, trunk and head too have room with this hand's grasp point at xyz, turned R (action frame).  A body that does not say: yes, as before."""
    f = getattr(ad, "stands_so", None)
    if f is None:
        return True
    def ask():
        r = f(bs, hand, xyz, R, shape, open_m)
        return bool(r.get("room")) or of_hand(r.get("part"), hand)
    return counted(ask)


def roomy(ad, bs, hand, places, r) -> dict:
    """openings()' answer r = {shape: [openings]} for places = {shape: (xyz, R)}, without the shapes in which the rest of the robot has no room (switch 0: r itself).  The rest of the robot is asked
    with the hand open as far as it stands clear."""
    if not body_on() or not r:
        return r
    return {s: (v if v and has_room(ad, bs, hand, *places[s], s, max(v)) else []) for s, v in r.items()}


def unit_on() -> bool:
    """HOST2_NEAR_IN_UNIT=1 (default 0; with HOST2_PICK_TURN_NEAR=1): the sentence also for a thing held in an instrument, where one hand has room beside its neighbour and the other
    has not.  Before, the heights' line named "palm left or right" alike there and low_turned says nothing as soon as one way with the fingers forward is clear: a tube at the gas sorption
    analyser's port, the next one 5 mm on its right, was taken 9 of 11 times with the palm on its free side and 0 of 22 with the palm between the two (run4, run5)."""
    return os.environ.get("HOST2_NEAR_IN_UNIT", "0") == "1"


def wanted(text) -> bool:
    """The line of heights over the surface the thing stands on, that looks at nothing beside it (not the one of a rack, not that of an instrument)."""
    t = text or ""
    if unit_on() and "before the hand itself touches what stands round it" in t:
        return True
    return "before the hand itself touches the surface it stands on" in t


def beside(sess, d) -> list:
    """[(direction, mm, what)]: what stands nearer than a finger's room on the left or right of the thing d, level with its middle, nearest first."""
    from rua.host2.manual import agent_facts
    from rua.isaac import clearance as CL, observe as OB

    r = max(d["r"], float(d["spec"].get("max_extent_m") or 0.0)) or 0.03
    m = CL.measure(sess.inner, OB.T_world_base(sess.inner), d["top"], d["axis"], r, d["base"] + d["axis"] * 0.5 * d["h"], skip_names=(d["n"], f"{d['n']}_cap"))
    return sorted(((n, float(h[0]), agent_facts(h[1])) for n, h in m["side"] if h is not None and n in ("+y", "-y") and h[0] < 1e3 * NEAR_M), key=lambda x: x[1])


def few(ways, most=2) -> list:
    """At most `most` ways of turning the hand (all their shapes): the one with the lowest grip point first, then those with the most openings (12-23: the list was the longest addition to
    the first message of a standard bottle, about 40 tokens a way)."""
    by = {}
    for w in ways:
        by.setdefault(tuple(w[1]), []).append(w)
    if len(by) <= most:
        return list(ways)
    room = lambda k: max(len(w[4]) for w in by[k])  # noqa: E731
    first = min(by, key=lambda k: (min(w[3] for w in by[k]), -room(k)))
    keep = [first] + sorted((k for k in by if k != first), key=lambda k: -room(k))[: most - 1]
    return [w for w in ways if tuple(w[1]) in keep]


def palm_said(text) -> str:
    """HOST2_NEAR_PALM_SAID=1 (default 0): a turn whose roll is 45 deg or more also in the words move() itself uses (hand_words): "fingers forward, palm right, yaw_deg 0, pitch_deg 0,
    roll_deg -90: tip at z 1.494".  The calcination's sorption tube (k 75): the line named that turn, two of three tries went there with palm='left' and stood 10 mm inside the next tube."""
    if (os.environ.get("HOST2_NEAR_PALM_SAID") or "0") in ("0", "") or not text:
        return text
    import re

    from rua.host2 import hand_words as HW

    def f(m):
        ypr = tuple(float(m.group(i)) for i in (1, 2, 3))
        q = HW.quat(HW.rot_ypr(*ypr)); w = HW.facing(q) if abs(ypr[2]) >= 45.0 else ""
        if w:                                                                 # only where the words alone are this very turn (yaw 60: they turn the hand 15 deg off it)
            q1 = HW.turned(None, *(x.split(" ", 1)[1] for x in w.split(", ")))
            w = w if abs(sum(float(b) * float(c) for b, c in zip(q, q1))) > 0.99966 else ""                 # 3 deg
        return (f"{w}, " if w else "") + m.group(0)          # in front: first_text.WAY_SHAPE reads "roll_deg N: shape"
    return re.sub(r"yaw_deg (-?\d+), pitch_deg (-?\d+), roll_deg (-?\d+):", f, text)


def in_words(f):
    import functools

    @functools.wraps(f)
    def g(*a, **k):
        return palm_said(f(*a, **k))
    return g


@in_words
def line(sess, cid, d) -> str:
    """The sentence behind the heights; "" when nothing stands near, or the body does not say."""
    from . import _clear_turn as CT, _facts as F

    if not near_on() or d["held"] or d["tilt"] >= F.LEANS_IN_DEG:
        return ""
    by = beside(sess, d)
    if not by:
        return ""
    out, of, met = [], {}, []
    for h in [x for x in ("left", "right") if x in tuple(sess.ad.hands(sess.bs))]:
        r = F.turned_in(sess, d, h)
        if r is None:
            return ""
        v = few(r[1])
        met.append(f"{h}" if v and (f := on_thing(sess, d, F.closing(sess), h)) and all(f(w[2], w[1], w[3]) for w in v) else "")
        n, m = (len({tuple(w[1]) for w in x}) for x in (v, r[1]))
        of[h] = f" ({n} of {m} ways)" if n < m else ""
        out.append((h, v))
    what = " and ".join(f"{mm:.0f} mm on its {'left' if n == '+y' else 'right'}" for n, mm, _w in by)
    looked = "the hand, its wrist, the arm and the rest of the robot looked at, not the way there" if body_on() else "the hand and its wrist looked at, not the arm's way there"
    from . import _cold as CR
    head = CR.near_head(cid, looked) if CR.on() else f" Beside {cid} there are only {what}. With that counted ({looked}) and its grip point over the middle of {cid}, "
    if not any(v for _h, v in out):
        return head + "no hand stands clear between its middle and 4 mm under its top, with the fingers forward or turned about the vertical by 30, 60 or 90 deg to either side."
    from . import _early_touch as ET
    e = ET.sentence([t for _h, v in out for t in ET.flat(None, [CT.say_ways(v, None, sess.ad)] if v else [])], 2.0 * d["r"], cid)
    if up_on() and any(met) and all(m for m, (_h, v) in zip(met, out) if v):
        head += f"its thumb and a finger closing on {cid} below its cap, "
    from . import _shoulder as SH                                                 # (HOST2_CAP_SHOULDER)
    tail = SH.on_cap(cid, {h: [("{} at yaw_deg {:.0f}, pitch_deg {:.0f}, roll_deg {:.0f}".format(w[2], *w[1]), f(w[2], w[1], w[3], told=True)) for w in v] for h, v in out if v and (f := on_thing(sess, d, F.closing(sess), h))}) if SH.on() else ""
    from . import _way_told as WT                                                 # (HOST2_WAY_TOLD)
    tail += WT.said(sess, d, out)
    from . import _open_now as ON                                                 # HOST2_OPEN_NOW: the hand as open as it is now
    tail += ON.said(sess, d, out)
    from . import _press_ways as PW                                               # (HOST2_WAYS_PRESS)
    tail = PW.higher_all(sess, d["n"], out) + tail
    if CR.on():
        return head + "a hand stands clear at: " + CR.by_hand({h: CT.by_ways(v, None, sess.ad) for h, v in out}) + "." + tail + (f" {e[0].upper() + e[1:]}." if e else "")
    return head + "a hand stands clear at: " + ". ".join(f"{h.capitalize()} hand{of[h]}: {CT.say_ways(v, None, sess.ad) or 'at none (fingers forward, or 30, 60, 90 deg to either side)'}" for h, v in out) + "." + tail + (f" {e[0].upper() + e[1:]}." if e else "")
