"""HOST2_THING_FELT=1: an arm that moves, and a hand that opens, feel the step's own thing before it goes over.

What was wrong.  The contact rule stops an arm at 14 N, an opening hand at nothing; a 2 mL vial tips from hundredths of a newton, a full 100 mL bottle from about 2 N.  So a hand that did not hold the thing
pushed it over and the answer said "reached" or "opening 50 mm".  run4's rounds 1 to 6: 32 of 503 picks and 13 of 418 places had it knocked over that way, run3 111 of 961 and 17 of 717; of
run3's first shoves the picks whose thing still stood came off 86 times where 76 are expected at the same thing and place (z 4.3).  A closing hand stops (HOST2_CLOSE_ON), a hand with a bottle's loose cap
stops at that bottle (HOST2_OWN_BOTTLE).
What it does.  The step's own thing (host2/free_thing.py sets ses.felt = its scene name; not one in a rack or a pocket), standing in no hand when the motion begins: once it leans TILT_DEG more than it did
then, touched by an arm (elbow to fingertips) whose hand did not have it between thumb and a finger, the motion ends there, the joints that moved go back the way they came to where they were at the touch (the last 0.2 s
at most), and the answer names it.  1 = the lean alone; 2 = also PUSH_M sideways (58 of run4's 341 done picks, where the lean alone stops 26).  0 = as before.
Fingers that open or change their shape within NEAR_M of it go at FINGER_SLOW of their rate.  By hand (lab 1, slot 61, 12-23 21:05 to 21:45): a 2 mL vial pushed over by a moving finger at 0.05 to 0.2 m/s 4 of 5,
with the rule it stood 4 of 4 (it had come to 5 to 7 deg).  A 20 mL vial met by the middle finger that folds from "open" to "tip" (1.5 rad/s, 0.15 m/s at the tip): fell 4 of 4 as before, 8 of 8 with the
stop alone (it has its swing from the blow; six of them with the way back), stood 7 of 7 at a third of the rate with stop and way back.  TOUCH_N is no sense of the hand: 4 mN tip such a vial, no finger feels
that; it says only that it is the robot that touches it.
HOST2_TOP_FELT=1 (default 0; only together with the rule above): a finger that comes DOWN on such a thing ends the motion at the touch, not at 5 deg.  At the rim a 2 mL vial tips from
0.4 N straight down and 4 mN sideways, a 14 N press pins it slanting between finger and bench, and what is pinned jumps out: stopped at 6 and 8 deg it fell 2 of 2 by hand.  "Down on it": the force on the
finger points up more than sideways (a finger that slides down a wall cannot do that: friction 0.75 is 37 deg) and is more than TOP_N and than the thing's weight.  Only for a thing taller than twice its
width (host2/free_thing.py): a crucible does not go over that way, and in run4's done picks 38 motions touched one from above.
HOST2_FELT_UPRIGHT=1 (default 0; only together with the first rule): the lean counts from upright too.  A vessel leans 3 to 8 deg in the grip of a turn; let go it rocks upright, and that way back
counted as 5 deg of being pushed: the turn ended ("swinging the open hand back: .. it has gone 0 mm and 5 deg", 16 of 738 turns with regrip in run5's first hour), or, while the fingers opened, they went back onto
the cap and the hand swung back with it (step traces, 20 mL vial on the hood pad: 2 of 21 turns).  1: the smaller of the two angles, against where it began and against upright."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ENV, ENV_TOP, ENV_UP = "HOST2_THING_FELT", "HOST2_TOP_FELT", "HOST2_FELT_UPRIGHT"
TILT_DEG, PUSH_M, TOUCH_N, LIES_DEG = 5.0, 0.003, 0.0005, 45.0
BACK_STEPS, FORGET_STEPS = 24, 12              # physics steps: the way back to the touch at most; without a touch for so long the touch is forgotten
TOP_N = 0.1                                   # 10 g: a light touch of a fingertip
NEAR_M, FINGER_SLOW = 0.15, 1.0 / 3.0         # so near the thing the fingers go at a third of their rate (0.15 m/s at the tips)


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def top_on() -> bool:
    return on() and os.environ.get(ENV_TOP, "0") == "1"


def _root(o) -> str:
    return str(o)[:-4] if str(o).endswith("_cap") else str(o)


def _pose(ses, k):
    f = getattr(ses, "felt_pose", None)
    if f is not None:
        return f(k)
    from . import kin as KM
    t = sys.modules[type(ses).__module__]._np(ses.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[ses._rperm][k]
    return t[:3], KM.quat_to_mat(t[3:7])[:, 2]


def _weight_n(ses, n, ks) -> float:
    f = getattr(ses, "felt_mass", None)
    if f is not None:
        return 9.81 * sum(float(f(ses.obj_names[k])) for k in ks)
    return 9.81 * float(sys.modules[type(ses).__module__]._np(ses.rv_obj.get_masses()).reshape(-1).astype(float)[ses._rperm][ks].sum())


def _from_above(ses, side, ks) -> tuple:
    """(link, N) of this arm's strongest press down on the thing in this physics step: only links whose force points up more than sideways."""
    ls = ses.sense_links[side]
    f = sum(ses.f_raw[1][[ses.si[l] for l in ls], k] for k in ks)
    d = np.where(f[:, 2] > np.linalg.norm(f[:, :2], axis=1), f[:, 2], 0.0)
    i = int(d.argmax())
    return ls[i], float(d[i])


def _has(ses, side, n) -> bool:
    """The hand has it (or its cap) between thumb and a finger, or holds it."""
    if _root(ses.gripped(side) or "") == n or _root(ses.holding(side) or "") == n:
        return True
    on_ = {f for f, o in ses._digits_on(side).items() if _root(o) == n}
    return "thumb" in on_ and len(on_) > 1


def start(ses, closing=None) -> dict | None:
    """At the start of a motion: what it feels; None: nothing.  closing: the hand that closes: only the vessels beside what it closes on.  near: near_felt.py's (HOST2_NEAR_FELT; 0: None)"""
    from . import near_felt as NF
    m, near = _own(ses) if closing is None else None, NF.start(ses, getattr(ses, "felt", None), closing)
    if near is None:
        return m
    return dict(m or dict(n=None, ks=[], p=None, up=None, touch=None, skip=(), trail=[], clear=0, top=None), near=near)


def _own(ses) -> dict | None:
    """The step's own thing: {k: its number, p, up, free: the hands that do not have it}; None: nothing to feel (off, no such thing, in a hand, lying)."""
    n = getattr(ses, "felt", None)
    if not on() or not n or n not in ses.obj_names:
        return None
    sides = tuple(ses.sense_links)
    if any(_has(ses, s, n) for s in sides):                                  # it goes with a hand
        return None
    k = ses.obj_names.index(n)
    p, up = _pose(ses, k)
    if math.degrees(math.acos(max(-1.0, min(1.0, abs(float(up[2])))))) > LIES_DEG:
        return None
    ks = [k] + ([ses.obj_names.index(n + "_cap")] if n + "_cap" in ses.obj_names else [])
    top = None
    if top_on() and getattr(ses, "felt_slim", True):                         # per hand: from which force on; one that presses already when the motion begins: only a rise counts, so it can leave
        w = max(TOP_N, _weight_n(ses, n, ks))
        top = {s: w + _from_above(ses, s, ks)[1] for s in sides}
    return dict(n=n, ks=ks, p=np.array(p), up=np.array(up), touch=None, skip=(), trail=[], clear=0, top=top)


def look(ses, m) -> tuple | None:
    """One physics step of a running motion: None, or (message, fields) as the contact rule gives them."""
    if m is None:
        return None
    hit = _look(ses, m) if m["n"] else None
    if hit is None and m.get("near"):
        from . import near_felt as NF
        hit = NF.look(ses, m["near"], m["skip"])
    return hit


def _look(ses, m) -> tuple | None:
    f_mat, now, above = ses.f_raw[1], False, None
    for s in ses.sense_links:
        if s in m["skip"]:
            continue
        ls = ses.sense_links[s]
        on_ = np.linalg.norm(sum(f_mat[[ses.si[l] for l in ls], k] for k in m["ks"]), axis=1)
        i = int(on_.argmax())
        if float(on_[i]) > TOUCH_N:
            now = True
            if m["touch"] is None or float(on_[i]) >= m["touch"]["n"]:
                m["touch"] = dict(side=s, on=ls[i].replace(f"{s}_", "").replace("_link", ""), n=float(on_[i]))
            if m.get("top"):
                l, down = _from_above(ses, s, m["ks"])
                if down > m["top"][s] and (above is None or down > above["n"]):
                    above = dict(side=s, on=l.replace(f"{s}_", "").replace("_link", ""), n=down)
    m["clear"] = 0 if now else m["clear"] + 1
    if m["clear"] > FORGET_STEPS:                                            # it was brushed and left: what it does now is not this touch's doing
        m["touch"], m["trail"] = None, []
    elif m["touch"] is not None:                                             # where the robot's joints were since the touch, BACK_STEPS at most
        m["trail"] = m["trail"][-BACK_STEPS:] + [np.array(ses.q, float)]
    q = m["touch"]
    if q is None:
        return None
    p, up = _pose(ses, m["ks"][0])
    way = 1e3 * float(np.linalg.norm((np.array(p) - m["p"])[:2]))
    lean = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(up, m["up"]))))))
    if os.environ.get(ENV_UP, "0") == "1":                                   # what leaned in the grip and rocks upright, let go, was pushed by nobody
        lean = min(lean, math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]))))))
    if above is not None and not _has(ses, above["side"], m["n"]):
        msg = f"the {above['side']} arm came down on {m['n']} (on: {above['on']}) with {above['n']:.1f} N, a hand that does not hold it; it has gone {lean:.0f} deg since the motion began"
        return msg, dict(contact_by=above["side"], contact_on=above["on"], contact_with=m["n"], contact_at=None, contact_value=round(above["n"], 2), contact_force_n=round(above["n"], 2),
                         contact_limit=round(m["top"][above["side"]], 2), contact_unit="N", felt=dict(mm=round(way, 1), deg=round(lean, 1), above=round(above["n"], 2)), touching=ses.touching(above["side"]))
    if lean < TILT_DEG and (os.environ.get(ENV) != "2" or way < 1e3 * PUSH_M) or _has(ses, q["side"], m["n"]):
        return None
    msg = f"the {q['side']} arm met {m['n']} (on: {q['on']}): it has gone {way:.0f} mm and {lean:.0f} deg since the motion began, pushed by a hand that does not hold it"
    return msg, dict(contact_by=q["side"], contact_on=q["on"], contact_with=m["n"], contact_at=None, contact_value=round(lean, 1), contact_force_n=round(q["n"], 2), contact_limit=TILT_DEG, contact_unit="deg",
                     felt=dict(mm=round(way, 1), deg=round(lean, 1)), touching=ses.touching(q["side"]))


def on_it(m, info) -> bool:
    """The motion ended by a contact with the thing it feels (not of an arm that is meant to push)."""
    w = _root(info.get("contact_with") or "")
    return bool(m) and w != "" and w in (m["n"], (m.get("near") or {}).get("hit")) and info.get("contact_by") not in m["skip"]


def back(ses, m, ids) -> bool:
    """The joints that moved go back the way they came, step for step (no faster than they came), to where they were at the touch, BACK_STEPS of the way at most, and stand there: the thing swings back or
    rests against the hand. True when there was a way back."""
    if m and (m.get("near") or {}).get("hit"):
        m = m["near"]
    if not m or not m["trail"]:
        return False
    k, way = getattr(ses, "substeps", 1), m["trail"][::-1]
    for q in way[k - 1::k] or way[-1:]:
        ses.tgt[ids] = q[ids]
        ses._step(k)
    ses.tgt[ids] = way[-1][ids]
    ses._step(max(k, BACK_STEPS - len(way)))
    return True


def finger_pace(ses, m, side) -> float:
    """The share of their rate the fingers of an opening hand go at: FINGER_SLOW when the thing (its lowest 250 mm) is within NEAR_M of the point they close on."""
    if m is None:
        return 1.0
    if m.get("near"):
        from . import near_felt as NF
        if NF.close_by(ses, m["near"], side):
            return FINGER_SLOW
    if not m["n"]:
        return 1.0
    a, h, u = np.asarray(ses.to_action(m["p"]), float), np.asarray(ses.grip_centre(side), float), np.asarray(ses.to_action(m["p"] + 0.25 * m["up"]), float)
    t = max(0.0, min(1.0, float(np.dot(h - a, u - a)) / float(np.dot(u - a, u - a))))
    return FINGER_SLOW if float(np.linalg.norm(h - a - t * (u - a))) < NEAR_M else 1.0


def manual(near=False) -> str:
    """The rule in the manual, behind "grows by more than 14 N".  near: this body feels the vessels beside the way too (near_felt.py)"""
    if not on():
        return ""
    return (", or when an arm that moves, or a hand that opens or closes only part way, has tilted the thing this step works on" + (", or any other vessel of the task that stands free (for these a hand that closes, too)," if near and os.environ.get("HOST2_NEAR_FELT", "0") == "1" else "") + " by 5 deg" + (" or shoved it 3 mm" if os.environ.get(ENV) == "2" else "") + " while no hand holds it and nothing stands round it (the arm or the fingers then go back to where they met it, 0.2 s of their way at most); fingers that open or change their shape within 15 cm of it go at a third of their speed"
            + ("; a finger that comes down on top of such a thing taller than twice its width stops already at the touch (0.1 N, or the thing's own weight where that is more)" if top_on() else ""))
