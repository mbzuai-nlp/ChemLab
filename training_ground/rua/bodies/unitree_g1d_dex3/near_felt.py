"""HOST2_NEAR_FELT=1 (default 0; only together with HOST2_THING_FELT): a motion ends, and goes back to the touch, when any OTHER vessel that stands free begins to go over, not only the step's own.

What was wrong.  thing_felt.py feels the step's own thing and nothing else; a vial, a cuvette or a flask beside the way goes over from hundredths of a newton, far under the 14 N of the contact rule, and the
answer says "reached .. in this call vial_2ml_2 was knocked over".  run6 to 20:50 of 12-24: 121 of 1,016 lost tries (6,269 in all) had a neighbour knocked over, none of the 121 was done: pipette 48 of 125
lost, uncap 20 of 92, recap 17 of 167, place 14, pour 8, pick 7, door 5; 25 of the 48 with the pipette in the hand and the move "reached".  Then the step has three more turns.
What it does.  Which things: host2/near_things.py (standing vessels in no holder and no hand).  Once one of them leans TILT_DEG (thing_felt's 5 deg) more than when the motion began, and more than that from
upright, the motion ends there, the joints that moved go back to where they were when it began to lean, BACK_STEPS at most, and the answer names it and what met it: the arm's link, or the thing in the hand.
A closing hand feels its neighbours too, not what stands within GRASP_M of the point it closes on (that it means to take); what a hand gets between thumb and finger goes along with it.  Fingers near such a thing go at a third of their rate, as near the own one.
With what a real robot knows it: its cameras (head and wrists).  5 deg are 2.7 mm at the top of a 2 mL vial, 5 pixels for the wrist's camera at 0.3 m, 2 for the head's at 0.7 m.  So the lean is looked at
FRAME_S apart and acted on one frame later, not in every physics step; nothing finer than the 5 deg is used or told.  Not modelled: a thing that no camera sees.  A push of hundredths of a newton no hand feels.
Not touched: the judge, the contact rule, the way finder, the step's own thing."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

ENV = "HOST2_NEAR_FELT"
BEGINS_DEG, STANDS_DEG = 0.5, 20.0            # from here on it is being pushed: the way back is kept; a thing that leans more when the motion begins is not one that stands
CLOSE_M = 0.08                                # fingers that end within this of its axis go slowly
FRAME_S = 1.0 / 30.0                          # the cameras' rate; what is seen is acted on one frame later
GRASP_M = 0.06                                # what a closing hand has between its fingers: its axis within this of the point they close on


def on() -> bool:
    from . import thing_felt as TF
    return TF.on() and os.environ.get(ENV, "0") == "1"


def _poses(ses, ks) -> tuple:
    """(places, up axes) of these things, world"""
    f = getattr(ses, "felt_pose", None)
    if f is not None:
        r = [f(k) for k in ks]
        return np.array([a for a, _u in r], float), np.array([u for _a, u in r], float)
    t = sys.modules[type(ses).__module__]._np(ses.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[ses._rperm][ks]
    x, y, z, w = t[:, 3], t[:, 4], t[:, 5], t[:, 6]
    return t[:, :3], np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], 1)


def _root(o) -> str:
    return str(o)[:-4] if str(o or "").endswith("_cap") else str(o or "")


def _in_hand(ses, s) -> str:
    return str(ses.holding(s) or ses.gripped(s) or "")


def _off(ses, side, p, up) -> float:
    """how far the point these fingers close on is from the axis of a vessel (its lowest 250 mm)"""
    h, a, u = np.asarray(ses.grip_centre(side), float), np.asarray(ses.to_action(p), float), np.asarray(ses.to_action(p + 0.25 * up), float)
    t = max(0.0, min(1.0, float(np.dot(h - a, u - a)) / float(np.dot(u - a, u - a))))
    return float(np.linalg.norm(h - a - t * (u - a)))


def start(ses, own, closing=None) -> dict | None:
    """At a motion's begin; own: the step's own thing (thing_felt.py's); closing: the hand that closes"""
    names = getattr(ses, "felt_near", None)
    if not names or not on():
        return None
    out = {_root(own), *(_root(x) for s in ses.sense_links for x in (ses.gripped(s), ses.holding(s)) if x)}
    n = [x for x in names if x in ses.obj_names and x not in out]
    if not n:
        return None
    ks = [ses.obj_names.index(x) for x in n]
    p, up = _poses(ses, ks)
    ok = up[:, 2] >= math.cos(math.radians(STANDS_DEG))
    if closing is not None:
        ok &= np.array([_off(ses, closing, a, u) > GRASP_M for a, u in zip(p, up)])
    if not ok.any():
        return None
    n, ks = [x for x, o in zip(n, ok) if o], [k for k, o in zip(ks, ok) if o]
    return dict(n=n, ks=ks, caps=[ses.obj_names.index(x + "_cap") if x + "_cap" in ses.obj_names else None for x in n], p=p[ok], up=up[ok], trail=[], hit=None, tick=0, seen=None, every=max(1, int(round(FRAME_S / float(getattr(ses, "dt", None) or FRAME_S)))), along=np.zeros(int(ok.sum()), bool))


def _who(ses, m, i) -> tuple:
    """(side, what of it, N): the link that presses most on thing i; none: the thing in the hand that is nearest to it"""
    best = ("", "", 0.0)
    for s, ls in ses.sense_links.items():
        for k in (m["ks"][i], m["caps"][i]):
            if k is not None:
                f = np.linalg.norm(ses.f_raw[1][[ses.si[l] for l in ls], k], axis=1)
                j = int(f.argmax())
                if float(f[j]) > max(best[2], 0.0005):
                    best = (s, ls[j].replace(f"{s}_", "").replace("_link", ""), float(f[j]))
    if best[0]:
        return best
    at = np.asarray(ses.to_action(m["p"][i]), float)
    s = min(ses.sense_links, key=lambda h: (not _in_hand(ses, h), float(np.linalg.norm(np.asarray(ses.grip_centre(h), float)[:2] - at[:2]))))
    return s, f"held {_in_hand(ses, s)}" if _in_hand(ses, s) else "hand", 0.0


def look(ses, m, skip=()) -> tuple | None:
    """Every physics step: None, or (message, fields) as the contact rule gives them"""
    if m is None or m["hit"] is not None:
        return None
    from . import thing_felt as TF
    if m["trail"]:
        m["trail"] = m["trail"][-TF.BACK_STEPS:] + [np.array(ses.q, float)]
    m["tick"] += 1
    if m["tick"] % m["every"]:
        return None
    p, up = _poses(ses, m["ks"])
    c = np.maximum(np.einsum("ij,ij->i", up, m["up"]), up[:, 2])             # what leaned and comes upright was pushed by nobody
    now = np.where(m["along"], 0.0, np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    lean, m["seen"] = m["seen"], now
    if lean is None:
        return None
    i = int(lean.argmax())
    if float(max(lean[i], now.max())) < BEGINS_DEG:
        m["trail"] = []
        return None
    m["trail"] = m["trail"] or [np.array(ses.q, float)]
    if float(lean[i]) < TF.TILT_DEG or m["along"][i]:
        return None
    if any(TF._has(ses, h, m["n"][i]) for h in ses.sense_links):               # it is between a hand's fingers now
        m["along"][i], m["trail"] = True, []
        return None
    s, on_, n_ = _who(ses, m, i)
    if s in skip:
        return None
    m["hit"], way, d = m["n"][i], 1e3 * float(np.linalg.norm((p[i] - m["p"][i])[:2])), float(now[i])
    msg = f"the {s} arm met {m['n'][i]} (on: {on_}): it has gone {way:.0f} mm and {d:.0f} deg since the motion began, pushed by a hand that does not hold it"
    return msg, dict(contact_by=s, contact_on=on_, contact_with=m["n"][i], contact_at=[round(float(v), 3) for v in np.asarray(ses.to_action(p[i]), float)], contact_value=round(d, 1), contact_force_n=round(n_, 2), contact_limit=TF.TILT_DEG, contact_unit="deg",
                     felt=dict(mm=round(way, 1), deg=round(d, 1)), touching=ses.touching(s))


def close_by(ses, m, side) -> bool:
    """one of them stands within CLOSE_M of the point these fingers close on"""
    return m is not None and any(_off(ses, side, p, up) < CLOSE_M for p, up in zip(m["p"], m["up"]))
