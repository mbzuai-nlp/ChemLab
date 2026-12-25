"""Starts whose hands are not wide open (training only): HOST2_START_OPENING=SHARE, default 0 = off.

Why: a verb begins with both hands open 177 mm, and on first turns the policies never set an opening before they move (4 of 1,287 in run3; 0 of 211 on tonight's text): 39 of 100 of those moves ended with
the hand inside something.  What a hand is open is the same number every time, so nothing ever told a policy that it is one of the things to choose.  Here this share of the tries of a pick, a door, a valve,
a regulator and a cap begins with each empty hand in another opening: too narrow for the thing, right for it, or too wide, as it falls.  Only the start differs: the state line says the hand's shape and
opening as always, the facts say with which openings a hand stands clear, the judge and the pay are the same.

Drawn by (start seed, task, verb): the same start again gives the same openings; without a seed, by the episode.  The openings are those the body's own look speaks of (HandBody.TRIED_MM), power and pinch.
Set by the body's own hand control where the hands wait (nothing else moves); as it was, with the reason in the record, when a finger met something or anything moved.
Never in an exam (the driver says that it trains), never beside a near start, never in a hand that has something."""
from __future__ import annotations

import hashlib
import os
import time

ENV = "HOST2_START_OPENING"
CLASSES = ("pick", "door", "valve", "regulator", "uncap", "recap")
SHAPES = ("power", "pinch")


def share() -> float:
    try:
        return min(1.0, max(0.0, float(os.environ.get(ENV) or 0.0)))
    except ValueError:
        return 0.0


def _u(*key) -> float:
    return int(hashlib.sha256("|".join(str(k) for k in key).encode()).hexdigest()[:8], 16) / 16 ** 8


def menu(tried) -> list:
    """[(shape, mm, value)] of every opening but the hand's widest."""
    out = [(s, mm, round(2.0 * mm / max(tried[s]) - 1.0, 3)) for s in SHAPES if tried.get(s) for mm in tried[s]]
    most = max((mm for _s, mm, _v in out), default=0)
    return [x for x in out if x[1] < most]


def draw(key, hands, tried, p) -> dict:
    """{hand: (shape, mm, value)}; {} when this try begins as every verb begins."""
    m = menu(tried)
    if not m or not hands or _u(key, "is it") >= p:
        return {}
    out = {}
    for h in hands:
        rows = [x for x in m if x[0] == [s for s in SHAPES if any(y[0] == s for y in m)][int(_u(key, h, "shape") * len({y[0] for y in m}))]]      # either shape as often, whatever it has openings
        out[h] = rows[int(_u(key, h, "mm") * len(rows))]
    return out


def begin(port, row, sess, key) -> dict | None:
    """On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its facts and state are read.  -> {hand: "pinch 75 mm"} | {"why_not"} | None (not drawn)."""
    if row.get("verb_class") not in CLASSES or sess is None:
        return None
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    hands = [h for h in ad.hands(bs) if not (ad.holding(bs, h) or ad.gripped(bs, h))]
    todo = draw(key, hands, getattr(ad, "TRIED_MM", None) or {}, share())
    if not todo:
        return None
    from . import assist as A
    from .heldstart import Before

    t0, was = time.time(), None
    try:
        was = Before(port, sess)
        for h, (shape, _mm, v) in todo.items():
            o = sess._act_main(ad.validate_action({"control": "hand", "hand": h, "shape": shape, "value": v}))
            if o.get("status") != "reached":
                was.back()
                return {"why_not": f"{h} {shape}: {o.get('status')} {o.get('reason') or ''} {str(o.get('message') or '')[:120]}".strip()}
        gone = A.disturbed(port, was.snap)
        if gone:
            was.back()
            return {"why_not": f"moved {gone[:3]}"}
        if hasattr(sess, "_reward_at"):
            sess._reward_at("start")
        return dict({h: f"{shape} {mm} mm" for h, (shape, mm, _v) in todo.items()}, s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        try:
            if was is not None:
                was.back()
        except Exception:  # noqa: BLE001
            pass
        return {"why_not": f"{type(exc).__name__}: {exc}"[:200]}
