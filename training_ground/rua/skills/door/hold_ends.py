"""HOST2_HOLD_ENDS=1, default 0: on what a hand closes in the ways the text names at a door's or lid's grip.

The text says in which ways an OPEN hand stands clear round the grip, not what the fingers end on when it closes there.  run5's first turns after a closing (rua/bodies/*/closes.py in a picture of leaf and grip,
grip point at the grip's middle): where a finger ends on the grip the leaf went along in 198 of 200; where the fingers end on the leaf beside it, not in the 21 at the gas cabinet's right leaf (run5 and run6
together 1 of 64), and that way stood first in the text of that leaf.  Said only where one of the named ways ends so, and only what thumb and fingers end on."""
from __future__ import annotations

import os

import numpy as np


def on() -> bool:
    return os.environ.get("HOST2_HOLD_ENDS", "0") == "1"


def _on(v) -> str:
    s = {None: "nothing", "it": "the grip", "leaf": "the leaf"}.get(v) or str(v)
    if s.split("/")[-1] == "base_link":                         # "the fingers on base_link" (X-ray instrument, k 354): the name of no thing; as the other lines of the facts call it
        from rua.host2 import one_word as OW
        return OW.room_words()
    return s


def words(e) -> tuple:
    """(a finger ends on the grip, what is said) of {digit: what it ends on}."""
    f = sorted({_on(v) for d, v in e.items() if d != "thumb"})
    return any(v == "it" for d, v in e.items() if d != "thumb"), f"the thumb ends on {_on(e.get('thumb'))}, the fingers on {' and '.join(f)}"


def told(rows) -> list:
    """rows: [(hand, fingers, palm, shape, {digit: ..})] of the ways named -> the line, or none when a finger ends on the grip in each of them."""
    bad, good = {}, 0
    for h, f, m, s, e in rows:
        ok, w = words(e)
        good += ok
        if not ok:
            bad.setdefault((f"fingers {f}, palm {m} ({s})", w), []).append(h)
    if not bad:
        return []
    n = len({h for h, *_ in rows})
    return ["When the hand closes there: " + "; ".join(f"{t}{'' if len(hs) == n else ' of the ' + hs[0] + ' hand'}: {w}, not on the grip"
                                                       for (t, w), hs in bad.items()) + ("; in the other ways named a finger ends on the grip." if good else ".")]


def lines(sess, P, v, opens) -> list:
    """_lines, and nothing where the body cannot say it: the lines after this one stay."""
    try:
        return _lines(sess, P, v, opens)
    except Exception:  # noqa: BLE001
        return []


def _lines(sess, P, v, opens) -> list:
    """opens: {(hand, fingers, palm): {shape: [openings (m) with which it stands clear at the middle of the grip]}} (facts.fits_at)."""
    from rua.host2 import hand_words as HW
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills import _facts as AF

    C, pts = AF.closing(sess), AF.shape_points(sess)
    if not opens or C is None or not hasattr(sess.ad, "ends_at"):
        return []
    c, _R, h_ = P.boxes(v)[grip_index(P)]
    p = np.asarray(sess.ad.to_action(sess.bs, np.asarray(c, float) + np.asarray(sess._o0(), float)), float)
    rows = []
    for (h, f, m), ways in opens.items():
        R = HW.rot(HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0]))
        for s, w in ways.items():
            e = sess.ad.ends_at(sess.bs, h, s, R, p, np.asarray(h_, float), np.asarray(C.of_hand((pts or {}).get(s) or C.grip_from_point(s), h), float), w)
            if e is None:
                return []
            rows.append((h, f, m, s, e))
    return told(rows)
