"""HOST2_SYRINGE_NOW=1 or 2 (default 0; the host reads it, the driver writes down what it is sent): the two-hand syringe draw says where the syringe is, as every other tool's step does.

Why.  Question round on h5 try 5, PLGA 94, 103, 202, 211 (12 tries, 12 x PLUNGER_NOT_TAKEN): the [target] line was "plunger of syringe_10ml_4: 0 of 15 mm drawn so far" in every turn of every try.  Of a
pipette the same line tells its place, its lean, its end and the way there.  k 211, try 2: the syringe stood upright at [0.675, 0.115], the policy took it for a lying one for 20 turns and closed about 25 times 15 to 60 mm
beside it.  And the start's text gave the barrel's size, not at which heights a hand gets to it.

now():    how it stands and on what or in whose hand (_now._thing, the pick's own words), the barrel's middle, its working end, the disc's middle, its lean, the tip test as it is, the ways from the near hands' grip points to
          the part that is not taken yet, which hand has the barrel and which the disc (by the step's own two readings, said in its facts).
barrel(): the length that is free for a hand and what ends it, the room round it, and the holds the pick's text names for a thing with a narrower part (rua/skills/_neck.py: this body's own hand, the check that refuses
          a move): every turn and height found, in its order; nothing from a try.
both():   =2: that, and where both hands have room on the syringe at once with its point in the liquid (syringe_hold.py).
Text only.  Room, judge, reward, the step itself: as before."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_SYRINGE_NOW"


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def _point(tu):
    """(name of the working end, its height on the syringe's axis from the syringe's origin (m))."""
    nm = (getattr(tu.inner, "syringe_needle", None) or {}).get(tu.obj_y)
    if nm is None:
        return "Luer tip's end", float(tu.sy["tip_z"])
    rel = ((getattr(tu.inner, "needle_at", None) or {}).get(nm) or {}).get("rel") or (0.0, 0.0, float(tu.sy["tip_z"]))
    return "needle point", float(rel[2])


def now(sess, tu, r=None) -> dict | None:
    """{"is": what words() says, measured now, "part": the share pulled}; None: the line stays as it was.  (The step's progress is 0.9 of that share until the end is right: 14.5 mm pulled read "13 of 15 mm".)"""
    if not on() or not hasattr(tu, "hands_now"):
        return None
    try:
        from rua.skills import _facts as F, _now as N

        o, ax, _R = tu._axis()
        sy, end = tu.sy, _point(tu)
        at = lambda s: [round(float(c), 4) for c in F.at(sess, o + s * ax)]  # noqa: E731
        d = {"thing": N._thing(sess, tu.dst), "end": end[0], "end_at": at(end[1]), "barrel_at": at(0.5 * float(sum(sy["barrel_z"]))), "disc_at": at(tu.disc_at()), "to": tu.src}
        out = tu.out_m()                                                                             # 12-25: the disc stands where the plunger is, not where it is when pushed in
        d["out_mm"] = None if out is None else round(1e3 * out, 1)
        d["by_hand"] = out is not None and getattr(tu, "mode", "") == "in the hands"                 # HOST2_SYRINGE_PLUNGER=1: the draw counts the pulling hand; 2: the plunger itself
        d["lean"] = N.lean([float(c) for c in ax], [float(c) for c in ax], F.at(sess, (0.0, 0.0, 0.0)), lambda v: F.at(sess, v))
        chk = tu._needle()
        d["test"] = {"ok": bool(chk.get("ok")), **{k: chk.get(k) for k in ("under_liquid_mm", "radial_mm", "r_in_mm")}}
        hold, pull, _g = tu._roles(tu.hands_now())
        d["barrel_in"], d["disc_in"] = hold, tu.open["hand"] if tu.open is not None else pull if hold is not None else None
        if hold and d["thing"].get("hand"):                                                          # both hands have it: the hand at the barrel is the one it is in (14:10: "in the left hand", which had the disc)
            d["thing"]["hand"] = hold
        body = tu.obj_y
        d["hands"] = [dict(h, what="disc" if d["thing"].get("hand") else "barrel") for h in N.hands_from(sess, d["disc_at"] if d["thing"].get("hand") else d["barrel_at"], body)
                      if h["hand"] not in (d["thing"].get("hand"), hold, d["disc_in"])]
        d["opening_at"] = _opening(sess, tu)
        mm = (r or {}).get("plunger_travel_mm")
        return {"is": d, **({"part": float(mm) / float(r["travel_planned_mm"])} if mm is not None else {})}
    except Exception as exc:  # noqa: BLE001 - the line stands without it
        print(f"[rua] syringe_now: not read: {exc!r}"[:300], flush=True)
        return None


def _opening(sess, tu) -> list | None:
    """The middle of the source's opening (action frame), as in the start's facts; None: it does not stand."""
    from rua.skills import _facts as F
    d = F.item(sess, tu.src)
    return None if d["tilt"] >= 15.0 else [round(float(c), 4) for c in F.at(sess, d["top"])]


def words(d, name) -> str:
    """Behind "0 of 15 mm drawn so far"."""
    from rua.host2 import hand_words as HW, syringe_hand as SH
    from rua.skills import _now as N

    s = f"; {name} {N._stands(d['thing'])}"
    k = d.get("lean") or {}
    if (k.get("deg") or 0) >= 3 and k.get("about") and float(d["thing"].get("tilt") or 0.0) >= 3.0:       # (_stands says a tilt from 3 deg on)
        s += f" (upright after a turn of {k['deg']} deg about [{', '.join(f'{c:.2f}' for c in k['about'])}])"
    s += f"; its barrel's middle at {N.xyz(d['barrel_at'])}, its {d['end']} at {N.xyz(d['end_at'])}, its disc's middle at {N.xyz(d['disc_at'])}"
    if d.get("out_mm") is not None:
        s += f" (its plunger {abs(d['out_mm']):.0f} mm out)"
    t = d.get("test") or {}
    if t.get("radial_mm") is not None:
        s += f"; the {d['end']} is {SH.now_words(t, d['to'])}: the tip test {'passes' if t['ok'] else 'fails'}"
        if not t["ok"] and d.get("opening_at"):
            say = HW.beside([a - b for a, b in zip(d["opening_at"], d["end_at"])], 0.001)
            s += f"; the middle of the opening of {d['to']} is {say} from it" if say else ""
    if d.get("barrel_in"):
        s += f"; the {d['barrel_in']} hand holds the barrel"
    if d.get("disc_in"):
        s += f"; the {d['disc_in']} hand's closed fingers have the disc"
    for what in ("barrel", "disc"):
        s += N._t_hands({"hands": [h for h in d.get("hands") or [] if h["what"] == what]}, f"the {what}'s middle")
    return s


def barrel(sess, tu) -> str:
    """The start's line on the barrel; "" with the switch at 0."""
    if not on():
        return ""
    from rua.skills import _facts as F, _neck as NK

    sy = tu.sy
    o, ax, _R = tu._axis()
    lo, hi = (float(c) for c in sy["barrel_z"])
    z = sorted(float(F.at(sess, o + s * ax)[2]) for s in (lo, hi))
    up = float(ax[2]) > 0.996                                                                        # 5 deg
    out = 0.5e3 * (float(sy["flange_m"][0]) - float(sy["od_m"]))
    s = (f"The barrel of {tu.dst} is free of its other parts over {1e3 * (hi - lo):.0f} mm" + (f", z {z[0]:.3f} to {z[1]:.3f} as it stands now" if up else "")
         + f", {1e3 * float(sy['od_m']):.1f} mm across all the way: towards the disc the finger flange ends it, which stands out {out:.0f} mm past the barrel to two sides, towards the tip the narrower Luer tip.")
    two, taken = both(sess, tu)
    try:
        d = F.item(sess, tu.dst)
        if not (d["held"] or F.hand_of(sess, d)):
            s += " " + F.item_space(sess, tu.dst, d)
            if not taken:                                                                            # (else that line names the holds on it where it stands, those that leave the disc free)
                h = NK.line(sess, tu.dst, d, True)
                if not h and (low := F.low_line(sess, tu.dst, d)):                                   # a body whose hand module does not follow its closing digits (h2plus): what its pick says
                    h = " " + low
                s += h
    except Exception as exc:  # noqa: BLE001 - a fact less
        print(f"[rua] syringe_now: barrel: {exc!r}"[:300], flush=True)
    return s + (" " + two if two else "")


def both(sess, tu) -> tuple:
    """HOST2_SYRINGE_NOW=2: where both hands have room on it at once with its point in the liquid (syringe_hold.line)."""
    if (os.environ.get(ENV) or "0") != "2":
        return "", False
    from rua.host2 import syringe_hold as SH
    return SH.line(sess, tu)
