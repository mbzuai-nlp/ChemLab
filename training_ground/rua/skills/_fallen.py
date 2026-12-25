"""HOST2_FALLEN_SAYS=1 (default 0): a thing that came to lie during the step: the [target] line of the answer after the fall says how high above its base a hand has to hold it
to stand clear when it is upright where the step wants it (a place: its place; an uncap, a recap: where the container stood).

Why: run4 to round 18: in 314 of 2,159 places, uncaps, recaps and swirls the vessel fell and came to lie on something; 2 of them were done in the end.  The line said how it lies and where its base and top are.
What it did not say decides whether the thing can be set up at all (by hand, labs 4 and 5, 12-23: held near its top a 15 mL tube went into its holder 3 of 3 and a jar onto its pad, held at the middle neither):
a lying thing is taken across its length and has to be turned upright in the hand, the hand is on its side then and needs room under it.

Also: which end of a fallen thing is its base and which its top, in every answer while it lies: a pick names two ends without saying which is which, an uncap and a recap named neither (0 of 100 answers after a
fall).  Silent on the heights where what the vessel held has run out and the step cannot count any more.

12-24: run4 rounds 41 to 61 and run5: of 629 falls the answer named an angle for a hand 0 times (of a standing thing every pick does), and in 422 of them no hand had the thing again; of the
moves of those tries most ended "goal_inside": the palm or the wide open fingers would stand in the bench.  So the line now begins with that: for every empty hand one pose across the lying thing at which it stands
clear, how far open, and whether move() gets there from where that hand is; then whether, held there, it can have it upright.  In a pick only the first.

Measured in the simulator (labtask/mishapstart.ways, way_there and rights: the body's own look, nothing moves), once for every resting place, some 6 s an empty hand; worded from the values by the driver, which
needs no switch.  Measurements only: which hand to take, whether to take it at all, is not said."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_FALLEN_SAYS"
ENV_STRAIGHT = "HOST2_FALLEN_STRAIGHT"      # (default 0): stages()
ENV_FEW = "HOST2_FALLEN_FEW"                # (default 0: no limit): so many "no room for the whole robot there" one hand gets in one(); what was not asked then is not spoken of.  A lying 20 mL vial on a free
                                            # pad of lab 4 cost about 6 min in one look (machine full), and run6 had looks of 61 to 122 s, all here: every blocked grip is a search for an arm pose of its own
ENV_START = "HOST2_FALLEN_START"            # (default 0): keep(), again()
STRAIGHTER_DEG = (7.0, -7.0, 14.0, -14.0)   # asked between straight across and MI.across()'s 20 deg
LIES_DEG = 60.0           # as the line's own "lying"
MOVED_M = 0.010           # an end of it this far from where it was looked at last: looked at again
MOST = 5                  # looks a step at most
UNDER_M = 0.008           # so far under its axis the grip point is asked about
EDGE_MM = 2.0
OFF_MM = 12               # ... and from so far over it down, for the palm
ROLL_AT = 0.6             # it can have it upright only when held higher than this part of its height: the same grip rolled is asked too
OVER_MM = 3.0             # added to the measured height: the look goes in steps of 4 mm and lets 4 mm of overlap pass


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def stages(turns) -> list:
    """The turns of MI.across() in the order they are asked, a later group only for a hand that has no good pose in those before it (one()).  HOST2_FALLEN_STRAIGHT=1: straight across; 7 and 14 deg from it; 20 deg.
    Off: all at once, as before: a pose at 20 deg was named wherever straight across was not clear, for nothing nearer was asked.
    Why: 462 grips on lying things (run4, run5, run6) with the first raise after each: low over the axis and near the middle 90 of 107 stayed with the fingers 74 to 91 deg to its length, 13 of 29 with 66 to 74.  Of the 272
    poses this line named in run6 until 17:15 66 stood at 67 to 72 deg."""
    turns = tuple(turns)
    if os.environ.get(ENV_STRAIGHT, "0") != "1" or not turns:
        return [turns]
    far = tuple(t for t in turns if 19.0 < abs(t - turns[0]) < 21.0)
    near = tuple(round(turns[0] + d, 1) for d in STRAIGHTER_DEG if abs(turns[0] + d) <= 91.0)
    return [g for g in (tuple(t for t in turns if t not in far), near, far) if g]


def better(kept, new, to) -> tuple:
    """(what one hand is told of these two stages, whether no further one is asked): the first pose move() gets to that can also have it upright (to: asked), else the first that can, else the first it gets to, else the first"""
    rank = lambda x: (0 if not x.get("at") else 1 + (not x.get("stops")) + 2 * (to is None or x.get("from_mm") is not None))      # noqa: E731
    best = new if kept is None or rank(new) > rank(kept) else kept
    return best, rank(best) == 4


def _it(d) -> dict | None:
    """The vessel of the step in a reading (skills/_now.py), when it lies in no hand; else None."""
    q = d if d.get("kind") == "place" else d.get("of") if d.get("kind") in ("uncap", "recap") else None
    if not isinstance(q, dict) or q.get("hand") or q.get("held") or q.get("how") != "lying" or float(q.get("tilt") or 0.0) < LIES_DEG:
        return None
    return q


def goal(sess, cid, kind) -> tuple | None:
    """(where its base belongs, env frame; the words for it); None: it does not belong upright anywhere."""
    if kind == "place":
        from .place.facts import lies_at

        to = (sess.ctx.get("plan") or {}).get("to")
        t = sess.inner.scene.target(dict(to), cid) if to else None
        return None if t is None or lies_at(t) else ([float(c) for c in t.rest_w], "at its place")
    p = sess.ctx.get("stood_at") or sess.reward_mem.get(("now0", cid))
    return ([float(c) for c in p], "where it stood") if p else None


def narrow(sess, it) -> tuple | None:
    """(where the middle of its longest narrower stretch is, as a part of its height; the width there, m) of a thing without a cap on that is narrower somewhere than at its widest (a flask's neck: its wall is
    level there when the flask lies; the wall of its cone leans, a grip over it slips off, 0 of 6 by hand 12-24); None: it has none.  Measured once a session (_widths.measure, rays)."""
    from . import _neck as NK, _widths as WD

    if (it.get("cap") or {}).get("on") or not it.get("r") or not it.get("h") or 2.0 * float(it["r"]) > NK.WIDEST_M:
        return None
    kept = sess.__dict__.setdefault("_narrow", {})
    if it["n"] not in kept:
        try:
            prof, h = WD.measure(sess, it), float(it["h"])
            runs = [((b if b is not None else h) - a, a, b if b is not None else h, 1e-3 * w) for a, b, w in (NK.stretches(prof, h) if prof else []) if 2.0 * float(it["r"]) - 1e-3 * w >= WD.THINNER_M]
            _l, a, b, w = max(runs) if runs else (0.0, 0.0, 0.0, 0.0)
            kept[it["n"]] = (0.5 * (a + b) / h, w) if runs else None
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a reading
            print(f"[rua] fallen: widths not measured: {exc!r}"[:300], flush=True)
            kept[it["n"]] = None
    return kept[it["n"]]


def hands(sess, n, base, top, wide, to=None, neck=None) -> dict:
    """one() of the thing at its middle; with neck (narrow()): of that part, with "wide_mm": how wide it is there; a hand that does not stand clear there: of its middle."""
    up = one(sess, n, base, top, neck[1], to, neck[0]) if neck else {}
    up = {h: dict(x, wide_mm=round(1e3 * neck[1])) if x.get("at") else x for h, x in up.items()}
    if up and all(x.get("at") for x in up.values()):
        return up
    got = {**one(sess, n, base, top, wide, to), **{h: x for h, x in up.items() if x.get("at")}}
    return {h: x for h, x in got.items() if x.get("at") or not neck or h in up}      # (HOST2_FALLEN_FEW: not asked through at its neck: "not clear" is not said either)


def over(from_m, tall) -> float:
    """The height (m) that is said for the least height that was measured: OVER_MM more, but no nearer to its top than MI.END_M (a flask held 5 mm under its rim slipped out at the lift)."""
    from rua.host2.labtask import mishapstart as MI

    return max(from_m, min(from_m + 1e-3 * OVER_MM, tall - MI.END_M))


def height(sess, h, row, z, wide, inner=False) -> float | None:
    """The height of the grip point at which the digits of this pose (a row of MI.ways) meet on the two sides of the lying thing whose axis is z high there (_band.across, the body's own closing digits): the
    middle of those heights as far as the hand's room (row[3], the lowest clear one) allows, no more than MI.OVER_M over it.  None: at no such height.  A body or a shape the model does not know: the row's own.
    (Not the axis itself: a flask's neck, 38 mm, in nip at its axis: down again 2 of 2, 2 to 4 mm under it: upright.)
    inner: None also where the hand gets only to the edge of that stretch (less than EDGE_MM, or half of it, inside).
    By hand 12-24: a flask's 38 mm neck in nip meets from 8 mm under to 1 mm over the axis; told at the axis it came along 1 time of 2; in tip from 6 to 9 mm over it, 6 was all it got: 0 of 4."""
    from rua.host2.labtask import mishapstart as MI
    from . import _band as B, _facts as F

    C, low = F.closing(sess), float(row[3])
    if not hasattr(C, "meets") or row[2] not in B.SHAPES:
        return low
    v = B.across(C, row[2], B._up_of(row[1], h), 1e3 * wide)
    e = min(EDGE_MM, 0.5 * (v[1] - v[0])) if v and inner else 0.0
    lo, hi = (max(low, z + 1e-3 * (v[0] + e)), min(z + MI.OVER_M, z + 1e-3 * (v[1] - e))) if v else (1.0, 0.0)
    return min(max(z + 5e-4 * (v[0] + v[1]), lo), hi) if lo <= hi + 1e-6 else None


def off_it(sess, h, rows, p, wide, skip) -> list:
    """The rows whose palm and finger roots are not in the lying thing itself at a height at which the digits meet, their lowest height raised to that (the body's own look, low_clear(over=True)).
    MI.ways leaves the thing out of its look.  12-24, a flask held at its neck: the palm, 90 mm wide, lay on its cone 2 mm too low and pressed it down while the fingers closed: it came along 2 of 6 times."""
    from rua.host2 import hand_words as HW
    from . import _facts as F

    C, pts, z, out = F.closing(sess), F.shape_points(sess), float(p[2]), []
    try:
        low = sess.ad.low_clear(sess.bs, h, [float(p[0]), float(p[1])], [z + 1e-3 * mm for mm in range(OFF_MM, -round(1e3 * UNDER_M) - 1, -1)],
                                [(r[2], C.of_hand(pts[r[2]], h), np.asarray(HW.rot_ypr(*(float(a) for a in r[1])), float)) for r in rows], wide, skip, over=True) or []
    except (TypeError, KeyError, AttributeError):             # a body without that look
        return []
    for r, l in zip(rows, low):
        q = None if l is None else (*r[:3], max(float(r[3]), float(l)), *r[4:])
        if q and height(sess, h, q, z, wide, True) is not None:
            out.append(q)
    return out


def meeting(sess, h, rows, p, wide, skip) -> list:
    """Of these rows those in which the digits meet on its sides, well inside the heights at which they do and with the palm off it; else without a look at the palm; else at the edge of those heights."""
    z = float(p[2])
    if not rows or not hasattr(_closing(sess), "meets"):
        return list(rows or [])
    return off_it(sess, h, rows, p, wide, skip) or [r for r in rows if height(sess, h, r, z, wide, True) is not None] or [r for r in rows if height(sess, h, r, z, wide) is not None]


def _closing(sess):
    from . import _facts as F

    return F.closing(sess)


def across_it(sess, h, p, wide, skip, turns) -> list | None:
    """MI.ways over the point p of its axis: meeting(); if there is none such, all of them."""
    from rua.host2.labtask import mishapstart as MI

    rows = MI.ways(sess, h, p, wide, skip, turns, UNDER_M)
    return rows and (meeting(sess, h, rows, p, wide, skip) or rows)


def one(sess, n, base, top, wide, to=None, s0=0.5) -> dict:
    """{hand: {"at": its grip point, "way": "yaw_deg .., pitch_deg .., roll_deg ..: nip open .. mm", "stops": True if move() does not get there from where that hand is now,
    "from_mm": the least height above its base at which it can have it upright at `to` (None: at none), "at_mm": how high above its base "at" is} | {"over": False}: not clear across it as it lies};
    of the empty hands, action frame.  to None: nothing of upright.  s0: the part of its height at which it is taken, wide: how wide it is there."""
    from rua.host2.labtask import mishapstart as MI

    ad, bs, out, skip = sess.ad, sess.bs, {}, (n, f"{n}_cap")
    tall = math.dist(base, top)
    at = lambda s: [float(a) + s * (float(b) - float(a)) for a, b in zip(base, top)]                       # noqa: E731
    from . import _near_ways as NW

    groups, along = stages(MI.across(base, top)), (float(top[0]) - float(base[0]), float(top[1]) - float(base[1]))
    for h in ad.hands(bs):
        if ad.holding(bs, h) or ad.gripped(bs, h):
            continue
        with NW.noes(int(float(os.environ.get(ENV_FEW) or 0))) as few:
            for turns in groups:
                got = one_hand(sess, h, turns, along, at, base, top, wide, to, s0, skip, tall)
                if got is None:                               # a body that does not say
                    return {}
                out[h], done = better(out.get(h), got, to)
                if done or few.cut:
                    break
        if few.cut and not out[h].get("at"):                  # "not clear" is said only when all was asked
            del out[h]
        elif few.cut and out[h].get("from_mm", 0) is None:    # and "at no height" too
            del out[h]["from_mm"]
    return out


def one_hand(sess, h, turns, along, at, base, top, wide, to, s0, skip, tall) -> dict | None:
    """one() of one hand at these turns"""
    from rua.host2.labtask import mishapstart as MI

    s, rows, more = s0, across_it(sess, h, at(s0), wide, skip, turns), []
    if rows is None:                                      # a body that does not say
        return None
    x = MI.rights(sess, h, rows, base, top, to, wide, skip) if rows and to is not None else None
    far = ROLL_AT * tall if s0 == 0.5 else tall - MI.END_M                                                          # at a neck: as far as it goes (38 mm neck, by hand 12-24: straight across 2 of 2, rolled 15 deg 2 of 5)
    if rows and to is not None and (x is None or x["from_m"] > far + 1e-6):                                        # straight across it needs nearly all of its height, or finds none: the same grip rolled
        more = meeting(sess, h, MI.rolled(sess, h, at(s0), wide, skip, along, rows), at(s0), wide, skip)
        for i in range(0, len(more), MI.WAYS_ASKED):
            y = MI.rights(sess, h, more[i:i + MI.WAYS_ASKED], base, top, to, wide, skip)
            if y and (x is None or y["from_m"] < x["from_m"] - 0.004):
                x = y
        rows = rows + more
    for _ in range(3):                                    # so far from its middle: the ways it has up there; that look can want it higher still: again
        s2 = over(x["from_m"], tall) / tall if x else 0.0
        if s2 <= s + 1e-6:
            break
        up = across_it(sess, h, at(s2), wide, skip, turns) or []
        up += meeting(sess, h, MI.rolled(sess, h, at(s2), wide, skip, along, up), at(s2), wide, skip) if tuple(x["way"][1:3]) in [tuple(v[1:3]) for v in more] else []
        if not any(tuple(v[1:3]) == tuple(x["way"][1:3]) for v in up):
            x = MI.rights(sess, h, up, base, top, to, wide, skip) if up else None
        if x:
            s, rows = s2, up
    else:
        x = None if x and over(x["from_m"], tall) > s * tall + 1e-6 else x
    if x:
        rows = [v for v in rows if tuple(v[1:3]) == tuple(x["way"][1:3])] or rows
    got = take(sess, h, rows, at(s), 1e3 * s * tall, wide) if rows else {"over": False}
    if rows and to is not None:
        got["from_mm"] = round(1e3 * over(x["from_m"], tall)) if x else None
    return got


def take(sess, h, rows, p, mm, wide) -> dict:
    """One pose of that hand across the lying thing at the point p of its axis: the first of rows move() gets to, else the first."""
    from rua.host2.labtask import mishapstart as MI
    from . import _clear_turn as CT, _near_ways as NW

    meets = height(sess, h, rows[0], float(p[2]), wide) is not None
    with NW.noes(0):                                          # these at most 3 are asked even when HOST2_FALLEN_FEW is used up: else the pose silently kept its lowest clear height, under the one where the digits meet
        rows = [at_height(sess, h, r, p, wide) for r in rows[:MI.WAYS_ASKED]]
    row = next((r for r in rows if MI.way_there(sess, h, p, [r])), None)
    w = row or rows[0]
    (turn, shapes), = CT.by_ways([w], z=w[3], ad=sess.ad, opens=True)
    return {"at": [round(float(p[0]), 3), round(float(p[1]), 3), round(float(w[3]), 3)], "way": f"{turn}: {shapes[0]}", "at_mm": round(mm), **({} if row else {"stops": True}), **({} if meets else {"slips": True})}


def at_height(sess, h, row, p, wide) -> tuple:
    """The row with its grip point at height(), if the refusing check has the hand clear there too; else as it was."""
    from rua.host2 import hand_words as HW
    from . import _facts as F, _near_ways as NW

    z = height(sess, h, row, float(p[2]), wide)
    if z is None or abs(z - float(row[3])) < 1e-3:
        return row
    C, pts, q, k = F.closing(sess), F.shape_points(sess), HW.quat(HW.rot_ypr(*(float(a) for a in row[1]))), row[2]
    at = {k: (HW.shift([float(p[0]), float(p[1]), z], q, C.of_hand(pts[k], h), -1.0), HW.rot(q))}
    v = NW.roomy(sess.ad, sess.bs, h, at, {k: [o for o in (sess.ad.openings(sess.bs, h, at) or {}).get(k) or [] if o >= wide + 0.003]})[k]
    return (*row[:3], z, v) if v else row


def lost(sess, d, n) -> bool:
    """It is open and has run out, in a step whose judge counts that (a place; an uncap with HOST2_UNCAP_SPILL; a recap with HOST2_RECAP_SPILL)."""
    if d.get("spill"):
        return True
    from . import _spill as SP

    from . import _recap_spill as RS

    if d["kind"] == "recap" and RS.ON:
        return RS.now(sess, n) is not None
    if d["kind"] != "uncap" or not SP.UNCAP:
        return False
    s = SP.spill(sess.inner, n, sess.ctx)
    return bool(s and s.get("spills"))


def add(sess, d) -> None:
    from . import _facts as F

    if d.get("kind") == "pick" and d.get("top") and d.get("how") == "lying" and not d.get("hand") and not d.get("held") and float(d.get("tilt") or 0.0) >= LIES_DEG:
        d["ends"] = True                                      # the two ends of the line are named
        mem = sess.reward_mem
        if not d.get("spill"):
            it = F.item(sess, d["name"])
            if fresh(sess, mem, [[float(c) for c in it[k]] for k in ("base", "top")]):
                d["upright"] = keep(sess, mem, seen(sess, it, None))
            elif (was := again(sess, mem, [[float(c) for c in it[k]] for k in ("base", "top")])):
                d["upright"] = was
        return
    q = _it(d)
    if q is None:
        return
    cid, mem = q["name"], sess.reward_mem
    it = F.item(sess, cid)
    ends = [[float(c) for c in it[k]] for k in ("base", "top")]
    if d["kind"] != "place":                                  # (a place's line has them)
        q["ends"] = [[round(float(c), 3) for c in F.at(sess, p)] for p in ends]
    if lost(sess, d, it["n"]):
        return
    if fresh(sess, mem, ends):
        q["upright"] = keep(sess, mem, seen(sess, it, goal(sess, cid, d["kind"])))
    elif (was := again(sess, mem, ends)):
        q["upright"] = was


def keep(sess, mem, said):
    """What a look found, with the number of robot calls made by then: again()."""
    mem["fallen"].update(said=said, calls=getattr(sess, "n_prims", None))
    return said


def again(sess, mem, ends) -> dict | None:
    """HOST2_FALLEN_START=1: what the last look found, for a thing that lies where it lay then, as long as the robot has done nothing since.
    A step's opening is read twice, for the reward's start (_reward.at) and for the first message.  The look went into the first of the two, which nobody reads: of 68 picks, places and recaps of run6 that began
    with their thing lying the first message named a hand's pose in none, with the look made and paid for in each."""
    was = mem.get("fallen") or {}
    if os.environ.get(ENV_START, "0") != "1" or was.get("calls") is None or was["calls"] != getattr(sess, "n_prims", None) or not was.get("said"):
        return None
    return was["said"] if max(math.dist(a, b) for a, b in zip(ends, was["ends"])) < MOVED_M else None


def fresh(sess, mem, ends) -> bool:
    """It has not been looked at where it lies now (and is written down as looked at)."""
    was = mem.get("fallen") or {"ends": None, "looks": 0}
    if was["looks"] >= MOST or was["ends"] and max(math.dist(a, b) for a, b in zip(ends, was["ends"])) < MOVED_M:
        return False
    mem["fallen"] = {"ends": ends, "looks": was["looks"] + 1}
    return True


def seen(sess, it, to) -> dict | None:
    """What is said of a lying thing (F.item) that belongs upright at `to` (goal(); None: nothing of that)."""
    from . import _facts as F

    base, top, cap = F.at(sess, it["base"]), F.at(sess, it["top"]), it.get("cap") or {}
    wide = 2.0 * max(float(it["r"]), float(cap.get("r") or 0.0) if cap.get("on") else 0.0)
    hh = hands(sess, it["n"], base, top, wide, F.at(sess, to[0]) if to else None, narrow(sess, it))
    return {"tall_mm": round(1e3 * math.dist(base, top)), "where": to[1] if to else None, "hands": hh} if hh else None


def words(u) -> str:
    """The sentence of seen(), "" for nothing."""
    if not u or not u.get("hands"):
        return ""
    can = {h: x for h, x in u["hands"].items() if x.get("at")}
    no = [h for h, x in u["hands"].items() if x.get("over") is False]
    s = []
    if can:
        s.append("clear across it as it lies: " + "; ".join(
            f"the {h} hand with its grip point at [{', '.join(f'{c:.3f}' for c in x['at'])}] ({x['at_mm']} mm above its base{f", where it is {x['wide_mm']} mm across" if x.get('wide_mm') else ''}), {x['way']}{' (thumb and finger do not meet on its sides there)' if x.get('slips') else ''}{' (from where that hand is now move() stops on the way there)' if x.get('stops') else ''}"
            for h, x in can.items()))
    if no:
        from . import _narrow_no as NN                    # (HOST2_NARROW_NO)
        s.append(NN.across("neither hand is" if len(no) > 1 else f"the {no[0]} hand is not"))
    if u.get("where") and any("from_mm" in x for x in can.values()):
        up = [f"the {h} hand is clear when it holds it {x['from_mm']} mm or more above its base" if x.get("from_mm") is not None else f"the {h} hand is clear at no height from where the robot stands now" for h, x in can.items() if "from_mm" in x]
        s.append(f"turned upright in the hand {u['where']} ({u['tall_mm']} mm tall with what is on it): " + ", ".join(up))
    return "; ".join(s)


def text(now) -> str:
    """What the [target] line gets, from the recorded values alone."""
    q, at = _it(now) or (now if now.get("kind") == "pick" and now.get("ends") is True else {}), lambda p: "[" + ", ".join(f"{c:.3f}" for c in p) + "]"                          # noqa: E731
    s = [f"its base centre at {at(q['ends'][0])}, its top at {at(q['ends'][1])}"] if isinstance(q.get("ends"), list) else []
    return "".join(f"; {x}" for x in (*s, words(q.get("upright"))) if x)
