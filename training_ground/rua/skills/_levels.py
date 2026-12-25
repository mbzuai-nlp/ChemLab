"""At which heights of the grip point a hand's thumb and finger both meet the side of a cap: one line of the start facts of uncap and recap,
one clause of the line [target] after every turn.  Geometry of the hand (rua/bodies/<body>/closing.py meets: the hulls of the digits' ends) against the measured cap and what rays
find beside and under it; every way of holding the hand stands there with its heights or as "at no height" with the reason.  No advice.

Why: in the exam of 12-22 the 27B put the grip point of a hand with the palm down at the middle of a screwed-on cap (its thumb then ends on the bottle under it), or at the
height the facts named as the lowest over a cap on a bench (palm down, pinch: the fingers then pass over its top), or 50 mm above it: 0 of 68 tries turned a cap.
Measured beside it (simulator, grip point over the cap's middle).  A 58 x 27 mm cap: screwed on, palm sideways 0: no, 10 .. 22 mm: gripped; palm down, pinch, 0 and 9: no,
16 .. 34: gripped; loose on a bench, pinch, pitch_deg 15, 12 .. 34: gripped and lifted, 40: no.  A 12 x 7 mm cap loose on a bench, nip (HOST2_LIGHT_SOLVER=255): level hand, the
finger on the cap's upper edge pushing it 26 deg down: lost in 3 of 6 lifts; pitch_deg 15 and 25, both tips on its side: kept in 8 of 8."""
from __future__ import annotations

import math
import os

LEVEL_DEG = 20.0          # a digit that pushes the cap further up or down than this stands on its edge, not on its side: see above (11 deg held, 26 lost half)
GIVE_M = 0.006            # a digit's end gives way this much to a bench under a loose cap and slides on it while it closes; on the container under a cap that is screwed on it does not (0)
AIR_M = 0.002
ROOM_MM = 10.0            # (narrow) an open hand's digits stand this much further apart than the cap is wide, both sides together
RIM_M = 0.0005            # the ends that hold stand this far above glass as wide as its cap
EDGE_MM = 2                # the last heights at either end of a range that is wide enough are not named
BESIDE_M = 0.012          # further than this beside the cap's axis a closing hand has it not in the middle: the live clause is left out (more for a wide cap)


def floor_mm(way, level, mid, give) -> float:
    """The lowest height of the grip point (mm over the cap's middle) at which nothing of the closing digits comes lower than what is under them.  way: closing.meets()["way"];
    level(d) -> the height of what is there d beside the axis (None: nothing near); give: how far an end gives way to it."""
    f = -99.0
    for d, z in way:
        s = level(1e-3 * d)
        if s is not None:
            f = max(f, 1e3 * (s - mid + AIR_M - give) - z)
    return f


def apart(row) -> float | None:
    """How many deg the thumb's push on the cap and the finger's lean apart: 0 = straight against each other, 30 = the thumb 15 deg down, the finger 15 deg up; None: one of them never meets it.  Pure."""
    fs = [v for k, v in row.items() if k != "thumb" and v is not None]
    return abs(row["thumb"][1] - min(fs, key=lambda v: abs(v[1]))[1]) if row.get("thumb") is not None and fs else None


def apart_most(C, shape, sideways) -> float | None:
    """HOST2_CAP_APART=1, default 0: with the palm to the side, the most the two may lean apart, as the body measured it (closing.APART_DEG); None: not asked, or not known of this body.
    Why: "pinch z 1.082", a height one millimetre wide, was named for every cap of 46 x 17 mm, and no hand that went there ever gripped one: thumb 15 deg down, finger 15 deg up, the cap rolls out."""
    return (getattr(C, "APART_DEG", None) or {}).get(shape) if sideways and os.environ.get("HOST2_CAP_APART", "0") == "1" else None


def ends_most(C, way="palm down") -> tuple | None:
    """HOST2_CAP_LEVEL=1, default 0: fingers forward, palm down, level or 15 or 25 deg down (closing.CAP_WAYS' names; other ways: not measured, not asked): (the most mm by which the finger's end may stand higher than the thumb's, the most mm by which either may hang below the cap's foot) for a height to
    be named, as the body measured them (closing.ENDS_MOST_MM); None: not asked, or not known of this body.  Why: a level hand presses the cap low with the thumb and at its upper edge with the finger.  These heights were named like the others, and
    first turns there took the cap off in 7 of 27 (run4, run5, two exams), all other named heights palm down in 101 of 177; by hand, 42 mm cap: pinch, 15 mm apart, 3 of 6, power, 22 mm, 0 of 3, tilted
    pinch, 3 mm, 9 of 9.  Ends more than 8 mm below the foot hold the cap by its lower edge: first turns 21 of 48 against 167 of 243, the same way round in run4's rounds 1 to 30, 31 to 61 and run5 + exams."""
    return getattr(C, "ENDS_MOST_MM", None) if way in ("palm down", "pitch 15", "pitch 25") and os.environ.get("HOST2_CAP_LEVEL", "0") == "1" else None


def narrow(C, shape, wide) -> bool:
    """HOST2_CAP_APART=1: the shape opens hardly wider than this cap: the open hand comes down on it instead of round it.  (tip, 51 mm open, on a 46 mm cap, by hand 12-23: 3 of 4 moves stopped on the
    cap, a push away of 31 to 39 mm; nip with 8 to 15 mm of room in run2 + run3: 6 of 7.)"""
    return os.environ.get("HOST2_CAP_APART", "0") == "1" and C.low_table()[shape]["opens_mm"] - 1e3 * wide < ROOM_MM


def holds(row, high_mm, rim_mm=None) -> tuple:
    """(do the thumb and a finger both meet the cap's side there, why not).  row: one of closing.meets()["rows"]; rim_mm: a height over the cap's middle the ends that hold stay above
    (something as wide as the cap goes on under it).  Pure."""
    fs = [k for k in row if k != "thumb"]
    f = min(fs, key=lambda k: 999.0 if row[k] is None else abs(row[k][1]))
    two = {"thumb": row["thumb"], "finger": row[f]}
    for k, v in two.items():
        if v is None:
            return False, {"digit": k, "why": "never"}
    if rim_mm is not None and min(v[0] for v in two.values()) < rim_mm + 1e3 * RIM_M:
        return False, {"digit": min(two, key=lambda k: two[k][0]), "why": "under"}
    k, v = max(two.items(), key=lambda q: abs(q[1][1]))
    return (True, None) if abs(v[1]) <= LEVEL_DEG else (False, {"digit": k, "why": "edge", "deg": v[1]})


def window(m, lo, hi, level, rim=None, give=GIVE_M, most=None, ends=None) -> tuple:
    """((lowest, highest) height of the grip point at which the thumb and a finger both meet the side of a cap that reaches from lo to hi, or None; the nearest miss).  m: closing.meets();
    most: the two lean apart no more than this (deg; None: not asked); ends: (mm the finger's end may stand over the thumb's, mm either may hang below the thing's foot; None: not asked).  Pure."""
    mid, high = 0.5 * (lo + hi), 1e3 * (hi - lo)
    f = floor_mm(m["way"], level, mid, give)
    runs, miss, near = [], None, None
    for o in sorted(m["rows"]):
        if o < f - 0.5:
            continue
        ok, why = holds(m["rows"][o], high, None if rim is None else 1e3 * (rim - mid))
        if ok and most is not None and (a := apart(m["rows"][o])) is not None and a > most:
            near = near if near is not None and near["deg"] <= a else {"why": "apart", "deg": a}
            continue
        if ok and ends is not None and (h := over_mm(m["rows"][o])) is not None:
            u = -0.5 * high - min(m["rows"][o]["thumb"][0], m["rows"][o]["thumb"][0] + h)
            if h > ends[0] or u > ends[1]:
                off = max(h - ends[0], u - ends[1])
                near = near if near is not None and (near["why"] != "ends" or near["off"] <= off) else {"why": "ends", "off": off, "over": h if h > ends[0] else None, "under": u, "deg": 0.0}
                continue
        if ok:
            if runs and runs[-1][1] == o - 1:
                runs[-1][1] = o
            else:
                runs.append([o, o])
        elif why["why"] == "edge" and (miss is None or abs(why["deg"]) < abs(miss["deg"])):
            miss = why
    if not runs:
        return None, near or miss
    a, b = max(runs, key=lambda q: q[1] - q[0])
    cut = min(EDGE_MM, (b - a) // 3)                                                      # the hand's own error of place stays inside
    a, b = a + cut, b - cut
    return (mid + 1e-3 * a, mid + 1e-3 * b), None


def levels(sess, c, skip):
    """d -> the height (action frame) most of what is under a ring of radius d about the cap's axis reaches (rays straight down from the cap's top, the cap and the
    robot not counted), or None.  Read once per ring."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills import _facts as F
    o, sk, seen = OB.env_origin(sess.inner), CL._skip(sess.inner, skip), {}
    top = [float(a) + float(b) for a, b in zip(c["hi"] if c["hi"][2] >= c["lo"][2] else c["lo"], o)]

    def level(d):
        k = max(int(round(1e3 * float(c["r"]))) + 3, 5 * int(round(200.0 * d)))              # rings every 5 mm, the first just outside the cap's wall
        if k not in seen:
            zs = [w[2] - h[0] for w in CL.ring(top, 1e-3 * k, top[2] + 0.004) if (h := CL.first_other(CL._rays(w, (0.0, 0.0, -1.0), 0.40), sk)) is not None]
            zs.sort()
            seen[k] = None if len(zs) < 4 else F.at(sess, [float(c["p"][0]), float(c["p"][1]), zs[len(zs) // 2] - float(o[2])])[2]
        return seen[k]
    return level


def _shapes(C, wide, stacked) -> list:
    """The shapes that take an upright thing this wide: open wide enough, and not with the thing going in between two fingers side by side."""
    return [s for s, r in C.low_table().items() if r["opens_mm"] >= 1e3 * wide + 3.0 and (stacked or not (hasattr(C, "between_fingers") and C.between_fingers(s, "palm down", wide)))]


def _scene(sess, d) -> dict | None:
    """The cap as the clause and the line need it: {lo, hi (action frame z), wide, level, rim, on}; read once a verb while the cap stays where it is."""
    from rua.skills import _facts as F
    c = d["cap"]
    if c is None or abs(float(c["axis"][2])) < 0.94:                                        # lies on its side or leans more than 20 deg: these heights are not its side
        return None
    z = sorted((F.at(sess, c["lo"])[2], F.at(sess, c["hi"])[2]))
    key = (round(float(c["p"][0]), 3), round(float(c["p"][1]), 3), round(z[0], 3), bool(c["on"]))
    mem = getattr(sess, "reward_mem", None)
    mem = mem if isinstance(mem, dict) else {}
    old = mem.get("cap_levels")
    if old is None or old["key"] != key:
        wide_under = c["on"] and float(d["r"]) >= float(c["r"]) - 0.0005 and float(d["r"]) < float(c["r"]) + 0.003        # a vial as wide as its cap
        from rua.host2 import cell_lid as _LD
        pl = _LD.plate(sess, d)                                                             # (HOST2_LID_TRUE)
        z = z if pl is None else (z[1] - pl[1], z[1])
        old = mem["cap_levels"] = dict(key=key, lo=z[0], hi=z[1], wide=2.0 * float(c["r"]) if pl is None else pl[0], rim=z[0] if wide_under or pl is not None else None, on=bool(c["on"]), **({} if pl is None else {"lid": True}),
                                       level=levels(sess, c, (f"{d['n']}_cap",)))
    return old


def low_end(C, shape) -> float:
    """HOST2_CAP_LOW_END=1, default 0: so far (m) over the lowest height at which the digits should meet a cap's side the named heights begin, as the body measured it (closing.LOW_END_M).  Why: of the
    first closings of run4's uncaps at a named height all 5 misses of 100 were pinch, within 1 mm of the named low end (17 of 22 there, 60 of 60 from 2 mm over it); named as one height with the palm
    to the side pinch gripped in 0 of 14 (run3 and run4): the thumb ends on the container.  A stretch with nothing left is not named."""
    return float((getattr(C, "LOW_END_M", None) or {}).get(shape, 0.0)) if os.environ.get("HOST2_CAP_LOW_END", "0") == "1" else 0.0


def ways(C, k) -> tuple:
    """([(words, [(shape, lowest, highest)])], [(words of the ways with no such height, the nearest miss)]) over the body's ways of holding a hand.  Pure but for the rays of k["level"]."""
    from rua.skills import _facts as F
    rows, none = [], []
    for w, p, r in getattr(C, "CAP_WAYS", C.WAYS):
        got, near = [], None
        for s in _shapes(C, k["wide"], w == "palm sideways"):
            if narrow(C, s, k["wide"]):
                continue
            m = C.meets(s, round(1e3 * k["wide"], 1), round(1e3 * (k["hi"] - k["lo"]), 1), tuple(C.up_in_hand(p, r)))
            v, miss = window(m, k["lo"], k["hi"], k["level"], k["rim"], 0.0 if k["on"] else GIVE_M, **({} if (most := apart_most(C, s, w == "palm sideways")) is None else {"most": most}), **({} if (ends := ends_most(C, w)) is None else {"ends": ends})) if m else (None, None)
            if v and v[0] + low_end(C, s) <= v[1] + 1e-9:
                got.append((s, v[0] + low_end(C, s), v[1]))
            elif miss and (near is None or abs(miss["deg"]) < abs(near["deg"])):
                near = dict(miss, shape=s)
        words = _words_of(w)
        (rows.append((words, got)) if got else none.append((words, near)))
    return rows, none


def says() -> bool:
    """HOST2_CAP_SAYS=1, default 0: two sentences of the uncap that the records call false (15:21 / 15:50).  (1) "Lowest height .. Not below its top: palm left or right" of a tube in a
    rack, three lines under "Where the digits meet the cap .. palm left or right: tip z 1.014 to 1.025": 94 of 161 such moves arrived.  (2) "closing from here that hand's thumb ends on its side, its
    finger on its side": true for pinch 32 of 39, power 8 of 11, false for tip 18 of 25 and nip 7 of 9: said for pinch and power only.  Read on the host."""
    return os.environ.get("HOST2_CAP_SAYS", "0") == "1"


def met_ways(sess, d) -> tuple:
    """The ways of holding a hand (closing.WAYS' names) for which an uncap's facts name a height where the digits meet the cap: no other line says of them that the hand does not come there."""
    from rua.skills import _facts as F
    if not says() or (getattr(sess, "step", None) or {}).get("verb_class") != "uncap" or not (d.get("cap") or {}).get("on"):
        return ()
    C = F.closing(sess)
    k = _scene(sess, d) if hasattr(C, "meets") else None
    said = [w for w, _g in ways(C, k)[0]] if k else []
    return tuple(w for w, _p, _r in getattr(C, "CAP_WAYS", C.WAYS) if _words_of(w) in said)


def _words_of(w) -> str:
    from rua.skills import _facts as F
    return f"fingers forward, palm down with pitch_deg {w.split()[-1]}" if w.startswith("pitch ") and w != "pitch 45" else F.LOW_WORDS.get(w, w)


def grip_kinds(sess, d) -> tuple | None:
    """HOST2_REACH_GRIP=1: the ways of the reach line (_facts.WAYS) in which thumb and finger meet the side of this cap at some height; None: setting off, not known, or none of them
    (then the reach line counts them all, as before).  Why: "within reach of the right hand (palm left)" stood over "At no height: fingers forward, palm left or right" for the same cap:
    uncaps of the training of 12-22/23 with such a pair of lines: 5 of 86 done, the others 76 of 217; where the first move took that way: 0 of 22."""
    import os

    from rua.skills import _facts as F
    C = F.closing(sess)
    k = _scene(sess, d) if (os.environ.get("HOST2_REACH_GRIP") or "0") not in ("0", "") and hasattr(C, "meets") else None
    if k is None:
        return None
    got = [w for w, _g in ways(C, k)[0]]
    kinds = tuple(n for n, w in F.WAYS if any(g == F.LOW_WORDS.get(w, w) or (n == "palm_down" and "palm down with pitch_deg" in g) for g in got))
    from rua.skills import _plain as PL                              # HOST2_PLAIN_FACTS: palm down only with its pitch
    return PL.kinds(kinds, got, F.LOW_WORDS.get("palm down", "palm down")) or None


def over_mm(row) -> float | None:
    """How many mm higher the end of the finger (the more level of them) is than the thumb's when they press on the cap.  row: one of closing.meets()["rows"].  The ends, not the touches: a pad lies flat on the
    wall and its innermost point jumps (19 mm for a hand 15 deg down); the ends agree with ten closings by hand (58 mm cap: level 20 for 12 to 23, 15 deg 4 for 1, 20 deg -1 for -1, 25 deg -6 for -6).  Pure."""
    fs = [v for k, v in row.items() if k != "thumb" and v is not None]
    return float(min(fs, key=lambda v: abs(v[1]))[0] - row["thumb"][0]) if row.get("thumb") is not None and fs else None


def low_told() -> bool:
    """HOST2_CAP_LOW_TOLD=1, default 0: on a vessel as wide as its cap, how far the ends of the digits hang below the cap's lower edge: with the grip point at the cap's own middle
    (first message), and of the hand that grips it (target line).  The policy played on next_h: the 20 mL vial 0 of 3: grip points 0, 2 and 4 mm over the cap's middle (the place the target line gives), the text
    named 4 to 9 mm; the vial turned 21 to 60 deg along or was pushed when the hand swung back.  Nothing said why the lower ones go wrong.  The same calls by hand: closing.LOW_TRIED."""
    return os.environ.get("HOST2_CAP_LOW_TOLD", "0") == "1"


def lets_go_words(C, k, rows) -> str:
    """(wording an earlier check; HOST2_LETS_GO_SAID=1, default 0): between two grips of a turn with regrip the hand does not do the same in every shape (rua/host2/lets_go.py).  Said of a cap on its
    thread, on a vessel as wide as it, whose line names a shape with the gentle letting go and one without; a cap being screwed on is let go in another way (HOST2_TURN_FOLLOWS): nothing.  The policy took tip in 13 of 19
    first turns on a free 20 mL vial (rehearsals of 12-24); nothing told it that the two let go differently.  No counts in the text: by hand the shapes opened alike (nip 24 of 25, tip 12 of 13).  Pure."""
    g, named = getattr(C, "LETS_GO_SHAPES", ()), {s for _w, got in rows for s, _a, _b in got}
    if os.environ.get("HOST2_LETS_GO_SAID", "0") != "1" or os.environ.get("HOST2_TURN_LETS_GO", "0") != "1":
        return ""
    if k["rim"] is None or not k["on"] or k.get("lid") or not named & set(g) or not named - set(g):
        return ""
    return (f" Between the grips of a turn with regrip a hand in {' or '.join(s for s in g if s in named)} takes its press off the cap, opens and waits until the cap has stopped rocking (1.5 s at most)"
            " before it swings back; in the other shapes it opens and swings back without that wait.")


def below_foot(row, high_mm) -> tuple | None:
    """(the thumb's, the finger's): how far each end hangs below the thing's lower edge (mm; negative: over it).  row: closing.meets()["rows"][o].  Pure."""
    if not row or row.get("thumb") is None:
        return None
    f = min((v for q, v in row.items() if q != "thumb" and v is not None), key=lambda v: abs(v[1]), default=None)
    return None if f is None else (-0.5 * high_mm - row["thumb"][0], -0.5 * high_mm - f[0])


def middle_words(C, k, rows) -> str:
    """The first message's sentence.  Pure."""
    if k["rim"] is None or not k["on"] or k.get("lid") or not rows:
        return ""
    mid, wmm, high = 0.5 * (k["lo"] + k["hi"]), round(1e3 * k["wide"], 1), round(1e3 * (k["hi"] - k["lo"]), 1)
    if any(a <= mid + 0.0005 for _w, got in rows for _s, a, _b in got):
        return ""
    by, out = {_words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}, []
    for words, got in rows:
        deep = []
        for s, _a, _b in got:
            m = C.meets(s, wmm, high, tuple(C.up_in_hand(*by[words]))) if words in by else None
            u = below_foot(m["rows"].get(0), high) if m else None
            if u and max(u) > 0.5:
                deep.append(f"{s} by {max(u):.0f} mm")
        if deep:
            out.append(f"{words}: " + ", ".join(deep))
    if not out:
        return ""
    t = getattr(C, "LOW_TRIED", None) if os.environ.get("HOST2_TURN_LETS_GO", "0") == "1" else None        # (counted with that letting go)
    return (f" The cap's own middle, z {mid:.3f}, is not among these heights: with the grip point there the lower end hangs below the cap's lower edge: {'; '.join(out)}."
            + (f" Tried by hand on a {t['what']} standing free, turn 360 with regrip: grip point at that middle: {t['low'][0]} of {t['low'][1]} opened, {t['how']}; 2 mm over it {t['over'][0]} of {t['over'][1]}; at a named height {t['named'][0]} of {t['named'][1]}."
               if t and abs(t["wide_mm"] - wmm) <= 1.0 and abs(t["high_mm"] - high) <= 1.0 else ""))


def held_low(sess, d, hand) -> dict | None:
    """The hand that grips a cap on its thread: {"thumb": mm, "finger": mm} below the cap's lower edge, when one of them is; None: nothing to say."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    if not low_told():
        return None
    C, k = F.closing(sess), _scene_of(sess, d)
    if k is None or k["rim"] is None or not k["on"] or k.get("lid"):
        return None
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(hand) or {}
    R, s = HW.rot(v.get("quat_xyzw")), v.get("shape")
    if R is None or s not in C.low_table():
        return None
    up = tuple(round(50.0 * x) / 50.0 for x in (R[2][0], R[2][1] * (1.0 if hand == "left" else -1.0), R[2][2]))
    if s not in _shapes(C, k["wide"], abs(up[1]) > 0.7):
        return None
    high = round(1e3 * (k["hi"] - k["lo"]), 1)
    m, g = C.meets(s, round(1e3 * k["wide"], 1), high, up), HW.shift(v["xyz"], v["quat_xyzw"], C.of_hand((F.shape_points(sess) or {}).get(s) or C.grip_from_point(s), hand))[2]
    u = below_foot(m["rows"].get(int(round(1e3 * (g - 0.5 * (k["lo"] + k["hi"]))))), high) if m else None
    return {"thumb": u[0], "finger": u[1], "edge": k["lo"]} if u and max(u) > -1e3 * RIM_M else None          # (nearer to the edge than a named height's ends may be)


def held_words(e) -> str:
    if not e:
        return ""
    one = lambda n, v: f"its {n}'s end hangs {v:.0f} mm below the cap's lower edge" if v > 0.5 else f"its {n}'s end is level with the cap's lower edge" if v > -1e3 * RIM_M else f"its {n}'s end is on the cap's side"            # noqa: E731
    return f" ({one('thumb', e['thumb'])}, {one('finger', e['finger'])}, z {e['edge']:.3f})"


def higher(C, k, rows) -> dict | None:
    """HOST2_CAP_TOUCHES=1, default 0: {(words, shape): over_mm() in the middle of the heights named for it}, palm down only (palm left or right: not tried by hand); None: the switch is off.  Why, by hand in lab 5 (styrene_250ml, 58 mm cap standing
    straight on its thread, grip point 18 mm over its middle, turn(-450, regrip=True)): a level hand (finger 12 to 14 mm higher, measured) closed on it straight, then the cap leaned 11 to 14 deg in the strokes and
    the bottle went along 172 and 165 deg, 276 and 239 of 450 counted; with pitch_deg 20 (1 mm) 3.7 deg, 4 deg along, 442 counted."""
    if os.environ.get("HOST2_CAP_TOUCHES", "0") != "1":
        return None
    turned, out = {_words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}, {}
    for words, got in rows:
        for s, a, b in got:
            up = tuple(C.up_in_hand(*turned[words])) if words in turned else (0.0, 1.0, 0.0)
            m = None if abs(up[1]) > 0.7 else C.meets(s, round(1e3 * k["wide"], 1), round(1e3 * (k["hi"] - k["lo"]), 1), up)
            row = m["rows"].get(int(round(1e3 * (0.5 * (a + b) - 0.5 * (k["lo"] + k["hi"]))))) if m else None
            if row and (v := over_mm(row)) is not None:
                out[(words, s)] = v
    return out


def line(sess, d, what) -> str | None:
    """The start fact.  d: the container (rua/skills/_facts.py item), what: 'the cap' | 'the loose cap'."""
    from rua.skills import _facts as F
    C = F.closing(sess)
    if not hasattr(C, "meets"):
        return None
    k = _scene(sess, d)
    T = C.low_table()
    if k is None:
        return None
    rows, none = ways(C, k)
    return line_text(what, k, rows, none, low={s: T[s]["palm down"] for s in _shapes(C, k["wide"], True)}, C=C, over=higher(C, k, rows))


def _clear_words(k) -> str:
    """HOST2_COLD_READ: of a loose cap on the bench the heights count the ends of the digits as clear while they are pushed up to GIVE_M onto it; the line said "clear"."""
    from rua.skills import _cold as CR
    return f"the ends of the digits at most {1e3 * GIVE_M:.0f} mm lower than what it lies on (they give way on it)" if CR.on() and not k.get("on", True) else "clear of what is under it"


def line_text(what, k, rows, none, low=None, C=None, over=None) -> str:
    head = (f"Where the digits meet {what} ({1e3 * k['wide']:.0f} mm across, its side from z {k['lo']:.3f} to {k['hi']:.3f}): with the grip point on the cap's axis, the thumb and a finger of a hand "
            f"that closes both press on that side, each within {LEVEL_DEG:.0f} deg of level, {'' if C is None or ends_most(C) is None else "with fingers forward and palm down the finger's end at most {:.0f} mm higher than the thumb's and neither more than {:.0f} mm below the cap's foot, ".format(*ends_most(C))}{_clear_words(k)}, when its grip point is at ")
    one = lambda s, a, b: f"{s} z {a:.3f}" + (f" to {b:.3f}" if b - a >= 0.0015 else "")                     # noqa: E731
    gap = lambda w, s: f" ({over[(w, s)]:+.0f} mm)" if over and (w, s) in over else ""                       # noqa: E731
    s = "; ".join(f"{w}: " + ", ".join(one(*g) + gap(w, g[0]) for g in got) for w, got in rows) if rows else "no height in any of these ways"
    def why(m):
        if m and m["why"] == "ends":
            return f" (nearest to it: {m['shape']}, " + (f"the finger's end stands {m['over']:.0f} mm higher than the thumb's)" if m["over"] is not None else f"the lower end hangs {m['under']:.0f} mm below the cap's foot)")
        if m and m["why"] == "apart":
            return f" (nearest to it: {m['shape']}, thumb and finger lean {m['deg']:.0f} deg apart, one pushes it down, the other up)"
        return "" if not m else f" (nearest to it: {m['shape']}, the {m['digit']} stands on the cap's {'upper' if m['deg'] > 0 else 'lower'} edge and pushes it {abs(m['deg']):.0f} deg {'down' if m['deg'] > 0 else 'up'})"
    s += f". At no height: {'; '.join(w + why(m) for w, m in none)}." if none and rows else "."
    s += " In brackets: how much higher the finger's end then is than the thumb's." if over and rows else ""
    s += middle_words(C, k, rows) if C is not None and low_told() else ""
    s += lets_go_words(C, k, rows) if C is not None else ""
    from rua.skills import _cold as CR
    if low and C is not None and CR.on() and rows:                   # (HOST2_COLD_READ; the 24)
        s += CR.ends_words(C, rows)
    elif low:                                                        # 12-22: opened as "open" after a pinch, the thumb came down on the bottle and tipped it with the cap on the thread start
        s += " While it opens or closes, palm down, a digit's end comes as low as " + ", ".join(f"{v} mm ({n}{', open' if n == 'power' else ''})" for n, v in low.items()) + " under the grip point."
    if k.get("lid"):                                                 # (HOST2_LID_TRUE)
        both, _n = ways(C, dict(k, rim=None))
        s += f" The digits' ends are taller than the {1e3 * (k['hi'] - k['lo']):.0f} mm of the plate" + ("" if not both else "; on the plate and on the glass under it together they press with the grip point at " + "; ".join(
            f"{w}: " + ", ".join(one(*g) for g in got) for w, got in both)) + "."
    return head + s


# ---------------------------------------------------------------------------------------------------------------- after every turn
def now_of(sess, d, hands) -> dict | None:
    """Where the digits of the nearest hand, whose grip point is at or over the cap and which does not hold it, end when it closes to the cap's width as it is held now."""
    if not hands or _scene_of(sess, d) is None or math.hypot(hands[0]["to"][0], hands[0]["to"][1]) > max(BESIDE_M, 0.4 * _scene(sess, d)["wide"]) or abs(hands[0]["to"][2]) > 0.08:
        return None
    e = ends_at(sess, d, hands[0]["hand"])
    return {"side_only": True, "lo": e["lo"], "hi": e["hi"]} if says() and e and e.get("shape") in ("tip", "nip") else e


def _scene_of(sess, d) -> dict | None:
    from rua.skills import _facts as F
    return _scene(sess, d) if hasattr(F.closing(sess), "meets") else None


def ends_at(sess, d, hand, shape=None) -> dict | None:
    """{hand, shape, wide_mm, lo, hi, thumb: z, finger: z, thumb_at, finger_at} for this hand where it is, closed to the cap's width in the shape it has (or in `shape`);
    {hand, wide_mm, shut_mm} when it is closed further than that already; None: nothing to say."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    C, k = F.closing(sess), _scene_of(sess, d)
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(hand) or {}
    R = HW.rot(v.get("quat_xyzw"))
    if k is None or R is None:
        return None
    s = shape or ("pinch" if v.get("shape") == "open" else v.get("shape"))                       # an open hand's xyz is where a pinch closes
    if shape is None and 1e3 * float(v.get("opening_m") or 0.0) < 750.0 * k["wide"]:            # as closed as this it has the cap not between its digits (the reward's own bound, uncap/reward.py SHUT)
        return {"hand": hand, "wide_mm": 1e3 * k["wide"], "shut_mm": 1e3 * float(v.get("opening_m") or 0.0)}
    up = tuple(round(50.0 * x) / 50.0 for x in (R[2][0], R[2][1] * (1.0 if hand == "left" else -1.0), R[2][2]))
    if s not in C.low_table() or s not in _shapes(C, k["wide"], abs(up[1]) > 0.7):
        return None
    m, g = C.meets(s, round(1e3 * k["wide"], 1), round(1e3 * (k["hi"] - k["lo"]), 1), up), HW.shift(v["xyz"], v["quat_xyzw"], C.of_hand((F.shape_points(sess) or {}).get(s) or C.grip_from_point(s), hand))[2]
    mid = 0.5 * (k["lo"] + k["hi"])
    row = m["rows"].get(int(round(1e3 * (g - mid)))) if m else None
    if row is None:
        return None
    f = min((f for f in row if f != "thumb"), key=lambda q: 999.0 if row[q] is None else abs(row[q][1]))
    deep = floor_mm(m["way"], k["level"], mid, 0.0 if k["on"] else GIVE_M) - 0.5 > 1e3 * (g - mid)
    most, a = apart_most(C, s, abs(up[1]) > 0.7), apart(row)
    return {"hand": hand, "shape": s, "wide_mm": 1e3 * k["wide"], "lo": k["lo"], "hi": k["hi"], "deep": deep, **({"apart": a} if most is not None and a is not None and a > most else {}), "thumb": _place(row["thumb"], g - mid, k), "finger": _place(row[f], g - mid, k),
            **({"over": h} if os.environ.get("HOST2_CAP_TOUCHES", "0") == "1" and abs(up[1]) <= 0.7 and (h := over_mm(row)) is not None else {})}


def _place(v, o, k) -> dict:
    """How a digit stands to the cap: {"at": on | edge | over | under, "deg": how far down it pushes}.  v: a digit's entry in closing.meets()["rows"]; o: the grip point over the cap's middle."""
    if v is None:                                                     # it closes past it: over it from above, under it from below
        return {"at": "over" if o > 0 else "under"}
    if k["rim"] is not None and 1e-3 * v[0] < k["rim"] - 0.5 * (k["lo"] + k["hi"]):
        return {"at": "under"}
    return {"at": "on" if abs(v[1]) <= LEVEL_DEG else "edge", "deg": v[1]}


def _words(p) -> str:
    if p["at"] == "edge":
        return f"on its {'upper' if p['deg'] > 0 else 'lower'} edge only, pushing it {abs(p['deg']):.0f} deg {'down' if p['deg'] > 0 else 'up'}"
    return {"on": "on its side", "over": "over its top", "under": "under it"}[p["at"]]


def now_text(d) -> str:
    if not d:
        return ""
    if d.get("side_only"):
        return f"; the cap's side: z {d['lo']:.3f} to {d['hi']:.3f}"
    if d.get("shut_mm") is not None:
        return f"; that hand is closed to {d['shut_mm']:.0f} mm, the cap is {d['wide_mm']:.0f} mm across"
    return (f"; closing on its {d['wide_mm']:.0f} mm from here ({d['shape']}) that hand's thumb ends {_words(d['thumb'])}, its finger {_words(d['finger'])}"
            + (f", its end {abs(d['over']):.0f} mm {'higher' if d['over'] > 0 else 'lower'} than the thumb's" if abs(d.get("over") or 0.0) >= 2.5 and d["thumb"]["at"] == d["finger"]["at"] == "on" else "")
            + (f"; the two lean {d['apart']:.0f} deg apart, one pushes it down, the other up" if d.get("apart") else "") + ("; its digits then come lower than what stands or lies under the cap" if d.get("deep") else "") + f"; the cap's side: z {d['lo']:.3f} to {d['hi']:.3f}")


def passed(sess, cid, hand, shape) -> str | None:
    """For a closing that ended with nothing in the hand although the cap was at its grip point: where the ends of the digits passed it (asked before the hand closes)."""
    from rua.skills import _facts as F
    e = ends_at(sess, F.item(sess, cid), hand, shape)
    if not e or "thumb" not in e or e["thumb"]["at"] == e["finger"]["at"] == "on":
        return None
    return f"and its digits passed it: the thumb closed {_words(e['thumb'])}, the finger {_words(e['finger'])}; the cap's side goes from z {e['lo']:.3f} to {e['hi']:.3f}"


def promises_seat() -> bool:
    """False with HOST2_CAP_SIT_NEAR=1 (default 0): the line no longer says "inside the bounds of the thread start: let go here it sits on it".  In the 21 recaps of the records (exams of
    12-23, run2, run3) in which the hand was opened right after it, the cap was on the thread afterwards in 11; less than 3 mm beside the axis in 5 of 7.  a prediction the text cannot keep
    is taken out, not softened, unless it holds in 9 of 10 under 3 mm.  HOST2_CAP_HAND_AT's place of the hand stands there instead."""
    return os.environ.get("HOST2_CAP_SIT_NEAR", "0") != "1"


def start_z(sess, d, seat, cfg) -> float | None:
    """Height (action frame) of the cap's centre when it sits on the thread start, if the cap is inside the bounds in which the thread takes it now (the lab's own rule:
    Matterix clamps / caps.ScrewCap, the numbers of the fact "On the thread start ..."); None: it is not.  12-22: a cap in the hand 21 mm over its seat was already there,
    and the line said "off, 22 mm from its seat"."""
    from rua.skills import _facts as F
    if not promises_seat():
        return None
    c, ax = d["cap"], [float(x) for x in d["axis"]]
    v = [float(a) - float(b) for a, b in zip(c["p"], seat)]
    along = sum(a * b for a, b in zip(v, ax))
    across = math.sqrt(max(0.0, sum(a * a for a in v) - along * along))
    tilt = math.acos(max(-1.0, min(1.0, sum(float(a) * b for a, b in zip(c["axis"], ax)))))
    if across >= float(cfg.capture_radial_m) or not -0.005 < along < float(cfg.capture_axial_m) or tilt >= float(cfg.capture_tilt_rad):
        return None
    up = float(getattr(cfg, "thread_start_m", 0.005)) + sum((float(a) - float(b)) * float(k) for a, b, k in zip(c["c"], c["p"], c["axis"]))
    return float(F.at(sess, [s + up * a for s, a in zip(seat, ax)])[2])


def tilts_left(sess, r) -> dict | None:
    """The tilts of the liquid that is still in the source of a pour (the judge's own liquid model): {left_ml, runs_deg: more of it leaves from there on, done_deg: what is
    missing of the asked amount (part = True), or all of it, has left}.  None: nothing left, or the source has no such model."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    left = r.get("left_in_source_ml") if r.get("left_in_source_ml") is not None else r.get("fill_ml")
    pr = PC.profile(sess.inner.scene.assets[sess.ctx["pour_watch"].src])
    if left is None or pr is None or float(left) <= float(r.get("drop_ml") or PC.DROP_ML):
        return None
    left, want = float(left), float(r.get("want_ml") or 0.0) - float(r.get("into_opening_ml") or 0.0)
    part = 0.0 < want < 0.98 * left
    lies, first = float(r.get("lies_deg") or 0.0), min(1e-7, 0.1e-6 * left)                      # 12-22: a dry powder lies still up to its angle of repose (pour/judge.py)
    return {"left_ml": left, "part": part, "runs_deg": max(lies, math.degrees(PC.tilt_for(pr, left * 1e-6, first)[0])),
            "done_deg": max(lies, math.degrees(PC.tilt_for(pr, left * 1e-6, want * 1e-6 if part else None)[0]))}


def counted(x, need) -> str:
    """'89.6 of 90' (deg of a thread): a count that is not there yet is never rounded up to the whole.  Exam 12-22, slot30 k236: "90 of 90 deg", the cap still on; the hand let go
    in the belief that it was free, and that was the end of the only uncap that had turned all the way."""
    x, need = max(0.0, float(x)), float(need)
    s = f"{x:.0f}"
    return (s if x >= need or float(s) < float(f"{need:.0f}") else f"{math.floor(10.0 * x) / 10.0:.1f}") + f" of {need:.0f}"
