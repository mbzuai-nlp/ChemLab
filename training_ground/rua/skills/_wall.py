"""Where a vessel's own wall is free, which hand reaches it, and whether both hands have room at once, one at the cap, the other on that wall (HOST2_WALL_FREE=1, default 0).

Why: an uncap's first text says that the thread drags the container round when nothing keeps it (176 of run3's 191), that both hands hold nothing (191 of 191) and that both reach the CAP (175); that a hand
gets at the vessel's own wall, and where, in none.  A cap gripped at the right height on a slim vessel that stands free was lost in 14 of 19 closings, in a holder in 6 of 88.  In 709 turned uncaps the
other hand was on the vessel twice.  The two hands are asked for together (rua/bodies/<body>/both_hands.py): each for itself finds room at many caps where the two do not.  Facts only: which hand holds what
is not said."""
from __future__ import annotations

import importlib
import math
import os

ROUND_M = 0.008           # a finger's end is round, half as thick as this: how near to the cap's edge it may press on the wall without pressing on the cap follows from that (edge)
ON_M = 0.002              # where thumb and finger press lies this far within the wall's ends
LEAST_M = 0.010           # less wall than this is no wall
BAND_M = 0.060            # a longer free wall is looked at in pieces of this height
YAWS = tuple(range(-120, 121, 30))
KEEP_YAWS = 4             # of each shape, way and height those with the fingers nearest to the line from the shoulder
SHOULDER_M = 0.15         # beside the robot's middle


def on() -> bool:
    return os.environ.get("HOST2_WALL_FREE", "0") in ("1", "3")


# HOST2_WALL_FREE=3, default 0: 1, and the hand at the wall is looked at half rolled over too.  By hand on a free 20 mL vial (lab 4, cap to be screwed on by the right hand): the left hand level or
# on its side meets the other hand or the pad; rolled 45 to 53 deg about its fingers, their two ends level, it holds the glass 25 to 40 mm over the pad while the other hand goes round the cap.
# Of the place on the glass the one nearest to the cap that leaves its hand the swing, and at each place at the cap how far that hand's arm turns it in one grip (both_hands.in_one_grip): played by
# the letter of an older sentence, one pair with the hand low on the glass, 0 of 4 (the arm had 16 to 36 deg there).
# Said only of a cap that is to go on, and of a slim vessel: a bottle has a pair of places without it, no uncap is known that needs it, a 2 mL vial has no room so either (0 of 144 pairs).
ROLLED = (("rolled", 10.0, -50.0),)
ROLLED_WIDE_M = 0.035


def rolled() -> tuple:
    return ROLLED if os.environ.get("HOST2_WALL_FREE", "0") == "3" else ()


def short() -> bool:
    """HOST2_WALL_FREE=2: where the wall is free, how wide, and at which heights a hand's digits meet it, as the cap's own line says it for the cap.  Nothing about two hands
    at once, no pair, no ways asked: 1 names a pair, and played by the letter that pair held 0 of 23; what held a 20 mL vial while the other hand turned was the tip on its glass, 8 of 8."""
    return os.environ.get("HOST2_WALL_FREE", "0") == "2"


def body(sess):
    """The body's module that asks for two hands, or None."""
    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.both_hands")
    except Exception:  # noqa: BLE001 - a body without one: no such line
        return None


# ---------------------------------------------------------------------------------------------------------------- places of a hand
def edge(over) -> float:
    """A finger's round end presses on a wall; the cap over it stands out by over (m): so far below the cap's lower edge it has to press for its end not to press on the cap too."""
    return 0.0 if over <= 0.0 else ROUND_M if over >= ROUND_M else math.sqrt(ROUND_M ** 2 - (ROUND_M - over) ** 2)


def places(C, kind, xy, wide, rows) -> list:
    """Hands at an upright round thing on the axis xy: rows [(way, pitch, roll of a left hand, shape, height of the grip point)], both hands, turned about the vertical by YAWS."""
    from rua.host2 import hand_words as HW
    out = []
    for w, p, r, s, z in rows:
        for h, sg in (("left", 1.0), ("right", -1.0)):
            line = math.degrees(math.atan2(xy[1] - sg * SHOULDER_M, max(0.05, xy[0])))
            for y in sorted(YAWS, key=lambda v: abs(v - line)):
                R = HW.rot_ypr(y, p, sg * r)
                g = C.of_hand(C.grip_from_point(s), h)
                out.append({"kind": kind, "hand": h, "shape": s, "way": w, "yaw": y, "z": z, "ypr": (y, p, sg * r), "off": abs(y - line), "R": R, "wide_m": wide,
                            "p": [c - sum(R[i][k] * g[k] for k in range(3)) for i, c in enumerate((xy[0], xy[1], z))]})
    return out


def cap_rows(C, LV, k) -> list:
    """The heights at which thumb and finger both meet the cap's side (the text's own: _levels.ways): of each stretch the middle and the top."""
    by = {LV._words_of(w): (w, p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}
    return [(*by[words], s, z) for words, got in LV.ways(C, k)[0] if words in by for s, a, b in got for z in ((0.5 * (a + b), b) if b - a > 0.002 else (0.5 * (a + b),))]


def wall_rows(C, LV, lo, hi, wide, cap=None) -> list:
    """[(way, pitch, roll, shape, height)]: heights of the grip point at which a closing hand's thumb and one finger both press on the wall between lo and hi (each within _levels.LEVEL_DEG of level), every 2 mm.  cap: (lo, hi, how far it stands out) of the cap over it: no digit of this hand ends there (with the palm to the side the upper finger is 27 mm over the
    grip point: it would press on the cap that the other hand is to turn)."""
    out, wmm = [], round(1e3 * wide, 1)
    on_cap = lambda z, row: cap is not None and any(v and z + 1e-3 * max(v[0], v[2]) > cap[0] - edge(cap[2]) and z + 1e-3 * min(v[0], v[2]) < cap[1] for v in row.values())                # noqa: E731
    for w, p, r in tuple(C.WAYS[:-1]) + rolled():                     # (fingers straight down: they stand along the wall, not round it)
        up = tuple(C.up_in_hand(p, r))
        for s in LV._shapes(C, wide, w == "palm sideways"):
            far = (C.meets(s, wmm, 400.0, up) or {"rows": {}})["rows"]                                                                      # where every digit ends on a wall without an end
            far = far.get(0, {})
            got, a = set(), lo
            while a < hi - 1e-6:
                b = min(hi, a + BAND_M)
                a = max(lo, b - BAND_M)
                m = C.meets(s, wmm, round(1e3 * (b - a), 1), up)
                mid = 0.5 * (a + b)
                for o, row in (m["rows"] if m else {}).items():
                    if LV.holds(row, 1e3 * (b - a))[0] and all(mid + 1e-3 * v[2] <= hi - ON_M for v in _two(row)) and not on_cap(mid + 1e-3 * o, far):
                        got.add(round(mid + 1e-3 * o, 3))
                if b >= hi - 1e-6:
                    break
                a = b - 0.5 * BAND_M
            z = sorted(got)
            out += [(w, p, r, s, v) for i, v in enumerate(z) if i % 2 == 0 or i == len(z) - 1]
    return out


def _two(row) -> tuple:
    """Of the digits that press the thumb and the finger nearest to level."""
    f = min((k for k in row if k != "thumb"), key=lambda k: 999.0 if row[k] is None else abs(row[k][1]))
    return row["thumb"], row[f]


SAME_M = 0.0015           # the wall is as wide as at its widest to within this much on either side


def barrel(zs, r, lo, hi) -> dict | None:
    """The longest stretch of the wall between lo and hi over which the vessel is as wide as at its widest there: {"lo", "hi", "wide"}; None: under LEAST_M of it.  zs, r: heights (rising), radii.  Pure."""
    q = [(z, x) for z, x in zip(zs, r) if lo - 1e-9 <= z <= hi + 1e-9]
    most, runs = max((x for _z, x in q), default=0.0), []
    if most <= 0.0:
        return None
    for z, x in q:
        if x >= most - SAME_M:
            if runs and runs[-1][2]:
                runs[-1][1] = z
            else:
                runs.append([z, z, True])
        elif runs:
            runs[-1][2] = False
    a, b, _ = max(runs, key=lambda v: v[1] - v[0])
    return dict(lo=a, hi=b, wide=2.0 * most) if b - a >= LEAST_M else None


def nearest(cands, keep=KEEP_YAWS) -> list:
    """Of each hand, way, shape and height the turns with the fingers nearest to the line from the shoulder."""
    n, out = {}, []
    for i, c in enumerate(cands):                                    # (places() has them nearest first)
        k = (c["hand"], c["way"], c["shape"], c["z"])
        n[k] = n.get(k, 0) + 1
        if n[k] <= keep:
            out.append(i)
    return out


# ---------------------------------------------------------------------------------------------------------------- the question
def ask(C, B, bs, k, wall, xy, paths, limit_s=30.0, held=None) -> dict:
    """k: the cap on the mouth (_levels._scene's keys: lo, hi, wide, level, rim, on); wall: {"lo", "hi", "wide"} (m, action frame z); xy: the vessel's axis.  held: the cap is in a hand: the one place of that hand with the
    cap on its mouth; the wall is then the other hand's.  What the body says (both_hands.look), with the places."""
    from rua.skills import _levels as LV
    cap = places(C, "cap", xy, k["wide"], cap_rows(C, LV, k))
    wal = places(C, "wall", xy, wall["wide"], wall_rows(C, LV, wall["lo"], wall["hi"], wall["wide"], (k["lo"], k["hi"], 0.5 * (k["wide"] - wall["wide"])))) if wall["hi"] - wall["lo"] >= LEAST_M else []
    cap, wal = ([q[i] for i in nearest(q)] for q in (cap, wal))
    if held:
        cap, wal = [held], [c for c in wal if c["hand"] != held["hand"]]
    return dict(B.look(bs, cap, wal, paths, xy, limit_s=limit_s, most=ASKED, enough=1, **({"beside": True} if rolled() else {})), cap_places=cap, wall_places=wal)


# ---------------------------------------------------------------------------------------------------------------- the line
ASKED = 2                 # pairs followed to the end, at most
LIMIT_S = 30.0            # only against a look that never ends: what is asked is counted, not timed (both_hands.look)
STANDS_DEG = 12.0         # leans more: no line (these heights are not its wall's)


def scene(sess, d) -> tuple | None:
    """(k of the cap where it is on the mouth, the wall {"lo", "hi", "wide", "from"}, the vessel's axis, the module of the body); None: nothing to say."""
    from rua.isaac import observe as OB
    from rua.skills import _facts as F, _levels as LV

    c = d["cap"]
    if c is None or d["held"] or d["tilt"] > STANDS_DEG or F.holder(sess, d["n"]):
        return None
    B = body(sess)
    if B is None:
        return None
    foot, scale = F.at(sess, d["base"]), float(d["axis"][2])
    if c["on"]:
        lo = F.at(sess, c["lo"])[2]
    else:
        cfg = sess.inner.P(f"{d['n']}/ScrewCap").cfg
        q = sess.inner.pose(d["n"])[1]
        lo = F.at(sess, d["p"] + OB.qmat([float(x) for x in q]) @ [float(x) for x in cfg.seat_pos] - d["axis"] * float((c["p"] - c["lo"]) @ c["axis"]))[2]
    h = F.holder_top(sess, d["base"], d["top"], d["r"], (d["n"], f"{d['n']}_cap"))
    up, zs = float((d["p"] - d["base"]) @ d["axis"]), [0.0005 + 0.001 * i for i in range(int(1e3 * d["h"]))]
    r = B.outline(sess.bs, B.paths_of(sess.bs, (d["n"],))[0], [z - up for z in zs])
    w = barrel([foot[2] + scale * z for z in zs], [float(x) for x in r], max(foot[2], h["z"] if h else -9.0), lo)
    wide_under = 0.5 * w["wide"] >= float(c["r"]) - 0.0005 and 0.5 * w["wide"] < float(c["r"]) + 0.003 if w else False
    k = dict(lo=lo, hi=lo + float(c["h"]) * scale, wide=2.0 * float(c["r"]), rim=lo if wide_under else None, on=True, level=lambda _dist: h["z"] if h else foot[2])
    if c["on"]:
        k = LV._scene(sess, d) or k
    k = dict(k, stands_in=h["name"] if h else None)
    return k, w and dict(w, holder=h["name"] if h and w["lo"] - h["z"] < 0.004 else None, foot=foot[2]), [0.5 * (a + b) for a, b in zip(foot, F.at(sess, d["top"]))][:2], B


def held_place(sess, d) -> dict | None:
    """The hand that holds the loose cap, as places() has them, where it is once that cap stands on the thread start, turned as now (or so far that the cap is upright); None: none holds it, or it does not
    get there so."""
    import numpy as np

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _now as NW
    from rua.skills.recap.reward import seat
    c = d["cap"]
    h = None if c["on"] else F.holder(sess, f"{d['n']}_cap")
    if h is None:
        return None
    s, pr = seat(sess.inner, d["n"])
    to = NW.cap_hand_at(sess, h, c, d["axis"], s, pr.cfg)
    if to is None:
        return dict(hand=h, lost=True)
    v = sess.ad.observe(sess.bs)["hands"][h]
    R0 = np.asarray(HW.rot(v["quat_xyzw"]), float)
    ypr = to[1] or HW.angles(v["quat_xyzw"])
    R = np.asarray(HW.rot_ypr(*ypr), float) if to[1] else R0
    off = R0.T @ (np.asarray(F.model_xyz(sess, h), float) - np.asarray(v["xyz"], float))
    shape = (sess.ad.hand_command(sess.bs, h) or {}).get("shape")
    return dict(kind="cap", hand=h, shape=shape if shape in F.shape_points(sess) else "pinch", way="as it holds the cap now", yaw=float(ypr[0]), ypr=[float(x) for x in ypr], z=float(to[0][2]), off=0.0, R=R.tolist(),
                wide_m=2.0 * float(c["r"]), p=(np.asarray(to[0], float) - R @ off).tolist())


def look(sess, d, limit_s=LIMIT_S, turns_along=False) -> dict | None:
    """What stands and what the two hands find there now: ask()'s answer with "wall" and "k".  None too for a vessel that stands in something that reaches round it, unless it is known to turn with its cap
    (12-23 by hand, a 50 mL tube in its rack: open in 5 of 5 without the other hand; run3's caps gripped at the right height were lost in 6 of 88 closings in a holder, in 14 of 19 without one)."""
    from rua.skills import _facts as F
    q = scene(sess, d)
    if q is None:
        return None
    k, w, xy, B = q
    if k["stands_in"] and not turns_along:
        return None
    held = held_place(sess, d)
    if held and held.get("lost"):
        return None                                                  # (the cap lies over in the hand: that hand's place with the cap on the mouth is not known)
    r = ask(F.closing(sess), B, sess.bs, k, w or dict(lo=0.0, hi=0.0, wide=k["wide"]), xy, B.paths_of(sess.bs, (d["n"], f"{d['n']}_cap")), limit_s, held)
    return dict(r, held=held and held["hand"], wall_is=w, k=k, xy=xy, cap_on=bool(d["cap"]["on"]))


def cap_hands(sess, d, enough=1) -> list:
    """One full hand pose (or more) of each hand at the cap as it stands now, on the mouth or loose and upright: [{"hand", "shape", "xyz" (the grip point: what move() takes), "ypr", "way", "opens": all
    the way}], the fingers nearest to the line from the shoulder first: thumb and finger both on the cap's side (_levels.ways), the hand open and closing clear of the room, arm and trunk get it there
    balanced.  Whether there is a clear way to it is not looked at.  [] : none, or a body that does not say.  Not behind this module's switch."""
    from rua.skills import _facts as F, _levels as LV
    k, B, C = LV._scene(sess, d), body(sess), F.closing(sess)
    if k is None or B is None or not hasattr(C, "meets"):
        return []
    mid = [0.5 * (a + b) for a, b in zip(F.at(sess, d["cap"]["lo"]), F.at(sess, d["cap"]["hi"]))]
    q = sorted(places(C, "cap", mid[:2], k["wide"], cap_rows(C, LV, k)), key=lambda c: c["off"])
    return [dict(hand=c["hand"], shape=c["shape"], xyz=[*mid[:2], c["z"]], ypr=c["ypr"], way=c["way"]) for c in (q[i] for i in B.one_hand(sess.bs, q, B.paths_of(sess.bs, (d["n"], f"{d['n']}_cap")), enough))]


def line(sess, cid, d, turns_along=False) -> str | None:
    """The sentence, or None.  turns_along: the vessel is known to turn with its cap (a turn has shown it): then a vessel in a holder is looked at too."""
    if short():
        return short_line(sess, cid, d)
    if not on():
        return None
    if rolled() and not hasattr(body(sess), "in_one_grip"):              # (value 3 is the G1-D's only: a body that cannot be asked so says nothing)
        return None
    if rolled() and (d["cap"] is None or d["cap"]["on"] or 2.0 * float(d["r"]) > ROLLED_WIDE_M):
        return None
    r = look(sess, d, turns_along=turns_along)
    return None if r is None else text(cid, r) + (getattr(body(sess), "PRESSES", "") if rolled() and r["pairs"] else "")


def short_line(sess, cid, d) -> str | None:
    """HOST2_WALL_FREE=2's sentence for a vessel that stands free, or None."""
    from rua.skills import _facts as F, _levels as LV
    q, C = scene(sess, d), F.closing(sess)
    if q is None or q[0]["stands_in"] or not hasattr(C, "meets"):
        return None
    k, w = q[0], q[1]
    if w is None:
        return f"{cid}'s own wall: under the cap's lower edge (z {k['lo']:.3f}) less than {1e3 * LEAST_M:.0f} mm of it is free."
    return short_text(cid, k, w, met(C, LV, k, w))


def met(C, LV, k, w) -> list:
    """[(words of the way, [(shape, low, high)])]: where a closing hand's thumb and a finger press on the wall, no digit on the cap (wall_rows)."""
    got = {}
    for way, p, r, s, z in wall_rows(C, LV, w["lo"], w["hi"], w["wide"], cap=(k["lo"], k["hi"], 0.5 * (k["wide"] - w["wide"]))):
        if s != "nip":                                                # by hand 12-23 it squeezed a round vial out in 3 of 11 (tip 0 of 8)
            got.setdefault((LV._words_of(way), s), []).append(z)
    out = {}
    for (words, s), z in got.items():
        out.setdefault(words, []).append((s, min(z), max(z)))
    return list(out.items())


def short_text(name, k, w, rows) -> str:
    """Pure."""
    s = (f"{name}'s own wall is free from z {w['lo']:.3f} ({'the top of ' + w['holder'] if w.get('holder') else 'its foot' if w['lo'] - w.get('foot', w['lo']) < 0.004 else 'narrower below'}) to {w['hi']:.3f}, "
         f"{1e3 * w['wide']:.0f} mm across; the cap's lower edge is at {k['lo']:.3f} with the cap on. ")
    if not rows:
        return s + "At no height do a closing hand's thumb and finger both press on it without touching the cap."
    one = lambda n, a, b: f"{n} z {a:.3f}" + (f" to {b:.3f}" if b - a >= 0.0015 else "")                     # noqa: E731
    return s + "With the grip point on its axis a closing hand's thumb and finger both press on it, no digit on the cap: " + "; ".join(f"{words}: " + ", ".join(one(*g) for g in got) for words, got in rows) + "."


def text(name, r) -> str:
    """The sentence.  Pure."""
    w, k = r["wall_is"], r["k"]
    if w is None:
        return f"{name}'s own wall: under the cap's lower edge (z {k['lo']:.3f}) less than {1e3 * LEAST_M:.0f} mm of it is free."
    s = (f"{name}'s own wall is free from z {w['lo']:.3f} ({'the top of ' + w['holder'] if w['holder'] else 'its foot' if w['lo'] - w.get('foot', w['lo']) < 0.004 else 'narrower below'}) to {w['hi']:.3f}, "
         f"{1e3 * w['wide']:.0f} mm across (the cap's lower edge {'is' if r.get('cap_on', True) else 'when it is on'} at {k['lo']:.3f}). ")
    whole = lambda v: f"{round(v) + 0:d}"                                                                                                                 # noqa: E731
    pose = lambda c: (f"{c['shape']}, xyz [{r['xy'][0]:.3f}, {r['xy'][1]:.3f}, {c['z']:.3f}], yaw_deg {whole(c['ypr'][0])}, pitch_deg {whole(c['ypr'][1])}, roll_deg {whole(c['ypr'][2])}")          # noqa: E731
    P, Q = r["wall_places"], r["cap_places"]
    if not P:
        return s + "At no height do a closing hand's thumb and finger both press on it."
    says = {}
    for h in dict.fromkeys(p["hand"] for p in P):
        z = [P[i]["z"] for i in r["wall"] if P[i]["hand"] == h]
        says[h] = "nowhere" if not z else f"at z {min(z):.3f}" + (f" to {max(z):.3f}" if max(z) - min(z) > 0.0015 else "")
    one = len(set(says.values())) == 1 and len(says) == 2
    s += "A hand has room to close on this wall alone and gets there from where the robot stands now with its xyz: " + (f"either hand {next(iter(says.values()))}. " if one else ", ".join(f"the {h} hand {v}" for h, v in says.items()) + ". ")
    if not r["wall"]:
        return s.rstrip()
    if not r["cap"]:
        return s + ("At the cap, on the mouth, no hand has room from here." if not r.get("held") else f"The {r['held']} hand, turned as it holds the cap now, has no room or does not get there with the cap on the mouth.")
    if r["pairs"]:
        i, j, gap, deg, who = r["pairs"][0]
        a, b = Q[i], P[j]
        if r.get("beside"):                                          # value 3: the one place at the wall, and at the cap all that go with it
            ways = {}
            for x in sorted(r["beside"]):
                ways.setdefault((Q[x]["shape"], whole(Q[x]["ypr"][1]), whole(Q[x]["ypr"][2])), []).append((Q[x]["ypr"][0], Q[x]["z"], r["beside"][x]))
            z3 = lambda v: f"{min(v):.3f}" + (f" to {max(v):.3f}" if f"{max(v):.3f}" != f"{min(v):.3f}" else "")                                              # noqa: E731
            arc = lambda v: ", ".join(f"{d} at yaw_deg {whole(y)}" for y, d in sorted({(y, d) for y, _z, d in v}))                                            # noqa: E731
            return s + (f"Both hands at once: with the {b['hand']} hand at this wall ({pose(b)}), which it gets to {'before' if who == 'wall' else 'after'} the other one, the {a['hand']} hand has room at the cap and gets there; "
                        f"how many deg the arm turns the cap there in one grip, trunk as looked at: " + "; ".join(f"{sh}, pitch_deg {pt}, roll_deg {rl}, z {z3([z for _y, z, _d in v])}: {arc(v)}" for (sh, pt, rl), v in ways.items())
                        + f". The two hands meet after {deg} deg.")
        return s + (f"Both hands at once, one at the cap and one at this wall: there is room, and the planner finds a way for each from here, the one at the {who} there first: {a['hand']} at the cap ({pose(a)}), "
                    f"{b['hand']} at the wall ({pose(b)}); {gap:.0f} mm between the hands, and the one at the cap turns {deg} deg round it before it meets the other.")
    if not r["tried"]:
        return s + "Both hands at once, one at the cap and one at this wall: no, only the same hand gets to both."
    first, end = "Both hands at once, one at the cap and one at this wall: ", " One after the other each of them gets there."
    if r["met"] >= r["tried"]:
        return s + first + f"no, in none of {r['tried']} pairs of places asked, the two hands meet in every one (in the best by {max(1.0, -1e3 * r['least']):.0f} mm)." + end
    # some pairs leave room between the hands: only those followed to the end are answered (12-23: "in the other 1846 one of them does not get there" was said with none followed)
    some = f"of {r['tried']} pairs of places the two hands meet in {r['met']}; of the other {r['apart']} "
    if r["asked"]:
        return s + first + ("not found: " if r.get("cut") else "no: ") + some + (f"the {r['asked']} followed to the end fail, one hand does not get there while the other stays"
                                                                               + (", the rest was not asked" if r.get("cut") else "")) + "." + end
    return s + first + ("open: " + some + f"the {r.get('looked', 0)} with the most room were looked at, and in none does each hand by itself get to its place; the rest was not asked." if r.get("cut") else "no: " + some + "there is none in which each hand by itself gets to its place.") + end
