"""(HOST2_SYRINGE_NOW=2; default 0): where both hands have room on the syringe at once while its point is in the source's liquid.

Why.  By hand on h5 try 5c, k 211, 05:50: the holds of the pick's text (nip, palm down, pitch 15, the barrel's middle) take the syringe off its pad at the first closing, and then the disc, 48 mm over the grip point, stands
beside that hand's own palm: the other hand's fingers met it 44 mm short of the disc, the syringe and the vial fell.  The pull is the one step of the lab in which both hands have to be on one thing 48 mm apart.
Asked of the body's own look for two hands (rua/bodies/<body>/both_hands.py, HOST2_WALL_FREE's: each hand's room, arms, trunk, balance, the hands against each other, the planner's way for the one and then for the other).
A place found is said with its numbers, as _wall.text says it; nothing from a try; when none is found, that."""
from __future__ import annotations

import numpy as np

UNDER_M, ASKED, FOUND, LIMIT_S = 0.005, 6, 3, 40.0
LOW_PART_M = 0.036
SLACK_MM = 0.5
DISC_UP_MM = 6                 # the step takes the disc's middle within 10 mm of the grip point along the syringe


def stands(sess, tu) -> dict | None:
    """The syringe upright on the source's axis, its point UNDER_M under the liquid (or half way down in less): {"xy", "lo", "hi", "disc", "under_mm", "dz"} in the action frame; None: the source does not stand."""
    from rua.host2 import syringe_now as SN
    from rua.skills import _facts as F

    d = F.item(sess, tu.src)
    chk = tu._needle()
    if d["tilt"] >= 5.0 or chk.get("under_liquid_mm") is None or chk.get("over_floor_mm") is None:
        return None
    o, ax, _R = tu._axis()
    end = SN._point(tu)[1]
    p = chk.get("point_w")
    z = float(F.at(sess, p if p is not None else o + end * ax)[2])
    top, floor = z + 1e-3 * float(chk["under_liquid_mm"]), z - 1e-3 * float(chk["over_floor_mm"])
    if top - floor < 0.003:
        return None
    under = min(UNDER_M, 0.5 * (top - floor))
    z0 = top - under - end                                                                    # the syringe's origin
    at = F.at(sess, d["top"])
    return dict(xy=[float(at[0]), float(at[1])], z0=z0, lo=z0 + float(tu.sy["barrel_z"][0]), hi=z0 + float(tu.sy["barrel_z"][1]), disc=z0 + float(tu.disc_at()), under_mm=1e3 * under)


def _pad(C, K, shape, digit, i):
    """Where the pad of a digit is (hand frame) at step i of its closing, by the body's own numbers."""
    if K is C:
        return np.asarray(C._pad(shape, i / (C.STEPS - 1.0), digit), float)
    o, M = K._ends(shape, i)[digit]
    return np.asarray(o, float) + np.asarray(C.S.SHAPE_PADS.get(shape, C.S.PAD_IN_DP)[digit], float) @ np.asarray(M, float)


def disc_rows(C, z, sy, lo_m) -> list:
    """[(way, pitch, roll, shape, height)] at which thumb and finger of a closing hand both stop on the disc's edge, not on the rod under it or past it, their pads as far apart as they come there: the height nearest to the
    disc's middle and the highest one, grip point at most DISC_UP_MM from it.  By the hand's own shape (closing._skin, _ends, _pad).
    The step counts a hand at the disc from an opening of 14 mm on (lo_m).  In the simulator the fingers press in and stop 3 to 4 mm narrower than their shape says: tip level (pitch 0) 13.2, 14.1, 14.0, 13.5 mm at
    -2, 0, +2, +4 mm (the shape: 18.4 to 17.8), tip at pitch 15 15.7 mm (3 draws that counted; the shape: 18.8), nip 11 to 13 mm (4 closings, none counted, and it let the syringe slip).  So only
    tip, and only the turns in which it stops within SLACK_MM of the widest it does on this disc."""
    from rua.skills import _levels as LV, _neck as NK
    K = C._shared() if hasattr(C, "_shared") else C
    if not all(hasattr(K, x) for x in ("_skin", "_ends", "_open_points", "STEPS")):
        return []
    wide, thick, rod = 2e3 * float(sy["disc_m"][0]), 1e3 * float(sy["disc_m"][1]), 1e3 * float(sy["rod_m"][0])
    foot, got, step = 14.0, {}, 0.0                                                              # so much rod under it is looked at
    T = NK.Shape([(1e-3 * x, 1e-3 * (rod if x < foot else wide)) for x in np.arange(0.0, foot + thick + 0.01, 0.5)], 1e-3 * (foot + thick))
    gap = lambda f, i, k: 1e3 * float(np.linalg.norm(_pad(C, K, "tip", "thumb", i) - _pad(C, K, "tip", f, k)))  # noqa: E731
    for w, p, r in getattr(C, "CAP_WAYS", C.WAYS):
        up = tuple(C.up_in_hand(p, r))
        if "tip" not in LV._shapes(C, 1e-3 * wide, w == "palm sideways"):
            continue
        for o in range(-DISC_UP_MM, DISC_UP_MM + 1):
            t = T.touch(K, "tip", up, foot + 0.5 * thick + o)
            if t and all(v[1] >= foot - 1.0 for v in t.values()):
                f = next(k for k in t if k != "thumb")
                i, k = t["thumb"][0], t[f][0]
                step = max(step, gap(f, i, k) - gap(f, min(i + 1, K.STEPS - 1), min(k + 1, K.STEPS - 1)))
                got.setdefault((w, p, r), {})[o] = gap(f, i, k)
    most = max((g for q in got.values() for g in q.values()), default=0.0)
    out = []
    for way, q in got.items():
        bar = max(1e3 * lo_m, most - max(SLACK_MM, step))
        ok = [o for o in q if all(q.get(o + e, 0.0) >= bar for e in (-1, 0, 1))]                 # and 1 mm to either side: a hand stands 1 to 3 mm off its goal
        if ok:
            out += [(*way, "tip", z + 1e-3 * o) for o in sorted({min(ok, key=abs), max(ok)})]
    return out


def barrel_rows(C, lo, hi, wide) -> list:
    """[(way, pitch, roll, shape, height)] at which thumb and finger of a closing hand both press on the barrel: of each way and shape the lowest, the highest and the one between (the lowest ones are looked for on the
    barrel's lower part by itself: closing.meets asks no further down than 12 mm under the middle of what it is given)."""
    from rua.skills import _levels as LV, _wall as WL
    by, out = {}, []
    for a, b in ((lo, min(hi, lo + LOW_PART_M)), (lo, hi)):
        for w, p, r, s, z in WL.wall_rows(C, LV, a, b, wide):
            if z <= hi:                                                                       # the step: the grip point not beyond the finger flange
                by.setdefault((w, p, r, s), set()).add(z)
    for k, v in by.items():
        z = sorted(v)
        out += [(*k, x) for x in dict.fromkeys((z[0], z[len(z) // 2], z[-1]))]
    return out


def look(sess, tu) -> dict | None:
    """{"at": stands(), "pairs": [(hold, disc, gap mm, who goes first, the hold on the syringe where it stands now or None)], "here": does it stand now?, ..}; None: nothing to say."""
    from rua.host2.syringe_hand import SY
    from rua.skills import _facts as F, _wall as WL

    C, B, at = F.closing(sess), WL.body(sess), stands(sess, tu)
    if at is None or B is None or not hasattr(C, "meets"):
        return None
    od, wide = float(tu.sy["od_m"]), 2.0 * float(tu.sy["disc_m"][0])
    paths = B.paths_of(sess.bs, tuple(x for x in (tu.obj_y, tu.dst, (getattr(tu.inner, "syringe_needle", None) or {}).get(tu.obj_y)) if x))
    rows = barrel_rows(C, at["lo"], at["hi"], od)
    hold = WL.places(C, "wall", at["xy"], od, rows)
    disc = WL.places(C, "cap", at["xy"], wide, disc_rows(C, at["disc"], tu.sy, wide - SY.DISC_NARROW_M))
    hold, disc = ([q[i] for i in WL.nearest(q)] for q in (hold, disc))
    r = {"at": at, "pairs": [], "holds": len(hold), "discs": len(disc), "s": 0.0, "here": False, "looks": []}
    if not hold or not disc:
        return r
    o, ax, _R = tu._axis()
    now = F.item(sess, tu.dst)
    parts, key, there = [hold], (lambda c, up=0.0: (c["hand"], c["shape"], c["way"], round(c["z"] - up, 4))), {}
    if float(ax[2]) > 0.996 and not now["held"] and not F.hand_of(sess, now):                # it stands: the holds a hand has room for there first, turned about the vertical as it likes (the syringe is round)
        a = [float(c) for c in F.at(sess, o)]
        dz = a[2] - at["z0"]
        here = WL.places(C, "wall", a[:2], od, [(*q[:4], q[4] + dz) for q in rows])
        here = [here[i] for i in WL.nearest(here)]
        for c, x in zip(here, B.alone(sess.bs, here, paths)):
            if x:
                there.setdefault(key(c, dz), []).append(c)
        parts = [[c for c in hold if key(c) in there], [c for c in hold if key(c) not in there]]
        r["here"] = True
    for some in parts:
        if not some:
            continue
        q = B.look(sess.bs, disc, some, paths, at["xy"], limit_s=LIMIT_S, most=ASKED, enough=FOUND)
        r["s"] += q["s"]
        r["looks"].append({k: q[k] for k in ("cap_room", "wall_room", "tried", "met", "apart", "looked", "both_reach", "asked", "why", "least", "s", "cut") if k in q})
        for i, j, gap, _deg, who in q["pairs"]:                                              # .. and does its arm get there from here?
            c = there.get(key(some[j])) or []
            k = B.one_hand(sess.bs, c, paths) if c else []
            r["pairs"].append((some[j], disc[i], gap, who, dict(c[k[0]], at=[*a[:2], c[k[0]]["z"]]) if k else None))
        if r["pairs"]:
            break
    r["pairs"].sort(key=lambda p: p[4] is None)
    r["pairs"] = [p for i, p in enumerate(r["pairs"]) if all(p[0]["hand"] != q[0]["hand"] for q in r["pairs"][:i])]                  # of each hand at the barrel the first
    return r


def words(r, dst, src, end) -> str:
    """The sentence.  Pure."""
    a = r["at"]
    n = lambda v: f"{round(v) + 0:d}"  # noqa: E731
    pose = lambda c: (f"{c['shape']}, xyz [{a['xy'][0]:.3f}, {a['xy'][1]:.3f}, {c['z']:.3f}], yaw_deg {n(c['ypr'][0])}, pitch_deg {n(c['ypr'][1])}, roll_deg {n(c['ypr'][2])}")  # noqa: E731
    s = (f"Both hands at once on {dst}, one at its barrel and one at its disc, looked at with the syringe upright in the middle of the opening of {src}, its {end} {a['under_mm']:.0f} mm under the liquid "
         f"(its barrel then from z {a['lo']:.3f} to {a['hi']:.3f}, its disc's middle at z {a['disc']:.3f}): ")
    if not r["pairs"]:
        q = r["looks"]
        if not q or not sum(x.get("tried", 0) for x in q):
            return s + "no two places were found, one for each hand, to ask together."
        met, tried = sum(x.get("met", 0) for x in q), sum(x.get("tried", 0) for x in q)
        return s + f"no pair of places was found: in {met} of {tried} pairs the two hands meet" + (", in the others looked at one hand does not get there" if met < tried else "") + "."
    spot = lambda c: f"xyz [{', '.join(f'{x:.3f}' for x in c['at'])}], yaw_deg {n(c['ypr'][0])}"  # noqa: E731
    s += "there is room, and the planner finds a way for each hand from where the robot stands (looked at without the syringe in the hand; at the disc in shape tip only, nip not asked; one pair for each hand at the barrel, others were not all asked): " + "; ".join(
        f"{h['hand']} hand at the barrel ({pose(h)}) with the {d['hand']} hand at the disc ({pose(d)}), {gap:.0f} mm between the hands, the one at the {'barrel' if who == 'wall' else 'disc'} there first"
        + ("" if not r["here"] else f" (at the barrel where the syringe stands now that hand has room so too and gets there: {spot(c)}, the same pitch and roll)" if c else " (at the barrel where the syringe stands now that hand does not get so)")
        for h, d, gap, who, c in r["pairs"]) + "."
    return s


def line(sess, tu) -> tuple:
    """(the start's line, does it name a hold on the syringe where it stands now?); "" when nothing can be said."""
    import time

    from rua.host2 import syringe_now as SN
    t = time.time()
    try:
        r = look(sess, tu)
        print(f"[rua] syringe_hold: {time.time() - t:.1f} s: {({k: v for k, v in (r or {}).items() if k != 'pairs'})}"[:900], flush=True)
        return ("", False) if r is None else (words(r, tu.dst, tu.src, SN._point(tu)[0]), any(p[4] for p in r["pairs"]))
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] syringe_hold: not asked: {exc!r}"[:300], flush=True)
        return "", False
