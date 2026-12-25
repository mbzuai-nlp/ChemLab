"""HOST2_TOOL_HOLD=1 (default 0): a spatula in its stand: what of the hand's shapes stays on it and where, and the turns in which a hand has room there.

Records of the served models (run2, the rehearsals, run6 rounds 1 to 4): begun with the spatula in the hand 11 of 11 scrapes done, begun with it in its stand 0 of 77.  In 50 of the 56 that gave numbers
the first way went to the held place the text names (the end of the 3 mm rod) to the millimetre; the first closing was pinch in 53, power in 23, nip in 1.  Pinch and power do not hold what is under 8 mm
wide, and no line said so (a tube end's facts do since 12-23, and there it helped).
By hand it left the stand in two holds: in tip on the rod at that very place, the palm to the robot's middle (12-24: an earlier check 5 of 5, an earlier check 5 of 5, an earlier check 2 of 2), and in nip on the blade above it, but
there only with the spoon brought over the ring's middle on the way up (an earlier check 2 of 3; straight up 0 of 6 by an earlier check, 0 of 2 by an earlier check: the ring takes it).  Tip ends with its two pads 9 mm apart: its three digits close round the rod.
Now: the smallest openings of the shapes stand beside the tool's own thickness, with the shapes a spatula has stayed in and where; and the turns in which a hand has room there are named, as for a vial or
a cap; where the hand alone has room and the trunk has not (lab 4, PLGA k 26: "the torso would be 60 mm inside the bench" at u_m 0, room at 0.1 to 0.2), from which places of the wheels it has; and while
the spoon is still under the ring, how far it is beside the ring's middle and how much passes.  Only words: no judge reads them, a hand may take the tool anywhere, nothing moves.  With the tool in a hand everything is as before."""
from __future__ import annotations

import math
import os
import re

import numpy as np

ENV = "HOST2_TOOL_HOLD"
SHAPES_ENV = "HOST2_HOLD_SHAPES"                           # default 0: every shape of the hand in the same words (each_shape), no word of which one a spatula has stayed in
TURNS = (0, 15, -15, 30, -30)                              # about the upright
WAYS = (("palm sideways", 0.0, -90.0), ("palm sideways", 15.0, -90.0), ("palm down", 0.0, 0.0), ("palm down", 15.0, 0.0), ("palm down", 30.0, 0.0))      # fingers forward: (words, pitch, roll of the left hand)
STEP_M, FAR, ASK_S = 0.05, 5, 1.5                         # other places of the wheels: so far apart, so many to each side, so long for one hand (s)
NEAR_RING_M = 0.04                                         # farther beside it the spoon is not under that ring
LIFT_M, LEAVE_M = 0.12, 0.003                              # the way out of the stand that is asked for the arm; so deep the tool may be in what is beside it
FACE_DEG = 30.0                                            # on the blade the pads close across its flat sides, not along them
KIND = re.compile(r"(tool_[a-z]+[0-9]*)_")                 # as host2/labtask/nearstart.py: a tool's kind in its scene name
HELD_IN = {"unitree_g1d_dex3": {"tip": "rod", "nip": "blade"}}          # the shapes a hand of this body took a spatula out of its stand in, and which part of it was between the digits


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def blade(tu):
    """(from, to, across, thick) of the flat part above the spoon, m; None: a tool without one, not a scrape, or the switch off."""
    if not on() or getattr(tu, "verb", None) != "scrape":
        return None
    from rua.skills.scrape.facts import spans

    return spans(tu.tool.spec).get("blade")


def held_in(sess, every=False) -> dict:
    from rua.skills import _terms as TM

    d = HELD_IN.get(TM.body_of(sess), {})
    if shapes_on():
        return d                                           # both ways a hand of this body has it are looked at, none left out for the other
    # 2: nip on the blade is out.  Taken out of the stand by it and still in the hand on the other side of the ring, by hand: the 200 mm spatula 5 of 14 (all five with the spoon moved over the ring in
    # steps), the 150 mm one 1 of 11, once more out and gone on the way; run6 1 of 6 (three of the lost ones pulled sideways at once).  By tip on the rod: by hand 20 of 24 and 4 of 4, run6 2 of 2.  On the blade it
    # turns about the two pads when the spoon leaves the ring.  Nip is named where in tip no turn has room
    return {k: v for k, v in d.items() if v == "rod"} if os.environ.get(ENV) == "2" and not every else d


def recorded(sess, tu) -> float | None:
    """How far over the middle of its spoon this body's hand has held a tool of this kind, on its blade (m; near.json, the grip point of the shape it had there).  None: no such hold on record."""
    import importlib

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _terms as TM

    b, pts, k = blade(tu), F.shape_points(sess), KIND.match(tu.name)
    if b is None or not pts:
        return None
    try:
        rows = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.nearstart").table().get("tools") or {}
    except Exception:  # noqa: BLE001 - a body without such a table
        return None
    for g in rows.get(k.group(1) if k else tu.name) or []:
        if g.get("shape") in pts:
            at = HW.shift(g["xyz"], HW.quat(HW.rot_ypr(*g["ypr"])), HW.offset(pts, g["hand"], {"shape": g["shape"]}))
            far = float(at[0]) - float(tu.tool.spec["spoon_m"][0])       # (along the tool, its own x)
            if b[0] <= far <= b[1]:
                return far
    return None


def up_the_blade(sess, tu) -> tuple:
    """(the point on the blade where a hand has held it, else its middle, env frame; how far over the held place, m)."""
    b, (g, w) = blade(tu), (np.asarray([float(c) for c in v], float) for v in tu.tool_now()[:2])
    far = recorded(sess, tu) or 0.5 * (b[0] + b[1])
    n = float(np.linalg.norm(g - w))
    return w + (g - w) / n * far, far - n


def rod_ends(tu, rod) -> str:
    """2: the held place of the two 3 mm spatulas is the very end of the rod: half of each pad is on the blade, which is as thin as paper.  Pulled up out of the stand there tonight 3 of 9 (an earlier check 0 of 3, an earlier check
    3 of 6; earlier in the day 12 of 12), 10 to 14 mm nearer to the spoon 6 of 7 (an earlier check 2 of 2, an earlier check 4 of 5); of the 150 mm one, whose rod goes on for 5 mm, 4 of 4 at the held place."""
    if os.environ.get(ENV) != "2" or not rod:
        return ""
    g, w = (np.asarray([float(c) for c in v], float) for v in tu.tool_now()[:2])
    return ", where the rod ends, and 10 to 14 mm nearer to the spoon" if float(rod[1]) - float(np.linalg.norm(g - w)) < 0.002 else ""


def shapes_on() -> bool:
    return on() and os.environ.get(SHAPES_ENV, "0") == "1"


def thin_hold(body) -> dict | None:
    """rua/bodies/<body>/thin_hold.json (made by rua/bodies/thin_hold.py), None: a body without one."""
    import json
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "bodies" / str(body) / "thin_hold.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def each_shape(T, rod_end, held, b, rod_mm, least_mm=None, thin=()) -> str:
    """(HOST2_HOLD_SHAPES).  In the question round of 12-25 (round_h5) 16 of 16 first grips on a spatula were tip, the only shape the text named, 15 of them asked for at the very held place it named, and 12 of
    the 16 were gone at the next move.  Two of the three spatulas are named at the very end of their rod, the third 5 mm under it: there a digit's end lies half beside the rod, over a blade 2.4 to 2.7 mm thinner.
    What a hand's shape does on such a tool, all shapes in the same words, none before another: where its digits lie, whether they push against each other, where along the tool they are all on one thickness.  How hard they push is not said: the one reading on a rod (12-25: 3.2 N) was taken across its end, and sank to 1.1 N before the tool was gone.
    rod_end, held, b: along the tool from the middle of the spoon (m; b: the blade's from, to, across, thick); T: thin_hold.json.  Pure."""
    def way(w, v):
        if not v["rod"]:
            return f"{w} the thumb alone, the tool is in the gap between the two fingers" if v.get("gap") else f"{w} not from two sides"
        return (f"{w} " + ", ".join(f"{f} {lo:d} to {hi:d}" for f, (lo, hi) in v["rod"]["lies_mm"].items()) + f", {v['rod']['off_deg']} deg" + ("" if v["blade"] else ", its pads do not come together on the blade"))
    rows, low, up = [], {}, {}
    for s, W in T["shapes"].items():
        rows.append(f"{s}: " + "; ".join(way(w, v) for w, v in W.items()))
        on = lambda part: [e for v in W.values() if v[part] for e in v[part]["lies_mm"].values()]      # noqa: E731,B023
        r, q = on("rod"), on("blade")
        low[s] = max(e[1] for e in r) if r else None
        up[s] = -min(e[0] for e in q) if q and max(e[1] for e in q) - min(e[0] for e in q) <= 1e3 * (b[1] - b[0]) else None
    far = lambda d: ", ".join(f"{s} {v} mm" if v is not None else f"{s} nowhere" for s, v in d.items())      # noqa: E731
    more = 1e3 * (rod_end - held)
    return ("Each shape of the hand closed on this tool, from the hand's own form: where its digits lie along it (mm from the grip point, + away from the spoon) and how far the thumb and the fingers are from pushing straight against each other (deg). "
            + ". ".join(rows) + f". The rod ({rod_mm:.3g} mm across) ends " + ("at the held place" if abs(more) < 2.0 else f"{more:.0f} mm beyond the held place, away from the spoon")
            + f", the blade ({1e3 * b[3]:.1f} mm thick) goes on from there for {1e3 * (b[1] - b[0]):.0f} mm; digits that lie across that end have the rod between them, not the blade. "
            f"All of a shape's digits lie on the rod with the grip point about this far from its end toward the spoon: {far(low)}; on the blade, about this far from it the other way: {far(up)}."
            + (f" What is under {least_mm:.0f} mm wide does not stay in {' and '.join(thin)}." if least_mm else ""))


def closes(sess, tu) -> str | None:
    """What of the hand's shapes stays on it."""
    from rua.skills import _facts as F, _terms as TM
    from rua.skills.scrape.facts import spans

    C, b = F.closing(sess), blade(tu)
    if C is None or b is None or not hasattr(C, "ends_at"):
        return None
    if shapes_on() and (T := thin_hold(TM.body_of(sess))) and (r := spans(tu.tool.spec).get("rod")):
        g, w = (np.asarray([float(c) for c in v], float) for v in tu.tool_now()[:2])
        no = [k for k in T["shapes"] if C.slips(k, b[3])]
        T = dict(T, shapes={k: {w_: dict(v, gap=C.between_fingers(k, "pitch 15" if "down" in w_ else "palm sideways", r[2])) for w_, v in W.items()} for k, W in T["shapes"].items()})
        return each_shape(T, r[1], float(np.linalg.norm(g - w)), b, 1e3 * r[2], 1e3 * max((x for x in (0.002 * i for i in range(1, 20)) if no and C.slips(no[0], x - 1e-6)), default=0.0), no)
    e, rod, was = C.ends_at(), spans(tu.tool.spec).get("rod"), held_in(sess)
    thin = [k for k in e if C.slips(k, b[3])]
    least = max((w for w in (0.002 * i for i in range(1, 20)) if thin and C.slips(thin[0], w - 1e-6)), default=None)
    where = {"rod": "on its rod at the held place" + rod_ends(tu, rod), "blade": f"on its blade, {1e3 * up_the_blade(sess, tu)[1]:.0f} mm further from the spoon"}
    return ("Closed on nothing, the two pads that meet are apart by: " + ", ".join(f"{k} {v:g} mm" for k, v in e.items()) + (f"; what is under {1e3 * least:.0f} mm wide does not stay in {' and '.join(thin)}" if least else "")
            + f". The blade is {1e3 * b[3]:.1f} mm thick" + (f", the rod {1e3 * rod[2]:.3g} mm" if rod else "") + "."
            + (" A spatula has stayed in a hand of this robot in " + ", and in ".join(f"{k}, {where[was[k]]}" for k in was if k in e) + "." if was else ""))


def pads_line(C, shape, hand) -> list | None:
    """The way the thumb's pad goes to the finger's, half closed, hand frame."""
    try:
        a, b = (np.asarray(C._pad(shape, 0.5, f), float) for f in ("thumb", "index"))
    except Exception:  # noqa: BLE001 - a body that does not give its pads: not asked
        return None
    d = b - a
    n = float(np.linalg.norm(d))
    return C.of_hand([float(c) / n for c in d], hand) if n > 1e-4 else None


def wheels(sess, tu, side, x, R, until) -> list | None:
    """[lo, hi]: the places of the wheels (u_m) at this station from which the arm and the trunk have room with the hand's frame at (x, R) (action frame) where the tool stands and LIFT_M straight up, the tool between its fingers
    (rua/bodies/<body>/startway.py, as _from_u asks it): the first stretch, nearest to where the wheels stand now, without its two ends: the move's own joints are not the ones found here, and at the near end the lab refused it (12-24, PLGA
    k 26: found 0.05 to 0.2; played 0.05 no, the trunk 56 mm in the bench; 0.1, 0.15, 0.2 yes).  None: none found in the time."""
    import importlib
    import time

    from rua.skills import _from_u as FR

    bs, prim = sess.bs, (lambda v: v if isinstance(v, str) else v[1])
    BW = importlib.import_module(type(bs).__module__.rsplit(".", 1)[0] + ".startway")
    u0, at = FR.roots(bs)
    a, b = min(at), max(at)
    if b - a < STEP_M:
        return None
    RA = np.asarray(bs.RA, float)
    hold = (RA @ np.asarray(R, float), RA @ np.asarray(x, float) + np.asarray(bs.oA, float))
    way = [(hold[1] + (0.0, 0.0, z), LEAVE_M) for z in (0.0, LIFT_M)]
    rack = [prim(v) for k, v in bs.objects.items() if k.startswith("tool_rack")]
    got = []
    for u in sorted((round(round(u0 / STEP_M) * STEP_M + k * STEP_M, 3) for k in range(-FAR, FAR + 1)), key=lambda u: abs(u - u0)):
        if not a <= u <= b or got and min(abs(u - g) for g in got) > STEP_M + 0.01:
            continue
        if time.perf_counter() >= until:
            break
        q = at[a][1] + (u - a) / (b - a) * (at[b][1] - at[a][1])
        if not BW.Way(bs, side, [prim(bs.objects[tu.name])], root=(f"u {u:g}", at[a][0], q), took=hold, leave=rack).walk([(hold[0], way)])[0][0]:
            got.append(u)
    lo, hi = (min(got) + STEP_M, max(got) - STEP_M) if got else (1.0, 0.0)
    return [round(lo, 3) + 0.0, round(hi, 3) + 0.0] if lo <= hi + 1e-6 else None


def ways(sess, tu, every=False) -> dict | None:
    """{shape: {hand: [(words, yaw, pitch, None | [lo, hi])]}}: the first turn of each palm in which a hand, half open and nearly shut, has room at that shape's place on the tool, arm and trunk too; else the first in
    which the hand alone has room there and arm and trunk have it from other places of the wheels at this station (u_m lo to hi).  None: the body does not say."""
    import time

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    C, pts, b, was = F.closing(sess), F.shape_points(sess), blade(tu), held_in(sess, every)
    if C is None or not pts or b is None or not was or not hasattr(sess.ad, "stand_look"):
        return None
    grip, flat = [float(c) for c in tu.tool_now()[0]], np.asarray(F.way(sess, np.asarray(tu.inner._tool_pose(tu.name)[1], float)[:, 2]), float)
    out = {}
    for s, part in was.items():
        if s not in pts:
            continue
        p, out[s] = F.at(sess, grip if part == "rod" else [float(c) for c in up_the_blade(sess, tu)[0]]), {}
        for h in ("left", "right") if p[1] > 0.0 else ("right", "left"):              # the hand on whose side it stands first
            d, wide, got, until = pads_line(C, s, h), 1e-3 * float(C.low_table()[s]["opens_mm"]), {}, time.perf_counter() + ASK_S
            looks = [sess.ad.stand_look(sess.bs, h, s, o) for o in (0.5 * wide, 0.25 * wide)]
            if any(v is None for v in looks):
                return None
            asked = set()
            for w, pi, ro in WAYS:
                other = None
                for y in TURNS:
                    if w in got:
                        break
                    q = HW.quat(HW.rot_ypr(float(y), pi, ro if h == "left" else -ro))
                    R = HW.rot(q)
                    if part == "blade" and d is not None and abs(float(np.dot(np.asarray(R, float) @ np.asarray(d, float), flat))) < math.cos(math.radians(FACE_DEG)):
                        continue
                    x = HW.shift([float(c) for c in p], q, C.of_hand(pts[s], h), -1.0)
                    if not all(bool(v.hand([x], [R])[0]) for v in looks):
                        continue
                    if looks[0].whole(x, R):
                        got[w] = (w if w == "palm down" else f"palm {'right' if h == 'left' else 'left'}", y, int(pi), None)
                    other = other or (y, x, R)
                if other and w not in got and part == "rod" and w == "palm sideways" and w not in asked:      # the hold that brought it out 12 of 12
                    asked.add(w)
                    u = wheels(sess, tu, h, other[1], other[2], until)
                    if u:
                        got[w] = (f"palm {'right' if h == 'left' else 'left'}", other[0], int(pi), u)
            if got:
                out[s][h] = list(got.values())
    return out


def said(got, was, over=None) -> str:
    """over: how far (mm) over the held place the grip point of a hold on the blade was looked at.  Pure."""
    turn = lambda w, y, pi, u: w + "".join(f" {k} {v}" for k, v in (("yaw_deg", y), ("pitch_deg", pi)) if v) + (f" with the wheels at u_m {u[0]:g}" + (f" to {u[1]:g}" if u[1] > u[0] else "") if u else "")  # noqa: E731
    at = lambda part: "" if over is None else " (grip point at the held place)" if part == "rod" else f" (grip point {over:.0f} mm from the held place, away from the spoon)"      # noqa: E731
    rows = [f"in {s} on its {was[s]}{at(was[s])}: " + ("; ".join(f"{h} hand " + " or ".join(turn(*r) for r in v) for h, v in by.items()) or "none") for s, by in got.items()]
    return f"Fingers forward, half open, palm down or to the robot's middle, turned by up to {max(TURNS)} deg, a hand stands clear there " + "; ".join(rows) + "."


def clear(sess, tu) -> str | None:
    r = ways(sess, tu)
    if r and not any(r.values()) and held_in(sess) != held_in(sess, True):
        r = ways(sess, tu, True)
    return None if not r else said(r, held_in(sess, True), 1e3 * up_the_blade(sess, tu)[1] if shapes_on() else None)


def in_ring(sess, tu, work) -> dict | None:
    """While the spoon of a spatula in a hand is still under the ring of its stand: {"under_mm": how much higher it is over the ring, "off_mm": how far the spoon's centre is beside the ring's middle, "way": from it to there (action frame), "pass_mm": how far
    beside it the spoon still passes}.  an earlier check: straight up from a hold on the blade the spoon hangs 8 to 9 mm beside the middle of a ring that lets 3.5 mm pass: lost 6 of 6; moved over it first: out."""
    if not on() or getattr(tu, "verb", None) != "scrape":
        return None
    from rua.skills import _facts as F, _rare as RA
    from rua.skills.scrape.facts import spans

    try:
        r = RA.ring(sess, tu)
        if r is None:
            return None
        spec, (p, q) = tu.tool.spec, sess.inner._dock_pose(tu.name)
        a, b = (spans(spec).get("spoon") or (-float(spec["spoon_r_m"]), float(spec["spoon_r_m"])))[:2]
        half = 0.5 * (b - a)
        c, at = [float(v) for v in tu.T.add(p, tu.T.mat_vec(tu.T.quat_mat(q), spec["spoon_m"]))], [float(v) for v in work]
        top = c[2] + 1e-3 * r["up_mm"] - half - RA.OVER_RING_M
        off = math.dist(c[:2], at[:2])
        if at[2] - half > top or off > NEAR_RING_M:
            return None
        m, w = F.at(sess, [c[0], c[1], at[2]]), F.at(sess, at)
        out = {"under_mm": 1e3 * (top - at[2] + half), "off_mm": 1e3 * off, "way": [round(x - y, 3) for x, y in zip(m[:2], w[:2])], "pass_mm": 0.5 * r["across_mm"] - 1e3 * float(spec["spoon_r_m"])}
        if turn_on() and r.get("wall_mm"):                         # the hole's own middle: the tool hangs up to 1.3 mm beside it, and the spoon has that much more room there
            x, y, g = middle(r["wall_mm"])
            m = F.at(sess, [c[0] + 1e-3 * x, c[1] + 1e-3 * y, at[2]])
            out.update(off_mm=1e3 * math.dist((c[0] + 1e-3 * x, c[1] + 1e-3 * y), at[:2]), way=[round(p - q, 3) for p, q in zip(m[:2], w[:2])], pass_mm=g - 1e3 * float(spec["spoon_r_m"]))
        h = F.holder(sess, tu.name) if os.environ.get("HOST2_RING_TURN", "0") == "2" else None
        if h:
            g = F.model_xyz(sess, h)
            out["hand"] = (h, [g[0], g[1], g[2] + 1e-3 * out["under_mm"] + RA.OVER_RING_M], 1e3 * RA.OVER_RING_M)
        return out if not turn_on() else {**out, "stands": stands(sess, tu, r, c, F)}
    except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
        return None


def turn_on() -> bool:
    """HOST2_RING_TURN=2: 1, and the way out is the hand's place, as in every other line, not only a difference."""
    return on() and os.environ.get("HOST2_RING_TURN", "0") in ("1", "2")


TOUCH_MM, BEYOND_MM = 1.0, 1.0                             # nearer to the wall than this it lies against it (places are read to about 0.5 mm); so far outside the measured wall it still counts as inside


def gap(wall, x, y) -> tuple:
    """(how far a point is from the ring's inside wall, mm, minus: outside it; the direction to the nearest point of the wall).  wall: its distance from the middle in evenly spread directions, None: no wall
    met there; x, y: the point from the middle, mm.  Pure."""
    n = len(wall)
    p = [(m * math.cos(2 * math.pi * k / n), m * math.sin(2 * math.pi * k / n)) for k, m in enumerate(wall) if m is not None]
    best, inside = None, False
    for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]):
        ux, uy = bx - ax, by - ay
        t = min(1.0, max(0.0, ((x - ax) * ux + (y - ay) * uy) / ((ux * ux + uy * uy) or 1e-12)))
        dx, dy = ax + t * ux - x, ay + t * uy - y
        d = math.hypot(dx, dy)
        if best is None or d < best[0]:
            best = (d, dx, dy)
        if (ay > y) != (by > y) and x < ax + (y - ay) * ux / uy:
            inside = not inside
    d, dx, dy = best
    k = (1.0 if inside else -1.0) / max(d, 1e-9)
    return (d if inside else -d), (dx * k, dy * k)


def middle(wall) -> tuple:
    """The point of a hole that is farthest from its wall (x, y from where the wall was measured, mm) and how far that is.  Pure."""
    at, step = (0.0, 0.0), 2.0
    g = gap(wall, *at)[0]
    while step > 0.02:
        more = max(((gap(wall, at[0] + step * i, at[1] + step * j)[0], (at[0] + step * i, at[1] + step * j)) for i in (-1, 0, 1) for j in (-1, 0, 1)), key=lambda v: v[0])
        if more[0] > g + 1e-6:
            g, at = more
        else:
            step *= 0.5
    return (*at, g)


def part_at(parts, s, d, wide_u, thick_u) -> float | None:
    """How far a tool reaches from its own line in the direction d, s m from the middle of its spoon, mm; None: past its end.  Pure."""
    at = [v for v in parts.values() if v[0] - 1e-4 <= s <= v[1] + 1e-4]
    if not at:
        return None
    return max(500.0 * (w if w == t else w * abs(d[0] * wide_u[0] + d[1] * wide_u[1]) + t * abs(d[0] * thick_u[0] + d[1] * thick_u[1])) for _, _, w, t in at)


def stands(sess, tu, r, c, F) -> dict | None:
    """HOST2_RING_TURN: how a tool stands in its stand's ring: {"in": False}: its line does not go through it; else {"room_mm": what is free between it and the ring's nearest side, "to": the way to that
    side (action frame), "turn": how far the spoon goes the other way for each mm the hand goes to that side once the tool lies against it: the lever about the ring}.
    (mannitol 30, nip on the blade): the hand went 45 mm to and fro in seven moves, the spoon 14 mm, each time the other way; reckoned from the heights 0.47, 0.27, 0.33, 0.16, seen 0.5, 0.3, 0.33, 0.14."""
    from rua.skills.scrape.facts import spans

    grip, work, _axis, _q = tu.tool_now()
    u = np.asarray(grip, float) - np.asarray(work, float)
    u /= np.linalg.norm(u)
    if u[2] < 0.05 or not r.get("wall_mm"):
        return {"in": False} if r.get("wall_mm") else None
    R, parts, best = _pose_of(tu), spans(tu.tool.spec), None
    for z in np.linspace(c[2] + 1e-3 * r["low_mm"], c[2] + 1e-3 * r["top_mm"], 5):
        s = (z - float(work[2])) / u[2]
        x, y = [1e3 * (float(work[i]) + s * u[i] - c[i]) for i in (0, 1)]
        g, d = gap(r["wall_mm"], x, y)
        e = part_at(parts, s, d, R[:, 1], R[:, 2])
        if e is not None and g > -BEYOND_MM and (best is None or g - e < best[0]):
            best = (g - e, d)
    if best is None:
        return {"in": False}
    room, d = best
    out, h = {"room_mm": max(0.0, room), "to": [round(float(v), 1) + 0.0 for v in F.way(sess, [d[0], d[1], 0.0])[:2]]}, F.holder(sess, tu.name)
    if h:
        z = c[2] + 5e-4 * (r["low_mm"] + r["top_mm"])                       # the ring's half height
        over = F.model_xyz(sess, h)[2] - F.at(sess, work)[2] - (z - float(work[2]))
        out["turn"] = (z - float(work[2])) / over if over > 0.02 and z > float(work[2]) else None
    return out


def _pose_of(tu):
    return np.asarray(tu.inner._tool_pose(tu.name)[1], float)


def ring_words(r) -> str:
    """Pure."""
    if not r:
        return ""
    up = f"over it once it is {r['under_mm']:.0f} mm higher"
    if r.get("hand"):
        h, g, over = r["hand"]
        # (52.): a spoon farther beside the ring's middle than it comes through meets the ring on that way: the height alone, no place
        up = (f"{over:.0f} mm over that ring once the {h} hand's z is {g[2]:.3f}" if r["off_mm"] > r["pass_mm"] else
              f"{over:.0f} mm over that ring once the {h} hand is at [{', '.join(f'{v + 0.0:.3f}' for v in g)}], turned as now, straight up from here")
    k = r.get("stands")
    if k is not None and k.get("in") is False:
        return "; it is beside the ring of its stand, not in it"
    if k is not None and r["off_mm"] > r["pass_mm"]:
        s = (f"; its spoon is still under the ring of the stand, {up}, {r['off_mm']:.1f} mm beside the ring's middle (from the spoon's centre to there [{', '.join(f'{v + 0.0:+.3f}' for v in r['way'])}]: "
             f"the spoon's way, not the hand's); it comes through up to {r['pass_mm']:.1f} mm beside it; the tool ")
        side = f"on the side [{', '.join(f'{v + 0.0:+.1f}' for v in k['to'])}]"
        s += f"lies against the ring {side}" if k["room_mm"] < TOUCH_MM else f"has {k['room_mm']:.0f} mm of room in the ring {side}"
        return s + (f"; when the hand goes {'to that side' if k['room_mm'] < TOUCH_MM else 'farther to that side'}, the tool turns about the ring and the spoon goes the other way, about {k['turn']:.1f} mm for each mm"
                    if k.get("turn") is not None and k["turn"] >= 0.05 else "")
    return (f"; its spoon is still under the ring of the stand, {up}, {r['off_mm']:.1f} mm beside the ring's middle (from the spoon's centre to there [{', '.join(f'{c + 0.0:+.3f}' for c in r['way'])}]); "
            f"it comes through up to {r['pass_mm']:.1f} mm beside it")
