"""HOST2_SEAT_AXIS=1 (default 0): at a seat where a thing does not stand upright (a syringe's port) the [target] line names the hand's place for the seat's own axis.

Why.  _now._place_hand_at reckons every place as one where the thing stands upright: the hand's xyz "turned as now", or the turn that sets it upright.  The NanoAssemblr's two Luer ports lie 13 to 15 deg
from level: an upright syringe with its base at the told point stands in the housing.  Exam of 12-24, the policy went to the told point to the millimetre, read "22 mm sideways (asked: at most 40), 21 mm
above (asked: at most 25)", pushed with 45 N, the syringe fell: 0 of 3 (three policies).  By hand it goes with the hand turned until the syringe lies along the port, lined up 60 mm out (doable table).
Said here: the port's own limits, those of the judge (hang_judge, skills_mount._seat_tols), instead of the lab's 40 and 25 mm; how the thing is to them now; the hand's place and turn with it seated; and the
same 60 mm out along the axis, both and the straight way between them put to the body's look (what stands clear is a matter of how the hand is turned round the thing's axis: the seat asks for none.
both ends clear, the elbow met the housing 38 mm short of the seat; turned 20 deg round the axis it went in).  No judge, no reward, nothing moved."""
from __future__ import annotations

import math
import os
import time

ENV = "HOST2_SEAT_AXIS"
AT_PORT_MM = 25.0
LIES, OUT_M, NEAR_MM, SAME_DEG = 0.98, 0.06, 100.0, 1.5        # lies: place/facts.py lies_at; near: from here on how far beside the axis and how far short of the seat it is
ASK_S = 8.0                                                    # the body's look is not asked longer than this
SPINS = (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180)
ASK_PORT_S = 16.0                                               # with HOST2_PORT_AXIS: a look for another bend of the arm takes 1.5 s a turn


def level() -> int:
    """0: off; 1: the seat first, then the place 60 mm out; 2 (12-24 15:55, rehearsal of the cut: 4 of 4 first moves went straight to the seat's numbers, came in from beside the axis, 4 to 40 mm off it, and
    met the housing; 3 of the 4 then pushed the syringe out of the fingers): the place out on the axis first, the seat as the end of the straight way from there, and near it that the end is beside the port."""
    v = os.environ.get(ENV, "0")
    return int(v) if v in ("1", "2") else 0


def on() -> bool:
    return level() > 0


def spin(u, deg) -> list:
    """The rotation by deg about the unit direction u (rows)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y, z = u
    return [[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s], [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]]


def ypr_of(R) -> list:
    """[yaw, pitch, roll] in tenths of a degree of a turn of the hand (rows), as the calls take them."""
    p = math.asin(max(-1.0, min(1.0, -R[2][0])))
    y, r = (math.atan2(R[1][0], R[0][0]), math.atan2(R[2][1], R[2][2])) if abs(math.cos(p)) > 0.02 else (math.atan2(-R[0][1], R[1][1]), 0.0)
    return [round(math.degrees(v), 1) + 0.0 for v in (y, p, r)]


def places(A, off, axis, seat, along, deg=0, told=None) -> dict:
    """A: the hand's turn now (rows), off: from its point to the thing's base, axis: base to top now, seat: the base when seated, along: base to top when seated (all action frame).
    -> {"ypr" (None: turned so already), "at": the hand's place with the thing seated, "out": the same OUT_M out along the seat's axis}; deg: the hand turned round the thing's axis as well.
    told: a turn of the hand named before for this hold (the smallest turn from where the hand is NOW is another one after every move, and a deg would be added again each time)."""
    from rua.host2 import hand_words as HW

    own, ax = in_hand(A, off), in_hand(A, axis)
    start = told or A
    up = [0.0, 0.0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0.0, 0.0]
    R = HW.mat(HW.carry(HW.mul(start, ax), along, HW.cross(along, up)), start)
    R = HW.mat(spin(along, deg), R) if deg else R
    same = sum(x * y for x, y in zip(HW.quat(A), HW.quat(R))) ** 2 > math.cos(math.radians(0.5 * SAME_DEG)) ** 2
    ypr = None if same else ypr_of(R)
    T = A if same else HW.rot_ypr(*ypr)                                        # from the numbers that are printed
    at = [float(s) - c for s, c in zip(seat, HW.mul(T, own))]
    return {"ypr": ypr, "R": T, "at": at, "out": [a + OUT_M * c for a, c in zip(at, along)]}


def in_hand(A, v) -> list:
    """A vector of the action frame seen from the hand that is turned A (rows)."""
    return [sum(A[k][i] * float(v[k]) for k in range(3)) for i in range(3)]


def seat_of(sess, n, t) -> dict | None:
    """{"base", "axis" (env frame), "port": {"across", "short", "past", "deg"} (mm, deg) or None} of a place where the thing lies; None: it stands upright there."""
    from matterix_tasks.chemlab_embodied import hang_judge as HJ, skills_mount as MNT

    from rua.skills.place.facts import rest_axis
    ax, rest = rest_axis(t), [float(c) for c in t.rest_w]
    if ax is None or ax[2] >= LIES:
        return None
    mi = MNT.mount_info(sess.inner.scene, t, n) if HJ.MOUNT_AXIS else None
    if mi is None:
        return {"base": rest, "axis": ax, "port": None}
    up = [float(c) for c in mi["up"]]                                          # as skills/_facts.py says it at the start: the stated point against the seat, along the port
    short = sum((r + a * float(mi["mouth_h"]) - float(s)) * u for r, a, s, u in zip(rest, ax, mi["seat"], up))
    along, across = MNT._seat_tols(mi)
    return {"base": [r - short * u for r, u in zip(rest, up)], "axis": ax,
            "port": {"across": 1e3 * across, "short": 1e3 * along, "past": 1e3 * HJ.ALONG_UP_M, "deg": float(HJ.TILT_DEG)}}


def add(sess, d, t) -> None:
    """d["place"]["axis_seat"] for the thing of the step at a place t where it lies."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    from rua.skills import _tenths as TE

    p = d.get("place")
    if not (on() and p) or p.get("clip") or getattr(getattr(sess, "tongs", None), "TX", None) is not None:
        return
    it = F.item(sess, sess.ctx["container"])
    s = seat_of(sess, it["n"], t)
    if s is None:
        return
    base, top, seat = TE.fine(sess, it["base"]), TE.fine(sess, it["top"]), TE.fine(sess, s["base"])
    end = TE.fine(sess, [a + b for a, b in zip(s["base"], s["axis"])])
    along, axis = HW.unit([a - b for a, b in zip(end, seat)]), HW.unit([a - b for a, b in zip(top, base)])
    if axis is None:
        return
    v = [a - b for a, b in zip(base, seat)]
    k = sum(a * b for a, b in zip(v, along))
    r = {"deg": math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(axis, along)))))), "short": 1e3 * k, "beside": 1e3 * math.sqrt(max(0.0, sum(c * c for c in v) - k * k)),
         "port": s["port"], "seat": seat, "along": along}
    if s["port"]:
        p.pop("tol_mm", None)                                                    # the lab's 40 and 25 mm are not what counts there
    h = d.get("hand")
    if h:
        o = sess.ad.observe(sess.bs)["hands"][h] or {}
        A = HW.rot(o.get("quat_xyzw"))
        if A is not None:
            r["hand"] = look(sess, h, o, A, [a - float(b) for a, b in zip(base, F.model_xyz(sess, h))], axis, seat, along)
    p["axis_seat"] = r


def look(sess, h, o, A, off, axis, seat, along) -> dict:
    """places() with the first turn round the thing's axis at which the body's look has the hand clear OUT_M out; {"stop": what stops it, held as now} where none is.  Asked once for a hold and a stand."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    own, ax, wide = in_hand(A, off), in_hand(A, axis), float(o.get("opening_m") or 0.0)
    m = sess.reward_mem.get("seat_axis")
    if m and m["h"] == h and math.dist(m["own"], own) < 0.003 and math.dist(m["ax"], ax) < 0.03 and math.dist(m["seat"], seat) < 0.005 and abs(m["wide"] - wide) < 0.005:
        return dict(places(A, off, axis, seat, along, told=m["R"]), stop=m["stop"], spun=m["deg"])
    pick, stop = 0, None
    if hasattr(sess.ad, "would"):
        first, open_end, bent, t0 = None, None, None, time.monotonic()
        so = HW.offset(F.shape_points(sess), h, o)
        _pt, palm = sess.bs.hand_pose(h)
        for deg in SPINS:
            w = places(A, off, axis, seat, along, deg)
            d = [sum(w["R"][i][k] * float(so[k]) for k in range(3)) for i in range(3)] if so is not None else [0.0, 0.0, 0.0]
            x, to = ([a - b for a, b in zip(w[p], d)] for p in ("out", "at"))
            P = HW.mat(HW.mat(w["R"], [list(c) for c in zip(*A)]), [[float(c) for c in q] for q in palm])
            got = sess.ad.would_go_in(sess.bs, h, x, P, to) if hasattr(sess.ad, "would_go_in") else sess.ad.would(sess.bs, h, x, P)
            if not got:
                break
            said = in_words(got)
            first = said if deg == 0 else first
            if got.get("free") and got.get("bent"):                                 # 12-25: free, but the arm has to bend another way than straight on from there: a turn that asks for none goes first
                bent = deg if bent is None else bent
            elif got.get("free"):
                pick, stop, bent = deg, None, None
                break
            if open_end is None and not got.get("free") and (said is None or got.get("why") == "line"):     # the hand has room 60 mm out: better than a turn that has none there
                open_end = (deg, said)
            if time.monotonic() - t0 > (ASK_PORT_S if os.environ.get("HOST2_PORT_AXIS", "0") == "1" else ASK_S):
                break
        if bent is not None:
            pick, stop = bent, None
        elif got and not got.get("free"):
            pick, stop = open_end or (0, first)
    w = places(A, off, axis, seat, along, pick)
    sess.reward_mem["seat_axis"] = dict(h=h, own=own, ax=ax, seat=list(seat), wide=wide, deg=pick, stop=stop, R=w["R"])
    return dict(w, stop=stop, spun=pick)


def in_words(got) -> str | None:
    """What stops the hand 60 mm out or on the way in from there; None: nothing, or only no way was found from where it is now."""
    from rua.host2 import one_word as OW
    from rua.skills import _named_asked as NA

    if got.get("why") != "line":
        return NA.words(got)
    if not got.get("part"):
        return "the straight way in from there is out of the arm's reach"
    n = got.get("share")
    return (f"on the straight way in from there the {OW.part_on_host(got['part'])} would meet {got.get('thing') or 'something'}"
            + (f" {1e3 * OUT_M * (1.0 - float(n)):.0f} mm before the end" if n is not None else ""))


IN_FROM, LEFT = ", but on the straight way in from there ", " mm before the end"


def before_it(stop, short) -> bool:
    """Whether what is met on the way in is still before the hand (farther in than that the place told lies behind it)."""
    return stop.startswith(IN_FROM) and (not stop.endswith(LEFT) or short > float(stop[:-len(LEFT)].rsplit(" ", 1)[-1]))


def text(d) -> str:
    """The words behind the distance from the place."""
    from rua.skills._now import num, xyz

    r = d["place"]["axis_seat"]
    q, w = r["port"], "port" if r["port"] else "place"
    s = f"; there it lies along the {w}'s axis, which its own is {num(r['deg'])} deg off now (asked: less than {(q or {}).get('deg', 15.0):.0f})"
    if q and math.hypot(r["beside"], r["short"]) < NEAR_MM:
        s += (f", {r['beside']:.1f} mm beside it (asked: at most {q['across']:.1f}) and {abs(r['short']):.1f} mm {'short of' if r['short'] >= 0 else 'past'} its seat "
              f"(asked: at most {q['short'] if r['short'] >= 0 else q['past']:.1f})")
        if level() == 2 and r["beside"] > q["across"] and q["short"] < r["short"] < AT_PORT_MM:      # (farther out than that it has not come to the port yet)
            s += ": its end is beside the port, not in it, and farther in from here is what stands round the port"
    g = r.get("hand")
    if not g:
        return s
    turn = "turned as now" if g["ypr"] is None else "yaw_deg {}, pitch_deg {}, roll_deg {}".format(*g["ypr"])
    if level() == 2 and q:
        stop = f", but {g['stop']}" if g.get("stop") else ""
        if r["beside"] <= q["across"] and r["deg"] < q["deg"] and -q["past"] < r["short"] < 1e3 * OUT_M + 5.0:        # on the axis, turned right: only the rest of the way
            if r["short"] <= q["short"]:                                                                              # and in as far as asked: nothing is left to go
                return s + "; it is as far in as asked now"
            if before_it(stop, r["short"]):                                                                           # 12-24 an earlier check
                return s + f"; it is on that axis now: straight on along it, {turn}, it would be seated with the {d['hand']} hand at {xyz(g['at'], 4)}, but on that way {stop[len(IN_FROM):]}"
            return s + f"; it is on that axis now: straight on along it, {turn}, it is seated with the {d['hand']} hand at {xyz(g['at'], 4)}"
        return s + (f"; the port takes it along that axis only: with the {d['hand']} hand at {xyz(g['out'], 4)}, {turn}, it is on the axis, {1e3 * OUT_M:.0f} mm out{stop}; the straight way from there on along "
                    f"the axis, turned the same, {'would end' if stop else 'ends'} with the hand at {xyz(g['at'], 4)}, where it {'would be' if stop else 'is'} seated"
                    + ("" if os.environ.get("HOST2_PORT_AXIS", "0") == "1" else "; on a way to that end from another side it meets what stands round the port"))      # 12-25: with it the arm itself takes the last stretch along the axis
    return s + (f"; it is {'seated' if q else 'there'} once the {d['hand']} hand is at {xyz(g['at'], 4)}, {turn}; {1e3 * OUT_M:.0f} mm out along that axis, turned the same, that hand is at {xyz(g['out'], 4)}"
                + (f", but {g['stop']}" if g.get("stop") else ""))
