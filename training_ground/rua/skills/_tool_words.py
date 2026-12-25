"""What a pipetting is told so that its numbers are the HAND's and a stroke that took nothing says by how much.  Three settings, each default 0; facts only: no judge, reward, start place
or motion is touched.

HOST2_HAND_PLACES=1  the facts of a verb that begins with the pipette in the hand name the places of that hand for the grip as it is, in place of the pipette's held place.  Why: "the held place of the
    upright tool with the tip's end in qtube15_2 [0.595, 0.062, 1.210]" is a point of the pipette; the hand that holds it has its own xyz 8 to 18 mm beside that point, and 84 to 137 mm lower where it
    holds the 10 mL pipette low.  Of the first moves of the 102 tries of run2 (round 28 on) and run3 that began held, 91 sent the hand to that point, 9 to the tip's own height, none to the right place; of
    76 releases aimed so 2 counted, of 91 aimed at the hand's place that the target line names 22.  2 = without the first source's places: for a driver whose first message has the [target] line of the
    start (the first text), which names them.
HOST2_STROKE_WHY=1   a draw or release that did not count says what was off, by the lab's own check of that moment, and the line says whether the tip is in the place now; a vessel that has fallen over is
    named as such and no place in it is given: 248 of 833 draws without effect were tried in a vessel that lay on its side, where the lab takes none.  "it is there with the hand at .." (read as "the tip
    is there") is now "it comes there with ..".
HOST2_TOOL_SHIFT=1   a move that ends "reached" says when the pipette gave way in the hand on the way: a tip that came in from the side below the rim was pushed 7 to 9 mm by it, three times running, and
    the outcome said "reached"."""
from __future__ import annotations

import contextlib
import math
import os
import re
import time

import numpy as np

from rua.host2 import one_word as OW
from rua.skills import _far_u as FU, _stand_front as SF


def _on(name) -> bool:
    return (os.environ.get(name) or "0") not in ("0", "")


def places_on() -> bool:
    return _on("HOST2_HAND_PLACES")


def why_on() -> bool:
    return _on("HOST2_STROKE_WHY")


def shift_on() -> bool:
    return _on("HOST2_TOOL_SHIFT")


# ------------------------------------------------------------------------------------------------ HOST2_HAND_PLACES
def part_at(tool_, up_m) -> str:
    """'its handle' / 'its shaft': the part of the tool that lies so high over its working end; '' when its shape does not say."""
    for n in ("handle", "shaft"):
        p = (tool_.spec.get("parts") or {}).get(n)
        if p is not None:
            kind, c, s = p
            half = 0.5 * float(s[1] if kind == "cyl" else s[2])
            if float(c[2]) - half <= up_m <= float(c[2]) + half:
                return "its " + n
    return ""


def held(sess, tu, h, grip, work, axis) -> dict:
    """The tool in the hand h as the target line has it (rua/skills/_now.py): {hand, g: that hand's xyz, q: its turn, tip, lean, up_m: how high over the tip it holds}, action frame."""
    from rua.skills import _facts as F
    from rua.skills import _now as N

    g = F.model_xyz(sess, h)
    tip = F.at(sess, work)
    q = ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
    le = N.lean([float(a) for a in axis], [float(a) - float(b) for a, b in zip(grip, work)], F.at(sess, (0.0, 0.0, 0.0)), lambda v: F.at(sess, v))
    return {"hand": h, "g": g, "q": q, "tip": tip, "lean": le, "up_m": math.dist(g, tip)}


def hand_at(H, what, p) -> tuple:
    """(xyz, ypr or None) of the hand with the tip's end at p (action frame): turned as now, or, where the tool leans more than that place takes, turned upright."""
    from rua.skills import _now as N
    return N.hand_for(H["g"], H["q"], H["lean"], N.LEAN_MOST.get(what, 7.0), H["tip"], [float(a) - float(b) for a, b in zip(p, H["tip"])])


def no_room(sess, H, name, xyz, ypr, sure=False) -> str:
    """What of the body does not fit at a place of the hand, by move()'s own check; '' where it fits, where only no way was found from here, or where the body does not say.  Nothing moves.
    sure: not by the quick look first (it knows neither what the hand holds nor move()'s margin: 12-23, it passed a place at which move() found the palm inside the balance)."""
    if ypr is not None or getattr(sess.ad, "would", None) is None:
        return ""
    ph, R = sess.bs.hand_pose(H["hand"])
    p, R = np.asarray(ph, float) + np.asarray(xyz, float) - np.asarray(H["g"], float), np.asarray(R, float)
    clear = getattr(sess.ad, "stands_clear", None)
    if not sure and clear is not None and clear(sess.bs, H["hand"], p, R, (name,)):
        return ""
    with quick(sess.bs):
        w = sess.ad.would(sess.bs, H["hand"], p, R)
    if w.get("free") or w.get("why") == "in_the_way":
        return ""
    if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":      # "30 mm inside Geometry/base_link": by the name of the thing it belongs to
        from rua.bodies._twohand.worldcontact import said
        w = said(w)
    part = OW.part_on_host(w.get("part") or "arm")
    return f"there the {part} would be {float(w.get('mm') or 0):.0f} mm inside {w.get('thing')}" + OW.back(w) if w.get("why") == "goal_inside" else "that is out of the arm's reach" + (f" by {float(w['mm']):.0f} mm" if w.get("mm") else "")


def grip_words(tu, H) -> str:
    """'; the right hand holds it 320 mm above that, at its handle'."""
    p = part_at(tu.tool, H["up_m"])
    return f"; the {H['hand']} hand holds it {1e3 * H['up_m']:.0f} mm above that" + (f", at {p}" if p else "")


def places_line(sess, tu, H, end, ways=None) -> str | None:
    """The xyz of the hand that holds the tool for every place the step needs, turned as now; a vessel on another bench is told by its distance.  ways: a list that gets [(what, that point in the
    env frame)], for the line on the way in from the front."""
    from rua.skills import _facts as F
    from rua.skills import _now as N

    said, far, seen, none = [], {}, set(), []
    for k, tp in enumerate(tu.plans):
        for ph, what in zip(tp.phases if tp is not None else (), ("draw", "release")):
            cid = ph.holder.cid
            if (cid, what) in seen or what == "draw" and k == 0 and os.environ.get("HOST2_HAND_PLACES") == "2":
                continue
            seen.add((cid, what))
            c, o = F._tool_place(sess, tu, ph, end, 0.0, k, int(tu.strokes))[1], F.over_opening(sess, tu, ph)
            level = []
            if way_on() and what == "release" and o is not None:                        # HOST2_WAY_OUT: the way across lies at the higher of the two mouths
                a = F.over_opening(sess, tu, tp.phases[0])
                if a is not None and a[2] - o[2] >= 0.005:
                    level = [(f"over the opening of {cid}, level with the place over the opening of {tp.phases[0].holder.cid}", (o[0], o[1], a[2]))]
                elif a is not None and o[2] - a[2] >= 0.005:
                    level = [(f"over the opening of {tp.phases[0].holder.cid}, level with the place over the opening of {cid}", (a[0], a[1], o[2]))]
                level = over_what_is_between(sess, tu, H, tp.phases[0].holder.cid, cid, a, o) or level
            for words, p in (*level, (f"over the opening of {cid}, 10 mm above its rim", o), (f"in the {what} place in {cid}", c)):
                if p is None:
                    continue
                x, ypr = hand_at(H, what, F.at(sess, p))
                if max(abs(x[0]), abs(x[1])) > N.FAR_M:
                    far.setdefault(cid, (math.hypot(x[0], x[1]), p))
                    continue
                r = no_room(sess, H, tu.name, x, ypr)
                if "out of the arm's reach" in r and cid not in none:
                    none.append(cid)
                said.append(f"{words}: {N.xyz(x)}" + (f", ypr {ypr}" if ypr else "") + (f" ({r})" if r else ""))
                if ways is not None:
                    ways.append((f"the {H['hand']} hand's place with {end} {words}", to_world(sess, x)))
    s = [f"Where the {H['hand']} hand is, holding {tu.name} as it does now and turned as now, when {end} is " + "; ".join(said) + "."] if said else []
    for cid, (m, p) in far.items():                          # (by the place itself: an instrument's own vessel, the Parr's cylinder, is no container of the scene)
        at = (ff := far_of(sess, p) or {}).get("at")
        s.append(f"{cid} is {m:.1f} m from the robot" + (f", at the station {at}{FU.words(ff)}" if at else "") + f": a move goes no farther than {N.FAR_M:g} m from where the robot stands.")
    for cid in none:                                             # (HOST2_FROM_U)
        from rua.skills import _from_u as FR
        w = FR.words(FR.of(sess, tu, H["hand"], H["g"], H["tip"], cid))
        if w:
            s.append(f"{cid}: {w}.")
    return " ".join(s) or None


def far_of(sess, p) -> dict | None:
    """{m, at}: the point p is beyond what a move takes from where the robot stands, at that station (the name base() takes); None: within it."""
    from rua.skills import _facts as F
    from rua.skills import _now as N
    x = F.at(sess, p)
    if max(abs(x[0]), abs(x[1])) <= N.FAR_M:
        return None
    at = N._station_near(sess, p)                            # the nearest of the step's own stations, however far: named only where the point is at it
    if at is not None:
        st = sess.bs.stations[at]
        o, v, (lo, hi) = st["origin_xy"], st["direction_xy"], st.get("u_range") or (0.0, 0.0)
        a, b = float(p[0]) - float(o[0]), float(p[1]) - float(o[1])
        u = max(float(lo), min(float(hi), a * float(v[0]) + b * float(v[1])))
        if math.hypot(a - u * float(v[0]), b - u * float(v[1])) > N.FAR_M:
            at = None
    return FU.add(sess, {"m": round(math.hypot(x[0], x[1]), 1), "at": at}, p)                 # HOST2_FAR_U: and where along that station's line


def far_line(sess, tu, grip) -> str | None:
    """The tool in its stand and the vessels of the step that are at another station, while no hand holds the tool.  Run3: 15 of 51 pipettings had one of them 3 to 17 m away, no first message said at
    which station, and in 12 of the 15 the hand was sent to that place ([-12.118, -12.020, 1.275]: "outside [-1, 1.6]")."""
    from rua.skills import _facts as F
    from rua.skills import _now as N
    pts, said = [(tu.name, grip)], []
    for tp in tu.plans:
        for ph in tp.phases if tp is not None else ():
            if ph.holder.cid not in [n for n, _p in pts]:
                pts.append((ph.holder.cid, F.over_opening(sess, tu, ph)))
    for n, p in pts:
        f = far_of(sess, p) if p is not None else None
        if f:
            said.append(f"{n} is {f['m']} m from the robot" + (f", at the station {f['at']}{FU.words(f)}" if f["at"] else ""))
    return "; ".join(said) + f": a move goes no farther than {N.FAR_M:g} m from where the robot stands." if said else None


@contextlib.contextmanager
def place_only(bs, thin=False):
    """Within it move()'s own check (would) says only whether the hand and what it holds have room at the place asked; the way there is not looked for: "in the way" counts as clear here, and that search is
    nearly all of the 1.3 s a place (host2/bodies.stands_so).  _finder: the body's own, one a session, both bodies keep it so.
    thin (HOST2_STAND_FRONT, _stand_front.py): and every ball of what a hand holds by itself."""
    f = getattr(bs, "_finder", None)
    was = getattr(f, "goal_only", False)
    if f is not None:
        f.goal_only = "thin" if thin else True
    try:
        yield
    finally:
        if f is not None:
            f.goal_only = was


def quick_on() -> bool:
    return os.environ.get("HOST2_LINE_QUICK", "0") in ("1", "2")


DEEP_MM = 5.0                                   # so much deeper inside than the next place is away: it is not asked


def known_deep(ask):
    """HOST2_LINE_QUICK=2: ask(x, R) -> would()'s answer, but a place nearer to one asked before, turned the same, than that one was deep inside something (DEEP_MM and more to spare) is not asked: it is
    inside too.  Ester 26 and 14, 22:17 and 22:24: the head 49 mm inside the hood's sash at the stand, and the places 5, 10, 15 and 20 mm beside it asked one by one, 1.5 s each: the line behind the release took 25 s."""
    seen = []

    def look(x, R):
        x, R = np.asarray(x, float), np.asarray(R, float)
        for x0, R0, w in seen:
            left = float(w["mm"]) - 1e3 * float(np.linalg.norm(x - x0))
            if left > DEEP_MM and float(np.abs(R - R0).max()) < 1e-6:
                return dict(w, mm=round(left))
        w = ask(x, R)
        if w.get("why") == "goal_inside" and w.get("mm"):
            seen.append((x, R, w))
        return w
    return look


HOLD_M, HOLD_R = 0.005, 0.03                    # the same hold of the tool: the tip in the hand, the hand's turn


def kept_ways(sess, tu, h, g, a, Rh, n, named, ask) -> dict:
    """HOST2_LINE_QUICK=2: what ask() found for the way into the stand, asked once for a hold, a turn of the hand and a place of the wheels: the places move with the line, what stands clear there does
    not change.  named(t): the hand at the stand, the tool turned by t, as the line names it."""
    now = (tu.name, h, n.get("hand_ypr") is None), np.array(sess.bs.root_p, float)[:2], np.asarray(Rh, float).T @ (np.asarray(a, float) - np.asarray(g, float)), np.array(Rh, float), np.array(n["hand_at"], float)
    was = sess.reward_mem.get("stand_kept")
    if was is None or was[0] != now[0] or max(np.abs(was[1] - now[1]).max(), np.abs(was[2] - now[2]).max()) > HOLD_M or np.abs(was[3] - now[3]).max() > HOLD_R:
        was = sess.reward_mem["stand_kept"] = (*now, ask())
    v, w = now[4] - was[4], dict(was[5])
    for k in ("short", "front"):
        if w.get(k):
            w[k] = [w[k][0], [round(float(c) + float(b), 3) for c, b in zip(w[k][1], v)], *w[k][2:]]
    if w.get("turned"):
        x, y = named(w["turned"]["turn"])
        w["turned"] = {"turn": w["turned"]["turn"], "hand_at": x, "ypr": y}
    return w


def quick(bs):
    """(HOST2_LINE_QUICK=1; 0 = as before): place_only() for the questions whose answer takes "a way was found" and "no way was found" for the same (no_room(), the turned holds of
    _now._tool_room).  With a loaded pipette in the neck of a bottle under the hood's edge each of them looked 6 to 7 s for a way that is not there: the [target] line behind one block took 13 to 29 s."""
    if not quick_on() or getattr(getattr(bs, "_finder", None), "goal_only", False):
        return contextlib.nullcontext()
    return place_only(bs)


def stand_open(sess, tu) -> str | None:
    """'[-1.0, 0.0, 0.0] (back)': the side the tool's stand is open on, measured as the start facts do for a tool that stands in it (rua/skills/_facts.stand_line), at its place there; read once
    for each way the robot faces.  Why: of the pipettings that had delivered all, 12 in run2 (round 28 on) and 1 in run3 were lost at the stand; its fork is open to the robot or away from it, and
    the held start never says which."""
    import re

    from rua.isaac import observe as OB
    from rua.skills import _facts as F
    o, x = F.at(sess, (0.0, 0.0, 0.0)), F.at(sess, (1.0, 0.0, 0.0))
    key = "stand_open " + str([round(float(a) - float(b), 1) for a, b in zip(x, o)])
    if key not in sess.reward_mem:
        try:
            p, q = sess.inner._dock_pose(tu.name)
            p, R = np.asarray([float(c) for c in p]), np.asarray(OB.qmat([float(c) for c in q]), float)
            g, w = (p + R @ np.asarray([float(c) for c in v], float) for v in (tu.tool.tcp_local, tu.tool.work_local))
            m = re.search(r"only towards (\[[^\]]*\] \([^;)]*)", F.stand_line(sess, tu, g, w) or "")
            sess.reward_mem[key] = m[1] + ")" if m else None
        except Exception:  # noqa: BLE001 - the rest of the line stands without it
            sess.reward_mem[key] = None
    return sess.reward_mem[key]


# ------------------------------------------------------------------------------------------------ HOST2_STAND_NOTCH
TIP_OFF_M, SIDE_M = 0.015, 0.006                # how far the tip may be off its place, how far the shaft off the middle of the ring's opening
NOTCH_TURNS = (30, -30, 60, -60, 90, -90)       # the tool upright, turned about its own axis: a stand's ring takes it at any turn


def notch_on() -> bool:
    return _on("HOST2_STAND_NOTCH")


def notch_place(g, way, up, f0) -> list | None:
    """The hand's place (action frame) with which the tool, leaning as it does, stands right over its place in the stand; None: at this lean tip and shaft cannot both be right (then: upright).  Pure.
      g    the hand now;  way  from the tool to its place (tip to tip);  up  the tool's axis, tip to handle;  f0  how high over the tip the stand holds it.
    The stand holds a pipette by its shaft, right under the handle, 146 to 264 mm over the tip.  With the TIP right, 2 deg of lean put the 10 mL's shaft 9 mm beside the middle of an opening that is as
    wide as the shaft (by hand: refused 0 of 29 times at 0 to 1 deg, 17 of 27 at 2 deg).  So the shaft is put right, as far as the tip stays within TIP_OFF_M of its place, and the tool
    LIFT_M over it: exactly at its place the hand's lower finger lies on the ring (38 contacts of run2 and run3, 31 at its top)."""
    from rua.skills._stand import LIFT_M
    u = np.asarray(up, float) / (float(np.linalg.norm(up)) or 1.0)
    tilt = math.hypot(u[0], u[1])
    f = f0 if f0 * tilt <= TIP_OFF_M else TIP_OFF_M / tilt
    if (f0 - f) * tilt > SIDE_M:
        return None
    return [round(float(a) + float(b) + f * (z - float(c)) + z * LIFT_M, 3) for a, b, c, z in zip(g, way, u, (0.0, 0.0, 1.0))]


def into_the_stand(sess, tu, h, n, tip, work, up) -> None:
    """_into_the_stand(), and with HOST2_WAY_CLEAR=1 the way there over what stands between (over_home)."""
    _into_the_stand(sess, tu, h, n, tip, work, up)
    if clear_on():
        try:
            over_home(sess, tu, h, n, tip)
        except Exception as exc:  # noqa: BLE001 - a fact for the line, never the end of a turn
            n.pop("home", None)
            print(f"[way_home] {type(exc).__name__}: {exc}"[:200], flush=True)


HOME_M, PAST_M = tuple(round(0.01 * i, 2) for i in range(46)), (0.08, 0.12)      # over the height of the place before the opening, which lies low; how far past the thing the next place is


def over_home(sess, tu, h, n, tip) -> None:
    """Something stands in the low level way from the vessel to the place before the stand's opening: n["home"] = {"thing", "past": the hand's place level past that thing, at the lowest height at which the
    rays pass over it and move()'s own look finds room there, "out": that height straight up from here (None: it is that high, or the tip is still in a vessel: then n["still"] names that height)}.
    Nothing between, before the opening already, or no such height within the arm's reach: no entry, the line as before.
    Only the first thing on the way: what stands beside the stand (the pipettes next to it are 150 mm higher than the way over the balance) is left to move()'s own search, which finds a way round it.
    12-23 22:01 (lab 2 k 195, 10 mL, the receiver on the pan of the balance): delivered over the balance's frame, then the line named the stand straight away, 277 mm lower: 6 of 6 moves stopped at the
    frame, "no way around was found".  Read by the line of the way back only; no judge knows of it."""
    from rua.skills import _facts as F
    k = n.get("ways") or {}
    if n.get("hand_ypr") or n.get("before_mm") is not None or not k.get("front"):
        return
    g, to, s = [float(c) for c in F.model_xyz(sess, h)], np.asarray(k["front"][1], float), n.get("still")
    at_ = np.asarray(s["hand_at"] if s else g, float)
    a, name, skip = np.array([at_[0], at_[1], to[2]]), tu.name, ("home",) + ((s["in"],) if s else ())
    was = sess.reward_mem.get("way_home")
    if was is None or was[0] != (name, h, *skip) or max(math.dist(was[1], a), math.dist(was[2], to)) >= 0.015:
        was = sess.reward_mem["way_home"] = ((name, h, *skip), a, to, past_it(sess, {"hand": h, "g": g, "tip": tip}, name, a, to, skip, float(at_[2])))
    r = was[3]
    if not r:
        return
    z = max(r["z"], round(float(at_[2]), 3))                                             # it is higher now: level from here
    up = z
    if clear_on() == 2 and z > max(at_[2], g[2] if not s else at_[2]) + 0.002:           # "straight up" was named 11 times running where the wrist is 11 mm inside the hood's sash
        if "up" not in r:
            r["up"] = room_up(sess, {"hand": h, "g": g, "tip": tip}, name, [float(at_[0]), float(at_[1])], float(at_[2]), z)
        up = max(r["up"], round(float(at_[2]), 3))
    if s and up > at_[2] + 0.002:
        s.update(hand_at=[s["hand_at"][0], s["hand_at"][1], up], above_mm=float(s.get("above_mm", 10.0)) + 1e3 * (up - float(at_[2])))
    n["home"] = {"thing": r["thing"], "past": [*r["past"], z], "out": None if s or g[2] >= up - 0.01 else [round(g[0], 3), round(g[1], 3), up]}
    if up < z - 0.002:
        n["home"].update(over_mm=round(1e3 * (z - (up if s or n["home"]["out"] else g[2]))), over="that" if s or n["home"]["out"] else "now")


def room_up(sess, H, name, xy, lo, z) -> float:
    """HOST2_WAY_CLEAR=2: the greatest height from z down to lo, by 10 mm, at which the hand has room over xy by move()'s own check; lo where it has none."""
    t0 = time.perf_counter()
    with place_only(sess.bs):
        for u in [z - 0.01 * k for k in range(int((z - lo) / 0.01) + 1)]:
            if u <= lo + 0.002 or time.perf_counter() - t0 >= ASK_S:
                break
            if not no_room(sess, H, name, np.array([*xy, u]), None, sure=True):
                return round(float(u), 3)
    return round(float(lo), 3)


def past_it(sess, H, name, a, to, skip, z_now) -> dict | None:
    """{"thing", "past": [x, y], "z"}: over_home()'s place; None: nothing stands between, or there is none."""
    off = np.asarray(H["g"], float) - np.asarray(H["tip"], float)
    first = between(sess, name, a, to, off, 0.0, skip)
    if first is None:
        return None
    thing, m = first[0], float(np.linalg.norm((to - a)[:2]))
    ends = [x[1] for u in HOME_M[::4] if (x := between(sess, name, to, a, off, u, skip, only=thing)) is not None]      # seen from the stand: the near side of the thing there
    if not ends:
        return None
    t0 = time.perf_counter()
    for past in PAST_M:
        f = min(1.0, 1.0 - min(ends) + past / m)
        x = a + (to - a) * f
        z = x + ENDS_M * (to - a) * [1.0, 1.0, 0.0] / m if clear_on() == 2 else x           # 12-24 22:22 (ester 210): the rays end 50 mm short of the place: the corner of a hot plate in the last 40 mm, 5 mm higher than the tip, was not seen
        clear = lambda u: between(sess, name, a, z, off, u, skip, only=thing) is None      # noqa: E731, B023
        i = next((i for i in range(0, len(HOME_M), 5) if clear(HOME_M[i])), None)           # every 50 mm, then the 10 mm steps under it
        if i is None:
            return None
        up = next(u for u in HOME_M[max(0, i - 4):i + 1] if u == HOME_M[i] or clear(u))
        p = np.array([x[0], x[1], max(float(to[2]) + up, z_now)])
        with place_only(sess.bs):
            if not no_room(sess, H, name, p, None, sure=True):
                return {"thing": thing, "past": [round(float(c), 3) for c in p[:2]], "z": round(float(p[2]), 3)}
        if time.perf_counter() - t0 >= ASK_S:
            break
    return None


def home_words(n) -> str:
    """The first places of the way into the stand (over_home)."""
    k = n.get("home")
    if not k:
        return ""
    from rua.skills import _plain as PL                      # HOST2_PLAIN_FACTS: "past L6Room_l6_room"
    xyz = lambda x: "[" + ", ".join(f"{float(c):.3f}" for c in x) + "]"      # noqa: E731
    return (f"{xyz(k['out'])} straight up; " if k["out"] else "") + f"{xyz(k['past'])} {'level with that' if not k.get('over_mm') else str(k['over_mm']) + ' mm higher than ' + k['over']}, past {PL.thing(k['thing'])} (lower, it stands in the way); "


def _into_the_stand(sess, tu, h, n, tip, work, up) -> None:
    """The way back into the stand by the ring that holds the tool there (rua/skills/_stand.py), into n: hand_at, hand_ypr, lift_mm, and ways as stand_ways gives them, asked at that place; when it does
    not stand clear there: ways["turned"] = {turn, hand_at, ypr}, the nearest turn of the upright tool with which it does.  Nothing is round the tool in its stand: as without the switch.
    tip: the tool's end in the action frame; work, up: the same end and the way from it to the held place, in the env frame."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _stand as SD
    from rua.skills._clear_turn import hand_goal

    key = "stand_ring " + tu.name
    if key not in sess.reward_mem:
        sess.reward_mem[key] = SD.ring(sess.inner, tu.name)
    r = sess.reward_mem[key]
    if r is None:
        n["ways"] = stand_ways(sess, tu, h, n)
        return
    g, q = F.model_xyz(sess, h), ((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("quat_xyzw")
    a, u = np.asarray(tip, float), np.asarray([p - c for p, c in zip(F.at(sess, [float(w) + float(v) for w, v in zip(work, up)]), tip)], float)
    home = a + np.asarray(n["way"], float) + np.array([0.0, 0.0, SD.LIFT_M])
    ph, Rh = (np.asarray(x, float) for x in sess.bs.hand_pose(h))
    p, at_ = notch_place(g, n["way"], u, 0.5 * (r["lo_m"] + r["hi_m"])), None

    def named(t):
        """the hand as the line names it, the tool upright and turned by t"""
        x, R = hand_goal(g, HW.rot(q), a, u, home, t)
        return [round(float(c), 3) for c in x], [round(float(c)) for c in HW.angles(HW.quat([[float(c) for c in row] for row in R]))]
    if p is not None:
        n["hand_at"], n["hand_ypr"], at_ = p, None, (ph + np.asarray(p, float) - np.asarray(g, float), Rh)
    else:
        (n["hand_at"], n["hand_ypr"]), at_ = named(0), hand_goal(ph, Rh, a, u, home, 0)
    n["lift_mm"] = 1e3 * SD.LIFT_M
    side = np.asarray(F.way(sess, r["open"], 4), float) if r["open"] is not None else None
    n["before_mm"] = before_opening(n["way"], side)
    ask = getattr(sess.ad, "would", None)
    if ask is None:
        return

    def would(*a):
        with place_only(sess.bs):
            return ask(*a)

    def thin(x, R):
        with place_only(sess.bs, thin=True):
            return ask(sess.bs, h, x, R)
    ck = ("stand_notch", h, tuple(round(float(c), 3) for c in (*g, *n["hand_at"], *Rh.ravel())))
    if sess.reward_mem.get("stand_notch", (None,))[0] == ck:
        n["ways"] = sess.reward_mem["stand_notch"][1]
        return
    tip_off = np.asarray(n["hand_at"], float) - np.asarray(g, float) - np.asarray(n["way"], float) if p is not None else np.array([0.0, 0.0, SD.LIFT_M])
    deep = known_deep if os.environ.get("HOST2_LINE_QUICK", "0") == "2" else (lambda f: f)
    plain, fine = deep(lambda x, R: would(sess.bs, h, x, R)), deep(thin)

    def asked():
        k = ways_out(plain, at_, n["hand_at"], side, tip_off, thin=fine if SF.on() else None)
        if k["inside"] and not k["short"]:
            for t in ((0,) if p is not None else ()) + NOTCH_TURNS:
                w = would(sess.bs, h, *hand_goal(ph, Rh, a, u, home, t))
                if w.get("free") or w.get("why") == "in_the_way":
                    x, y = named(t)
                    k["turned"] = {"turn": t, "hand_at": x, "ypr": y}
                    break
        return k
    n["ways"] = kept_ways(sess, tu, h, g, a, Rh, n, named, asked) if os.environ.get("HOST2_LINE_QUICK", "0") == "2" else asked()
    sess.reward_mem["stand_notch"] = (ck, n["ways"])


BEFORE_MM, ASIDE_MM, HIGHER_MM = (-15.0, 135.0), 25.0, 40.0     # out of its place on the open side (30 and more: before the opening); beside that line (a lean of 5 deg at the ring is 21); above or under


def before_opening(way, side) -> float | None:
    """How far out on the open side the tool stands, when it stands on the way from before the opening to its place; else None.  way: from the tool's end to its place in the stand, action frame.  Pure."""
    if side is None:
        return None
    v = -1e3 * np.asarray(way, float)
    out = float(v @ np.asarray(side, float))
    aside = float(np.linalg.norm((v - out * np.asarray(side, float))[:2]))
    return round(out) if BEFORE_MM[0] <= out <= BEFORE_MM[1] and aside <= ASIDE_MM and abs(float(v[2])) <= HIGHER_MM else None


def way_in_words(n, hand) -> str:
    """The way into the stand in the order in which the hand goes it: before the opening, then straight in ('' : not both places are named clear; then as before).  By hand 12-23 (lab 4 k 4, 10 mL):
    over the place before the opening 9 of 9 were taken; from the vessel to the last place in one move the pipette met the stand 50 mm short of it and slid in the hand (1 of 1)."""
    k = n.get("ways") or {}
    if not (n.get("lift_mm") and n.get("hand_at") and k.get("front")) or k.get("inside"):
        return ""
    xyz, turned = lambda x: "[" + ", ".join(f"{float(c):.3f}" for c in x) + "]", f"to ypr {n['hand_ypr']}" if n.get("hand_ypr") else "as now"       # noqa: E731
    last = f"the tool right over its place, {n['lift_mm']:.0f} mm above it"
    if len(k["front"]) > 2 and (n.get("before_mm") is None or n.get("hand_ypr")):          # HOST2_STAND_FRONT
        return SF.words(n, hand, last, xyz, home_words(n))
    if n.get("before_mm") is not None and not n.get("hand_ypr"):
        return ("; it is before the opening now" if n["before_mm"] >= 30 else "") + f"; {last}, straight in from here: the {hand} hand at {xyz(n['hand_at'])}, turned as now"
    return f"; the {hand} hand's places on the way into it, turned {turned}: {home_words(n)}{xyz(k['front'][1])} before its opening, {k['front'][0]} mm out on the open side; {xyz(n['hand_at'])} straight in from there, {last}"


def ways_out(look, at_, hand_at, side, tip_off, thin=None) -> dict:
    """{inside, short, front} as stand_ways has them, asked at the hand's pose at_ = (p, R), hand_at as the line names it; side: the open side (action frame) or None; tip_off: the tip from its place
    there: no `short` place is named from which the stand would not take the tool; thin: HOST2_STAND_FRONT.  Pure but for look."""
    from rua.skills._stand import TAKES_M
    out, (p, R) = {"inside": None, "short": None, "front": None}, at_

    def ask(mm):
        v = 1e-3 * mm * side if mm else np.zeros(3)
        w = look(np.asarray(p, float) + v, R)
        return bool(w.get("free") or w.get("why") == "in_the_way"), w, [round(float(c) + float(b), 3) for c, b in zip(hand_at, v)]
    for mm in SHORT_MM if side is not None else (0,):
        if mm and float(np.linalg.norm(np.asarray(tip_off, float) + 1e-3 * mm * side)) > TAKES_M - 0.003:
            continue
        ok, w, x = ask(mm)
        if mm == 0 and not ok:
            out["inside"] = {"why": w.get("why"), "part": OW.part_on_host(w.get("part") or "arm"), "mm": w.get("mm"), "thing": w.get("thing")}
        if ok:
            out["short"] = [mm, x] if mm else None
            break
    if thin is not None and side is not None:
        out["front"] = SF.front(lambda v: thin(np.asarray(p, float) + v, R), lambda v: look(np.asarray(p, float) + v, R), hand_at, side, FRONT_MM)
        return out
    for mm in FRONT_MM if side is not None else ():
        ok, _w, x = ask(mm)
        if ok:
            out["front"] = [mm, x]
            break
    return out


SHORT_MM = (0, 5, 10, 15, 20)                  # how far out of its place on the open side the tool is looked at: the stand takes it within 25 mm
FRONT_MM = (60, 80, 100, 120)                  # and before the opening


def stand_ways(sess, tu, h, n) -> dict | None:
    """Where the hand h stands clear with the tool at its stand, by move()'s own check (nothing moves): {inside: {mm, thing} or None at the place itself, short: [mm out, xyz], front: [mm out, xyz]}, out = on
    the open side.  Why: run2 and run3, 71 moves to the very place the line named for the hand: 18 arrived, 6 were refused because the held tool would be 5 mm inside the stand."""
    at, side = n.get("hand_at"), n.get("open")
    if not at or not side or n.get("hand_ypr") or getattr(sess.ad, "would", None) is None:
        return None
    from rua.skills import _facts as F

    u = np.asarray([float(c) for c in side[1:side.index("]")].split(",")], float)
    u, g = u / (float(np.linalg.norm(u)) or 1.0), np.asarray(F.model_xyz(sess, h), float)
    ph, R = sess.bs.hand_pose(h)
    ph, R = np.asarray(ph, float), np.asarray(R, float)
    key = ("stand_ways", h, tuple(round(float(c), 3) for c in (*g, *at, *R.ravel())))
    if sess.reward_mem.get("stand_ways", (None,))[0] == key:
        return sess.reward_mem["stand_ways"][1]
    out = {"inside": None, "short": None, "front": None}

    def look(mm):
        x = np.asarray(at, float) + 1e-3 * mm * u
        with place_only(sess.bs):
            w = sess.ad.would(sess.bs, h, ph + x - g, R)
        return bool(w.get("free") or w.get("why") == "in_the_way"), w, [round(float(c), 3) for c in x]
    for mm in SHORT_MM:
        ok, w, x = look(mm)
        if mm == 0 and not ok:
            out["inside"] = {"why": w.get("why"), "part": OW.part_on_host(w.get("part") or "arm"), "mm": w.get("mm"), "thing": w.get("thing")}
        if ok:
            out["short"] = [mm, x]
            break
    if SF.on():
        def at_(v, t):
            with place_only(sess.bs, thin=t):
                return sess.ad.would(sess.bs, h, ph + np.asarray(at, float) + v - g, R)
        out["front"] = SF.front(lambda v: at_(v, True), lambda v: at_(v, False), at, u, FRONT_MM)
    for mm in FRONT_MM if not SF.on() else ():
        ok, _w, x = look(mm)
        if ok:
            out["front"] = [mm, x]
            break
    sess.reward_mem["stand_ways"] = (key, out)
    return out


def stand_words(n, hand) -> str:
    """Behind the place in the stand: what does not fit there, where it does, and the place before the opening."""
    k = n.get("ways") or {}
    s, i, a, b = "", k.get("inside"), k.get("short"), k.get("front")
    xyz = lambda x: "[" + ", ".join(f"{float(c):.3f}" for c in x) + "]"       # noqa: E731
    if i:
        s += f"; there the {i['part']} would be {float(i.get('mm') or 0):.0f} mm inside {i.get('thing')}" + OW.back(i) if i.get("why") == "goal_inside" else "; that place is out of the arm's reach" + (f" by {float(i['mm']):.0f} mm" if i.get("mm") else "")
        if a:
            s += f"; {a[0]} mm out of it on the open side it stands clear: the {hand} hand at {xyz(a[1])}" + (f", ypr {n['hand_ypr']}" if n.get("lift_mm") and n.get("hand_ypr") else "")
        elif k.get("turned"):                                # (HOST2_STAND_NOTCH)
            c = k["turned"]
            s += ("; upright" + (f" and turned {abs(c['turn'])} deg about the upright to the {'left' if c['turn'] > 0 else 'right'}" if c["turn"] else "")) + f" it stands clear there: the {hand} hand at {xyz(c['hand_at'])}, ypr {c['ypr']}"
        elif not b and i.get("why") == "goal_inside":        # (lab 4 k 38 by hand: silent here, and the same blocked move was made five times)
            s += f"; turned as now and from where the robot stands it does not stand clear {SHORT_MM[1]} to {SHORT_MM[-1]} mm or {FRONT_MM[0]} to {FRONT_MM[-1]} mm out of it on the open side either"
    if b:
        s += f"; {b[0]} mm out on the open side{SF.more(b)}, before the opening: the {hand} hand at {xyz(b[1])}" + (f", ypr {n['hand_ypr']}" if n.get("lift_mm") and n.get("hand_ypr") else "")
    return s


def to_world(sess, x):
    """A point of the action frame in the env frame (the inverse of _facts.at)."""
    from rua.skills import _facts as F
    o = np.asarray(F.at(sess, (0.0, 0.0, 0.0)), float)
    M = np.stack([np.asarray(F.at(sess, tuple(e)), float) - o for e in np.eye(3)], axis=1)
    return np.linalg.solve(M, np.asarray(x, float) - o)


# ------------------------------------------------------------------------------------------------ HOST2_STROKE_WHY
def check(tu, ph) -> dict | None:
    """The lab's own check of a stroke (what actuate asks) as the tool stands now; nothing is counted by asking."""
    was, tu._in_act = tu._in_act, True
    try:
        return tu.inner._work_check(tu.name, tu.tool, ph, tu.full, tu.verb)
    except Exception:  # noqa: BLE001 - a reading for a fact
        return None
    finally:
        tu._in_act = was


def _mm(v) -> str:
    return f"{v:.1f}" if abs(v) < 9.95 else f"{v:.0f}"


def _over(v, lim) -> str:
    """A number that is over its limit, never rounded onto it."""
    s = _mm(v)
    return s if float(s) > lim else f"{math.ceil(v * 10.0 - 1e-6) / 10.0:.1f}" if v > lim else s


def _under(v, lim) -> str:
    s = _mm(v)
    return s if float(s) < lim else f"{math.floor(v * 10.0 + 1e-6) / 10.0:.1f}" if v < lim else s


def off(chk, what, cid, end, tol, top_mm=None, r_mm=None) -> dict:
    """{"ok", "why": [what is off, in words], "fallen": words or None} of the lab's check chk of a draw or a release; tol: (lo, hi) in mm (skills_tools.WORK_TOL).  Pure."""
    chk = chk or {}
    out = {"ok": bool(chk.get("ok")), "why": [], "fallen": None}
    if out["ok"] or chk.get("error"):
        return out
    c = chk.get("container_tilted") or {}
    lean = float(c.get("tilt_deg") if c.get("tilt_deg") is not None else chk.get("container_tilt_deg") or 0.0)
    if c.get("retains_ml") is not None and c["retains_ml"] < c.get("needs_ml", 0.0) or c.get("upright_below_deg") is not None and lean >= c["upright_below_deg"]:
        out["fallen"] = (f"{cid} {'lies on its side' if lean > 60.0 else 'leans'} ({lean:.0f} deg from upright)" + (f": so it keeps {c['retains_ml']:.0f} mL, not the {c['needs_ml']:.0f} mL of this step" if c.get("retains_ml") is not None else "")
                         + f"; no {'draw from' if what == 'draw' else 'release into'} it counts while it does")
        return out
    lo, hi = tol
    loc = c.get("frame_local_mm") or chk.get("work_local_mm") or [0.0, 0.0, 0.0]
    side = float(chk.get("radial_mm") or 0.0) if what == "draw" else math.hypot(float(loc[0]), float(loc[1]))
    r = float(chk.get("r_in_mm") or 0.0) if what == "draw" else r_mm
    if what == "draw":
        d = float(chk.get("immersion_mm") or 0.0)
        if d <= 0.0:
            out["why"].append(f"{_mm(abs(d))} mm above the liquid's surface")
        elif d < lo:
            out["why"].append(f"only {_under(d, lo)} mm under the liquid's surface ({lo:g} at least)")
        elif d > hi:
            out["why"].append(f"{_over(d, hi)} mm under the liquid's surface ({hi:g} at most)")
        most = 8.0
    else:
        d = float(chk.get("below_rim_mm") or 0.0) if top_mm is None else top_mm - float(loc[2])
        if d < lo:
            out["why"].append(f"{_over(-d, -lo)} mm above the rim ({-lo:g} at most)")
        elif d > hi:
            out["why"].append(f"{_over(d, hi)} mm below the rim ({hi:g} at most)")
        most = 47.0
    if r is not None and side >= r:
        out["why"].append(f"{_over(side, r)} mm beside the middle of {'it' if what == 'draw' else 'its opening'} ({r:.0f} at most)")
    t = float(chk.get("tilt_deg") or 0.0)
    if t >= most:
        out["why"].append(f"the tool leaning {t:.0f} deg ({most:.0f} at most)")
    return out


PRESS_UP_MM = 2.0


def press_up(ph) -> float:
    """HOST2_PRESS_ROOM=1 (lab 2 k 170; 0 = as before): how much of a pipette's release place, at its upper edge, the thumb's own press takes: the lab reads the
    place when the thumb has pressed.  Told "0.6 mm above its rim; that is in the release place" with a pipette leaning 43 deg, the release was read 2.3 mm above the rim (2 at most) and the load
    was spilled.  97 presses of run3 and run4, nearly all upright: the tip's end 0 to 1 mm up and up to 10 mm (half of them 2) aside.  mm; 0: no such stroke, or switched off."""
    return PRESS_UP_MM if getattr(ph, "name", None) == "dispense" and os.environ.get("HOST2_PRESS_ROOM", "0") == "1" else 0.0


def press_words(up) -> str:
    return f"the lab reads it after the thumb's press, which can raise the tip by {up:.0f} mm, and takes it up to 2 mm above the rim then"


def off_now(tu, ph, what, end, chk=None) -> dict:
    """off() of the tool as it stands, or of a check that was made."""
    from matterix_tasks.chemlab_embodied import skills_tools as STL

    inn = tu.T.interior(ph.holder.type_id)
    lo, hi = STL.WORK_TOL[ph.name]
    c = check(tu, ph) if chk is None else chk
    o = off(c, what, ph.holder.cid, end, (1e3 * lo, 1e3 * hi), 1e3 * float(inn.top), 1e3 * float(min(inn.box) if inn.box else inn.mouth_r()))
    if chk is None and o["ok"] and (up := press_up(ph)):                         # as it stands now, before the press
        loc = (c.get("container_tilted") or {}).get("frame_local_mm") or c.get("work_local_mm")
        d = 1e3 * float(inn.top) - float(loc[2]) if loc else float(c.get("below_rim_mm") or 0.0)
        if d < 1e3 * lo + up:
            o = dict(o, ok=False, why=[f"{_over(-d, -1e3 * lo - up)} mm above the rim before the press ({press_words(up)})"])
    return o


def lying_on() -> bool:
    """HOST2_SCRAPE_LYING, default 0: the same for a spatula: a vessel of the scrape that has gone over is told as such, with where it lies, and no place in it is given; a scoop or a release
    there says so too.  run6: in 13 scrapes the vessel lay on its side (9 the alumina bottle, k 79), 2 to 7 turns were played on after the fall and none was done: the one word of it was the event of the
    call; the line went on with "the middle of the draw place is there once the right hand is at .." and "the spoon's centre is inside it, 65 mm below its rim"."""
    return _on("HOST2_SCRAPE_LYING")


def lying(cid, chk) -> str | None:
    """The words for a scrape's vessel of which the lab's own check says that it holds nothing so (off(), without its mL: a solid's)."""
    o = off(dict(chk or {}, ok=False), "draw" if ((chk or {}).get("container_tilted") or {}).get("role") != "receiver" else "release", cid, "", (0.0, 0.0), 0.0)["fallen"]
    return None if not o else re.sub(r": so it keeps [^;]*", "", o)


def vessel_now(sess, tu, ph, what) -> dict | None:
    """{"ok", "why", "fallen", "at", "top", "side_mm"} where the vessel of the next draw or release has gone over; None: it stands."""
    from rua.skills import _facts as F

    cid, it = ph.holder.cid, F.item(sess, ph.holder.cid)
    if not it:
        return None
    p0 = sess.reward_mem.setdefault(("now0", cid), [float(c) for c in it["base"]])          # where it stood when the step began (_now._thing's own)
    o = lying(cid, check(tu, ph)) if float(it["tilt"]) >= 10.0 else None
    return o and {"ok": False, "why": [], "fallen": o, "at": F.at(sess, it["base"]), "top": F.at(sess, it["top"]), "side_mm": 1e3 * math.dist([float(c) for c in it["base"][:2]], p0[:2])}


def spoon(tu, ev) -> str:
    """HOST2_RARE_FACTS: the same for a spatula: where its spoon was at a draw or release that did not count, with the lab's own limits.  Lab 3 k 79 (16:17 to 16:20): six loads let go
    in turn 24 mm above the rim and 160 mm below it, each answered with "outside the target's work point" alone; the policy then looked for the place by the hand's height."""
    from matterix_tasks.chemlab_embodied import skills_tools as STL

    c, what = ev["check"], ev.get("event")
    if what not in ("draw", "release") or not str(ev.get("effect") or "").startswith(("not at the source", "released outside")):
        return ""
    if lying_on() and (o := lying((c.get("container_tilted") or {}).get("container") or "the vessel", c)):
        return f": {o}"
    lo, hi = (1e3 * float(v) for v in STL.WORK_TOL["scoop" if what == "draw" else "tip"])
    d, why = c.get("into_solid_mm" if what == "draw" else "below_rim_mm"), []
    if d is not None:
        d = float(d)
        if d < lo:
            why.append(f"{_over(-d, -lo)} mm above the {'solid' if what == 'draw' else 'rim'} ({-lo:g} at most)")
        elif d > hi:
            why.append(f"{_over(d, hi)} mm {'deep in the solid' if what == 'draw' else 'below the rim'} ({hi:g} at most)")
    lean = c.get("container_tilted") if what == "release" else None                       # a vessel that leans is asked in its own frame: its mouth is not over its foot
    if isinstance(lean, dict) and lean.get("inside") is False and lean.get("frame_local_mm") and c.get("r_in_mm") is not None:
        x, y = (float(v) for v in lean["frame_local_mm"][:2])
        tilt = lean.get("tilt_deg")
        if tilt is None and lying_on():                                                                       # 12-25 (calcination k 263): under 5 deg the lab leaves it out here; "leaned 0 deg" was told of 5.0
            tilt = c.get("container_tilt_deg")
        why.append(f"{math.hypot(x, y):.0f} mm beside the middle of its opening: {lean.get('container') or 'the vessel'} leaned {float(tilt or 0.0):.0f} deg at that moment")
    elif c.get("radial_mm") is not None and c.get("r_in_mm") is not None and float(c["radial_mm"]) >= float(c["r_in_mm"]):
        why.append(f"{_over(float(c['radial_mm']), float(c['r_in_mm']))} mm beside the middle of {'it' if what == 'draw' else 'its opening'} ({float(c['r_in_mm']):.0f} at most)")
    return ": the spoon's centre was " + ", ".join(why) if why else ""


def effect(tu, ev) -> str:
    """What to add to the outcome of a draw or release that did not count: ' (the tip's end was 13 mm beside the middle of its opening (7 at most))'; '' when it counted or nothing is known."""
    if not ev.get("ok") and (ev.get("check") or {}).get("shut"):                 # the place was right: only the cap is why
        return f": {ev['check']['shut']}"
    if not ev.get("ok") and isinstance(ev.get("check"), dict) and getattr(tu, "verb", None) == "scrape" and os.environ.get("HOST2_RARE_FACTS", "0") == "1":
        return spoon(tu, ev)
    if ev.get("ok") or not isinstance(ev.get("check"), dict) or getattr(tu, "verb", None) != "pipette":
        return ""
    end = "the tip's end"
    e = str(ev.get("effect") or "")
    if not (e.startswith("not at the source") or e.startswith("released outside")):
        return ""
    what = ev.get("event")
    k = tu.done_strokes if what == "draw" else int(ev.get("stroke") or 1) - 1
    ph = tu.phase(k, what)
    if ph is None:
        return ""
    o = off_now(tu, ph, what, end, ev["check"])
    return f": {o['fallen']}" if o["fallen"] else f": {end} was " + ", ".join(o["why"]) + f", in {ph.holder.cid}" * (what == "draw") if o["why"] else ""


# ------------------------------------------------------------------------------------------------ HOST2_WAY_OUT
NEAR_MOUTH_MM, THROUGH_MM = 40.0, 3.0


def way_on() -> bool:
    return os.environ.get("HOST2_WAY_OUT", "0") == "1"


HIGHER_M, UNDER_M, ENDS_M, ASK_S, MORE_M = tuple(round(0.01 * i, 2) for i in range(21)), 0.012, 0.05, 1.5, 0.05


def clear_on() -> int:
    """HOST2_WAY_CLEAR; 2: as 1, and on the way home "straight up" is named only as high as the hand has room there."""
    v = os.environ.get("HOST2_WAY_CLEAR", "0")
    return int(v) if way_on() and v in ("1", "2") else 0


RAY_M = 0.003                   # 12-23 22:30 by hand: every 30 mm they went past the rail over the balance's open side door (8 mm high, k 195 of lab 2) and called the way free; 0.06 ms a ray, 25 ms a height


def between(sess, name, a, b, off, up, skip=(), only=None) -> tuple | None:
    """(thing, how far along 0..1): the first thing that stands in the level way of a held tool from hand place a to b (action frame), `up` higher than they are, or None.  off: the grip point from the tool's
    end.  Level rays at the tool's own height, from 12 mm under its end to 40 mm over the grip point, every RAY_M, three side by side, 50 mm short of either end; milliseconds.  skip: the two vessels.
    only: this one thing."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    a, b, off = (np.asarray(v, float) for v in (a, b, off))
    d = (b - a) * [1.0, 1.0, 0.0]
    m = float(np.linalg.norm(d))
    if m < 2 * ENDS_M + 0.05:
        return None
    inner, d = sess.inner, d / m
    sk = CL._skip(inner, [name, *(inner.scene.containers[c] for c in skip if c in inner.scene.containers)])
    w0 = to_world(sess, (0.0, 0.0, 0.0))
    M, o = np.stack([to_world(sess, tuple(e)) - w0 for e in np.eye(3)], axis=1), np.asarray(OB.env_origin(inner), float) + w0      # once a call: a ray costs little then
    dw, side, hit = M @ d, np.array([-d[1], d[0], 0.0]), None
    for h in np.arange(-UNDER_M, float(off[2]) + 0.04, RAY_M):
        p = a - off + off * min(1.0, max(0.0, h / max(0.01, float(off[2])))) + d * ENDS_M
        p[2] = float(a[2] - off[2]) + h + up
        for c in (0.0, -0.02, 0.02):
            hits = CL._rays(M @ (p + c * side) + o, dw, m - 2 * ENDS_M)
            r = CL.first_other(hits if only is None else [x for x in hits if CL.body_label(x[1] or x[2], x[2]).split("/")[0].removeprefix("Prop_") == only], sk)
            if r is not None and (hit is None or r[0] < hit[1]):
                hit = r[1].split("/")[0].removeprefix("Prop_"), r[0]
    return None if hit is None else (hit[0], (hit[1] + ENDS_M) / m)


def clear_level(sess, H, name, a, b, skip=()) -> dict:
    """What stands between two places of the hand at one height (a, b: action frame), and how much higher the straight way from one to the other is clear.  -> {"up_mm": 0 | 10 .. 200 | None (none of these is
    clear), "thing": what stands in the way at the height asked}.  Nothing between by the rays: no more is asked.  Else the lowest height the rays pass, or MORE_M above that where move()'s own look at a
    place finds no room over that thing at the first (1.2 s a look on a full machine: two at most, begun only in the first 1.5 s; no room at either: the first).
    12-23 21:40 (k 180 of lab 2, the balance's frame): every 10 mm, for the arm holds a 10 mL pipette 346 mm over its end and gets it 110 to 140 mm higher, not 150; by 100 it meets the frame.
    12-23: the height was that of the two rims alone; lab 5's reactor beside the hood met the pipette by 1 to 5 mm, 7 of 7 moves
    stopped there, 50 mm higher is free; in run4 4 of 23 moves to that place were stopped by an instrument between (k 30, k 180: the balances)."""
    t0, a, b = time.perf_counter(), np.asarray(a, float), np.asarray(b, float)
    off = np.asarray(H["g"], float) - np.asarray(H["tip"], float)
    first = between(sess, name, a, b, off, 0.0, skip)
    if first is None:
        return {"up_mm": 0, "thing": None}
    up = next((u for u in HIGHER_M[1:] if between(sess, name, a, b, off, u, skip) is None), None)
    for u in (up, up + MORE_M) if up is not None else ():
        if u > HIGHER_M[-1] or time.perf_counter() - t0 >= ASK_S:
            break
        with place_only(sess.bs):
            if not no_room(sess, H, name, a + (b - a) * first[1] + np.array([0.0, 0.0, u - UNDER_M]), None, sure=True):
                up = u
                break
    return {"up_mm": None if up is None else round(1e3 * up), "thing": first[0]}


def level_of(sess, tu, H, a, b, skip=()) -> dict | None:
    """clear_level(), kept for the same two vessels as long as neither place has moved by 15 mm (a carried tip stands a little otherwise each turn).  None: the scene cannot say."""
    was = sess.reward_mem.get("way_clear")
    if was is not None and was[0] == (tu.name, H["hand"], *skip) and max(math.dist(was[1], a), math.dist(was[2], b)) < 0.015:
        return was[3]
    try:
        r = clear_level(sess, H, tu.name, a, b, skip)
    except Exception as exc:  # noqa: BLE001 - a fact for the line, never the end of a turn
        print(f"[way_clear] {type(exc).__name__}: {exc}"[:200], flush=True)
        r = None
    sess.reward_mem["way_clear"] = ((tu.name, H["hand"], *skip), [float(c) for c in a], [float(c) for c in b], r)
    return r


def over_what_is_between(sess, tu, H, src, dst, a, o) -> list | None:
    """For the start facts (HOST2_WAY_CLEAR): the two places of the way across where it has to lie higher than the two rims, else None.  a, o: 10 mm above the one rim and the other, env frame."""
    from rua.skills import _facts as F
    if not clear_on() or a is None or o is None:
        return None
    top = max(float(a[2]), float(o[2]))
    (xa, ya), (xb, yb) = (hand_at(H, w, F.at(sess, (float(p[0]), float(p[1]), top))) for w, p in (("draw", a), ("release", o)))
    s = level_of(sess, tu, H, xa, xb, (src, dst)) if ya is None and yb is None else None
    if not s or not s["up_mm"]:
        return None
    z = round(top + 1e-3 * s["up_mm"], 4)
    return [(f"over the opening of {src}, {1e3 * (z - float(a[2])) + 10:.0f} mm above its rim", (a[0], a[1], z)),
            (f"over the opening of {dst}, level with that" + (f" (lower, {s['thing']} stands in the way across)" if s["thing"] else ""), (o[0], o[1], z))]


def way_over(sess, tu, h, n, o, g, tip, work) -> dict | None:
    """From the vessel the tip is in or over (o: the phase it comes from) to the opening of the next one: the places of the hand h, turned as now (n["hand_ypr"]: as the next place wants it):
      out     straight up, the tip 10 mm above the higher of the two rims' lines (the source's own rim + 10 mm, or the next one's);   None: it is that high now
      across  level from there, over the middle of the next opening;   None: that is the place 10 mm above its rim itself
      over    10 mm above the next rim.
    Each with what stands in its way by move()'s own check ('' : clear), and through: the straight line from `out` to `over` goes through the rim it comes out of.
    12-23: in 94 of 181 pipettings of run2 and run3 with a loaded tool it met its own source on the way to the target; 4 of them were done, 10 of the 87
    others.  Both places were named and right, the line between them goes down through the neck."""
    from rua.skills import _now as N
    from rua.skills.pipette import reward as PR

    k, m = N._mouth(sess, tu, o, work), n.get("mouth") or {}
    if not k or not m.get("over") or k["off_mm"] > NEAR_MOUTH_MM:
        return None
    t = float(tip[2])
    src, dst = t - 1e-3 * k["up_mm"] + N.OVER_RIM_M, t + float(m["over"][2])
    top, x, ypr = max(src, dst), [float(c) for c in n["hand_at"]], n.get("hand_ypr")
    r3 = lambda p: [round(float(c), 3) for c in p]      # noqa: E731
    H = {"hand": h, "g": g, "tip": tip}
    seen = level_of(sess, tu, H, (g[0], g[1], float(g[2]) + top - t), (x[0], x[1], x[2] + top - dst), (o.holder.cid, n.get("in"))) if clear_on() and ypr is None else None      # (HOST2_WAY_CLEAR)
    top += 1e-3 * seen["up_mm"] if seen and seen["up_mm"] else 0.0
    out = r3((g[0], g[1], float(g[2]) + top - t)) if t < top - 0.003 else None
    across = r3((x[0], x[1], x[2] + top - dst)) if top - dst >= 0.005 else None
    rows = {"from": o.holder.cid, "between": seen, "down_mm": round(-k["up_mm"]) if k["up_mm"] < 0.0 and k["off_mm"] <= 0.0 else None, "above_mm": round(1e3 * (top - src)) + 10, "drop_mm": round(1e3 * (top - dst)), "out": out,
            "across": across, "over": r3(x), "no": {w: no_room(sess, H, tu.name, p, None if w == "out" else ypr, sure=True) for w, p in (("out", out), ("across", across), ("over", x)) if p is not None}}
    try:
        _rim, r = PR.opening(tu, o, PR.work_target(sess.inner, o))
        far = math.hypot(float(m["over"][0]), float(m["over"][1]))
        rows["through"] = bool(across is not None and far > 0 and 1e3 * (top - src + N.OVER_RIM_M - (top - dst) * min(1.0, float(r) / far)) < THROUGH_MM)
    except Exception:  # noqa: BLE001 - the places stand without it
        rows["through"] = False
    return rows


def way_words(d, n) -> str:
    """'; the tip's end is in A, 62 mm below its rim; the left hand's places on the way to B, turned as now: [..] straight up, ..; [..] level from there, ..; [..] 192 mm straight down, ..; [..] in the release place'."""
    from rua.skills import _now as N
    from rua.skills import _plain as PL
    w, L = n["cross"], []
    b = w.get("between") or {}
    b = {**b, "thing": PL.thing(b["thing"])} if b.get("thing") else b
    met = "" if not b.get("thing") else f"; lower, {b['thing']} stands in the way across" if b["up_mm"] else f"; {b['thing']} stands in the way across, and no height up to {1e3 * HIGHER_M[-1]:.0f} mm more was found clear" if b["up_mm"] is None else ""
    no = lambda k: f" ({w['no'][k]})" if w["no"].get(k) else ""      # noqa: E731
    if w["out"]:
        L.append(f"{N.xyz(w['out'])} straight up, {d['end']} {w['above_mm']} mm above the rim of {w['from']}{no('out')}")
    if w["across"]:
        L.append(f"{N.xyz(w['across'])} level {'from there' if w['out'] else 'with where it is now'}, over the middle of the opening of {n['in']}{no('across')}{met}")
        L.append(f"{N.xyz(w['over'])} {w['drop_mm']} mm straight down from there, 10 mm above the rim of {n['in']}{no('over')}")
    else:
        L.append(f"{N.xyz(w['over'])} level {'from there' if w['out'] else 'with where it is now'}, over the middle of the opening of {n['in']}, 10 mm above its rim{no('over')}{met}")
    if n.get("in_at"):
        L.append(f"{N.xyz(n['in_at'])} in the {n['what']} place")
    return ((f"; {d['end']} is in {w['from']}, {w['down_mm']} mm below its rim" if w["down_mm"] else "") + f"; the {d['hand']} hand's places on the way from {w['from']} to {n['in']}, turned "
            + (f"as now for the first, then to ypr {n['hand_ypr']}" if n.get("hand_ypr") and w["out"] else f"to ypr {n['hand_ypr']}" if n.get("hand_ypr") else "as now") + ": " + "; ".join(L)
            + (f"; a straight line from the {'first' if w['out'] else 'place it is at'} to the one 10 mm above the rim of {n['in']} goes through the rim of {w['from']}" if w["through"] else ""))


# ------------------------------------------------------------------------------------------------ HOST2_TIP_CLOSED
def closed_on() -> bool:
    return os.environ.get("HOST2_TIP_CLOSED", "0") == "1"


@contextlib.contextmanager
def only_open(tu):
    """While this is open a stroke counts only from / into an open vessel: the answer of the scene's own work check is turned to "not ok" where shut() says why (kept in it as "shut")."""
    inner = getattr(tu, "inner", None)
    if not closed_on() or not hasattr(inner, "_work_check"):
        yield
        return
    own, before = "_work_check" in vars(inner), inner._work_check

    def check(name, tool, ph, *a, **k):
        c = before(name, tool, ph, *a, **k)
        why = shut(tu, ph) if isinstance(c, dict) and c.get("ok") else ""
        return dict(c, ok=False, shut=why) if why else c

    inner._work_check = check
    try:
        yield
    finally:
        if own:
            inner._work_check = before
        else:
            del inner._work_check


def shut(tu, ph) -> str:
    """'the cap of X is on it' / 'the cap of X lies loose on it, in the tool's way' : a stroke whose place is right by depth, side and lean, but whose vessel is closed; '' : open, or the scene cannot say.
    The scene's work check measures only the place (after the closed pour that counted).  A loose cap counts only where the tool's own line goes through it."""
    from rua.skills import _reward as RW
    try:
        cid, inner = ph.holder.cid, tu.inner
        n = inner.scene.containers.get(cid)
        if n is None:                                       # an instrument's own vessel: it has no cap of this kind
            return ""
        if inner.cap_on(n):
            return f"the cap of {cid} is on it"
        cap = RW.item_box(inner, f"{n}_cap")
        if cap is None:
            return ""
        _grip, tip, axis, _q = tu.tool_now()
        c, H, half = (np.asarray(x, float) for x in cap)
        w = c - np.asarray(tip, float)
        ax = np.asarray(axis, float) / np.linalg.norm(np.asarray(axis, float))
        up = float(w @ ax)                                  # the cap's middle, along the tool from the tip's end
        side = float(np.linalg.norm(w - up * ax))
        return f"the cap of {cid} lies loose on it, in the tool's way" if 0.0 < up < 0.35 and side < 0.8 * float(np.sort(half)[1]) else ""
    except Exception as exc:  # noqa: BLE001 - a scene that cannot say: as before, but it is written down
        print(f"[tip_closed] {type(exc).__name__}: {exc}"[:200], flush=True)
        return ""


# ------------------------------------------------------------------------------------------------ HOST2_TOOL_SHIFT
SHIFT_MM = 5.0                                              # (the thumb's stroke alone moves it by 4)


def in_hand(sess) -> dict | None:
    """{hand, name, tip: the tool's working end in the frame of the palm that holds it} now; None: no tool of this step in a hand."""
    tu = getattr(sess, "tooluse", None)
    if tu is None or getattr(tu, "error", None) or getattr(tu, "verb", None) != "pipette" or not hasattr(tu, "tool_now"):
        return None
    from rua.skills import _facts as F
    try:
        h = F.holder(sess, tu.name)
        if h is None:
            return None
        p, R = sess.bs.hand_pose(h)
        tip = sess.ad.to_action(sess.bs, np.asarray(sess._o0(), float) + np.asarray(tu.tool_now()[1], float))      # (not _facts.at: outside a reading its frame is not the body's)
        return {"hand": h, "name": tu.name, "tip": np.asarray(R, float).T @ (np.asarray(tip, float) - np.asarray(p, float))}
    except Exception:  # noqa: BLE001 - a reading for a fact
        return None


def shifted(a, b) -> dict | None:
    """{name, hand, mm}: how far the tool's end has moved against the hand that held it before and after a call; None: under SHIFT_MM, or not in the same hand.  Pure."""
    if not a or not b or a["hand"] != b["hand"] or a["name"] != b["name"]:
        return None
    mm = 1e3 * float(np.linalg.norm(b["tip"] - a["tip"]))
    return {"name": a["name"], "hand": a["hand"], "mm": round(mm, 1)} if mm >= SHIFT_MM else None


def shift_words(o) -> str:
    v = o.get("tool_shift")
    return "" if not v else f"; in this call {v['name']} gave way in the {v['hand']} hand: its tip's end is {v['mm']:.0f} mm from where that hand would have it, held as before the call"
