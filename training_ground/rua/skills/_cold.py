"""HOST2_COLD_READ=1, default 0: places of the first message that the cold reading of an earlier version's 36 first messages (labs 2 and 3) found at odds with another line of it.

1 uncap   "Turned about the vertical a hand stands clear lower ..: power at z 1.120" (_top_ways.py, made for picks) named turns in which, five lines above, the digits meet the cap "at no height" (3 of 4
          hands on ICP's 50 mL tube): only the turns, shapes and heights in which they meet the cap's side are asked now (windows).
2 pick    two lists of heights for the same shape and turn, the one in which more is counted the lower one: the first keeps 2 mm of air with the hand open all the way, the second (the check that
          refuses a move) lets 4 mm of overlap pass: now said (near_head).
3 pick    "open wider than its 45 mm .. nip (46 mm) not": 3 mm or more wider is what is asked, now said (wider).
7 uncap   "river_water_rx with its cap and the hand's shapes: .. wider than its 58 mm": heights of a hand over the bench 16 cm under the cap the step is about: not said where no part of a hand gets
          down to that surface from the cap (at_cap).
17 pick   the same fault as 1 where the highest heights are told too (HOST2_GRIP_BAND): _pick_windows.
18 door   "117 mm from its grip stands the grip of its other door" at 304 mm: measured from another piece of the leaf than the grip told (door/facts.py near_grips).
19 pipette "left hand (fingers forward with palm right or palm down), right hand (..)" for each of five places, five times the same: once (same_reach).
24 recap  the ends of the digits of a level hand behind heights that are only named for a pitched one (ends_words).
25        "closes on the 34 mm" of a tube told as 30 mm across: the cap's width (across).
26 tools  a vessel in the balance: which of its doors are open (_facts.tool, container_place).
27, 28    "tool_pipette200_bench/tip_16_ngon": the tool's name; one height told twice in a row, "(at x 0.50 to 0.50)" (one_height).
31        "from its wall" was told from 2 mm outside it (from_the_wall).
29, 30, 33  doors and wheels: up to 4 mm inside a thing counts as clear (first_text.py); whose the boxes round a wheel are (whose_box); "Dressing/notebook_planner_03".
14, 15    one gap in two numbers ("only 42 mm on its right", "-y 40 mm"); eight directions "0 mm (holder_..)" one by one: said once (near_head, round_words).
Read by the simulator.  No number is new, none is changed but the heights of 1, which begin where the digits meet the cap."""
from __future__ import annotations

import os

ENV = "HOST2_COLD_READ"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def wider() -> str:
    return "open 3 mm or more wider than its" if on() else "open wider than its"


def round_words(rows) -> str:
    """[(mm, direction, what)], nearest first -> "+x, +y, -x 0 mm (rack), -y 12 mm (vial_2)"; all eight alike: "all round 0 mm (rack)"."""
    by = {}
    for mm, n, who in rows:
        by.setdefault((round(float(mm)), who), []).append(n)
    return ", ".join(f"{'all round' if len(v) == 8 else ', '.join(v)} {mm} mm ({who})" for (mm, who), v in by.items())


def by_hand(ways) -> str:
    """{hand: [[way, [shape at height, ..]]]} -> "Either hand: ..; ... Left hand: .."; what both hands have alike is said once (a bottle between two neighbours: 6 entries were 3 said twice)."""
    say = {h: [f"{w}: {', '.join(v)}" for w, v in ws] for h, ws in ways.items()}
    both = [t for t in next(iter(say.values()), []) if len(say) > 1 and all(t in v for v in say.values())]
    out = [f"Either hand: {'; '.join(both)}"] if both else []
    for h, v in say.items():
        own = [t for t in v if t not in both]
        if own or not both:
            out.append(f"{h.capitalize()} hand{' also' if both else ''}: {'; '.join(own) or 'at none (fingers forward, or 30, 60, 90 deg to either side)'}")
    return ". ".join(out)


def same_reach(rows) -> list:
    """[(place, who gets there)] -> places that the same hands get to in the same ways are one entry (a pipette's step has five places: 830 of 1,250 characters said the same thing five times)."""
    by = {}
    for what, who_ in rows:
        by.setdefault(who_, []).append(what)
    return [("; ".join(v), h) for h, v in by.items()]


def tool_top(tool_, long_m) -> float:
    """How far an upright tool goes up from its working end, m: a pipette's parts stand along z, a spatula's along x from its spoon; no parts: its held place."""
    spec = getattr(tool_, "spec", None) or {}
    i = 0 if "spoon_m" in spec else 2
    x0 = float(spec["spoon_m"][0]) if i == 0 else 0.0
    return max([float(long_m)] + [float(c[i]) + (float(s[0]) if i == 0 else 0.5 * float(s[1])) - x0 if kind == "cyl" else float(c[i]) + 0.5 * float(s[i]) - x0 for kind, c, s in (spec.get("parts") or {}).values()])


def roof(sess, name, cid, p_w, up_m) -> tuple | None:
    """(what, its height in the action frame): the first thing straight above the middle of a vessel's opening that the upright tool `name`, up_m long, would go through with its end at p_w (env frame);
    None: nothing.  an earlier check: a pipette and a spatula into the vial on the balance's pan, door_top shut: the lines looked at the hand alone, which has room over the shut roof."""
    import numpy as np

    from rua.host2 import shut_part as SP
    from rua.host2.manual import agent_facts
    from rua.isaac import clearance as CL, observe as OB
    from rua.skills import _facts as F

    inner, p = sess.inner, np.asarray(p_w, float)
    n = (getattr(inner.scene, "containers", None) or {}).get(cid)
    rays, skip = CL._rays(p + np.asarray(OB.env_origin(inner), float), np.array([0.0, 0.0, 1.0]), float(up_m)), CL._skip(inner, [name] + ([n, f"{n}_cap"] if n else []))
    h = CL.first_other(rays, skip)
    return None if h is None else (SP.words(SP.first_path(rays, skip), agent_facts(h[1])), float(F.at(sess, p + np.array([0.0, 0.0, h[0]]))[2]))


def roofs(sess, name, tool_, long_m, over) -> tuple:
    """over: [(vessel, the point 10 mm above the middle of its rim, env frame)] -> ({vessel}, the line or None): the vessels an upright tool cannot stand in now because of what is over them."""
    from rua.skills import _facts as F
    if not on():
        return set(), None
    up, said, who_ = tool_top(tool_, long_m), [], set()
    for cid, p in over:
        r = None if cid in who_ else roof(sess, name, cid, p, up)
        if r is not None:
            who_.add(cid)
            said.append(f"{r[0]} is over {cid} now, at z {r[1]:.3f}: {name} upright with its end 10 mm above the rim goes up to z {F.at(sess, p)[2] + up:.3f}, through that")
    return who_, "; ".join(said) + "." if said else None


def across(d, wide_mm) -> str:
    """What a hand closes on, behind "while it closes on": "the 34 mm of its cap" (a 30 mm tube whose cap is on), "its 23 mm"."""
    if not on():
        return f"the {wide_mm:.0f} mm"
    cap = d.get("cap")
    return f"the {wide_mm:.0f} mm of its cap" if cap and cap["on"] and float(cap["r"]) > float(d["r"]) and abs(2e3 * float(cap["r"]) - wide_mm) < 0.6 else f"its {wide_mm:.0f} mm"


def end_under(C, shape, pitch, roll) -> int:
    """So many mm under the grip point the lowest end of a digit comes while a hand held so opens or closes (closing.low_table's own reckoning, for any turn)."""
    C = C._shared() if hasattr(C, "_shared") else C
    R, g = C._rot(pitch, roll), C._open_points(shape)[1]
    low = min(float((R @ v)[2]) - C.FINGER_END_M[f] for t in (0.0, 0.2, 0.4, 0.6, C.CLOSES_TO) for f, v in C._open_points(shape, t)[0].items())
    return int(round(1e3 * (float((R @ g)[2]) - low)))


def ends_words(C, rows) -> str:
    """The end of the line "Where the digits meet the cap": it told the ends of a level hand, for which that very line names no height at a loose cap (power 66 mm under a grip point at 0.945: 21 mm in the
    bench); now of the turns that are named.  rows: [(words of the way, [(shape, ..)])]."""
    from . import _levels as LV

    ways, out = {LV._words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}, []
    for w, got in rows:
        out.append(f"{w}: " + ", ".join(f"{s} {end_under(C, s, *ways[w])}" for s, *_z in got))
    return " While it opens or closes a digit's end comes lower than the grip point, by so many mm at most: " + "; ".join(out) + "."


def whose_box(b, cells, names) -> str:
    """" (the gauge ..)": whose the highest point of a box of _facts.around_line is; b: (i from, i to, j from, j to, top)."""
    from rua.host2.manual import agent_facts
    if not on():
        return ""
    k = max((q for q in cells if b[0] <= q[0] <= b[1] and b[2] <= q[1] <= b[3]), key=lambda q: cells[q], default=None)
    return "" if k is None or not names.get(k) else f" ({agent_facts(names[k])})"


def from_the_wall(side, up, gap_mm) -> tuple:
    """The free lengths of rays that start gap_mm outside a thing's wall, told "from its wall" (the 31: 16 mm here, 18 mm in the pick's own line).  0 (something touches the start) stays 0."""
    more = lambda d: d if d is None or d[0] <= 0 else (d[0] + gap_mm, *d[1:])                      # noqa: E731
    return [(n, more(d)) for n, d in side], more(up)


def one_height(line) -> str:
    """"from x 0.66 z 0.908, from x 0.69 z 0.908 (holder)" -> the first of the two; "(at x 0.50 to 0.50)" -> "(at x 0.50)"."""
    import re
    if not on():
        return line
    if line.startswith("- Between the robot and"):
        def one(m):                                                  # the first without a name has the next one's (first_text._named)
            return m[0] if m[3] and m[4] and m[3] != m[4] or m[3] and not m[4] else f"from x {m[1]} z {m[2]}{m[4] or ''}"
        while (t := re.sub(r"from x (-?[\d.]+) z (-?\d+(?:\.\d+)?)( \([^()]*\))?, from x -?[\d.]+ z \2(?![\d.]*\d)( \([^()]*\))?", one, line)) != line:
            line = t
    line = re.sub(r"(?<![\w.])-0 (deg|mm)\b", r"0 \1", line)          # "now at -0 deg"
    return re.sub(r"\(at x (-?[\d.]+) to \1\)", r"(at x \1)", line)


def near_head(cid, looked) -> str:
    return (f" With what stands beside {cid} counted too ({looked}; a hand that is up to 4 mm inside a thing counts as clear here, not above: some heights are lower than those; open all the way where no "
            f"opening is named) and its grip point over the middle of {cid}, ")


# ------------------------------------------------------------------------------------------------------------------------ at a cap
class Windows(dict):
    what = "the cap's"


def _pick_windows(sess, d) -> dict | None:
    """The same at a pick that has the highest heights in its line too (HOST2_GRIP_BAND): (.., highest height of the grip point at which thumb and finger both press on its side).
    the 17: of 6 hands named turned at the balance's pan 4 could not press on the crucible's side by the line behind them."""
    from . import _band as GB, _facts as F

    C, cap = F.closing(sess), d.get("cap")
    wide = 2e3 * float(d.get("r") or 0.0)
    if (not GB.on() or C is None or not hasattr(C, "meets") or not GB.THIN_MM <= wide <= GB.WIDE_MM or float(d.get("h") or 0.0) > GB.TALL_M or float(d.get("tilt") or 0.0) >= GB.STANDS_DEG
            or (getattr(sess, "step", None) or {}).get("verb_class") != "pick"):
        return None
    lo, hi, out = F.at(sess, d["base"])[2], F.at(sess, cap["lo"] if cap and cap["on"] else d["top"])[2], Windows()
    out.what = "its"
    for w, p, r in C.WAYS:
        for s in C.low_table():
            u = GB._high(C, s, GB._key(C.up_in_hand(p, r)), float(round(wide)), float(round(min(1e3 * abs(hi - lo), GB.UPPER_MM))), GB.cap_of(cap, wide))      # power too, which that line does not tell
            if u is not None:
                out[(w, s)] = (-9.0, max(lo, hi) - 1e-3 * u)
    return out


def windows(sess, d) -> dict | None:
    """{(way, shape): (lowest, highest height of the grip point at which thumb and finger both press on the cap's side)} of an uncap whose cap is on (_levels.ways, the line "Where the digits meet the
    cap"); None: not asked, or not known of this body."""
    if not on():
        return None
    if (getattr(sess, "step", None) or {}).get("verb_class") != "uncap" or not (d.get("cap") or {}).get("on"):
        return _pick_windows(sess, d)
    from . import _facts as F, _levels as LV

    C = F.closing(sess)
    k = LV._scene(sess, d) if hasattr(C, "meets") else None
    if k is None:
        return None
    name = {LV._words_of(w): w for w, _p, _r in C.WAYS}
    return Windows({(name[w], s): (a, b) for w, got in LV.ways(C, k)[0] if w in name for s, a, b in got})


def meets(win, way, shape, z) -> bool:
    a, b = (win or {}).get((way, shape), (0.0, 0.0) if win is not None else (-9.0, 9.0))
    return a - 5e-4 <= z <= b + 5e-4


def raised(win, C, hand, got) -> list:
    """got: [(((yaw, pitch, roll), shape, R), lowest clear z)] -> the same at the lowest height at which the digits meet the cap too; without those that do so nowhere (win None: got itself)."""
    if win is None:
        return got
    way = {(p, r): w for w, p, r in C.ways_of(hand)}
    out = [(q, max(z, win[way[q[0][1:]], q[1]][0])) for q, z in got if (way[q[0][1:]], q[1]) in win]
    return [(q, z) for q, z in out if meets(win, way[q[0][1:]], q[1], z)]


def who(win) -> str:
    return "" if win is None else f" whose digits press on {win.what} side"


def at_cap(sess, name, d) -> str | None:
    """low_line for a container with its cap on; None where it only counts from a surface no hand at the cap gets down to."""
    from . import _facts as F

    s = F.low_line(sess, name, d)
    if not on() or not s or "touches the surface it stands on" not in s:
        return s
    deep = max(v for r in F.closing(sess).low_table().values() for k, v in r.items() if k != "opens_mm")          # the lowest part of an open hand under its grip point, in any way (mm)
    return None if 1e3 * (F.at(sess, d["cap"]["lo"])[2] - F.at(sess, d["base"])[2]) >= deep else s
