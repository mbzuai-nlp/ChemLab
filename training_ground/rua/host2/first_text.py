"""first_text.py - the first message of a step, put in order (RUA_FIRST_TEXT; 0 = as it was).

The facts of a step (rua/skills/*/facts.py) stand in the order in which they were written, and what was measured for turn 0 (the reading behind the [target] line) was
thrown away.  run3, 789 first turns: a place whose text gives the xyz of the HAND began right 96 of 96 times, one whose text gives only the thing's place 5 of 38 (27 sent the
hand to the thing's foot); a held pipette 0 of 14, a pour 0 of 31, a cap put on turned the opening way in 32 of 33.

arrange(facts, now, hands, cls) -> facts: the same measured facts, nothing advised; a line whose form is not known here passes as it is.
  1. what the hand needs for its first act comes first: its own xyz, turn and opening in one piece;
  2. the reach lines are shorter, what surrounds the thing comes last;
  3. what a switch of the host says already (HOST2_CAP_START_AT, HOST2_POUR_FACTS, HOST2_HAND_PLACES, HOST2_PLACE_HAND_AT) is not said again; the sense of turning is HOST2_TURN_SENSE's."""
from __future__ import annotations

import math
import os
import re

from rua.host2 import hand_words as HW
from rua.host2 import told_plain as TP

N = r"(-?\+?[\d.]+)"
P3 = r"\[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]"


def xyz(p) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.3f}" for c in p) + "]"


def _axis(v) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.2f}".rstrip("0").rstrip(".") for c in v) + "]"


def _q(v):
    return v.get("quat_xyzw") or v.get("q") or (HW.quat(HW.rot_ypr(*v["ypr"])) if v.get("ypr") else None)


def _turned(q0, q1, v) -> list:
    """v (seen from a hand turned q0) after that hand is turned to q1."""
    A = HW.rot(q0)
    return HW.mul(HW.rot(q1), [sum(A[k][i] * v[k] for k in range(3)) for i in range(3)])


# ------------------------------------------------------------------------------------------------- wording: the same line, fewer words
def _short(s: str) -> str:
    s = re.sub(r"At that height and side the joints alone \(nothing in the way counted, each at its best yaw([^)]*)\) take the (grip point of the )?left hand to x ",
               r"Farthest x of a hand's grip point at that height and side (joints alone, nothing in the way counted, best yaw\1): left hand ", s)
    s = s.replace("Asked: all (pour --all: the whole fill)", "Asked: all of it")                  # a word of the lab's shell, not of this robot
    s = s.replace("; the right hand to x ", "; right hand ").replace(" palm down (both fingers forward)", " palm down")
    s = re.sub(r"within reach of the left hand and of the right hand(?! \()", "within reach of both hands", s)       # with a bracket behind it the ways are the right hand's only
    s = s.replace("A move that names no fingers, palm or angle, or these same words, keeps this turn; a turn about the vertical does not change how it leans; every other turn leans it by as much.",
                  "A move that names no fingers, palm or angle, or these same words, keeps this turn; a turn about the vertical keeps its lean; every other turn leans it by as much.")
    s = re.sub(r"^- (.+?) is held in the (left|right) hand and turns with it\. That hand is turned now: ([^;]+); at this turn (?:\1|[Tt]he cap) stands upright\. A move that names no fingers, palm or angle, or these same words, "
               r"keeps this turn; a turn about the vertical keeps its lean; every other turn leans it by as much\.",
               r"- \1 turns with the \2 hand that holds it, turned now \3: it stands upright. A move that names no fingers, palm or angle, or these same words, keeps this turn; a turn about the vertical keeps "
               r"its lean, every other one leans it by as much.", s)
    s = re.sub(r"That hand turned about the upright axis \(from where the robot stands, that exact point only\) by 30, -30, 60, -60, 90, -90(, 15, -15, 45, -45, 75, -75)?(, 120, -120, 150, -150, 180)? deg: not clear either(?:; nor (\d+ mm) to any side of it)?\.",
               lambda m: "From here it does not stand clear at that exact point turned " + ("about the upright by any other angle (" + ("15 deg apart up to 90, then 30" if m[1] else "30 deg apart") + ")" if m[2] else
                                                                                                ("15, 30, 45, 60, 75" if m[1] else "30, 60") + " or 90 deg to either side about the upright")
               + " either" + (f", nor {m[3]} to any side of it" if m[3] else "") + ".", s)
    from rua.skills import _false_no as FN
    s = FN.looked(re.sub(r"; by (?:-?\d+, ){3,}-?\d+ deg: not clear either", "; by no other angle asked (15 or 30 deg apart)", s))      # FN: 12-24 (HOST2_FALSE_NO)
    s = s.replace("- On its whole way to the asked value the leaf passes the robot's body where it stands now without meeting it.", "- On its way there the leaf does not meet the robot's body where it stands now.")
    return s.replace("at this turn The cap", "at this turn the cap")


from rua.skills import _plain as PL  # noqa: E402  12-24 (HOST2_PLAIN_FACTS=1 only)

FARTHEST = re.compile(r"Farthest x of a hand's grip point at that height and side \(joints alone, nothing in the way counted, best yaw\): ")


FORWARD_REACH = re.compile(r"\. Farthest x (?:of a hand's grip point at that height and side \(joints alone, nothing in the way counted, best yaw\)|there, counted the same): "
                           r"left hand (\d\.\d\d) palm right, (\d\.\d\d) palm down, (\d\.\d\d|nowhere) fingers down; right hand (\d\.\d\d) palm left, (\d\.\d\d) palm down, (\d\.\d\d|nowhere) fingers down: within reach of the left hand \(fingers forward with palm right or palm down\) and of the right hand \(fingers forward with palm left or palm down\)\.")
ALL_REACH = re.compile(r"\. Farthest x (?:of a hand's grip point at that height and side \(joints alone, nothing in the way counted, best yaw\)|there, counted the same): "
                       r"((?:(?:left|right) hand \d\.\d\d palm (?:left|right), \d\.\d\d palm down, \d\.\d\d fingers down(?:; )?){2}): within reach of both hands\.")


def _no_xy(l: str) -> str:
    return re.sub(r"( is -?[\d.]+ m (?:ahead of|behind) the chassis front, [\d.]+ m to the (?:left|right)) \(x -?[\d.]+, y -?[\d.]+\)", r"\1", l)


def _forward(l: str) -> str:
    """Within reach of both hands with the fingers forward, not with the fingers down (105 of 309 first texts, 430 characters each): one clause, the ends of the six numbers."""
    m = FORWARD_REACH.search(l)
    if not m:
        return l
    ahead, down = sorted(m.group(1, 2, 4, 5), key=float), sorted({x for x in m.group(3, 6) if x != "nowhere"}, key=float)
    return l[:m.start()] + (f": within reach of both hands with the fingers forward (palm down, or the left hand's to the right, the right hand's to the left), not with the fingers down (the arm's joints alone, nothing in the way counted: a grip point gets to x "
                            f"{ahead[0]} .. {ahead[-1]} there, with the fingers down " + (f"to {' .. '.join(down)}" if down else "nowhere") + ").") + l[m.end():]


def _reach(l: str) -> str:
    """Every way of both hands reaches it (that is when the line says "both hands"): the least and the most of the six numbers.  It names no way: the line above may say that one of them does not grip."""
    m, x = ALL_REACH.search(l), re.search(r" \(x (-?[\d.]+), y -?[\d.]+\)", l)
    v = sorted(re.findall(r"\d\.\d\d", m[1])) if m else []
    if not m or not x or float(x[1]) > float(v[0]):              # fingers down gets to 0.26 only and the wheel is at 0.57: "both hands" without a way is said there too (_clear leaves the ways out)
        return l
    return l[:m.start()] + f": within reach of both hands (the arm's joints alone, nothing in the way counted: a grip point gets to x {v[0]} .. {v[-1]} there, by how the hand points)." + l[m.end():]


def _farthest(ls) -> list:
    """What the reach lines count is said at the first of them."""
    seen, out = False, []
    far = any(l.startswith("- The place ") and " does not get there: out of the arm's reach" in l for l in ls)
    for l in ls:
        if far and l.startswith("- From where the robot stands the middle of "):
            l = re.sub(r"within reach of ", "within reach, empty and at its best turn, of ", l, count=1)
        if FARTHEST.search(l):
            l, seen = FARTHEST.sub("Farthest x there, counted the same: ", l) if seen else l, True
        out.append(l)
    return out


ROOM = "the room's bench, wall or shelf"


def _named(ls) -> list:
    """The room's own shapes by their long name once, then "the room" (up to 11 times 31 characters in one text)."""
    out, seen, short = [], False, "bench or wall" if os.environ.get("HOST2_COLD_READ", "0") == "1" else "the room"      # "the room" beside a bottle read as another thing (14 of 36 messages)
    for l in ls:
        i = l.find(ROOM)
        if i >= 0 and not seen:
            seen, l = True, l[:i + len(ROOM)] + l[i + len(ROOM):].replace(ROOM, short)
        elif i >= 0:
            l = l.replace(ROOM, short)
        out.append(l)
    return out


def _once(l: str) -> str:
    """Neighbours in one list that carry the same name: "from x 0.33 z 0.900 (the room), from x 0.39 z 0.925 (the room)" -> "from x 0.33 z 0.900, from x 0.39 z 0.925 (the room)"."""
    if not l.startswith("- Between the robot and"):
        return l
    while (t := re.sub(r"(from x -?[\d.]+ z -?[\d.]+) \(([^()]*)\)(, from x -?[\d.]+ z -?[\d.]+(?:, from x -?[\d.]+ z -?[\d.]+)*) \(\2\)", r"\1\3 (\2)", l)) != l:
        l = t
    if re.search(r"from x -?[\d.]+ z -?[\d.]+(?=,)", l) and os.environ.get("HOST2_COLD_READ", "0") == "1":      # "from x 0.36 z 0.955, from x 0.38 z 0.915 (esco_efa5uduvw)": what stands at 0.36?
        l = l.replace("heights of what lies there up to its top)", "heights of what lies there up to its top; a name in brackets also for the unnamed heights before it)", 1)
    return l


# ------------------------------------------------------------------------------------------------- per class
PLACE = re.compile(r"^- The place (\S+): (\S+?)'s base centre belongs at (" + P3 + r"), (within [\d.]+ mm sideways and [\d.]+ mm in height, tilted less than [\d.]+ deg|as the stage's clip takes it \(its rule below\)|tilted less than [\d.]+ deg)\.(.*)$")
BUT = " But there, held as now: "
ABOVE = re.compile(r" With its base centre (\d+) mm above that point the hand stands clear (?:at (yaw_deg -?\d+(?:\.\d)?, pitch_deg -?\d+(?:\.\d)?, roll_deg -?\d+(?:\.\d)?)|as it is turned now): that hand's xyz is then (" + P3 + r")")
HAND = re.compile(r"the (left|right) hand to xyz (" + P3 + r"), (turned as now|yaw_deg -?\d+(?:\.\d)?, pitch_deg -?\d+(?:\.\d)?, roll_deg -?\d+(?:\.\d)?)")


def _place(ls, now, hands):
    """The place of a held thing said for the HAND that holds it (its xyz and turn), the thing's own base centre after it; also when no hand stands clear there.  Before, the thing's
    base centre stood first in every text and the hand's xyz in another line, or in none: run3's hands went to the base centre in 42 of 217 first turns."""
    i = next((k for k, l in enumerate(ls) if PLACE.match(l)), None)
    m0 = next((m for l in ls if (m := re.search(r"Its base centre is \[" + ", ".join([N] * 3) + r"\] from that hand's xyz ", l))), None)
    h = next((x for x in ("left", "right") if (hands.get(x) or {}).get("holding")), None)
    if i is None or not m0 or not h:
        return ls
    p = PLACE.match(ls[i])
    P = [float(c) for c in p.group(4, 5, 6)]
    off, q0, at, turn, where, rest, k = [float(c) for c in m0.groups()], _q(hands[h]), None, "turned as now", "", "", None
    for n, l in enumerate(ls):
        if m := re.match(r"- With the (left|right) hand turned as now it is there when that hand's xyz is (" + P3 + r")\.(.*)$", l):
            k, h, at, rest = n, m[1], m[2], m[6]
            break
        if m := re.match(r"- It stands upright with the (left|right) hand at (yaw_deg -?\d+(?:\.\d)?, pitch_deg -?\d+(?:\.\d)?, roll_deg -?\d+(?:\.\d)?); turned so, its base centre is (.*?),? when that hand's xyz is (" + P3 + r")\.(.*)$", l):
            k, h, turn, at, rest = n, m[1], m[2], m[4], m[8]
            where = "" if m[3] == "there" else re.sub(r"than that point|of that point", lambda v: v[0].replace("that point", "that"), m[3])
            break
        if l.startswith("- Its base centre at exactly that point, upright in the "):
            up, tilt = now.get("upright_at"), float(now.get("tilt") or 0.0)
            if not q0 or not (up or tilt < 3.0):
                return ls
            lean = bool(up) and tilt >= 3.0
            o = _turned(q0, HW.quat(HW.rot_ypr(*[float(a) for a in up])), off) if lean else off
            k, at, rest = n, xyz([a - b for a, b in zip(P, o)]), BUT + l.split(" hand as it is held now: ", 1)[-1]
            turn = "yaw_deg {}, pitch_deg {}, roll_deg {}".format(*[round(float(a)) for a in up]) if lean else turn
            break
    if at is None:
        return ls
    if rest.startswith(BUT) and not rest.startswith(BUT + "the hand stands clear"):           # held so it does not get there: its xyz is no place to go to
        ls[i] = f"- The place {p[1]}: {p[2]}'s base centre belongs at {p[3]}, {p[7]}.{p[8]}{TP.fact(h, at, turn, rest)} Held as now the {h} hand does not get there: {rest[len(BUT):]}"      # TP: 12-24 (HOST2_HAND_THERE)
        ls.pop(k)
        return ls
    ls[i] = (f"- The place {p[1]} takes the {h} hand to xyz {at}, {turn}: {p[2]} then stands upright in it, its base centre " +
             (f"at {p[3]}, where it belongs" if not where else f"{where}; it belongs at {p[3]}") + f", {p[7]}.{p[8]}{rest}")
    ls.pop(k)
    return ls


def _cap(ls, now, hands):
    """A loose cap in a hand: the hand's xyz with the cap on its seat (the text gives the seat, the rim's place; 17 of 18 first moves took that height for the hand's)."""
    h, w, t = now.get("hand"), now.get("to_seat"), float(now.get("tilt") or 0.0)
    g = (hands.get(h) or {}).get("xyz")
    i = next((k for k, l in enumerate(ls) if l.startswith("- The cap is held in the ")), None)
    if not (now.get("closing") and h and w and g) or i is None or t >= 20.0 or any("stands on the thread start" in l for l in ls):
        return ls
    ls[i] += f" With the {h} hand at xyz {xyz([a + float(b) for a, b in zip(g, w)])}, turned as now, the cap is on its seat, all the way down; the thread begins about 5 mm higher."
    return ls


def _pour(ls, now, hands):
    """Which turn tilts it further, and at which tilt it runs (the reading of turn 0 has both)."""
    b = next((m for l in ls if (m := re.search(r"the centre of its base is at " + P3 + r", its top at " + P3, l))), None)
    i = next((k for k, l in enumerate(ls) if l.startswith("- Its mouth:")), None)
    if i is None or (now.get("pf") or {}).get("facts"):
        return ls
    more, t, s = now.get("more") or {}, float(now.get("tilt") or 0.0), ""
    if more.get("runs_deg") is not None and more.get("done_deg") is not None:
        r, e = float(more["runs_deg"]), float(more["done_deg"])
        s = f" It is tilted {t:.0f} deg now; " + (f"liquid starts to leave it at a tilt of {r:.0f} deg, " if r < e - 0.5 else "") + f"what is asked has left it at {max(r, e):.0f} deg."
    if b and t >= 5.0:
        g = [float(c) for c in b.groups()]
        d = [g[3 + j] - g[j] for j in range(3)]
        h = math.hypot(d[0], d[1])
        if h > 1e-4:
            s += f" A positive angle_deg about {_axis([-d[1] / h, d[0] / h, 0.0])} tilts it further the way it leans, a negative one sets it upright."
    elif b or t < 5.0:
        s += " A turn about the vertical does not tilt it; a positive angle_deg about [0, 1, 0] tilts its top ahead, about [1, 0, 0] to the right, a negative one the other way."
    ls[i] += s
    return ls


VALUE = re.compile(r"(pinch|power|tip|nip) open (\d+(?: to \d+)?) mm \(value (-?[\d.]+(?: to -?[\d.]+)?)\)")
WAY = re.compile(r"(pinch|power|tip|nip) open (\d+)(?: to (\d+))? mm")


ONE = re.compile(r"shape (\w+) at (value -?[\d.]+(?: to -?[\d.]+)? \([^)]*? mm open\)(?: or value -?[\d.]+(?: to -?[\d.]+)? \([^)]*? mm open\))*)")
VAL_MM = re.compile(r"value (-?[\d.]+)(?: to (-?[\d.]+))? \((\d+)(?: to (\d+))? mm open\)")


BAR_AIR_MM = 20.0          # HOST2_OPEN_ONE: a bar closed from so little more than its width goes along (a pinch on 16 mm bars of run5 and run6: from 40 to 60 mm 347 of 384, from 61 to 130 mm 30 of 59)


def _looked_at(shape, runs, most, bar=None) -> float:
    """The opening to name for a shape clear in the runs [(lo, hi)] (mm): one at which the look asked (bodies.HandBody.TRIED_MM of the body whose hand opens so far).  On a bar `bar` mm wide the narrowest that leaves
    BAR_AIR_MM beside it, none: the widest there is; else (a wheel) the nearest to the middle of the first run, the wider of two.  With HOST2_OPEN_GAPS=0 a run may have touching ones in it: its end."""
    from rua.host2 import bodies as B
    tried = next((t[shape] for c in vars(B).values() if isinstance(c, type) and (t := vars(c).get("TRIED_MM")) and shape in t and abs(t[shape][-1] - most) <= 2.0), ())
    of = lambda R: [float(m) for m in tried if any(lo - 1.0 <= m <= hi + 1.0 for lo, hi in R)] if os.environ.get("HOST2_OPEN_GAPS", "0") == "1" else []      # noqa: E731
    if bar is not None and (v := of(runs)):
        return next((m for m in v if m >= bar + BAR_AIR_MM), v[-1])
    lo, hi = runs[0]
    return min(v, key=lambda m: (abs(m - 0.5 * (lo + hi)), -m)) if (v := of(runs[:1])) else hi


def _one_value(w: str, bar=None) -> str:
    """HOST2_OPEN_ONE=1 (default 0; with HOST2_MOVE_OPEN=1; the DRIVER reads it): a handle's or wheel's opening as ONE value, as move() takes it and as a pick's hold has it: "shape pinch at value
    -0.37 to -0.13 (40 to 55 mm open)" -> "shape pinch, value -0.37 (40 mm open; clear from 40 to 55 mm)": one of the openings the look found clear.  run6, rounds 1 and 2: of the first moves that named an
    opening, those told one value (picks) named another in 0 of 15, those told a range (doors, wheels) in 10 of 32 (1, -1, 0.2, 0.0), and all 10 ended inside the handle."""
    def one(m) -> str:
        V = VAL_MM.findall(m[2])
        if len(V) == 1 and not V[0][1]:
            return f"shape {m[1]}, {m[2]}"
        runs = [(float(a), float(b or a)) for _v, _u, a, b in V]
        hi, u = max((float(b or a), float(u or v)) for v, u, a, b in V)      # (the widest: there the two decimals of the value weigh least)
        most = 2.0 * hi / (u + 1.0) if u > -0.99 else hi
        mm = _looked_at(m[1], runs, most, bar)
        clear = " and ".join(f"at {a:.0f}" if a == b else f"from {a:.0f} to {b:.0f}" for a, b in runs)
        return f"shape {m[1]}, value {2.0 * mm / most - 1.0:.2f} ({mm:.0f} mm open; clear {clear} mm)"
    return ONE.sub(one, w)


def _bar(ls) -> float | None:
    """How wide the grip of the part is across its long side (mm), as the facts give its box: "- Its grip: a box of 200 x 16 x 16 mm"."""
    m = next((m for x in ls if (m := re.match(r"- Its grip: a box of ([\d.]+) x ([\d.]+) x ([\d.]+) mm", x))), None)
    return sorted(float(c) for c in m.groups())[1] if m else None


def _each(ways, hands) -> str:
    """Of empty hands that are not all wide open: with which of the ways each stands clear as open as it is."""
    out = []
    for h, v in hands.items():
        sh, mm = {"open": "power"}.get(v.get("shape"), v.get("shape")), v.get("opening_mm")
        if v.get("holding") or not mm or sh not in ("power", "pinch"):
            continue
        mine = [w for w in ways if not re.search(r"\((left|right) hand\)", w.split(":")[0]) or f"({h} hand)" in w.split(":")[0]]
        ok = [w for w in mine if any(s == sh and float(a) - 2 <= float(mm) <= float(b or a) + 2 for s, a, b in WAY.findall(w))]
        what = f"the {h} hand is now ({sh}, {float(mm):.0f} mm) it stands clear "
        if len(ok) < len(ways) or not mine:
            out.append(what + ("only with " + "; ".join(re.sub(r" \((?:left or right|left|right) hand\)", "", w.split(":")[0]) for w in ok) if ok else "in none of these ways"))
        else:
            out.append(what + "in all of these ways")
    return "".join(f" As open as {o}." for o in out)


def _own_middle(ls) -> list:
    """HOST2_COLD_READ: a handle that turns about its own middle (the reactor's vent: a bar of 40 x 10 x 10 mm) was told in the words of a door: "The leaf's outer side looks along [1, 0, 0]"
    where its grip "faces [-1, 0, 0]", the leaf the same box as the grip, its place at the asked opening and the reach there the same as now, each said twice.  22 steps of lab 5; run4 opened it from
    far in 2 to 5 of about 20 tries at most of them."""
    c = next((m[1] for x in ls if (m := re.match(r"- Its grip: a box of [^\[]*centred at (\[[^\]]*\])", x))), None)
    k = next((k for k, x in enumerate(ls) if c and (x == f"- At the asked opening the grip is at {c}." or x.startswith(f"- At the asked opening the grip is at {c};"))), None)
    if k is None or not any(re.match(r"- The \S+ of \S+: a hinged part, .*through the hinge point ", x) for x in ls):
        return ls
    out = []
    for i, x in enumerate(ls):
        if i == k:
            out.append(f"- It turns about its own middle: the grip's middle stays at {c}, its two ends go round it.")
        elif x.startswith("- The leaf: ") or re.match(r"- From where the robot stands its grip at the asked opening is ", x):
            continue                                                  # (the same box, the same place)
        elif x.startswith("- The leaf's outer side looks along "):
            continue                                                  # (a bar has no outer side)
        else:
            out.append(re.sub(r"\bthe leaf\b(?! beside)", "the handle", x))
    return out


def _clear(ls, hands):
    """The ways in which a hand stands clear round a grip: first the opening, since a hand as open as now goes into the thing."""
    k = next((k for k, l in enumerate(ls) if re.search(r"^- With its grip point at .* a hand touches nothing else there when it is turned so: ", l)), None)
    if k is None:
        return ls
    m = re.match(r"- With its grip point at (.*?) a hand touches nothing else there when it is turned so: (.*?)(\.? Turned so it does touch something.*)?$", ls[k])
    if not m:
        return ls
    ways, op = [w.strip() for w in m[2].rstrip(".").split(";")], [float(v["opening_mm"]) for v in hands.values() if v.get("opening_mm") and not v.get("holding")]
    if os.environ.get("HOST2_COLD_READ", "0") == "1":                # with no way that touches, "(tried: .. power open 60 to 177 mm)" hangs on the last way and was read as that way's own opening:
        ways[-1] = re.sub(r"\s*\(tried: [^)]*\)$", "", ways[-1])     # "as open as now (177 mm) .. clear only with .. fingers down, palm forward", told as clear up to 126 and 90 mm (the vent handle: 3 of 3 of the rehearsal)
    s, said = "", [VALUE.sub(lambda v: f"shape {v[1]} at value {v[3]} ({v[2]} mm open)", w) for w in ways]
    if os.environ.get("HOST2_OPEN_ONE", "0") == "1" and os.environ.get("HOST2_MOVE_OPEN", "0") == "1":      # 12-24 an earlier check
        said = [_one_value(w, _bar(ls)) for w in said]
    own = os.environ.get("HOST2_START_OPENING", "0") not in ("", "0") and any(v.get("shape") not in (None, "open") for v in hands.values() if v.get("opening_mm") and not v.get("holding"))
    if own:                                                        # the hands begin with a shape and an opening each (labtask/openstart.py)
        s = _each(ways, hands)
    elif op and max(op) - min(op) <= 3.0:
        ok = [w for w in ways if any(sh in ("power", "pinch") and float(a) - 2 <= op[0] <= float(b or a) + 2 for sh, a, b in WAY.findall(w))]
        now = f"As open as {'both hands are' if len(op) > 1 else 'the free hand is'} now ({op[0]:.0f} mm)"
        if not ok:
            s = f" {now} a hand stands clear in none of these ways."
        elif len(ok) < len(ways):
            s = f" {now} a hand stands clear only with " + "; ".join(w.split(":")[0].replace(" (left or right hand)", "") for w in ok) + "."
    t = re.search(r"\(tried: ([^)]*)\)", m[3] or "")                 # the ways that touch are not named: run3's model took the last named one, "palm left", for the clear one (5 of 5 wheels)
    l = f"- With its grip point at {m[1]} a hand stands clear so: " + "; ".join(said) + "." + s + (f" No other way tried stands clear ({t[1]})." if t else f" Tried: {tail[1]}." if (tail := re.search(r"\(tried: ([^)]*)\)\.?$", m[2])) and os.environ.get("HOST2_COLD_READ", "0") == "1" else (m[3] or "").lstrip("."))
    if os.environ.get("HOST2_COLD_READ", "0") == "1":                # (the 29): a pinch "55 mm open" stands clear round a wheel told as 60 mm across
        l += " A hand that is up to 4 mm inside a thing counts as clear."
    ls.pop(k)
    i = next((k for k, x in enumerate(ls) if x.startswith(("- Its grip:", "- It stands at ", "- The handwheel", "- The adjusting knob"))), 0)
    ls.insert(i + 1, l)
    ls = _round(ls, i + 2)
    for k, x in enumerate(ls):                                     # with the clear ways told, the ways the joints alone allow are no second list of ways
        if "stands its grip at the asked" not in x and " at the asked opening is " not in x:
            ls[k] = re.sub(r"within reach of the left hand \([^)]*\) and of the right hand \([^)]*\)", "within reach of the left hand and of the right hand", x)
    return ls


WHEEL_HOLDS = "With the hand closed round the wheel in one of these ways, "      # rua/skills/valve/holds.py
HELD_SO = re.compile(r"- The grip held so, the arm's joints with column and waist go round with the leaf from here \(nothing in the way counted; (\d+) deg asked\): (.*)\.$")
HELD_ANY = re.compile(r"- The grip held so, the arm's joints with column and waist go round with the leaf from here \((?P<how>nothing in the way counted|(?:as a move\(\) straight from here leaves trunk and elbow; )?the room not counted); (?P<deg>\d+) deg asked\): (?P<ways>.*)\.$")


def _no_finger(rows, ls):
    """HOST2_HOLD_ENDS says of a way "the fingers on the leaf, not on the grip"; the next line named the same way among those "with the hand closed round the grip", with its degrees and no word of it.
    rows: [(deg, "left hand, fingers forward, palm left: 64 deg")] -> the same, those ways marked, with the shape they are closed in (another shape of the same way may end on the grip)."""
    e = next((l for l in ls if l.startswith("- When the hand closes there: ")), "")
    bad = re.findall(r"(fingers [\w-]+, palm [\w-]+) \((\w+)\)(?: of the (left|right) hand)?: the thumb ends on ", e)
    out = []
    for d, t in rows:
        s = [shape for way, shape, h in bad if f" hand, {way}: " in t and (not h or t.startswith(h))]
        out.append((d, t + (f" (no finger on the grip in {' and '.join(s)})" if s else "")))
    return out


def _held_first(ls, at):
    """HOST2_HELD_FIRST=1 (default 0; the DRIVER reads it): _round for the line as HOST2_TURN_LED and HOST2_HELD_ASKED write it ("the room not counted" in the place of "nothing in the way
    counted"), which HELD_SO does not know: in run5 and run6 the furthest hold stood first in none of 1022 door steps.  Where two holds were told 20 deg or more apart, the policy took one of the furthest in
    107 of 109 first turns when the first way named was one, in 28 of 137 when it was not.  With it what the digits end on (HOST2_HOLD_ENDS) comes right behind the ways."""
    k = next((k for k, l in enumerate(ls) if HELD_ANY.match(l)), None)
    if k is not None:
        m, rows = HELD_ANY.match(ls[k]), []
        for way, hold in re.findall(r"(fingers [\w-]+, palm [\w-]+): ((?:(?!; fingers ).)*)", m["ways"]):
            for d, _n, h, w in re.findall(r"(?:(\d+) deg|(none)) in the (left|right) hand(?: \(((?:the robot's|up to) [^()]*)\))?", hold):
                rows.append((int(d or -1), f"{h} hand, {way}: " + (f"{d} deg" if d else "none") + (f" ({w})" if w else "")))
        if rows:
            rows = _no_finger(rows, ls)
            ls.pop(k)
            ls.insert(at if k >= at else at - 1, f"- With the hand closed round the grip (value -1) in one of these ways, how far the arm's joints with column and waist go round with the leaf from here, of the "
                      f"{m['deg']} deg asked ({m['how']}): " + "; ".join(t for _d, t in sorted(rows, key=lambda r: -r[0])) + ".")
    k = next((k for k, l in enumerate(ls) if l.startswith("- When the hand closes there: ")), None)
    if k is not None:
        ls.insert(at if k >= at else at - 1, ls.pop(k))
    return ls


def _round(ls, at):
    """How far round each hold goes with the leaf, right behind the ways to hold it and the furthest first.  an earlier check, it_0008, four doors, five answers each: the first grip took a way that goes furthest
    19 of 20 times so, 13 of 20 with the line seven to nine lines further down.  And an earlier check, it_0009, two doors, eight answers each: begun with "Held so, how far .." right behind "stands clear so: shape
    pinch at value -0.37 to -0.13" the policy took that value for the hold and closed the hand in 4 of 16 first programs; with "With the hand closed round the grip (value -1) .." in 16 of 16."""
    k = next((k for k, l in enumerate(ls) if l.startswith("- " + WHEEL_HOLDS)), None)
    if k is not None:                                              # a cylinder's wheel says it in a line of its own (HOST2_WHEEL_HOLDS)
        ls.insert(at if k >= at else at - 1, ls.pop(k))
        return ls
    if os.environ.get("HOST2_HELD_FIRST", "0") == "1":
        return _held_first(ls, at)
    k = next((k for k, l in enumerate(ls) if HELD_SO.match(l)), None)
    if k is None:
        return ls
    m, rows = HELD_SO.match(ls[k]), []
    for way, hold in re.findall(r"(fingers [\w-]+, palm [\w-]+): ((?:(?!; fingers ).)*)", m[2]):
        found = re.findall(r"(?:(\d+) deg|(none)) in the (left|right) hand(?: \((the robot's [^()]*)\))?", hold)
        rows += [(int(d or -1), f"{h} hand, {way}: " + (f"{d} deg" if d else "none" + (f" ({w})" if w else ""))) for d, _n, h, w in found]
    if not rows:
        return ls
    ls.pop(k)
    ls.insert(at if k >= at else at - 1, f"- With the hand closed round the grip (value -1) in one of these ways, how far the arm's joints with column and waist go round with the leaf from here, of the {m[1]} deg asked (nothing in the way counted): "
              + "; ".join(t for _d, t in sorted(rows, key=lambda r: -r[0])) + ".")
    return ls


def _end_once(ls):
    """HOST2_DOOR_END_ONCE=1 (default 0; the DRIVER reads it): "From where the robot stands its grip at the asked opening is .. within reach of both hands" goes where the line of the holds says how far
    each hand goes round with the leaf.  The place stands as xyz in "At the asked opening the grip is at [..]".  The reach is that of the joints at their best yaw, not of a hand that holds the grip: in 62 of the 164
    door texts of run6 with both lines it had a hand and a way "within reach" at the end that the other line lets go 5 deg or more short of it (the FT-IR's lid: 74 of 90)."""
    if os.environ.get("HOST2_DOOR_END_ONCE", "0") != "1":
        return ls
    held = next((l for l in ls if l.startswith(("- The grip held so, ", "- With the hand closed round the grip (value -1) in one of these ways, "))), "")
    if not re.search(r": \d+ deg", held) or not any(l.startswith("- At the asked opening the grip is at [") for l in ls):
        return ls
    return [l for l in ls if not l.startswith("- From where the robot stands its grip at the asked opening is ")]


def _leaf(ls, mark):
    """A hinged part: what the [target] line of the same message says is not said in the facts too; that hands and body all stand on the outer side of a shut leaf says nothing."""
    out = []
    for l in ls:
        if l.startswith("- The leaf's outer side looks along "):
            if l.endswith("Now on its outer side: the left hand, the right hand and the robot's body."):
                continue
            if re.search(r"(?:on|in front of) its (?:outer|inner) side now: ", mark):
                l = re.sub(r" Now on its (?:outer|inner) side: [^.]*\.$", "", l) if "the robot's body" not in l else l
        elif ", from here moving along " in mark:
            l = re.sub(r"^- Toward the asked value the grip starts to move along " + P3 + r" and arrives moving along ", "- At the asked value the grip arrives moving along ", l)
        out.append(l)
    return out


def _pick(ls):
    for i, l in enumerate(ls):
        if "how low an open hand's grip point gets there before the hand itself touches the surface it stands on" in l:
            ls[i] = l.replace(" or, palm down, its top:", " or, palm down, its top (walls and things beside it not counted):", 1)
    return ls


def _tool(ls, now, hands):
    """A tool that is in a hand: heights over a rim said for that hand, not for the point where a hand is planned to hold it."""
    i = next((k for k, l in enumerate(ls) if re.match(r"- Where the (left|right) hand is, holding ", l)), None)
    if i is not None:                                             # HOST2_HAND_PLACES: every place of that hand in one line: before the places of the tool's end
        j = next((k for k, l in enumerate(ls) if re.match(r"- (draw|release): ", l)), i)
        ls.insert(min(i, j), ls.pop(i))
        return ls
    h = now.get("hand")
    g = hands.get(h) or {}
    t = float((now.get("lean") or {}).get("deg") or 0.0)
    if not h or not now.get("at") or not g.get("xyz") or t >= 8.0:
        return ls
    up, off = float(g["xyz"][2]) - float(now["at"][2]), [float(a) - float(b) for a, b in zip(g["xyz"], now["at"])]
    for i, l in enumerate(ls):
        m = re.match(r"- (draw|release): the tip's end in (\S+), (.*?that is z ([\d.]+) to ([\d.]+), within [\d.]+ mm of its axis at x (-?[\d.]+), y (-?[\d.]+);)(.*)$", l)
        if m:
            c = [float(m[6]), float(m[7]), 0.5 * (float(m[4]) + float(m[5]))]
            ls[i] = f"- {m[1]}: with the {h} hand at xyz {xyz([a + b for a, b in zip(c, off)])}, turned as now, the tip's end is in the middle of its place in {m[2]}: {m[3]}{m[8]}"
    for i, l in enumerate(ls):
        m = re.search(r"Its rim is at z ([\d.]+) \(an upright tool's end is over it while the held place is above z [\d.]+\)", l)
        if m:
            ls[i] = l.replace(m[0], f"Its rim is at z {m[1]} (the upright tool's end is over it while the {h} hand is above z {float(m[1]) + up:.3f}, as it holds it now)", 1)
    return ls


# what stands round the thing comes last, in this order
LAST = ("- Free space ", "- The way in from the front", "- The other straight ways", "- Between the robot and", "- Standing round ")
BACK = re.compile(r"^- (?:Both hands|The (?:left|right) hand) (?:are|is) in front of that\b")
PART = re.compile(r"^- [\w ]+ of [\w:]+: at -?[\d.]+ (mm|deg) now \(fully open")


def _order(ls):
    def rank(l):
        r = next((k for k, s in enumerate(LAST) if l.startswith(s)), None)
        return 1 + r if r is not None else 9 if PART.match(l) else 0
    groups = []
    for l in ls:                                                  # "- Both hands are in front of that .." points at the line before it: they stay together
        if BACK.match(l) and groups:
            w = re.match(r"- Between the robot and (.+?) \(along y ", groups[-1][0])
            groups[-1].append(re.sub(r" (?:are|is) in front of that and lower now", lambda m: m[0].replace("that", f"what lies there, before {w[1]},"), l, count=1) if w else l)
        else:
            groups.append([l])
    return [l for g in sorted(groups, key=lambda g: rank(g[0])) for l in g]                # stable: the rest keeps its order


def _no_empty_ways(ls, hands):
    """HOST2_POUR_NO_WAYS=1 (found by an earlier check): in a pour the turns in the bracket behind "within reach of the right hand (fingers forward-right, palm left-forward; ..)" are those of an EMPTY hand, by its
    joints alone; a hand that holds the open vessel and takes them tips it on the way.  First moves of a pour by these very words: the vessel leaned by 15 deg or more in 19 of 51 (run5 14 of 38, run6 5 of 13), in
    pours without the bracket in 12 of 117.  The brackets go, "within reach of" stays."""
    if os.environ.get("HOST2_POUR_NO_WAYS", "0") != "1" or not any(h.get("holding") for h in (hands or {}).values()):
        return ls
    out = []
    for l in ls:
        i = l.find("within reach")
        out.append(l if i < 0 else l[:i] + re.sub(r"(of the (?:left|right) hand) \([^)]*\)", r"\1", l[i:]))
    return out


def arrange(facts: str, now, hands, cls=None, mark="") -> str:
    """facts: the step's facts as they were written ("- ..." a line); now: the reading of turn 0 behind the [target] line; hands: {side: {xyz, ypr or quat_xyzw, opening_mm, holding}}."""
    try:
        ls, now = [l for l in facts.split("\n") if l.strip()], now if isinstance(now, dict) else {}
        head = [l for l in ls if not l.startswith("- ")]
        body = [l for l in ls if l.startswith("- ")]
        if len(head) + len(body) != len(ls):
            return facts
        kind = now.get("kind")
        if kind == "place":
            body = _place(body, now, hands)
        elif kind == "pour":
            body = _pour(body, now, hands)
        elif kind == "tool":
            body = _tool(body, now, hands)
        elif kind == "pick":
            body = _pick(body)
        elif now.get("closing") is not None and "stands on the thread start once" not in mark:
            body = _cap(body, now, hands)
        body = _clear(body, hands)
        if kind == "pour":
            body = _no_empty_ways(body, hands)
        if os.environ.get("HOST2_COLD_READ", "0") == "1":
            body = _own_middle(body)
        if "door" in mark or "its grip centred at" in mark:
            body = _end_once(_leaf(body, mark))
        k = next((k for k, l in enumerate(body) if l.startswith("- Where the digits meet the")), None)      # a cap: where a hand closes on it comes right after the cap itself
        if k is not None:
            i = next((i for i, l in enumerate(body) if l.startswith("- Its cap:")), None)
            if i is not None and i < k:
                body.insert(i + 1, body.pop(k))
        from rua.skills import _cold as CR
        return "\n".join(head + [CR.one_height(_once(l)) for l in _named(_farthest([PL.first_the_bracket(_no_xy(_forward(_reach(_short(l))))) for l in _order(body)]))])
    except Exception:  # noqa: BLE001 - the text as it was
        return facts


def target(text: str, facts: str, now) -> str:
    """The [target] line of turn 0: for a place also the hand's xyz (its turn) that the facts give; for a pour whose first and last liquid leave together, one tilt."""
    if not text or not isinstance(now, dict):
        return text
    if "through the hinge point [" in facts:                      # HOST2_BASE_KEEP's line of every turn: at the start the facts give that point
        text = re.sub(r"; its hinge line goes through \[[^\]]*\]", "", text)
    if now.get("kind") == "place":
        m = next((m for l in facts.split("\n") if l.startswith("- The place ") and " takes the " in l and (m := HAND.search(l))), None)
        if m and "once the " not in text:
            text += f"; it is not in its place now: it stands there once the {m[1]} hand is at {m[2]}, {m[6]}"
        b = next((m for l in facts.split("\n") if l.startswith("- The place ") and (m := re.search(r" Held as now the (left|right) hand does not get there: (.*?)\.(?: |$)", l))), None)
        if b and "does not get there" not in text:
            text = re.sub(r"; it is not in its place now: it stands there.*$|; from its base centre to the place: \[[^\]]*\]", "", text) + f"{TP.of_facts(b.string)}; it is not in its place now, and held as now the {b[1]} hand does not get there: {b[2]}"
            up = next((m for l in facts.split("\n") if (m := ABOVE.search(l))), None)
            if up:
                nw = ""
                if os.environ.get("HOST2_SAY_ALL", "0") == "1" and up.string[up.end():].startswith(" (no way to it was found"):
                    from rua.skills import _say_all as SA                                    # the driver's own form of the line (HOST2_PLACE_HAND_AT=0) says it too
                    nw = SA.NO_WAY
                if os.environ.get("HOST2_ABOVE_NOT_PLACE", "0") in ("1", "2"):               # (default 0: the words as before): the point above is not the place to let go
                    from rua.skills import _above_not_place as AN

                    text += AN.words(up[1], b[1], up[3], up[2] or "turned as now", nw)
                else:
                    text += f"; it stands clear with the base centre {up[1]} mm higher: once the {b[1]} hand is at {up[3]}, " + (up[2] or "turned as now") + nw
        return text
    if now.get("kind") == "pour":
        k = now.get("more") or {}
        if k and float(k.get("runs_deg") or 0.0) >= float(k.get("done_deg") or 0.0):
            text = re.sub(r"start to leave at a tilt of [\d.]+ deg, (.*?) has left at [\d.]+ deg", lambda m: f"leave together at a tilt of {float(k['runs_deg']):.0f} deg", text)
    return text


# ------------------------------------------------------------------------------------------------- the driver's side
def mode() -> int:
    """RUA_FIRST_TEXT, read by the DRIVER: 0 = the first message as it was; 1 = it ends with the [target] line of turn 0; 2 = that, and the facts in order."""
    v = os.environ.get("RUA_FIRST_TEXT") or "0"
    return int(v) if v in ("1", "2") else 0


def hands_of(state_text: str) -> dict:
    """{side: {shape, xyz, ypr, opening_mm, holding}} as the start's [state] lines print them."""
    H = {}
    for m in re.finditer(r"(?:^|\] )(left|right) hand \[([^\]]+)\], .*?\(ypr \[([^\]]+)\]\)([^\n]*)", state_text, re.M):
        o, h = re.search(r"opening (\d+) mm", m[4]), re.search(r"holding (\S+)", m[4])
        g = h and h[1].rstrip(",;")
        w = re.search(r"\bshape (\w+)", m[4])
        H[m[1]] = {"shape": w[1] if w else None, "xyz": [float(x) for x in m[2].split(",")], "ypr": [float(x) for x in m[3].split(",")], "opening_mm": float(o[1]) if o else None, "holding": None if g == "nothing" else g}
    return H


STANDS = re.compile(r"^- The robot stands at u_m (-?[\d.]+), v_m (-?[\d.]+) of the station: ")


def _stands_said(l: str, state: str) -> bool:
    """The robot's u_m and v_m stand in the [state] line of the same message (what they mean is in the manual's base line)."""
    m, st = STANDS.match(l), re.search(r"\bu_m (-?[\d.]+), v_m (-?[\d.]+)", state)
    return bool(m and st) and all(abs(float(x) - float(y)) < 0.0075 for x, y in zip(m.groups(), st.groups()))


OR_VALUE = re.compile(r"( mm open\)) or (\d+(?: to \d+)?) mm \(value (-?[\d.]+(?: to -?[\d.]+)?)\)")
WAY_SHAPE = re.compile(r"(roll_deg -?\d+): (shape \w+, value )")


def opening_words(text: str) -> str:
    """HOST2_MOVE_OPEN=1: an opening the facts name is said in the words move() takes it by: "pinch open 65 to 70 mm (value 0.03 to 0.11)" -> "shape pinch, value 0.03 to 0.11 (65 to 70 mm open)".
    run5's last policy, 35 picks told such an opening: brought by 0 of 560 first answers while move() could not take it, by 61 of 100 with the words of before, by 76 of 100 with these."""
    if os.environ.get("HOST2_MOVE_OPEN", "0") != "1":
        return text
    text, n = VALUE.sub(lambda v: f"shape {v[1]}, value {v[3]} ({v[2]} mm open)", text), 1
    while n:                                                                  # ".. or 100 to 126 mm (value 0.59 to 1.00)": the further ranges of the same shape
        text, n = OR_VALUE.subn(r"\1 or value \3 (\2 mm open)", text)
    return WAY_SHAPE.sub(r"\1, \2", text)                                     # a comma, not a colon, between the angles and the shape: they are one call's words (it_0021, same prompts: 79 against 59 of 100 bring the opening, tips 44 against 35)


def message(head, mark: str, now, how=None) -> list:
    """head (step_session.header(): the step, the facts, the start, the cameras) with what turn 0 was measured at: mark = the "[target] ..." line, now = the reading behind it."""
    how = mode() if how is None else how
    out = list(head)
    k = next((i for i, p in enumerate(out) if isinstance(p, str) and p.startswith("== THE START")), None)
    f = next((i for i, p in enumerate(out) if isinstance(p, str) and p.startswith("== FACTS")), None)
    if not how or k is None:
        return out
    if how >= 2 and f is not None:
        out[f] = arrange(out[f], now, hands_of(out[k]), mark=mark)
        out[f] = "\n".join(l for l in out[f].split("\n") if not _stands_said(l, out[k]))
        if mark.startswith("[target] "):
            mark, nl, own = mark.partition("\n[opening] ")           # that line stays as it is
            mark = "[target] " + target(mark[len("[target] "):], out[f], now) + nl + own
    if mark:
        out[k] = out[k].rstrip("\n") + "\n" + mark
        if f is not None and "stands on the thread start" in mark:           # HOST2_CAP_START_AT's line in the facts: the [target] line of the same message says it
            out[f] = "\n".join(l for l in out[f].split("\n") if not l.startswith("- The cap is not on the thread now: "))
    if f is not None:
        out[f] = opening_words(out[f])
    return out
