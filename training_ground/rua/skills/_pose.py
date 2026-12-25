"""HOST2_HAND_POSE=1 (default 0): where something has to be gripped, pushed or turned the [target] line ends with ONE full pose at which a hand stands clear at the thing
as it stands NOW (which hand, shape and opening, grip point, turn), or with how many poses were looked at when none does.

Why: of 20,459 recorded states of that kind (run3, the exam of the five other tasks) the last line named a place for the hand in none; 54 of 100 moves went to the thing's own point, the one the line
names.  There a pick went on in that turn 483 of 1,175 times when the hand stood clear and 65 of 805 when it had the wrong opening or turn; FACTS name openings and turns for the start only.

The look is the one that refuses a move (HandBody.openings(whole=True): arm and trunk joints that bring the hand there from where the robot stands, none: not named; then the hand in that opening AND the rest of
the robot as it stands there, head, trunk and both arms, against the room as it is, 4 mm of overlap: with the hand alone 8 of 38 poses named put the head or the trunk into something).  Not looked at: the way there.
Most places fall by the hand alone (HandBody.stand_look: every place at one go, no arm asked, one picture of the room for a hand and its opening); only the rest are asked with the arm.
Asked first is the hand AS IT IS (its shape and opening now; a policy goes to the point and turn it reads and does not set the opening before: told openings taken 10 of 29, an earlier check 0 of 42),
and one shape that closes on the thing there; only when no pose is clear like that one with its own opening.  A pose the hand was sent to and did not come to is not named again.  Facts: nothing says that the hand should go there.  About 0.04 to 0.15 s a pose, so the poses are asked in the order
of how the recorded grips that came off were held (wits.py, 1,241 picks and 174 caps), each turn goes on where the last one stopped, and nothing is asked while thing and robot stand where they stood."""
from __future__ import annotations

import math
import os
import time
from . import _band                      # HOST2_GRIP_BAND=1: only heights at which thumb and finger press on the side (_band.within)

ENV = "HOST2_HAND_POSE"
FIRST_S, TURN_S = 1.5, 0.15               # wall time a look may take: before the first message, at each later turn (the pose begun is looked at to its end)
MOVED_M, MOVED_DEG, OTHER_M = 0.004, 2.0, 0.05      # thing or robot moved by more: asked anew; the other hand moved by more: the pose named is looked at once more
MISS_M, SENT_M = 0.010, 0.012             # a hand sent to within SENT_M of the pose that ended MISS_M short of its goal did not come to it
TURNS = (30, -30, 60, -60, 90, -90)
THIN_M, WIDE_M = 0.015, 0.046


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ------------------------------------------------------------------------------------------------------------------------ the poses, in the order they are asked
def _sides(p, hands) -> list:
    """The hands, the one on the thing's side first."""
    return sorted(hands, key=lambda h: (h == "left") != (float(p[1]) >= 0.0))


def _ways(C, hand) -> dict:
    return {w: (0.0, p, r) for w, p, r in C.ways_of(hand)}


def orders(wide) -> tuple:
    """((way, shape), ..) of the grips that came off at an upright thing this wide, the most frequent first."""
    D, S, P15, P45, V = "palm down", "palm sideways", "pitch 15", "pitch 45", "pointing down"
    if wide >= WIDE_M:
        return (S, "pinch"), (S, "power"), (D, "pinch"), (D, "power"), (P45, "pinch"), (P45, "power"), (V, "pinch"), (V, "power")
    a, b = ("nip", "tip") if wide < 0.025 else ("tip", "nip")
    return (D, a), (D, b), (S, "pinch"), (S, "tip"), (P45, "tip"), (P15, a), (P15, b), (S, "nip"), (V, "tip"), (S, "power"), (D, "pinch"), (P45, "nip"), (V, "nip")


def heights(base_z, top_z, wide, cap_lo=None) -> list:
    """Heights of the grip point on an upright thing: thin 16 mm under its top (under the cap's lower edge), wide 10 mm over its middle; then its middle, then nearer to its top."""
    mid = 0.5 * (base_z + top_z)
    z = mid + 0.010 if wide >= WIDE_M else top_z - 0.016
    if cap_lo is not None and cap_lo - 0.004 > mid:
        z = min(z, cap_lo - 0.004)
    z = min(max(z, mid), max(mid, top_z - 0.005))
    out = [z]
    for y in (mid, top_z - 0.008):
        if y >= mid - 1e-9 and all(abs(y - q) > 0.006 for q in out):
            out.append(y)
    return out


def upright(C, hands, base, top, wide, cap_lo=None, skip=()) -> list:
    """Poses at an upright thing: [{hand, shape, p, ypr}]."""
    H, first, rest, turned = _sides(base, hands), [], [], []
    T = C.low_table()
    fit = lambda w, s: s in T and s not in skip and T[s]["opens_mm"] >= 1e3 * wide + 3.0 and not C.between_fingers(s, w if w == "palm sideways" else "palm down", wide)      # noqa: E731
    rows = [(w, s) for w, s in orders(wide) if fit(w, s)]
    for n, z in enumerate(heights(base[2], top[2], wide, cap_lo)):
        k = (z - base[2]) / max(1e-6, top[2] - base[2])                        # it may lean a little: on its axis at that height
        p = [base[0] + k * (top[0] - base[0]), base[1] + k * (top[1] - base[1]), z]
        for h in H:
            W = _ways(C, h)
            for i, (w, s) in enumerate(rows):
                (first if n == 0 and i < 5 else rest).append(dict(hand=h, shape=s, p=p, ypr=W[w]))
                if n == 0 and w != "pointing down" and i < 5:
                    turned += [dict(hand=h, shape=s, p=p, ypr=(float(t), *W[w][1:])) for t in TURNS]
    turned.sort(key=lambda q: abs(q["ypr"][0]))
    return first + rest + turned


def lying(C, hands, base, top, wide, skip=()) -> list:
    """Poses at a thing that lies: the palm over it, the fingers across its length, the grip point on its middle line and a little over it."""
    c = [0.5 * (a + b) for a, b in zip(base, top)]
    along, T, out = math.degrees(math.atan2(top[1] - base[1], top[0] - base[0])), C.low_table(), []
    ss = [s for s in (("tip", "nip", "pinch") if wide < WIDE_M else ("pinch", "power")) if s in T and s not in skip and T[s]["opens_mm"] >= 1e3 * wide + 3.0]
    yaws = sorted({(along + a + 180.0) % 360.0 - 180.0 for a in (90.0, -90.0)}, key=abs)
    for up in (0.0, 0.010):
        for yaw in yaws[:1] + ([yaws[1]] if abs(yaws[1]) <= 120.0 else []):
            for h in _sides(c, hands):
                for pitch in (0.0, 45.0, 15.0):
                    out += [dict(hand=h, shape=s, p=[c[0], c[1], c[2] + up], ypr=(yaw, pitch, 0.0)) for s in ss]
    return out


def at_cap(C, LV, hands, k, xy) -> list:
    """Poses at a cap that stands upright (on the mouth, loose on it, or on what it was put down on): the heights at which thumb and finger both end on its side (_levels.ways)."""
    by = {LV._words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}
    rows = [(by[words], s, 0.5 * (a + b)) for words, got in LV.ways(C, k)[0] if words in by for s, a, b in got]
    rows.sort(key=lambda q: (abs(q[0][1]) > 45.0, q[0][0], ("pinch", "nip", "tip", "power").index(q[1]) if q[1] in ("pinch", "nip", "tip", "power") else 9))      # palm down first (163 of 174)
    out = []
    for t in (0, *TURNS[:4]):
        for h in _sides(xy, hands):
            out += [dict(hand=h, shape=s, p=[xy[0], xy[1], z], ypr=(float(t), p, r if h == "left" else -r)) for (p, r), s, z in rows]
    return out


def on_side(CO, sess, it, hands) -> list:
    """The pose at a cap that lies on its side which the look found (_cap_over.lying): with this grip the cap also stands on the mouth."""
    r = CO.lying(sess, it)
    return [dict(hand=r["hand"], shape=r["shape"], p=list(r["xyz"]), ypr=tuple(float(x) for x in r["ypr"]))] if r and r.get("hand") in hands else []


FITS = {"door": (("left", "forward"), ("right", "forward"), ("forward", "left"), ("forward", "right"), ("up", "forward"), ("down", "forward"), ("forward", "down")),
        "turn": (("forward", "down"), ("forward", "left"), ("forward", "right"), ("left", "down"), ("right", "down"), ("left", "forward"), ("right", "forward"), ("down", "forward")),
        "tool": (("forward", "left"), ("forward", "right"), ("forward", "down"), ("left", "forward"), ("right", "forward"))}
SHAPES = {"door": ("pinch", "power"), "turn": ("pinch", "power"), "tool": ("pinch", "power")}


def at_part(hands, p, kind, shapes=None) -> list:
    """Poses at a fixed part (a door's grip, a wheel, a knob, a tool in its stand)."""
    from rua.host2 import hand_words as HW

    out, H = [], _sides(p, hands)
    for f, m in FITS[kind]:
        if kind == "tool" and m in ("left", "right"):          # palm to the robot's middle: the thumb is not on the outer side
            hs = [h for h in H if (h == "left") == (m == "right")] + [h for h in H if (h == "left") != (m == "right")]
        else:
            hs = H
        q = HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0])
        out += [dict(hand=h, shape=s, p=list(p), q=q, words=f"fingers {f}, palm {m}") for h in hs for s in (shapes or SHAPES[kind])]
    return out


# ------------------------------------------------------------------------------------------------------------------------ what the step asks a hand to go to now
def wanted(sess, d) -> tuple | None:
    """(points that say whether it moved, how wide (m) what the hand closes on is, a function that makes the poses) for a reading of _now.py; None: nothing to grip, push or turn, or the line has a hand's
    place already."""
    from . import _facts as F
    from . import _levels as LV

    k, C = d.get("kind"), F.closing(sess)
    if C is None or not hasattr(sess.ad, "openings"):
        return None
    hands = free(sess)
    if not hands:
        return None
    if k in ("pick", "place"):
        if d.get("hand") or d.get("held") or (k == "place" and _in_place(d)):
            return None
        it = F.item(sess, d["name"])
        capped = bool(it.get("cap") and it["cap"]["on"])
        lo, hi = F.at(sess, it["base"]), F.at(sess, it["cap"]["hi"] if capped else it["top"])
        wide = 2.0 * max(float(it["r"]), float(it["cap"]["r"]) if capped else 0.0)
        thin = F.thin_for(C, C.low_table(), wide)
        if it["tilt"] > 60.0:
            return [*lo, *hi], wide, lambda: _band.within(C, lying(C, hands, lo, hi, wide, thin), lo, hi, wide, True)
        if it["tilt"] > 15.0:
            return None                                       # it leans in or on something: neither of the two
        return [*lo, *hi], wide, lambda: _band.within(C, upright(C, hands, lo, hi, wide, F.at(sess, it["cap"]["lo"])[2] if capped else None, thin), lo, F.at(sess, it["cap"]["lo"]) if capped else hi, wide, False)
    if k in ("uncap", "recap"):
        if d.get("hand") or bool(d["on"]) == (k == "recap"):          # nothing to grip: a cap that is on (recap) or off (uncap)
            return None
        it = F.item(sess, d["name"])
        if k == "recap" and it["cap"].get("axis") is not None:
            from . import _cap_over as CO
            t = CO.tilt_of([float(x) for x in F.way(sess, it["cap"]["axis"], 4)])
            if t >= CO.UP_DEG:                                       # open side up: a hand gets hold of it, but no such grip brings it on (0 of 5 sizes): not named
                return None
            if t >= CO.SIDE_DEG:                                     # on its side: only a grip with which it also stands on the mouth (1 to 3 s, once while it lies so)
                c = F.at(sess, it["cap"]["c"])
                return list(c), 2.0 * float(it["cap"]["r"]), lambda: on_side(CO, sess, it, hands)
        s = LV._scene_of(sess, it)
        if s is None:
            return None
        c = F.at(sess, it["cap"]["c"])
        return list(c), 2.0 * float(it["cap"]["r"]), lambda: at_cap(C, LV, hands, s, c[:2])
    if k == "tool":
        if d.get("syringe") or not d.get("grip_at") or d.get("hand") or d.get("held"):
            return None
        return list(d["grip_at"]), 0.030, (lambda: at_part(hands, d["grip_at"], "tool", ("pinch", "power") if d.get("verb") == "pipette" else ("tip", "nip", "pinch"))) if d.get("docked") else None
    if k == "turn":
        if d.get("ok") or not d.get("at"):
            return None
        return list(d["at"]), 0.0, lambda: at_part(hands, d["at"], "turn")
    if k == "joint":
        if d.get("what") != "its grip" or d.get("fits") or d.get("flat") or not d.get("at") or _gripped(d) or (d.get("tol") is not None and abs(d["value"] - d["asked"]) <= d["tol"]):
            return None
        return list(d["at"]), 0.0, lambda: at_part(hands, d["at"], "door")
    return None


def free(sess) -> tuple:
    """The hands that hold nothing."""
    H = sess.ad.observe(sess.bs).get("hands") or {}
    return tuple(h for h in sess.ad.hands(sess.bs) if not ((H.get(h) or {}).get("holding") or (H.get(h) or {}).get("gripped")))


def _in_place(d) -> bool:
    p = d.get("place") or {}
    t = p.get("tol_mm") or (10.0, 10.0)
    return bool(p) and p.get("side_mm", 9e9) <= t[0] and abs(p.get("up_mm", 9e9)) <= t[1] and float(d.get("tilt") or 0.0) <= float(p.get("lean_max") or 99.0)


def _gripped(d) -> bool:
    """Thumb and a finger of one hand press on the part now."""
    on = {}
    for h, part, _w, _n in d.get("touch") or []:
        on.setdefault(h, set()).add(str(part).split()[0])
    return any("thumb" in v and len(v) > 1 for v in on.values())


# ------------------------------------------------------------------------------------------------------------------------ the look
def tried(ad, shape, wide) -> tuple:
    """The openings (mm) asked: all the way open, and the least that leaves the thing 7 mm on either side."""
    t = ad.TRIED_MM[shape]
    snug = next((m for m in t if m >= 1e3 * wide + 14.0), t[-1])
    return (t[-1],) if snug == t[-1] else (t[-1], snug)


def groups(poses) -> list:
    """The poses with one hand, point and turn together, in the order they first come: [{hand, p, quat, words, shapes: [..]}]."""
    from rua.host2 import hand_words as HW

    G = {}
    for q in poses:
        k = q.get("q") or HW.quat(HW.rot_ypr(*q["ypr"]))
        g = G.setdefault((q["hand"], tuple(q["p"]), tuple(round(x, 4) for x in k)), dict(hand=q["hand"], p=list(q["p"]), quat=list(k), words=q.get("words") or turn_words(q["ypr"]), shapes=[]))
        if q["shape"] not in g["shapes"]:
            g["shapes"].append(q["shape"])
    return list(G.values())


def as_is(sess, hand, wide) -> tuple | None:
    """(shape, opening m) of this hand now; None: closed further than the thing is wide, or set finger by finger."""
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(hand) or {}
    s, o = v.get("shape"), v.get("opening_m")
    return (s, float(o)) if o is not None and (s == "open" or s in sess.ad.TRIED_MM) and float(o) >= wide + 0.004 else None


class Looks:
    """The body's looks of one turn (HandBody.stand_look: one picture for each hand, shape and opening, kept while nothing moves); a body without them is asked place by place (openings(whole=True))."""

    def __init__(self, sess, C, pts):
        self.s, self.C, self.pts, self.made = sess, C, pts, {}

    def frame(self, g, shape):
        """The hand frame (xyz, R) of a pose, whose point is the grip point of that shape."""
        from rua.host2 import hand_words as HW

        return HW.shift(g["p"], g["quat"], self.C.of_hand(self.pts.get(shape) or self.C.grip_from_point("power" if shape == "open" else shape), g["hand"]), -1.0), HW.rot(g["quat"])

    def of(self, hand, shape, open_m):
        k, f = (hand, "power" if shape == "open" else shape, round(1e3 * open_m)), getattr(self.s.ad, "stand_look", None)
        if k not in self.made:
            self.made[k] = f(self.s.bs, k[0], k[1], 1e-3 * max(1, k[2])) if f else None
        return self.made[k]

    def room(self, g, shape, open_m) -> bool:
        """Does the arm bring the hand there, and has the whole robot room then?"""
        L, (x, R) = self.of(g["hand"], shape, open_m), self.frame(g, shape)
        if L is not None:
            return bool(L.whole(x, R))
        k = "power" if shape == "open" else shape
        return bool((self.s.ad.openings(self.s.bs, g["hand"], {k: (x, R)}, {k: (max(1, round(1e3 * open_m)),)}, whole=True) or {}).get(k))

    def alone(self, G, hand, shape, open_m) -> list:
        """Of the poses G those of that hand at which it has room by itself (all at one go, no arm asked)."""
        mine = [g for g in G if g["hand"] == hand]
        L = self.of(hand, shape, open_m) if mine else None
        if L is None:
            return mine
        F = [self.frame(g, shape) for g in mine]
        return [g for g, k in zip(mine, L.hand([x for x, _R in F], [R for _x, R in F])) if k]


def look(L, g, wide, now, shapes, just=False) -> dict:
    """{"now": does the hand stand clear at the pose g as it is (now = as_is)?, shape: the widest opening (m) tried with which it does}; what is not clear is not in it.  just: as it is or not at all."""
    out = {}
    if now:
        if L.room(g, *now):
            out["now"] = now[1]
        elif just:
            return out
    for s in shapes:
        if "now" in out and s == now[0]:                        # it closes from where it is
            out[s] = now[1]
            break
        v = next((1e-3 * mm for mm in tried(L.s.ad, s, wide) if L.room(g, s, 1e-3 * mm)), None)
        if v:
            out[s] = v
            break
        if "now" not in out:                                     # not clear as it is: only the shape that came off most often is asked
            break
    return out


def filtered(L, m, I, wide) -> None:
    """m["todo"] = [(pose, shapes, the hand's opening now or None)] of those the hand alone has room at, in their order: first as open as it is, once those are used up with the openings that suit the thing,
    one hand and shape at a time (m["left"] = what of that is still to be filtered)."""
    G = m["all"]
    if m["left"] is None:
        ok = {id(g) for h, now in I.items() if now for g in L.alone(G, h, *now)}
        m["todo"], m["left"] = [(g, g["shapes"], I[g["hand"]]) for g in G if id(g) in ok], [(h, s) for h, s in dict.fromkeys((g["hand"], s) for g in G for s in g["shapes"]) if h in I]
        return
    h, s = m["left"].pop(0)
    mine, ok = [g for g in G if s in g["shapes"]], set()
    for mm in tried(L.s.ad, s, wide):
        ok |= {id(g) for g in L.alone([g for g in mine if id(g) not in ok], h, s, 1e-3 * mm)}
    m["todo"] = [(g, [s], None) for g in mine if id(g) in ok]


def _robot(sess) -> list:
    b = getattr(sess.ad, "base_xy_yaw", None)
    return [float(x) for x in b(sess.bs)] if b else [0.0, 0.0, 0.0]


def _missed(sess, m) -> bool:
    """Was a hand sent to the pose named last since then, and did it not come to it?  In the pose's own shape: the move stopped short though the hand was open as named, or hand() did not get it there
    (host2/shape_place.py).  In another shape (sent there as open as it was): only when no way to it was found; the pose itself is clear still."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    n, c = m.get("log", 0), m.get("said")
    rows, m["log"] = sess.log[n:], len(sess.log)
    if not c:
        return False
    C, pts = F.closing(sess), F.shape_points(sess) or {}
    for r in rows:
        a, o = r["action"], r["outcome"]
        if a.get("hand") != c["hand"]:
            continue
        if a.get("control") == "hand":
            k = o.get("kept") if isinstance(o.get("kept"), dict) else {}
            if a.get("shape") == c["shape"] and k.get("place") and (o.get("reason") == "not_there" or k.get("stuck") in ("no_room", "no_reach")) and math.dist(k["place"], c["p"]) <= SENT_M:
                return True
            continue
        if a.get("control") != "move" or a.get("xyz") is None or o.get("status") not in ("stopped", "refused") or (o["status"] == "stopped" and float(o.get("goal_off_m") or 0.0) <= MISS_M):
            continue
        q = HW.orientation(a, [0.0, 0.0, 0.0, 1.0]) if (a.get("fingers") is None) == (a.get("palm") is None) else None
        q = q or ((sess.ad.observe(sess.bs).get("hands") or {}).get(c["hand"]) or {}).get("quat_xyzw")      # no turn named: it kept its own
        if q is None or abs(sum(x * y for x, y in zip(q, c["quat"]))) < math.cos(math.radians(5.0)):
            continue
        came = [k for k in ("power", "pinch", "tip", "nip") if math.dist(HW.shift(a["xyz"], q, C.of_hand(pts.get(k) or C.grip_from_point(k), c["hand"])), c["p"]) <= SENT_M]
        if came and (c.get("now") or o.get("reason") == "in_the_way" or (o["status"] == "refused" and not o.get("clear_open")) or (c["shape"] in came and not (o.get("clear_open") or {}).get(c["shape"]))):
            return True
    return False


def add(sess, d) -> None:
    """d["pose"] = {hand, now (mm, when it is clear as open as it is), shape, open, p, words} or {"none": how many there are, "more": > 0 while not all were looked at}."""
    from . import _facts as F

    mem = sess.reward_mem
    w = wanted(sess, d)
    if w is None or w[2] is None:
        mem.pop("hand_pose", None)
        return
    pts, wide, make = w
    m, b, fr, t0 = mem.get("hand_pose"), _robot(sess), free(sess), time.perf_counter()
    if d["kind"] in ("turn", "joint"):                              # the facts list every clear way at these where they stood when the step began (a pose picked from it is no gain): said once the part or the robot has moved
        z = mem.setdefault("hand_pose_at0", (list(pts), b))
        if max(abs(x - y) for x, y in zip(pts, z[0])) <= MOVED_M and math.dist(b[:2], z[1][:2]) <= MOVED_M and abs(math.degrees(b[2] - z[1][2])) <= MOVED_DEG:
            return
    same = m is not None and m["free"] == fr and len(m["pts"]) == len(pts) and max(abs(x - y) for x, y in zip(pts, m["pts"])) <= MOVED_M and math.dist(b[:2], m["robot"][:2]) <= MOVED_M \
        and abs(math.degrees(b[2] - m["robot"][2])) <= MOVED_DEG
    if not same:
        first = m is None and not sess.log
        m = mem["hand_pose"] = dict(pts=pts, robot=b, free=fr, all=groups(make()), todo=[], left=None, n=0, said=None, log=len(sess.log), first=first)
    elif _missed(sess, m):
        m["said"], m["out"] = None, m.get("out", 0) + 1
    H = {h: [float(x) for x in F.model_xyz(sess, h)] for h in sess.ad.hands(sess.bs)}
    L, limit = Looks(sess, F.closing(sess), F.shape_points(sess) or {}), FIRST_S if m.pop("first", False) else TURN_S
    I = {h: as_is(sess, h, wide) for h in fr}
    c = m["said"]
    if c is not None:
        was, now = c["as"], I[c["hand"]]
        if any(math.dist(H[h], c["others"].get(h, H[h])) > OTHER_M for h in H if h != c["hand"]) or (was is None) != (now is None) or was and (was[0] != now[0] or abs(was[1] - now[1]) > 0.003):
            v = look(L, c, wide, now, [c["shape"]])     # the other hand stands elsewhere now, or this one is open otherwise
            m["n"] += 1
            if c["shape"] not in v:
                m["said"] = c = None
            else:
                c.update({"now": v.get("now"), "as": now, "others": H, "open_m": v[c["shape"]]})
    while c is None and time.perf_counter() - t0 < limit:
        if not m["todo"]:
            if m["left"] == []:
                break
            filtered(L, m, I, wide)
            continue
        g, shapes, now = m["todo"].pop(0)
        if now and I[g["hand"]] is None:
            continue
        v = look(L, g, wide, now and I[g["hand"]], shapes, just=bool(now))
        m["n"] += 1
        k = next((k for k in v if k != "now"), None)
        if k is not None and (now is None or "now" in v):
            c = m["said"] = dict({q: g[q] for q in ("hand", "p", "quat", "words")}, shape=k, open_m=v[k], now=v.get("now"), **{"as": I[g["hand"]], "others": H})
    m["s"] = time.perf_counter() - t0
    d["pose"] = {"hand": c["hand"], "now": None if c["now"] is None else round(1e3 * c["now"]), "shape": c["shape"], "open": sess.ad.open_words(c["shape"], [c["open_m"]]), "p": [round(float(x), 3) for x in c["p"]],
                 "words": c["words"], "n": m["n"], "s": round(m["s"], 3)} if c else {"none": len(m["all"]), "out": m.get("out", 0), "more": len(m["todo"]) + len(m["left"] or []) + (m["left"] is None), "s": round(m["s"], 3)}


# ------------------------------------------------------------------------------------------------------------------------ the words
def turn_words(ypr) -> str:
    """The turn in the words of the calls where they say it exactly, else its three angles."""
    from rua.host2 import hand_words as HW

    if ypr[0] == 0.0 and ypr[1] in (0.0, 90.0):
        return HW.facing(HW.quat(HW.rot_ypr(*ypr)))
    return "yaw_deg {:.0f}, pitch_deg {:.0f}, roll_deg {:.0f}".format(*ypr)


def text(d) -> str:
    """The end of the [target] line.  Pure."""
    from ._now import xyz

    p = d.get("pose")
    if not p:
        return ""
    if "none" in p:
        n = p["none"]
        if not n or p.get("more"):                                  # not all looked at yet: nothing is said (the look goes on in the next turn)
            return ""
        return f"; no{' other' if p.get('out') else ''} hand pose that stands clear there now was found in {n} looked at"
    if p.get("now") is not None:
        return f"; a hand stands clear there now, as open as it is ({p['now']} mm): {p['hand']}, grip point {xyz(p['p'])}, {p['words']}"
    return f"; the {p['hand']} hand is clear there not as open as it is but {p['open']}: grip point {xyz(p['p'])}, {p['words']}"
