"""A try that begins after a mishap a person with these hands would put right (12-23; training only, off unless the driver asks: the stage "mishap", its own share beside the near starts,
rl_lab/nearstart.py mishap_word).

Why: of 5,410 failed tries of run2 to run4 1,105 ended with the step's own thing lying on the bench, 377 with it standing beside its place, 105 with the cap on its side, 65 with the pipette lying about.
In the next step the helper has put all of it right, so the policy meets these states only in the few turns after its own mistake: 289 of 1,993 were made good, without the picks 82 of 1,285, a bottle
that fell over while it was being opened 0 of 245.  It says rightly what happened and goes for the thing; what it cannot do is take up what lies and turn it upright.

Which mishap, by class (KINDS; where there are two the seed says which):
  pick, uncap       the thing lies on its side near where it stood
  place             it lies near the place it goes to, or stands beside it, in no hand
  recap             the open cap lies on its side where it lay; its container stands
  pipette, scrape   the tool lies on the bench, out of its stand
Not here: a door half open (ajarstart.py has it), a pour (what it pours is open and full: once it lies, it is spilled), a cap open side up (an earlier check: no single grip also has it over the mouth; let fall to
turn it over it came to lie top up 2 of 5).
How far away: drawn from how far such things lay in the records (AWAY_MM).  Made by the lab's own writes (the helper's: god_assist's pose write, the tool's own release from its dock), then the scene
stands until the thing is at rest; nothing is ever put into a hand.

Never made: anything broken, spilled or on the floor.  A vessel that is open and holds something, or of which that is not known, is not laid down; one that carries another thing neither.  The spot is
flat, free, no part of an instrument, a cabinet or a fridge (their shelves neither: a pick out of one begins as usual), reached by an empty hand, and that hand stands clear over the thing as it lies, its fingers across its length, and gets there from where it is (the checks that refuse a move); a cap only turned so that the lab names a hand which takes it
from its side and has it over the mouth with that grip (_cap_over.lying).  Else the verb begins as it would have, with the reason in its record, and everything is where it was.

What does not change: the sentence of the step, the judge and its tolerance, the reward.  The text measures the scene after this start, so it says "it lies .. (tilt 90 deg): its middle is at [..]".  One
line of facts is added for an uncap, where the rule speaks of the place at which the container stood: which place that is (says())."""
from __future__ import annotations

import contextlib
import math
import re
import time

import numpy as np

from . import asidestart as AS, assist as A

STAGE = "mishap"
STAGES = (STAGE,)
WORD = re.compile(r"mishap(?::(\d+))?(?:\+(\w+))?$")           # mishap[:seed][+the stage it falls back to]
KINDS = {"pick": ("lies",), "uncap": ("lies",), "place": ("lies", "beside"), "recap": ("cap on its side",), "pipette": ("tool lies",), "scrape": ("tool lies",)}
CLASSES = tuple(KINDS)
# mm from where it stood (place: from where it goes; tool: from its stand): the 5, 25, 50, 75 and 95 % marks of run2 to run4 (708, 245, 381, 314, 121 tries; a scrape as a pipetting)
AWAY_MM = {("pick", "lies"): (6, 10, 22, 45, 129), ("uncap", "lies"): (7, 12, 33, 81, 165), ("place", "lies"): (8, 48, 92, 154, 408),
           ("place", "beside"): (15, 54, 93, 151, 482), ("pipette", "tool lies"): (8, 159, 287, 413, 964), ("scrape", "tool lies"): (8, 159, 287, 413, 964)}
FAR_M = 0.20                  # not farther than this, or than the records' 95 % mark where that is more: no spot nearer free = no such start
MARKS = (0.05, 0.25, 0.5, 0.75, 0.95)
ROOM_M = 0.020                # free all round it as it lies: a digit is about this thick
DIGIT_M = 0.018               # this far outside its wall, on both sides of its middle, a digit comes down
LOOK_M, LOW_M = 0.20, 0.015   # ... looked at from this far above; what is lower than this over the surface is not in its way
FLAT_M = 0.003
BELOW_M, ABOVE_M = 0.25, 0.05  # the surface: this much under and over the foot of the thing as it stood
ASKED = 6                     # spots that are looked at closely
OFF_M = 0.010                 # "beside": so far outside the place's own tolerance at least
WAYS_ASKED = 3                # poses of a hand for which move() is asked whether it would go there
FACINGS = 4                   # ways round in which a cap is laid on its side until a hand has it (one of three)
RESTS_S, REST_V, REST_W = 2.0, 0.01, 0.2        # at rest within this time: slower than 1 cm/s and 0.2 rad/s
NEAR_SPOT_M = 0.06            # it may roll or slide this far while it comes to rest
LIES_DEG = (60.0, 120.0)
OVER_M = 0.006                # the grip point at most this far over its axis (6 of 153 rose from higher up)
LOOKS_S = 20.0                # no new spot is tried when so much time has gone (lab 4: a vial none of whose spots a hand could take cost 77 s)
END_M = 0.008                 # a grip's middle stays this far under the top end
ENDS_ASKED = 3                # turns at the place, the lowest grips first, that are put to the whole robot's own look
MORE_ASKED = 9                # ... if none of them has room (HOST2_FALLEN_SAYS): so many in all, each further one APART_DEG or more from those that had none
APART_DEG = 20
LONG = 1.3                    # longer than wide by this much: the hand has to stand across it
CLOSED_BY_ITSELF = ("syringe", "microfluidic_cartridge")        # as skills/_spill.py


# ------------------------------------------------------------------------------------------------ pure
def parse(level):
    """(is it this start, its seed, the stage asked for when it cannot be made) of the driver's word."""
    m = WORD.match(str(level or ""))
    return (True, int(m.group(1) or 0), m.group(2)) if m else (False, 0, None)


def pick_kind(cls, seed):
    k = KINDS.get(cls) or ()
    return k[seed % len(k)] if k else None


def away_m(cls, kind, seed) -> float:
    """The distance for this seed, from the records' marks (straight between them, none beyond the outer two)."""
    marks = AWAY_MM.get((cls, kind))
    if marks is None:
        return 0.0
    u = (seed // 7 % 1000) / 999.0
    return 1e-3 * float(np.interp(u, MARKS, marks))


def most_m(cls, kind) -> float:
    return max(FAR_M, 1e-3 * (AWAY_MM.get((cls, kind)) or (0,))[-1])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


TIP = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])        # what points up points along x: tipped over


def tipped(R0, psi, half=None, axes=None):
    """The turn of a thing that stands (R0) when it lies on its side, its long axis along psi.  half, axes: its box (a tool that lies in its stand already is only turned about the vertical)."""
    if half is not None and abs(float((axes @ np.eye(3)[int(np.argmax(half))])[2])) < 0.5:
        return rz(psi) @ R0
    yaw = math.atan2(R0[1, 0], R0[0, 0])
    return rz(psi) @ TIP @ rz(-yaw) @ R0 if R0[2, 2] > 0.94 or half is not None else rz(psi) @ TIP


def bounds(R, p0, R0, boxes):
    """(lo, hi) round the thing's own point when it is turned as R; boxes: [(centre, axes, half sizes)] of it and what is screwed to it, as they are now at (p0, R0)."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for c, ax, h in boxes:
        m = R @ (R0.T @ (np.asarray(c, float) - p0))
        e = np.abs(R @ R0.T @ np.asarray(ax, float)) @ np.asarray(h, float)
        lo, hi = np.minimum(lo, m - e), np.maximum(hi, m + e)
    return lo, hi


def segment(x, y, psi, length, width):
    """The two ends of the middle line of a thing lying at (x, y) along psi: a rod with round ends covers it."""
    k = max(0.0, 0.5 * (length - width))
    return (x - k * math.cos(psi), y - k * math.sin(psi)), (x + k * math.cos(psi), y + k * math.sin(psi))


def to_segment(q, a, b) -> float:
    d = (b[0] - a[0], b[1] - a[1])
    n = d[0] ** 2 + d[1] ** 2
    t = 0.0 if n <= 0.0 else max(0.0, min(1.0, ((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / n))
    return math.dist(q, (a[0] + t * d[0], a[1] + t * d[1]))


def free_of(seg, width, others, room=ROOM_M) -> bool:
    """others: [(x, y, radius)]."""
    return all(to_segment(o[:2], *seg) >= o[2] + 0.5 * width + room for o in others)


def under(x, y, psi, length, width, margin=0.004):
    """The points at which the surface under a lying thing is looked at."""
    c, s = math.cos(psi), math.sin(psi)
    return [(x + a * c - b * s, y + a * s + b * c) for a in np.linspace(-0.5 * length - margin, 0.5 * length + margin, 7) for b in (-0.5 * width - margin, 0.0, 0.5 * width + margin)]


def candidates(points, anchor, want, most=math.inf) -> list:
    """The points whose distance from the anchor is nearest to the one drawn, first; none farther than `most`."""
    return sorted((q for q in points if math.dist(q, anchor[:2]) <= most), key=lambda q: (round(abs(math.dist(q, anchor[:2]) - want), 3), q))


# ------------------------------------------------------------------------------------------------ what the scene says
def closed(inner, n, ctx):
    """"" when nothing can run out of the vessel however it lies, else why it is not laid down."""
    on = inner.cap_on(n)
    if on:
        return ""
    plan = ctx.get("plan") or {}
    rec = plan.get("holds") or {}
    if plan.get("family") in CLOSED_BY_ITSELF or on is None and rec.get("capped"):
        return ""
    if "ml" not in rec or rec["ml"] is None:
        return "open, and what it holds is not known"
    return f"open, and it holds {float(rec['ml']):.3g} mL" if float(rec["ml"]) > 1e-6 else ""


def _look(x, y, z0, depth):
    from .cap_spot import _ray

    return _ray(x, y, z0, depth)


def surface(inner, o, pts, z_top, depth):
    """The height (env frame) of the one flat surface under all the points, None: a step, an edge, nothing, or a part of an instrument that moves."""
    hits = [_look(x + o[0], y + o[1], z_top + o[2], depth) for x, y in pts]
    if any(h is None for h in hits) or max(h[0] for h in hits) - min(h[0] for h in hits) > FLAT_M:
        return None
    units = [k for k in (getattr(inner.env.scene, "articulations", None) or {})]
    if any(u in b and "pad_" not in b for _z, b in hits for u in units):
        return None
    return sum(h[0] for h in hits) / len(hits) - o[2]


def digits(o, x, y, z, psi, width) -> bool:
    """Do a thumb and a finger come down on both sides of its middle?"""
    d = 0.5 * width + DIGIT_M
    for s in (-1.0, 1.0):
        h = _look(x - s * d * math.sin(psi) + o[0], y + s * d * math.cos(psi) + o[1], z + LOOK_M + o[2], LOOK_M)
        if h is not None and h[0] - o[2] > z + LOW_M:
            return False
    return True


def framed(sess, ask):
    """ask() with the facts speaking of THIS robot's frame, as the host reads them.  A start runs before that: without it facts.at() took a point before the robot for one 80 m away and no spot was ever
    within reach (seen at lab 5's fume hood: 0 of 900 points, with it 119)."""
    f = getattr(sess, "_in_body_frame", None)
    return f(ask) if f is not None else ask()


def reached(sess, at) -> list:
    """The hands whose grip point gets to this point (env frame) from where the robot stands, by the reach the step's facts speak of; a body without a reach table: every hand."""
    from rua.skills import _facts as F

    r = F.reach_ways(sess, [float(c) for c in at])
    return [h for h in ("left", "right") if h in sess.ad.hands(sess.bs)] if r is None else [h for h, how in r[0].items() if how]


def others(port, skip, z) -> list:
    """[(x, y, radius)] of the things near that height: round the middle of their bound, by the bound's larger side when they lie or have no radius of their own."""
    from rua.skills import _reward as RW

    inner, out = port._inner(), []
    for k in inner.env.scene.rigid_objects.keys():
        if k in skip or k.startswith("pad_"):
            continue
        try:
            b = RW.item_box(inner, k)
            c, r = (b[0], None) if b is not None else (inner.pose(k)[0], 0.02)
            if r is None:
                e = np.abs(b[1]) @ b[2]
                r = float(max(e[0], e[1]))
        except Exception:  # noqa: BLE001 - no pose of its own
            continue
        if abs(float(c[2]) - z) < 0.35:
            out.append((float(c[0]), float(c[1]), min(r, 0.20)))
    return out


def across(a, b) -> tuple:
    """The turns (deg about the upright axis) at which a hand's fingers point across a thing that lies from a to b (action frame), the straight one first; within the +-90 deg a hand is asked about.
    of the lifts of a lying thing 59 of 88 rose with the fingers across its length, 14 of 168 with them along it."""
    y = (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 90.0) % 180.0             # 0 .. 180: the same line both ways
    y = y - 180.0 if y > 90.0 else y
    out = [y] + ([y - math.copysign(180.0, y)] if abs(y) > 89.0 else []) + [y + d for d in (20.0, -20.0)]
    return tuple(round(t, 1) for t in out if abs(t) <= 91.0)


def ways(sess, hand, mid, wide, skip, turns=None, under=0.0) -> list | None:
    """How that empty hand stands clear with its grip point on the lying thing, by the check that refuses a move (skills/_clear_turn.ways_in).  turns: only at these (across()).  under: asked down to so far
    (m) under its middle.  None: this body does not say."""
    from rua.host2.session import TwoHandSession as TH
    from rua.skills import _clear_turn as CT, _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or getattr(sess.ad, "low_clear", None) is None:
        return None
    thin = F.thin_for(C, C.low_table(), wide)
    return CT.ways_in(sess.ad, sess.bs, hand, C, lambda k: C.of_hand(pts[k], hand), [float(mid[0]), float(mid[1]), float(mid[2]) - under], wide, skip, float(mid[2]) + min(0.4 * wide, OVER_M if turns else 0.02),
                      lambda *a: [k for k in TH._shapes_for(*a) if k not in thin], CT.TURNS_DEG if turns is None else turns)


ROLLED_DEG = (15.0, -15.0, 30.0, -30.0, 45.0, -45.0)


def rolled(sess, hand, mid, wide, skip, along, rows) -> list:
    """The same grips with the hand rolled about the line on which its digits close (level, across the thing; along: its axis, level): rows as ways() gives them, those that stand clear.
    12-24, labs 1 and 4: held straight across, the hand is on its side once the thing is upright and wants most of its height as room under it (a 20 mL vial: held at 0.8 of its height or higher);
    rolled by 15 to 45 deg, the fingers sloping down along it, the same vial stood clear held at 0.4 to 0.5 of it."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _near_ways as NW

    ad, bs = sess.ad, sess.bs
    C, pts = F.closing(sess), F.shape_points(sess)
    ax = np.array([-float(along[1]), float(along[0]), 0.0])
    if not rows or C is None or float(np.linalg.norm(ax)) < 1e-6:
        return []
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    _t, ypr, k, z, _v = rows[0]                                                                             # one grip that stands clear straight across
    R0, of, out = np.asarray(HW.rot_ypr(*(float(a) for a in ypr)), float), C.of_hand(pts[k], hand), []
    turned = [(d, (np.eye(3) + math.sin(math.radians(d)) * K + (1 - math.cos(math.radians(d))) * K @ K) @ R0) for d in ROLLED_DEG]
    slack, zs = 0.006, sorted({float(z), float(mid[2])}, reverse=True)
    low = ad.low_clear(bs, hand, [float(mid[0]), float(mid[1])], [h + slack for h in zs], [(k, of, R) for _d, R in turned], wide, skip) or []
    for (d, R), h in zip(turned, low):
        if h is None:
            continue
        q, g = HW.quat(R), float(h) - slack
        at = {k: (HW.shift([float(mid[0]), float(mid[1]), g], q, of, -1.0), HW.rot(q))}
        v = NW.roomy(ad, bs, hand, at, {k: [o for o in (ad.openings(bs, hand, at) or {}).get(k) or [] if o >= wide + 0.003]})[k]
        if v:
            out.append((d, tuple(round(float(a), 1) + 0.0 for a in HW.angles(q)), k, g, v))
    return out


def way_there(sess, hand, mid, rows) -> bool:
    """Would move() take that empty hand to one of these poses (rows of ways()), from where it is now?  Its own answer, nothing moves (bodies.would); the first WAYS_ASKED of them, about 1 s each.
    Seen at lab 5's fume hood: a vial lay where one hand stood clear over it, and no way led there past the bottle before it.  "goal_inside" is no answer to this: it is said of the fingers as they are
    now, wide open, and ways() has asked about the pose with the fingers of its shape (seen: "inside pad_P5", and with the fingers in nip it was reached and the vial held)."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    ask = getattr(sess.ad, "would", None)
    if ask is None:
        return True
    C, pts = F.closing(sess), F.shape_points(sess)
    for _t, ypr, shape, z, _v in rows[:WAYS_ASKED]:
        R = HW.rot_ypr(*(float(a) for a in ypr))
        xyz = HW.shift([float(mid[0]), float(mid[1]), float(z)], HW.quat(R), C.of_hand(pts[shape], hand), -1.0)
        r = ask(sess.bs, hand, [float(c) for c in xyz], R @ sess.bs.M[hand])
        if r.get("free") or r.get("why") == "goal_inside":
            return True
    return False


def spots(port, sess, anchor, want, seed, size, skip, most=math.inf) -> list:
    """[(x, y, z of the surface, psi)] where a thing of size (length, width) can lie: free, flat, room for two digits, within reach; the ones whose distance from the anchor is nearest to `want` first."""
    inner, (length, width) = port._inner(), size
    st = port.SC.stations(inner).get(port.body[2]) or {}
    if not st.get("origin_xy"):
        return []
    o = [float(c) for c in port.SC.env_origin(inner)]
    near = others(port, skip, float(anchor[2]))
    at = [float(c) for c in st["origin_xy"]]
    turn, out = [math.radians(15.0 * ((seed // 11 + 5 * i) % 24)) for i in range(4)], []
    for x, y in candidates(AS.grid((at[0] - o[0], at[1] - o[1]), float(st.get("facing_yaw") or 0.0)), anchor, want, most):
        if any(math.dist((x, y), q[:2]) < 0.04 for q in out):
            continue
        for psi in turn:
            if not free_of(segment(x, y, psi, length, width), width, near):
                continue
            z = surface(inner, o, under(x, y, psi, length, width), float(anchor[2]) + ABOVE_M + 0.10, BELOW_M + ABOVE_M + 0.12)
            if z is None or not -BELOW_M <= z - float(anchor[2]) <= ABOVE_M or not digits(o, x, y, z, psi, width) or not reached(sess, (x, y, z + 0.5 * width)):
                continue
            out.append((x, y, z, psi))
            break
        if len(out) >= ASKED:
            break
    return out


# ------------------------------------------------------------------------------------------------ what is done
def write(inner, n, p, R, along=()):
    """The thing written at (p, R) (env frame), what is screwed to it with it, by the lab's own pose write; at the lowest height at which the physics does not push it out of a body."""
    from rua.host2.room.carry import R2q

    GA, P, M4 = A._god()
    p0, q0 = ([float(c) for c in x] for x in inner.pose(n))
    was = {k: inner.pose(k) for k in along}
    if [*M4._detach(inner, n), *P._holds_off(inner, n)]:
        inner.hold(0.05)
    q = tuple(float(c) for c in R2q(R))
    for lift in GA.LIFTS_M:
        at = (float(p[0]), float(p[1]), float(p[2]) + 0.001 + lift)
        GA._write_pose(inner, n, at, q)
        for k, (pr, qr) in was.items():
            GA._write_pose(inner, k, *A.goes_along(at, q, p0, q0, [float(c) for c in pr], [float(c) for c in qr]))
        inner.hold(float(inner.dt))
        v, w = speed(inner, n)
        if v <= GA.KICK_V_M_S and w <= GA.KICK_W_RAD_S:
            break


def speed(inner, n) -> tuple:
    GA = A._god()[0]
    v = A._t(inner.env.scene[n].data.root_link_lin_vel_w)[int(getattr(inner, "env_index", 0))]
    return math.sqrt(sum(float(c) ** 2 for c in v)), float(GA._vel(inner, n)[1])


def comes_to_rest(inner, n) -> bool:
    for _ in range(int(round(RESTS_S / 0.2))):
        inner.hold(0.2)
        v, w = speed(inner, n)
        if v < REST_V and w < REST_W:
            return True
    return False


def undock(inner, name):
    """The scene's own release of a tool from its stand (as isaac/host_fx._free_tool: what happens in the step in which a hand holds it)."""
    if hasattr(inner, "_dock_joint_off"):
        inner._dock_joint_off(name)
    inner.docked[name] = False


def says(cls, cid, stood, foot, upright=None) -> str:
    """The one line of facts this start adds: which place "where it stood" means (stood: the lab's own words for it, "at hood_pad:P3"); for a place whose thing lies: how high above its base a hand has to
    hold it to stand clear when it is upright there (upright: rights() of each hand asked)."""
    if cls == "place" and upright and any(upright.values()):
        tall = next(x["tall_m"] for x in upright.values() if x)
        each = [f"the {h} hand stands clear when it holds it {1e3 * x['from_m']:.0f} mm or more above its base" if x else f"the {h} hand does not stand clear at any height" for h, x in sorted(upright.items())]
        return f"- {cid} taken as it lies, the fingers across its length, and turned upright at its place ({1e3 * tall:.0f} mm tall with what is on it): {'; '.join(each)}."
    if cls != "uncap" or not foot:
        return ""
    return (f"- Before this step {cid} stood {stood}, upright, the centre of its base at [{', '.join(f'{float(c):.3f}' for c in foot)}]: \"where it stood\" in the rule of this step is that place.")


def begin(port, row, level, sess) -> dict:
    """On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its facts and state are read (nearstart.begin calls it)."""
    from . import heldstart as HS

    (_is, seed, _else), cls = parse(level), row.get("verb_class")
    kind = pick_kind(cls, seed)
    t0, rec, was = time.time(), {"start": "far", "asked": STAGE, "kind": kind, "seed": seed}, None
    docked0 = getattr(getattr(sess, "tooluse", None), "docked0", None)

    def far(why):
        if was is not None:
            was.back()
            if was.lost:
                why = f"{why}; not back in the hand: {was.lost}"
            if docked0 is not None:
                sess.tooluse.docked0 = docked0
            (AS._tell if cls == "place" else lambda s: _told(s, cls))(sess)
        return dict(rec, why_not=why, s=round(time.time() - t0, 2))
    try:
        if sess is None or kind is None:
            return far(f"no such start for {cls}")
        w = framed(sess, lambda: _wanted(port, row, sess, cls, kind, seed))
        if isinstance(w, str):
            return far(w)
        if not w["spots"]:
            return far(f"no free spot within reach ({w['looked']})")            # nothing was moved, nothing is put back
        was = HS.Before(port, sess)
        for s in w["spots"]:
            if rec.get("tried") and time.time() - t0 > LOOKS_S:
                return far("; ".join(rec["tried"] + [f"no further spot after {LOOKS_S:.0f} s"]))
            why = _make(port, sess, w, s, was)
            if not why:
                break
            rec.setdefault("tried", []).append(why)
            was.back()
        else:
            return far("; ".join(rec["tried"]))
        n, (p, _q) = w["n"], port._inner().pose(w["n"])
        if kind == "tool lies":
            sess.tooluse.docked0 = False                   # what the facts say of it: "lies out of its stand"
        if cls == "place":
            AS._tell(sess, n, [float(c) for c in p])
        else:
            _told(sess, cls, (n, [float(c) for c in p]) if cls == "pick" else None)
        from rua.skills import _fallen as FL
        line = "" if FL.on() and cls == "place" else says(cls, w["cid"], w.get("stood"), w.get("foot"), w.get("upright"))       # HOST2_FALLEN_SAYS: the [target] line of the start says it, as after a fall in the step
        if FL.on() and kind == "lies" and w.get("foot"):           # HOST2_FALLEN_SAYS: where an uncap's thing belongs
            sess.ctx["stood_at"] = list(w["anchor"])
        return dict(rec, start=STAGE, item=n, spot=[round(float(c), 3) for c in s[:3]], away_mm=round(1e3 * math.dist(s[:2], w["anchor"][:2])), wanted_mm=round(1e3 * w["want"]), hands=w.get("clear"),
                    **({"says": line} if line else {}), s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        import traceback

        trace = traceback.format_exc()[-700:]
        try:
            return dict(far(f"{type(exc).__name__}: {exc}"[:200]), trace=trace)
        except Exception:  # noqa: BLE001 - nothing had been moved
            return dict(rec, why_not=f"{type(exc).__name__}: {exc}"[:200], trace=trace)


def _wanted(port, row, sess, cls, kind, seed):
    """{n, along, anchor, want, spots, ..}: what is to lie where; or why there is no such start for this verb."""
    from rua.skills import _facts as F, _reward as RW

    ad, bs, inner, ctx = port.SC.STATE["adapter"], port.body[0], port._inner(), sess.ctx or {}
    had = {h: ad.holding(bs, h) or ad.gripped(bs, h) for h in ad.hands(bs)}
    if kind == "tool lies":
        n = getattr(getattr(sess, "tooluse", None), "name", None)
        if not n or not inner.docked.get(n, True) or n in had.values():
            return "the tool does not stand in its stand"
        along, anchor, cid = (), None, None
    else:
        cid = ctx.get("container")
        n = (getattr(inner.scene, "containers", None) or {}).get(cid)
        if n is None:
            return f"no body of {cid} in this scene"
    if all(had.values()) and cls != "place":
        return "both hands are full"
    if cls == "recap":
        return _cap(port, sess, n, cid, kind, had)
    if kind != "tool lies":
        holds = [h for h, x in had.items() if x == n]
        if (cls == "place") != (len(holds) == 1):
            return f"it is in {len(holds)} hands"
        if ctx.get("clamp") and cls != "place":
            return "a clamp's jaws have it"
        why = closed(inner, n, ctx) if kind == "lies" else ""
        if why:
            return why
        d = F.item(sess, cid)
        if cls == "uncap" and not inner.cap_on(n):
            return "it is not closed"
        if cls != "place" and d["tilt"] > 10.0:
            return "it does not stand upright as the verb begins"
        cap = [f"{n}_cap"] if f"{n}_cap" in inner.env.scene.keys() and inner.cap_on(n) else []
        rides = [r[0] for r in A._god()[2]._riders(inner, n, [float(c) for c in inner.pose(n)[0]]) if r[0] not in cap]
        if rides:
            return f"it carries {rides[:2]}"
        along = tuple(cap)
    p0, R0 = np.asarray([float(c) for c in inner.pose(n)[0]]), RW.quat_mat(inner.pose(n)[1])
    boxes = [b for b in (RW.item_box(inner, k) for k in (n, *along)) if b is not None]
    if not boxes:
        return "its size is not known"
    want = away_m(cls, kind, seed)
    out = dict(n=n, cid=cid, along=along, kind=kind, cls=cls, want=want, boxes=boxes, p0=p0, R0=R0, foot=None)
    if cls == "place":
        to = (ctx.get("plan") or {}).get("to")
        t = inner.scene.target(dict(to), cid) if to else None
        if t is None:
            return "the place is not in this scene"
        anchor, out["hand"] = [float(c) for c in t.rest_w], holds[0]
        if kind == "beside":
            return _beside(port, sess, out, d, t, anchor, want)
    elif kind == "tool lies":
        lo = bounds(R0, p0, R0, boxes)[0]
        anchor = [float(p0[0]), float(p0[1]), float(p0[2] + lo[2])]
    else:
        anchor = [float(c) for c in d["base"]]
        out.update(foot=[float(c) for c in F.at(sess, d["base"])], stood=F.at_place(d["where"]))
    main = boxes[0]
    lo, hi = bounds(tipped(R0, 0.0, *(main[2], main[1]) if kind == "tool lies" else ()), p0, R0, boxes)
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    out.update(anchor=anchor, size=size, spots=spots(port, sess, anchor, want, seed, size, {n, f"{n}_cap", *along}, most_m(cls, kind)), looked=f"{1e3 * size[0]:.0f} x {1e3 * size[1]:.0f} mm")
    return out


def beside_spots(points, goal, want, off, r, near, height, most=math.inf) -> list:
    """[(x, y, z)] where a thing (radius r) can stand off its place (not nearer than `off`), the ones as far from it as drawn first.  near: [(x, y, radius)]; height(x, y, radius) -> z of the flat surface, or None."""
    out = []
    for x, y in candidates(points, goal, want, most):
        if math.dist((x, y), goal[:2]) < off or any(math.dist((x, y), q[:2]) < 0.04 for q in out) or any(math.dist((x, y), o[:2]) < o[2] + r + ROOM_M for o in near):
            continue
        z = height(x, y, r + 0.005)
        if z is not None and -BELOW_M <= z - goal[2] <= ABOVE_M:
            out.append((x, y, z))
        if len(out) >= 4 * ASKED:
            break
    return out


def _beside(port, sess, out, d, t, anchor, want):
    """A place whose thing stands upright off its place, in no hand."""
    from rua.skills.place.reward import tolerance

    inner, r, h = port._inner(), float(d["r"]) or 0.02, float(d["h"])
    st = port.SC.stations(inner).get(port.body[2]) or {}
    if not st.get("origin_xy"):
        return "the station has no line"
    o, at = [float(c) for c in port.SC.env_origin(inner)], [float(c) for c in st["origin_xy"]]

    def height(x, y, rr):
        z = A._flat(x + o[0], y + o[1], anchor[2] + o[2] + h + 0.12, rr, depth=h + 0.12 + BELOW_M + 0.02)
        return None if z is None else z - o[2]
    off = float(tolerance(inner, out["n"], t)) + OFF_M
    here = beside_spots(AS.grid((at[0] - o[0], at[1] - o[1]), float(st.get("facing_yaw") or 0.0)), anchor, want, off, r, others(port, {out["n"], f"{out['n']}_cap"}, anchor[2]), height, most_m("place", "beside"))
    here = [(x, y, z, 0.0) for x, y, z in here if reached(sess, (x, y, z + 0.5 * h))]
    out.update(anchor=anchor, spots=here[:ASKED], size=(h, 2 * r), looked=f"{2e3 * r:.0f} mm across, {len(here)} free", base_m=float(d["spec"].get("base_offset_m") or 0.0), off=off)
    return out


def _cap(port, sess, n, cid, kind, had):
    """A recap whose open cap lies on its side, where it lies now (the helper has laid it at a place with room for a hand)."""
    from rua.skills import _cap_over as CO, _facts as F, _reward as RW

    inner, c = port._inner(), f"{n}_cap"
    if c not in inner.env.scene.keys() or inner.cap_on(n) is not False:
        return "its cap is not off"
    if c in had.values() or n in had.values():
        return "a hand holds the cap or its container"
    if float(inner.tilt_deg(inner.pose(n)[1])) > 10.0:
        return "the container does not stand"
    B, k = CO.body(sess), F.item(sess, cid).get("cap") or {}
    if B is None or not hasattr(B, "take") or not k or not B.grips_for(2.0 * float(k["r"]), float(k["h"])):
        return "no grip of this body is known for a cap of that size on its side"
    p0, R0, b = np.asarray([float(x) for x in inner.pose(c)[0]]), RW.quat_mat(inner.pose(c)[1]), RW.item_box(inner, c)
    if b is None or R0[2, 2] < 0.94:
        return "the cap does not lie top up as the verb begins"
    lo, hi = bounds(R0, p0, R0, [b])
    x, y, z = float(p0[0] + 0.5 * (lo[0] + hi[0])), float(p0[1] + 0.5 * (lo[1] + hi[1])), float(p0[2] + lo[2])
    return dict(n=c, cid=cid, along=(), kind=kind, cls="recap", want=0.0, anchor=(x, y, z), boxes=[b], p0=p0, R0=R0, size=(float(hi[0] - lo[0]), float(hi[2] - lo[2])),
                spots=[(x, y, z, math.radians(15.0 * ((sum(map(ord, c)) + 7 * i) % 24))) for i in range(FACINGS)], looked="where it lies")


def _make(port, sess, w, spot, was) -> str:
    """"" when it lies (stands) there at rest and an empty hand can take it, else what is wrong."""
    from rua.skills import _cap_over as CO, _facts as F

    from . import heldstart as HS

    inner, n, kind, (x, y, z, psi) = port._inner(), w["n"], w["kind"], spot
    with A._Hold(port):
        if w["cls"] == "place":
            A._walk_pose(port)                             # the arms away from the spot first
        if kind == "tool lies":
            undock(inner, n)
        if kind == "beside":
            AS.set_down(inner, n, (x, y, z), w["base_m"])
        else:
            R = tipped(w["R0"], psi, *(w["boxes"][0][2], w["boxes"][0][1]) if kind == "tool lies" else ())
            lo, hi = bounds(R, w["p0"], w["R0"], w["boxes"])
            write(inner, n, (x - 0.5 * (lo[0] + hi[0]), y - 0.5 * (lo[1] + hi[1]), z - lo[2]), R, w["along"])
        if w["cls"] == "place":
            HS.Go(port, sess, None).act("hand", hand=w["hand"], shape="open")
            A.ready_pose(port)
        if not comes_to_rest(inner, n):
            return "it does not come to rest"
        why = lies_there(inner, w, (x, y, z)) or ("a hand holds it" if n in A.hands_hold(port) else "")
        if why:
            return why
        gone = A.disturbed(port, was.snap, held=[n, f"{n}_cap", *w["along"]])
        if gone:
            return f"moved {gone[:3]}"
        if w["cls"] == "recap":
            r = framed(sess, lambda: CO.lying(sess, F.item(sess, w["cid"])))
            return "" if r and "none" not in r else f"no hand takes it from its side and has it over the mouth ({'no grip is known for it' if r is None else str(r['none']) + ' looked at'})"
        w["clear"] = framed(sess, lambda: clear_hands(port, sess, w))
        if not w["clear"] and any(x is None for x in (w.get("upright") or {}).values()):
            return "no hand that takes it as it lies stands clear with it upright at its place"
        return "" if w["clear"] else "no empty hand stands clear over it as it lies and gets there"


def lies_there(inner, w, at) -> str:
    """"" when the thing lies (stands) as it was meant to, near the spot, on that surface."""
    from rua.skills import _reward as RW

    n, kind = w["n"], w["kind"]
    b, tilt = RW.item_box(inner, n), float(inner.tilt_deg(inner.pose(n)[1]))
    e = np.abs(np.asarray(b[1])) @ np.asarray(b[2])
    side, low = math.dist([float(c) for c in b[0][:2]], at[:2]), float(b[0][2] - e[2]) - at[2]
    if side > NEAR_SPOT_M + (0.03 if w["along"] else 0.0) or not -max(0.015, float(e[2])) <= low <= 0.015:      # a tool's bound is wider than the tool: its middle stays over the surface
        return f"it came to lie {1e3 * side:.0f} mm off, {1e3 * low:.0f} mm over the surface"
    if kind in ("lies", "cap on its side") and not LIES_DEG[0] <= tilt <= LIES_DEG[1]:
        return f"it does not lie on its side: tilt {tilt:.0f} deg"
    if kind == "beside" and (tilt > AS.STAYS_DEG or math.dist([float(c) for c in inner.pose(n)[0]][:2], w["anchor"][:2]) < w["off"] - 0.005):
        return f"it does not stand beside its place: tilt {tilt:.0f} deg"
    return ""


@contextlib.contextmanager
def without(ses, names):
    """While this lasts, the robot's own look at the room leaves these things out (bodies.stands_so asks where a hand has room that HOLDS the thing by then).  12-24, lab 1: a bottle that lay
    beside its place was itself what the hand had no room for: "at no height" for both hands, and the left one stood it upright there 2 of 2.  A body without that look: nothing is done."""
    f = getattr(ses, "_finder", None)
    r = f._room() if f is not None and hasattr(f, "_room") else None
    if r is None:
        yield
        return
    was, near, out = vars(r).get("near"), r.near, {}

    def left(*a):
        rows = near(*a)
        for k in rows:
            if int(k) not in out:
                out[int(k)] = f.name(r.name(k)) in names
        return rows[[not out[int(k)] for k in rows]] if len(rows) else rows

    r.near = left
    try:
        yield
    finally:
        if was is None:
            del r.near
        else:
            r.near = was


def _has_room(sess, hand, xyz, R, shape, wide, skip) -> bool:
    ad = sess.ad
    if not hasattr(ad, "stands_so"):
        return True
    from rua.skills import _fallen as FL, _near_ways as NW

    with without(sess.bs, skip) if FL.on() else contextlib.nullcontext():
        return NW.counted(lambda: bool(ad.stands_so(sess.bs, hand, xyz, R, shape, wide)["room"]))


def rights(sess, hand, rows, base, top, goal, wide, skip) -> dict | None:
    """Can that hand, which takes the lying thing (base, top: the middles of its ends, action frame) in one of these ways (rows of ways()), have it standing upright with its base at goal?
    {"from_m": the least height above the base at which it holds it there, "way": the row} or None.  The thing turns with the hand, so the way it is taken says how the hand stands then, but for a turn
    about the upright axis; a hand on its side needs room under it, on one side more than on the other.  Seen in lab 5, 12-23: a jar 78 mm tall taken 39 mm above its base: the wrist 8 mm in the pad when it
    stood; taken 62 mm above it: set down, judged OK; a vial 32 mm tall: at no turn.  Nothing moves."""
    from rua.host2 import hand_words as HW
    from rua.skills import _clear_turn as CT, _facts as F, _fallen as FL

    C, pts, ad = F.closing(sess), F.shape_points(sess), sess.ad
    base, top, goal = (np.asarray([float(c) for c in p], float) for p in (base, top, goal))
    tall = float(np.linalg.norm(top - base))
    D, turns, best = CT.upright(top - base), CT.TURNS_DEG + CT.FINE_DEG + CT.FURTHER_DEG, None
    between = tuple(d for d in range(-175, 180, 5) if d not in turns)      # 12-24: a 15 mL tube between its neighbours: 85 mm at one yaw of the lying tube, "at no height" 8 deg further; the gap was narrower than the 15 deg of the first round
    zs = [float(goal[2]) + float(s) for s in np.arange(tall - END_M, min(0.3 * tall, tall - END_M) - 1e-6, -0.004)]
    at = [float(goal[0]), float(goal[1])]
    for some in (turns, between) if FL.on() else (turns,):                  # HOST2_FALLEN_SAYS
        for row in rows[:WAYS_ASKED]:
            ypr, shape = row[1], row[2]
            of = C.of_hand(pts[shape], hand)
            Rs = [CT._rz(t) @ D @ np.asarray(HW.rot_ypr(*(float(a) for a in ypr)), float) for t in some]
            low = ad.low_clear(sess.bs, hand, at, zs, [(shape, of, R) for R in Rs], wide, skip, opens={shape: wide})      # the fingers are closed on it all the way
            none = []                                                                              # the turns that had no room
            for z, R, d in sorted(((z, R, d) for z, R, d in zip(low or (), Rs, some) if z is not None), key=lambda r: r[0]):
                if best is not None and z - goal[2] >= best["from_m"] - 1e-6 or len(none) >= (MORE_ASKED if FL.on() else ENDS_ASKED):
                    break
                if len(none) >= ENDS_ASKED and any(abs((d - x + 180) % 360 - 180) < APART_DEG for x in none):
                    continue
                q = HW.quat(R)
                if _has_room(sess, hand, HW.shift([*at, float(z)], q, of, -1.0), HW.rot(q), shape, wide, skip):
                    best = dict(from_m=round(float(z - goal[2]), 3), way=row, tall_m=round(tall, 3))
                    break
                none.append(d)
        if best is not None:
            break
    return best


def clear_hands(port, sess, w) -> list:
    """The empty hands that stand clear with their grip point on the thing as it lies and get there; a body that cannot say: those whose arm gets there.  For a place also: that can have it upright at
    its place (rights; w["upright"]: what was found for each hand asked)."""
    from rua.skills import _facts as F, _reward as RW

    ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()
    b, o = RW.item_box(inner, w["n"]), [float(c) for c in port.SC.env_origin(inner)]
    mid, out = [float(c) for c in bs.to_action(np.asarray(b[0], float) + np.asarray(o))], []
    k, turns = int(np.argmax(b[2])), None
    if w["kind"] in ("lies", "tool lies") and w["size"][0] > LONG * w["size"][1]:
        e = np.asarray(b[1], float)[:, k] * float(b[2][k])
        turns = across(*([float(c) for c in bs.to_action(np.asarray(b[0], float) + s * e + np.asarray(o))] for s in (-1.0, 1.0)))
    for h in reached(sess, b[0]):
        if ad.holding(bs, h) or ad.gripped(bs, h):
            continue
        r = ways(sess, h, mid, float(w["size"][1]), (w["n"], f"{w['n']}_cap"), turns)
        if r is None or r and way_there(sess, h, mid, r):
            out.append(h)
            if r and w["cls"] == "place" and w["kind"] == "lies":
                d = F.item(sess, w["cid"])
                ends, goal = [F.at(sess, d[k]) for k in ("base", "top")], F.at(sess, w["anchor"])
                x = rights(sess, h, r, *ends, goal, float(w["size"][1]), (w["n"], f"{w['n']}_cap"))
                if x and x["from_m"] > 0.5 * x["tall_m"]:          # so far from its middle: does the hand stand clear over it there, as it lies?
                    s = x["from_m"] / x["tall_m"]
                    p = [float(a) + s * (float(b_) - float(a)) for a, b_ in zip(*ends)]
                    there = ways(sess, h, [p[0], p[1], mid[2]], float(w["size"][1]), (w["n"], f"{w['n']}_cap"), turns) or []
                    if not any(tuple(v[1:3]) == tuple(x["way"][1:3]) for v in there):          # clear over its middle that way, but not up here: the ways it has here
                        x = rights(sess, h, there, *ends, goal, float(w["size"][1]), (w["n"], f"{w['n']}_cap"))
                w.setdefault("upright", {})[h] = x
                w["ends"] = ends
                if x is None:
                    out.pop()
    return out


def _told(sess, cls, at=None) -> None:
    """The step counts from the scene as it is now.  at: (name, place) of a thing that is to be picked up: that is where it stood when the step began.  For an uncap and a recap nothing is changed in what the
    judge compares with: the container's own place stays the one it had."""
    if at is not None and isinstance(sess.ctx.get("pre_pos"), dict):
        sess.ctx["pre_pos"][at[0]] = at[1]
    if hasattr(sess, "_turned_in"):
        sess._turned_in.clear()
    if hasattr(sess, "_reward_at"):
        sess._reward_at("start")
