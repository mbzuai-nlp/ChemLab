"""Where the open hand's grip point is and how low it gets over a surface, per hand shape and way of holding the hand.

Geometry of the hand alone, from the URDF model (kin.py) with the fingers at the shape's open end: used by the step facts
(rua/skills/_facts.py) through low_table() and grip_from_point().  Two numbers of it were measured in the simulator (spec.MEASURED:
the open hand palm down touches at 117 mm, palm sideways at 44 mm) and set the two margins below."""
from __future__ import annotations

import functools
import math
import os

from . import spec as S                  # numpy and the kinematics only where they are used: the manual imports this file, and the cards are made without them

FINGER_END_M = {"thumb": 0.0043, "index": 0.006, "middle": 0.006}       # how far a finger's end reaches past its tip point, sideways to the finger
PALM_EDGE_M = 0.044                                                     # palm sideways: the palm's lower edge under the grasp point (measured)
OPEN_MOUTH_M = (-0.007, 0.0, -0.053)     # open / power, value 1: midway between the thumb pad and the finger pads, hand frame, from the grasp point
GRIP_AT = dict(S.GRIP_AT, nip=S.NIP_POINT_HAND_M)      # a shape whose pads meet elsewhere than midway between them when open: tip measured, nip half closed (12 mm things: 12 mm further from the palm than midway open)
CLOSES_TO = 0.8                          # low_table looks at the hand from open to here: on a thing of 6 mm and more the fingers stop before
WAYS = (("palm sideways", 0.0, -90.0), ("palm down", 0.0, 0.0), ("pitch 15", 15.0, 0.0), ("pitch 45", 45.0, 0.0), ("pointing down", 90.0, 0.0))


def _rot(p, r):
    import numpy as np

    cp, sp, cr, sr = math.cos(math.radians(p)), math.sin(math.radians(p)), math.cos(math.radians(r)), math.sin(math.radians(r))
    return np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def _links(shape, t):
    """(link, a point on it) -> that point of the left hand, hand frame, from the grasp point, with the fingers closed as far as t."""
    import numpy as np

    names = [f"left_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
    s = S.SHAPES[shape]
    q = {n: float((v + ((s["closed"] or s["open"])[i] - v) * t) * k) for i, (n, v, k) in enumerate(zip(names, s["open"], S.CURL_SIGN["left"]))}
    T, _F = _kin().fk(q)
    Rp, pp = T["left_hand_palm_link"]
    M = np.array(S.PALM_IN_HAND["left"])

    def at(link, p):
        R, o = T[f"left_hand_{link}_link"]
        return M @ (Rp.T @ (o + R @ np.array(p) - pp) - np.array([S.GRASP_X_M, 0.0, 0.0]))
    return at


@functools.lru_cache(maxsize=None)
def _pad(shape, t, finger):
    """Where a digit's pad is (the inner face it holds with), as _open_points gives the tips."""
    return _links(shape, t)(*S.SHAPE_PADS.get(shape, {}).get(finger, S.PAD_POINTS[finger]))


@functools.lru_cache(maxsize=None)
def _open_points(shape, t=0.0) -> tuple:
    """({finger: tip}, grip point), left hand, hand frame, from the grasp point; t: how far the fingers have closed (0 = the shape's open end, 1 = closed on nothing)."""
    import numpy as np

    at = _links(shape, t)
    tips = {f: at(*S.TIP_POINTS[f]) for f in S.TIP_POINTS}
    g = GRIP_AT.get(shape)
    if g is not None:
        return tips, np.array(g) - np.array([S.GRASP_X_M, 0.0, 0.0])
    pads, faced = S.SHAPE_PADS.get(shape, S.PAD_POINTS), S.OPPOSING.get(shape, ("index", "middle"))
    return tips, 0.5 * (at(*pads["thumb"]) + sum(at(*pads[f]) for f in faced) / len(faced))


@functools.lru_cache(maxsize=None)
def _kin():
    from . import kin as KM

    return KM.Kin()


# 12-22: where the tips of nip come together on something 0.6 to 3 mm thin, in the frame of grip_from_point (left hand; the URDF's closing arcs, checked in
# test_scrape3_1222): 4 mm further back and 5 mm lower than the half open hand's grip point; with that one at a spatula's flat blade the thumb ended beside it (0 N)
SHUT_AT = {"nip": (-0.0081, -0.0275, -0.0774)}


def grip_from_point(shape) -> list:
    """The open hand's grip point from the grasp point (hand frame, left hand; right hand: y negated)."""
    return [round(float(c), 4) + 0.0 for c in _open_points(shape)[1]]


# HOST2_WIDE_HOLD: how much further out from the palm than the open hand's grip point the middle of an upright round thing 80 to 110 mm across is when the closed hand holds it.  Measured in the simulator
# by hand on a full 101 mm bottle (1482 g), palm to the side: power 20 to 30 mm out 8 of 9 held, 17 mm 7 of 9, 36 mm 1 of 2, 0 to 14 mm 1 of 10; pinch 0 to 8 mm out 6 of 6
WIDE_OUT_MM, WIDE_ROUND_MM = {"power": 24.0, "pinch": 5.0}, (80.0, 110.0)


def wide_out(shape, wide_mm) -> float | None:
    """WIDE_OUT_MM of a thing this wide; None: not measured."""
    return WIDE_OUT_MM.get(shape) if WIDE_ROUND_MM[0] <= wide_mm <= WIDE_ROUND_MM[1] else None


def finger_end() -> list:
    """HOST2_FINGER_AT: the end of the straight index finger in shape point, from the grasp point (hand frame, left hand; right hand: y negated)."""
    return [round(float(c), 4) + 0.0 for c in _links("point", 0.0)(*S.TIP_POINTS["index"])]


def ways_of(hand) -> list:
    """WAYS for this hand: [(way, pitch_deg, roll_deg)] (the palm sideways looks to the other hand)."""
    return [(w, p, r if hand == "left" else -r) for w, p, r in WAYS]


def of_hand(p, hand) -> list:
    """A point given for the left hand, for this hand."""
    return [p[0], p[1] if hand == "left" else -p[1], p[2]]


@functools.lru_cache(maxsize=None)
def low_table() -> dict:
    """{shape: {"opens_mm": largest opening, way: mm}}: how far above a level surface the open hand's grip point is when the hand's lowest part touches it,
    while the hand is open or closes (the fingertips of nip and power go down as they close)."""
    out = {}
    for shape in ("power", "pinch", "tip", "nip"):
        g = _open_points(shape)[1]
        row = {"opens_mm": round(1e3 * S.SHAPES[shape]["aperture"][0][1])}
        for name, p, r in WAYS:
            R = _rot(p, r)
            low = min(float((R @ v)[2]) - FINGER_END_M[f] for t in (0.0, 0.2, 0.4, 0.6, CLOSES_TO) for f, v in _open_points(shape, t)[0].items())
            if name == "palm sideways":
                low = min(low, -PALM_EDGE_M)
            row[name] = int(round(1e3 * (float((R @ g)[2]) - low)))
        out[shape] = row
    return out


FINGER_FACE_M = 0.009                    # from a finger's middle line to its inner face (spec.PAD_POINTS)


def under_top(shape, way, r_m) -> float | None:
    """How far (m) the open hand's grip point can be below the top of a thing of radius r_m that stands under its fingers, before the fingers lie on that top; None for a
    way in which the fingers do not go over it (palm sideways, pointing down).  From the front as from above: palm down, the fingers reach on over the thing."""
    pitch = {"palm down": 0.0, "pitch 15": 15.0, "pitch 45": 45.0}.get(way)
    if pitch is None:
        return None
    p = math.radians(pitch)
    return (-float(_open_points(shape)[1][2]) - FINGER_FACE_M) / math.cos(p) - r_m * math.tan(p)


FINGER_GAP_M = 0.031                     # free width between the two fingers the thumb closes between (power, pinch: spec.SHAPES)
SIDE_PINCH_OVER_M = 0.030                # HOST2_SIDE_PINCH: a pinch from the side on a thing up to this wide ends with its digits 12 mm apart beside it (23 mm vials 13 of 16 lost, a 12 mm stem 14 of 15)


def between_fingers(shape, way, wide_m) -> bool:
    """True when an upright thing of this width goes into the gap between the hand's two fingers instead of against them: the thumb closes between the two (power,
    pinch), and with the palm down or back they stand side by side across the thing; palm sideways they stand one above the other along it."""
    if way == "palm sideways":
        return shape == "pinch" and wide_m <= SIDE_PINCH_OVER_M and os.environ.get("HOST2_SIDE_PINCH", "0") == "1"
    return shape in ("power", "pinch") and wide_m < FINGER_GAP_M


@functools.lru_cache(maxsize=None)
def ends_below(shape, wide_mm) -> tuple:
    """(thumb, fingers): how far (mm) the ends of the digits that hold are below the shape's grip point, palm down, when their pads are wide_mm apart: the 27B, palm down with the
    grip point at the middle of a bottle's cap, had the thumb's end on the bottle under the cap 3 times of 3."""
    t = S.aperture_to_t(shape, 1e-3 * wide_mm)
    tips, g = _open_points(shape, t)[0], _open_points(shape)[1]
    return tuple(max(0, int(round(-1e3 * min(float((tips[f] - g)[2]) for f in fs)))) for fs in (("thumb",), S.OPPOSING.get(shape, ("index", "middle"))))


def up_in_hand(pitch, roll) -> list:
    """The vertical, seen from the left hand's frame, for a hand turned by this pitch and roll (WAYS); a right hand's is the same with its roll negated."""
    return [float(c) for c in _rot(pitch, roll)[2]]


# (rua/skills/_levels.py apart_most): palm to the side, how far the thumb's and the finger's push on a cap may lean apart.  From this hand's closings on screwed caps in run2 + run3 + the two
# exams of 12-23, at the heights the facts named: pinch up to 20 deg gripped 101 of 104, more 0 of 9; power up to 10 deg 4 of 4, more 0 of 6; tip up to 10 deg 23 of 28, more 1 of 7; nip 6 of 10 (none more).
# With the palm down there is no such border (more than 20 deg: 14 of 21 gripped).
LOW_END_M = {"pinch": 0.002}      # (HOST2_CAP_LOW_END, read in rua/skills/_levels.py): this shape misses at the lowest heights at which thumb and finger should meet a cap's side (run4: 17 of 22 there, 60 of 60 from 2 mm over it)
APART_DEG = {"pinch": 20.0, "power": 10.0, "tip": 10.0, "nip": 10.0}
LETS_GO_SHAPES = ("nip",)      # the shapes in which this hand lets a cap go gently between two grips of a turn (rua/host2/lets_go.py on(); a test holds the two together)
LOW_TRIED = dict(wide_mm=20.5, high_mm=10.5, what="20 mL vial", low=(0, 9), over=(1, 3), how="the vial turned 10 to 167 deg along or fell over", named=(36, 38))      # by hand, the lab's own thread, standing
#                                   free on a hood pad, one hand, turn 360 with regrip, HOST2_TURN_LETS_GO=1: grip point at the cap's middle: tip 15 deg 0 of 3, nip 15 deg 0 of 3, nip 25 deg 0 of 3; 2 mm over it tip 15 deg
#                                   1 of 3; at the named heights (4, 5 and 9 mm over it) 32 of 33 in lab 1, 4 of 5 in lab 5; nip 24 of 25, tip 12 of 13; 11 of the 38 sent as the policy sends it (move with the open hand, then close).  Both tips press on the cap alone (4 N each) at every one of these heights: what goes wrong low down is not a touch of the glass
ENDS_MOST_MM = (13.0, 8.0)        # (HOST2_CAP_LEVEL, read in rua/skills/_levels.py ends_most): palm down, first turns at named heights whose finger end stood 15 mm or more over the thumb's: 7 of 27 took the
#                                   cap off (42 and 46 mm caps 2 of 20, 58 mm 5 of 7), 12 mm (68 mm cap, power, 15 deg down) 14 of 14; nothing named lies between the two.  Second number: how far
#                                   an end may hang below the cap's foot: more than 8 mm 21 of 48, up to 8 mm 167 of 243 (run4 to round 30 10 of 19 against 47 of 68, after it 4 of 10 : 81 of 113, run5 + exams 7 of 19 : 39 of 62)

# 12-22: the ways of holding a hand that are looked at for a cap: pitch 25 beside WAYS, because a thing 7 mm high lies level between the two tips of nip only at about 20 .. 30 deg
CAP_WAYS = WAYS[:3] + (("pitch 25", 25.0, 0.0),) + WAYS[3:]
OVER_MM = tuple(range(-12, 71))          # heights of the grip point over the middle of the thing at which meets() looks
STEPS = 91                               # positions of a closing digit (under 1 mm apart at its end)


@functools.lru_cache(maxsize=None)
def _skin(finger):
    """(points, outward normals) of the last link of a digit, about one a mm2, link frame of the left hand: the convex hull that touches things in the simulator (finger_ends.json)."""
    import json
    import os

    import numpy as np
    from scipy.spatial import ConvexHull

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finger_ends.json"), encoding="utf-8") as f:
        v = 1e-3 * np.asarray(json.load(f)["thumb" if finger == "thumb" else "finger"], float)
    h = ConvexHull(v)
    a, b, c = v[h.simplices[:, 0]], v[h.simplices[:, 1]], v[h.simplices[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(1e6 * area.sum())
    k = np.minimum(np.searchsorted(np.cumsum(area), (np.arange(n) + 0.5) / n * area.sum()), len(area) - 1)
    u, w = (0.5 + 0.7548776662466927 * np.arange(n)) % 1.0, (0.5 + 0.5698402909980532 * np.arange(n)) % 1.0       # evenly spread, the same every time
    u, w = np.where(u + w > 1.0, 1.0 - u, u)[:, None], np.where(u + w > 1.0, 1.0 - w, w)[:, None]
    return a[k] + u * (b[k] - a[k]) + w * (c[k] - a[k]), h.equations[k, :3]


@functools.lru_cache(maxsize=None)
def _ends(shape, i) -> dict:
    """{digit: (its last link's origin, its axes as rows)}, hand frame of the left hand from the grasp point, at step i of STEPS of the closing."""
    import numpy as np

    at, out = _links(shape, i / (STEPS - 1.0)), {}
    for f, (link, _p) in S.PAD_POINTS.items():
        o = np.asarray(at(link, (0.0, 0.0, 0.0)), float)
        out[f] = (o, np.array([np.asarray(at(link, e), float) - o for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]))
    return out


@functools.lru_cache(maxsize=512)
def meets(shape, wide_mm, high_mm, up) -> dict | None:
    """12-22: where the digits of a closing hand meet an upright round thing (a cap) whose axis goes through the grip point, for each height of the grip point over its middle.
    up: the vertical in the left hand's frame (up_in_hand; a right hand: its y negated), a tuple.  None: the shape does not open that wide.  Else {"rows": {height over the middle (mm):
    {digit: (its end's height over the middle, mm; how many degrees down it pushes the thing; the height of the touch over the middle, mm) or None (never touches it)}},
    "way": [(mm beside the grip point, lowest point there under / over the grip point, mm)] of the digits while they close that far (and of the palm's edge)}.
    Why: a finger's end is round and slants: palm down, nip's index stood on the upper edge of a 7 mm high cap and pushed it 26 deg down, the thumb low on its side; of 6 lifts 3 lost it
    (simulator), while the fact, from the ends' heights alone, called these heights good."""
    import numpy as np

    if 1e3 * S.SHAPES[shape]["aperture"][0][1] < wide_mm + 3.0:
        return None
    u, g, r, h2 = np.asarray(up, float), np.asarray(_open_points(shape)[1], float), 0.5e-3 * wide_mm, 0.5e-3 * high_mm
    o = 1e-3 * np.asarray(OVER_MM, float)
    lo, hi = -o - h2, -o + h2                                          # the thing's foot and top from the grip point
    rows, ways = {k: {} for k in OVER_MM}, []
    near = int((STEPS - 1) * S.aperture_to_t(shape, min(S.SHAPES[shape]["aperture"][0][1], 1e-3 * wide_mm + 0.030)))
    if abs(float(u[1])) > 0.7:                                          # palm sideways: the palm's lower edge, as far beside as the palm is
        ways.append((1e3 * abs(float(g[2])), 1e3 * (-PALM_EDGE_M - float(u @ g))))
    for f in ("thumb",) + tuple(S.OPPOSING.get(shape, ("index", "middle"))):
        P, N = _skin(f)
        left, found, low7 = np.ones(len(o), bool), [None] * len(o), []
        for i in range(STEPS):
            if i < near and i % 3:                                      # far open: every third step is enough
                continue
            o0, M = _ends(shape, i)[f]
            d = o0 + P @ M - g
            z = d @ u
            rho = np.sqrt(np.maximum(0.0, (d * d).sum(1) - z * z))
            if i % 6 == 0:
                low7.append((i, z, rho))
            m = np.nonzero(rho <= r)[0]
            if len(m):
                zm = z[m]
                hit = left & ((zm[None, :] >= lo[:, None]) & (zm[None, :] <= hi[:, None])).any(1)
                for k in np.nonzero(hit)[0]:
                    c = m[(zm >= lo[k]) & (zm <= hi[k])]
                    b = c[int(np.argmin(rho[c]))]
                    down = -float((N[b] @ M) @ u)
                    found[k] = (i, 1e3 * (float(z.min()) + o[k]), math.degrees(math.asin(max(-1.0, min(1.0, down)))), 1e3 * (float(z[b]) + o[k]))
                left &= ~hit
                if not left.any():
                    break
        stop = min((x[0] for x in found if x), default=STEPS)
        for i, z, rho in low7:                                          # how low it comes on its way, by the distance beside the axis
            if i <= stop:
                q = (rho / 0.005).astype(int)
                ways += [(5.0 * b + 2.5, 1e3 * float(z[q == b].min())) for b in np.unique(q[q < 16])]
        for k, x in zip(OVER_MM, found):
            rows[k][f] = None if x is None else (x[1], x[2], x[3])
    best = {}
    for d, z in ways:
        best[d] = min(z, best.get(d, 9e9))
    return {"rows": rows, "way": sorted(best.items())}


if __name__ == "__main__":
    for k, v in low_table().items():
        print(k, grip_from_point(k), v)


def ends_at() -> dict:
    """{shape: the smallest opening (mm) of its two pads, closed on nothing} (spec.SHAPES, measured)."""
    return {k: round(1e3 * S.SHAPES[k]["aperture"][-1][1], 1) for k in ("power", "pinch", "tip", "nip")}


def ends_shut() -> dict:
    """{shape: how far (mm) the lowest digit's end is below the grip point, palm down, after hand(.., value -1) on nothing}: at the joints' end (t 1, session._do_hand), where the digits of a pinch
    have passed each other (its pads read 27 mm again), not at the table's smallest opening.  Without the shapes whose ends are above the grip point then (power: a fist)."""
    out = {}
    for k in ("pinch", "tip", "nip", "power"):
        tips, g = _open_points(k, 1.0)[0], _open_points(k)[1]
        low = int(round(-1e3 * min(float((p - g)[2]) for p in tips.values())))
        if low > 0:
            out[k] = low
    return out


def ends_run(shape) -> dict:
    """HOST2_SLIDE_RUN: {"fingers", "thumb": how far that end goes (m; hand frame, left hand) from the open hand to the end of the closing on nothing}."""
    a, b = _open_points(shape)[0], _open_points(shape, 1.0)[0]
    f = S.OPPOSING.get(shape, ("index", "middle"))
    return {"fingers": sum(b[k] - a[k] for k in f) / len(f), "thumb": b["thumb"] - a["thumb"]}


def slips(shape: str, wide_m: float) -> bool:
    """a thing this wide does not stay between the pads of this shape (spec.SLIPS_BELOW_M, measured; HOST2_THIN_FACT=2: SLIPS_BELOW_2_M, measured on 12 mm too)."""
    import os

    return wide_m < (S.SLIPS_BELOW_2_M if os.environ.get("HOST2_THIN_FACT") == "2" else S.SLIPS_BELOW_M).get(shape, 0.0)
