"""Where this hand's grip point is and how low the open hand gets over a surface, per hand shape and way of holding the hand: what
rua/bodies/unitree_g1d_dex3/closing.py says for the first body, read by the step facts (rua/skills/_facts.py), by the short manual and
through it by rua/host2/hand_words.py.  Frame: the hand's own (x along the fingers, y to the left, z the way the back of the hand faces), from the
point the body's move places (spec.GRASP_POINT); left hand, the right hand is its mirror image (y negated)."""
from __future__ import annotations

import functools

from . import spec as S

WAYS = (("palm sideways", 0.0, -90.0), ("palm down", 0.0, 0.0), ("pitch 15", 15.0, 0.0), ("pitch 45", 45.0, 0.0), ("pointing down", 90.0, 0.0))      # name, pitch, roll of the left hand
# the middle between the pads when they are as far apart as what the shape usually holds is wide (robot model; the middle moves as the fingers close, up to 8 mm to the closed hand)
HOLDS_MM = {"pinch": 40, "tip": 15, "tripod": 56, "nip": 12, "lateral": 15}
GRIP_M = {"pinch": (0.021, -0.023, -0.03), "tip": (0.019, -0.021, -0.027), "tripod": (0.021, -0.014, -0.031), "nip": (0.045, -0.013, 0.005), "lateral": (-0.008, -0.032, -0.003)}
# mm above a level surface at which the open hand's grip point is when its lowest part touches that surface (fully open): the maker's collision meshes, checks/hand_low.py
LOW_MM: dict = {
    "power": {"palm sideways": 56, "palm down": 77, "pitch 15": 58, "pitch 45": 30, "pointing down": 105},
    "tripod": {"palm sideways": 70, "palm down": 42, "pitch 15": 18, "pitch 45": 13, "pointing down": 79},
    "tip": {"palm sideways": 77, "palm down": 42, "pitch 15": 19, "pitch 45": 16, "pointing down": 78},
    "nip": {"palm sideways": 95, "palm down": 15, "pitch 15": 9, "pitch 45": 3, "pointing down": 54}}


LIFTS_COUNTED = False       # "in earlier runs N of M lifts .. left it behind" (host2/left_behind.py, grip_slant.py, grip_narrow.py) counts lifts of the first body's three-fingered hand: not said of this one until its own are counted


def grip_from_point(shape) -> list:
    """The grip point of a shape: where the pads meet round what it holds (GRIP_M); every other shape (open, power, hook, point): the point itself."""
    return [float(v) for v in GRIP_M.get(shape, (0.0, 0.0, 0.0))]


def ways_of(hand) -> list:
    """WAYS for this hand: [(way, pitch_deg, roll_deg)] (the palm sideways looks to the other hand)."""
    return [(w, p, r if hand == "left" else -r) for w, p, r in WAYS]


def of_hand(p, hand) -> list:
    """A point given for the left hand, for this hand."""
    return [p[0], p[1] if hand == "left" else -p[1], p[2]]


def between_fingers(shape, way, wide_m) -> bool:
    """Does an upright thing of this width go into the gap between two fingers instead of against them?  Not on this hand: its four fingers stand side by side, 1.6 .. 2.1 mm
    apart (robot model, fingers straight)."""
    return False


def low_table() -> dict:
    """{shape: {"opens_mm": largest opening, way: mm}} (LOW_MM)."""
    return {k: dict(opens_mm=round(1e3 * S.APERTURE_TABLE[k][0]), **v) for k, v in LOW_MM.items()}


# ------------------------------------------------------------------------------------------------ 12-23: what the first body's closing.py says beyond that
# Asked by the step facts with hasattr / getattr, so each name is there only when its switch is on: with the switch off this body's texts stay as they were.
_ASKED_WITH = {"meets": "HOST2_REACH_GRIP", "ends_below": "HOST2_REACH_GRIP", "CAP_WAYS": "HOST2_REACH_GRIP", "under_top": "HOST2_RACK_FACT", "ends_at": "HOST2_RARE_FACTS"}


def __getattr__(name):
    import os
    k = _ASKED_WITH.get(name)
    if k is None or (os.environ.get(k) or "0") in ("0", ""):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals()["_" + name]


_CAP_WAYS = WAYS[:3] + (("pitch 25", 25.0, 0.0), ("pitch 35", 35.0, 0.0)) + WAYS[3:]      # the ways looked at for a cap: with 35, because this hand had its caps at 30 and 36 deg (near.json)
OVER_WAYS = ("palm down", "pitch 15", "pitch 45", "pointing down")                       # a part of the hand lies over a thing at its grip point


def _ends_at() -> dict:
    """{shape: the smallest opening (mm) of its two pads, closed on nothing} (spec.APERTURE_TABLE, robot model), of the shapes whose thumb meets a finger."""
    return {k: round(1e3 * S.APERTURE_TABLE[k][-1], 1) for k in ("power", "pinch", "tripod", "tip", "nip")}


def slips(shape: str, wide_m: float) -> bool:
    """A thing this wide does not stay between the pads of this shape (HOST2_THIN_FACT, HOST2_RARE_FACTS; the first body: 8 mm in pinch and power, measured).  TO BE MEASURED on this hand
    (a record of the projectus6/measure/slips.py -> spec.SLIPS_BELOW_M); until then no shape is said to lose anything."""
    return wide_m < S.SLIPS_BELOW_M.get(shape, 0.0)


def slips_known(shape: str) -> bool:
    """Somebody has measured it (skills/_rare.py: "pinch and nip keep it" is only said of such a shape).  A shape that keeps everything stands in SLIPS_BELOW_M with 0."""
    return shape in S.SLIPS_BELOW_M


@functools.lru_cache(maxsize=None)
def shut_at(shape, wide_mm) -> tuple:
    """The middle between the pads that meet when they are wide_mm apart, as GRIP_M (which is for the widths in HOLDS_MM): what a thin thing is held at."""
    import numpy as np

    from .session import Session
    L, pads = _links(shape, Session.s_of_opening(shape, 1e-3 * wide_mm)), S.SHAPE_PADS.get(shape, S.PAD_IN_DP)
    P = {f: L[f"{f}_DP"][0] + np.asarray(pads[f], float) @ L[f"{f}_DP"][1] for f in ("thumb", *S.OPPOSING[shape])}
    m = 0.5 * (P["thumb"] + np.mean([P[f] for f in S.OPPOSING[shape]], axis=0))
    return tuple(round(float(c), 4) for c in m)


THUMB_SHORT_MM = 2.0       # this body's thumb hardly moves when a grip closes (nip: 1 to 4 mm of 20, nearstart.THUMB_OFF_M): it may end this far short of the thing, which the finger then brings to it


def up_in_hand(pitch, roll) -> list:
    """The vertical, seen from the left hand's frame, for a hand turned by this pitch and roll (WAYS); a right hand's is the same with its roll negated."""
    from .session import euler_H
    return [float(c) for c in euler_H(0.0, pitch, roll)[2]]


@functools.lru_cache(maxsize=None)
def _model():
    import json
    import os

    import numpy as np

    from .model import kin
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finger_ends.json"), encoding="utf-8") as f:
        d = json.load(f)
    return kin.Model(), {k: 1e-3 * np.asarray(v, float) for k, v in d.items() if k != "_what"}


@functools.lru_cache(maxsize=None)
def _links(shape, s) -> dict:
    """{link of the left hand: (its origin, its axes as rows)}, hand frame, from the grasp point, with the shape closed as far as s (0 open, 1 closed)."""
    import numpy as np

    from .session import R_REF, Session
    m, hull = _model()
    T = m.fk(Session.shape_goal(None, "left", shape, s))
    (Rp, pp), g = [x[0] for x in T[S.PALM_LINK.format(side="left")]], np.array(S.GRASP_POINT["left"])
    names = [k for k in hull if "_" in k]
    return {k: (((T[f"left_{k}"][1][0] - pp) @ Rp - g) @ R_REF.T, T[f"left_{k}"][0][0].T @ Rp @ R_REF.T) for k in names}


@functools.lru_cache(maxsize=None)
def _hand(shape, s):
    """Every hull point of the open or closing left hand, hand frame, from the grasp point."""
    import numpy as np
    return np.concatenate([o + _model()[1][k] @ M for k, (o, M) in _links(shape, s).items()])


def _under_top(shape, way, r_m) -> float | None:
    """How far (m) the open hand's grip point can be below the top of a thing of radius r_m that stands round its axis, before a part of the hand over it lies on that top (the
    fingers that do not hold, the palm): the maker's hulls.  None for the palm to the side, and where nothing of the hand is over the thing."""
    import numpy as np

    from .session import euler_H
    w = next((x for x in WAYS if x[0] == way), None)
    if w is None or way not in OVER_WAYS or shape not in LOW_MM:
        return None
    P = (_hand(shape, 0.0) - np.array(grip_from_point(shape))) @ euler_H(0.0, w[1], w[2]).T
    z = P[np.hypot(P[:, 0], P[:, 1]) <= r_m][:, 2]
    return float(z.min()) if len(z) else None


@functools.lru_cache(maxsize=None)
def _ends_below(shape, wide_mm) -> tuple:
    """(thumb, fingers): how far (mm) the ends of the digits that hold are below the shape's grip point, palm down, when their pads are wide_mm apart."""
    from .session import Session
    s, g = Session.s_of_opening(shape, 1e-3 * wide_mm), grip_from_point(shape)
    low = lambda f: min(float((o + _model()[1][k] @ M)[:, 2].min()) for k, (o, M) in _links(shape, s).items() if k in (f"{f}_DP", f"{f}_elastomer")) - g[2]      # noqa: E731
    return tuple(max(0, int(round(-1e3 * min(low(f) for f in fs)))) for fs in (("thumb",), S.OPPOSING[shape]))


def ends_shut() -> dict:
    """{shape: how far (mm) the lowest digit's end is below the grip point, palm down, after hand(.., value -1) on nothing}, the fingers that do not hold too (skills/_low_grip.py, HOST2_LOW_GRIP; as the
    first body's, without the shapes whose ends are above the grip point then)."""
    ends = lambda k: min(float((o + _model()[1][n] @ M)[:, 2].min()) for n, (o, M) in _links(k, 1.0).items() if n.endswith(("_DP", "_elastomer")))      # noqa: E731
    low = {k: int(round(-1e3 * (ends(k) - grip_from_point(k)[2]))) for k in ("pinch", "tip", "tripod", "nip", "power")}
    return {k: v for k, v in low.items() if v > 0}


@functools.lru_cache(maxsize=None)
def _shared():
    """The first body's closing.py once more with this hand in it: its meets() for the digits that hold."""
    import importlib.util
    import types

    import numpy as np

    from rua.bodies.unitree_g1d_dex3 import closing as OTHER

    from .session import Session
    p = importlib.util.spec_from_file_location("rua.bodies.unitree_g1d_dex3._closing_h2plus", OTHER.__file__)
    m = importlib.util.module_from_spec(p)
    p.loader.exec_module(m)
    m.__file__ = __file__                                    # its _skin() reads finger_ends.json beside its file: this hand's ("thumb", "finger")
    m._ends = functools.lru_cache(maxsize=None)(lambda shape, i: {f: _links(shape, i / (m.STEPS - 1.0))[f"{f}_DP"] for f in ("thumb", *S.OPPOSING[shape])})
    m._open_points = lambda shape, t=0.0: ({}, np.array(grip_from_point(shape)))
    m.S = types.SimpleNamespace(SHAPES={k: {"aperture": ((0.0, v[0]),)} for k, v in S.APERTURE_TABLE.items()}, OPPOSING=S.OPPOSING, aperture_to_t=Session.s_of_opening)
    return m


@functools.lru_cache(maxsize=512)
def _meets(shape, wide_mm, high_mm, up) -> dict | None:
    """The first body's meets() (where the digits of a closing hand meet an upright round thing, per height of the grip point) with this hand's digits.  "way", how low the hand comes beside the
    grip point while it closes that far, is of the whole hand: the fingers that do not hold stay straight or folded beside the thing."""
    import numpy as np

    from .session import Session
    got, more = (_shared().meets(shape, wide_mm + 2.0 * d, high_mm, up) for d in (0.0, THUMB_SHORT_MM))
    if got is None:
        return None
    if more is not None:
        got = dict(got, rows={o: {f: v if v is not None else more["rows"][o][f] for f, v in r.items()} for o, r in got["rows"].items()})
    u, g, best = np.asarray(up, float), np.array(grip_from_point(shape)), {}
    s1 = Session.s_of_opening(shape, 1e-3 * wide_mm)
    for s in {round(k * s1, 3) for k in (0.0, 0.35, 0.7, 1.0)}:
        d = _hand(shape, s) - g
        z = d @ u
        q = (np.sqrt(np.maximum(0.0, (d * d).sum(1) - z * z)) / 0.005).astype(int)
        for b in np.unique(q[q < 16]):
            k = 5.0 * b + 2.5
            best[k] = min(best.get(k, 9e9), 1e3 * float(z[q == b].min()))
    return dict(got, way=sorted(best.items()))
