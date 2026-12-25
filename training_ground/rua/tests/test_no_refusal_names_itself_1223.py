"""no refusal may ever offer the very pose it refuses.  300 made-up rooms: what stands clear at a thing is drawn at random, the kept answer (_facts.turned_in, asked once
a verb) is of another moment, the hand asks for a turn at or up to 6 deg beside one of the named ones, over the thing or beside it.  The whole way of the words is run: _opens_here, _clear_ways, _way."""
import math
import random
import re
import types

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.host2 import session as HS
from rua.host2 import step_session as SS
from rua.skills import _facts as F

P = {k: C.grip_from_point(k) for k in C.low_table()}
YAWS, SHAPES = (0, 30, -30, 60, -60, 90, -90), ("tip", "nip", "pinch", "power")


class Ad:
    TRIED_MM = {"tip": (20, 50), "nip": (20, 46), "pinch": (40, 126), "power": (60, 177)}

    def __init__(self, clear, q):
        self.clear, self.q = clear, q

    def observe(self, bs):
        return {"hands": {"right": {"shape": "open", "quat_xyzw": self.q, "opening_m": 0.177}}}

    def open_words(self, k, v):
        return f"{k} open {1e3 * max(v):.0f} mm"

    def openings(self, bs, hand, poses, tried=None):
        return {k: [0.046] if self.clear(HW.quat(R), k) else [] for k, (_p, R) in poses.items()}


def far(a, b):
    """deg between two turns"""
    return 2.0 * math.degrees(math.acos(min(1.0, abs(sum(float(x) * float(y) for x, y in zip(a, b))))))


def offers(text):
    """[(turn or None for "as asked", shape, height or None)] of what a refusal says does stand clear"""
    out = []
    for s in text.split("; turned ")[1:]:
        s = s.split("; nor ")[0].split("; there ")[0]
        if s.startswith("as asked"):
            out += [(None, m.group(1), m.group(2) and float(m.group(2))) for m in re.finditer(r"(tip|nip|pinch|power) open \d+ mm(?: at z ([\d.]+))?", s)]
            continue
        for m in re.finditer(r"(yaw_deg (-?\d+), pitch_deg (-?\d+), roll_deg (-?\d+)|fingers ([\w-]+), palm ([\w-]+)(?: with pitch_deg (-?\d+))?): ((?:(?:tip|nip|pinch|power) open \d+ mm(?: at z [\d.]+)?(?: or )?)+)", s):
            g = m.groups()
            q = HW.quat(HW.rot_ypr(*(float(c) for c in g[1:4]))) if g[1] is not None else HW.orientation(dict({"fingers": g[4], "palm": g[5]}, **({"pitch_deg": float(g[6])} if g[6] else {})), [0.0, 0.0, 0.0, 1.0])
            out += [(q, w.group(1), w.group(2) and float(w.group(2))) for w in re.finditer(r"(tip|nip|pinch|power) open \d+ mm(?: at z ([\d.]+))?", g[7])]
    return out


def one(rng, monkeypatch):
    """(the refusal's words, the turn asked for, the height asked for, the shapes said to be clear nowhere there)"""
    base = (rng.choice(YAWS), rng.choice((0, 15, 45)), rng.choice((0, 90)))
    ask = tuple(c + rng.choice((0, 0, 0, 1, -2, 6)) for c in base)
    q, z = HW.quat(HW.rot_ypr(*(float(c) for c in ask))), 1.0
    yes = {(y, p, r, s) for y in YAWS for p in (0, 15, 45, 90) for r in (0, 90) for s in SHAPES if rng.random() < 0.25}
    named = [(HW.quat(HW.rot_ypr(float(y), float(p), float(r))), s) for y, p, r, s in yes]
    clear = lambda t, k: far(t, q) >= 0.05 and any(s == k and far(t, w) < 0.5 for w, s in named)          # noqa: E731 - the pose asked for is refused in every shape
    kept = lambda: [(y, (y, p, r), s, z + rng.choice((0.0, 0.001, 0.004, 0.03)), [0.046]) for y in YAWS for p in (0, 15, 45) for r in (0, 90) for s in ("tip", "nip") if rng.random() < 0.15] \
        + ([(base[0], base, "tip", z, [0.046])] if rng.random() < 0.5 else [])          # noqa: E731
    d, beside = {"n": "cr", "held": None}, rng.choice((0.0, 0.0, 0.02))
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: P)
    monkeypatch.setattr(F, "item", lambda s, n: d)
    store = {}

    def turned_in(s, d_, h):
        k = s._turned_in.setdefault((d_["n"], h), ([0.5 + beside, -0.2, z], kept()))
        store["asked"] = store.get("asked", 0) + 1
        return k
    monkeypatch.setattr(F, "turned_in", turned_in)
    me = types.SimpleNamespace(ctx={"container": "cr"}, step={"verb_class": "pick"}, ad=Ad(clear, q), bs=None, _shapes_for=lambda c, w, R: list(SHAPES), _thing_wide=lambda: 0.012, _turned_in={},
                               _in_body_frame=lambda f: f())
    for f in ("_clear_ways", "_same_turn"):
        setattr(me, f, types.MethodType(getattr(HS.TwoHandSession, f), me))
    off = HW.offset(P, "right", me.ad.observe(None)["hands"]["right"])
    a = {"xyz": HW.shift([0.5, -0.2, z], q, off, -1.0), "quat_xyzw": q}
    o = HS.TwoHandSession._opens_here(me, "right", a)
    if not o:
        return None
    t = SS._way(dict({"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_palm_link", "thing": "x", "depth_mm": 9}}, **o), {})
    return t, q, z, [k for k, v in o["clear_open"].items() if not v]


def wrong(n, monkeypatch, seed=7):
    rng, bad, said = random.Random(seed), [], 0
    for _ in range(n):
        r = one(rng, monkeypatch)
        if r is None:
            continue
        t, q, z, no = r
        for w, s, h in offers(t):
            said += 1
            same_turn, same_z = w is None or far(w, q) < 2.9, h is None or abs(h - z) < 0.0025
            if same_turn and same_z and (w is not None or s in no):
                bad.append((s, h, t[:400]))
    return bad, said


def test_no_refusal_offers_the_pose_it_refuses(monkeypatch):
    monkeypatch.setenv("HOST2_PICK_TURN", "1")
    monkeypatch.setenv("HOST2_WAYS_OPEN", "2")
    bad, said = wrong(300, monkeypatch)
    assert said > 500 and not bad, (len(bad), said, bad[:3])


def test_the_test_sees_the_fault_of_run4(monkeypatch):
    monkeypatch.setenv("HOST2_PICK_TURN", "1")
    monkeypatch.setenv("HOST2_WAYS_OPEN", "1")
    assert wrong(300, monkeypatch)[0]          # (28 of run4's 118 such refusals)
