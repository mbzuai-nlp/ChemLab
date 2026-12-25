"""HOST2_TENTHS: a place that leaves the held thing less than 3 mm of play is told in tenths of a millimetre, reckoned from unrounded numbers."""
import math
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import first_text as FT, hand_words as HW
from rua.isaac import clearance as CL, observe as OB
from rua.skills import _facts as F, _now as N, _tenths as TE

HAND, BASE, REST = [0.33946, -0.20031, 1.15004], [0.35044, -0.19944, 1.00049], [0.53151, 0.27649, 0.95551]
Q = HW.quat(HW.rot_ypr(0, 0, 90))


@pytest.fixture
def world(monkeypatch):
    """A tube in the right hand, its place, and round that place a wall `gap` mm from the tube at some heights."""
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: list(HAND))
    monkeypatch.setattr(F, "item", lambda sess, cid: IT)
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "clear_turn", lambda *a, **k: (0, None))
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/own"])
    monkeypatch.setattr(CL, "outer_radius", lambda spec, default=0.03: spec["radius_m"])
    asked = []

    def make(low_gap=10.0, deck=None, on="1", rays=16):
        """low_gap: at the seat; deck: (z over the seat, gap) of a plate higher up"""
        def cast(p, d, reach):
            asked.append(p)
            z, k = 1e3 * (p[2] - REST[2]), round(math.degrees(math.atan2(d[1], d[0])) / 22.5) % 16
            gap = deck[1] if deck and abs(z - deck[0] + 1.5) < 1.0 else low_gap if z < 100 else None
            r = [(0.0001, "/own/x", "/own/x")]
            return r + ([(0.0025 + 1e-3 * gap, "/rack", "/rack")] if gap is not None and k < rays and 0.0025 + 1e-3 * gap <= reach else [])
        monkeypatch.setattr(CL, "_rays", cast)
        monkeypatch.setattr(F, "holder_top", lambda *a, **k: {"name": "rack", "z": round(REST[2], 3) + 1e-3 * deck[0]} if deck else None)
        monkeypatch.setenv(TE.ENV, on)
        tg = NS(rest_w=REST, key="rack:A1")
        ad = NS(observe=lambda bs: {"hands": {"right": {"xyz": HAND, "quat_xyzw": Q}}})
        return NS(ctx={"container": "tube", "plan": {"to": {"place": "rack"}}}, bs=None, ad=ad, inner=NS(scene=NS(target=lambda to, c: tg)))
    make.asked = asked
    return make


IT = {"n": "tube", "base": BASE, "top": [BASE[0], BASE[1], BASE[2] + 0.18], "spec": {"radius_m": 0.0025}, "h": 0.18, "tilt": 0.0, "cap": None, "held": True}
D = {"name": "tube", "hand": "right", "held": True, "up_mm": 0.0, "at": [round(c, 3) for c in BASE], "tilt": 0.4, "place": {"name": "rack:A1", "at": [round(c, 3) for c in REST], "side_mm": 500.0, "up_mm": 40.0}}
TRUE = [r + h - b for r, h, b in zip(REST, HAND, BASE)]


def line(sess):
    d = dict(D, place=dict(D["place"]))
    N._place_hand_at(sess, d)
    return d["place"], N._t_place(d) if hasattr(N, "_t_place") else ""


@pytest.mark.parametrize("low,deck,fine", [(10.0, None, False), (3.2, None, False), (2.0, None, True), (10.0, (117, 0.7), True), (10.0, (117, 8.0), False)])
def test_only_where_the_play_is_under_three_millimetres(world, low, deck, fine):
    p, t = line(world(low, deck))
    assert bool(p.get("fine")) == fine
    assert all(abs(a - b) <= (0.000051 if fine else 0.0021) for a, b in zip(p["hand_at"], TRUE))
    n = t.split("once the right hand is at [")[1].split("]")[0].split(", ")
    assert all(len(x.split(".")[1]) == (4 if fine else 3) for x in n)


def test_the_start_facts_say_the_same_number(world):
    s = world(10.0, (117, 0.7))
    told = F.hand_at(s, IT, REST)
    p, _ = line(s)
    assert told == f"With the right hand turned as now it is there when that hand's xyz is {TE.told(p['hand_at'])}."


def test_the_play_is_measured_from_the_axis_and_once(world):
    s = world(10.0, (117, 0.7))
    assert TE.play(s, IT, REST) == pytest.approx(0.7, abs=1e-6)          # a wall nearer than the 2 mm at which clearance.measure begins its rays
    n = len(world.asked)
    TE.play(s, IT, REST)
    assert len(world.asked) == n


def test_a_wall_on_some_sides_only_is_no_hole(world):
    assert TE.play(world(1.0, None, rays=9), IT, REST) is None


@pytest.mark.parametrize("on", ["0", ""])
def test_off_nothing_is_asked_and_the_words_are_as_before(world, on):
    s = world(10.0, (117, 0.7), on=on)
    old = [round(a - b, 3) for a, b in zip(D["place"]["at"], [b - h for b, h in zip(D["at"], HAND)])]
    p, t = line(s)
    assert p["hand_at"] == old and "fine" not in p and F.hand_at(s, IT, REST).endswith(f"{[round(float(c), 3) for c in np.asarray(HAND) - np.asarray(D['at']) + np.asarray(D['place']['at'])]}.") and not world.asked


def test_what_cannot_be_measured_is_told_as_before(world, monkeypatch, capsys):
    s = world(10.0, (117, 0.7))
    monkeypatch.setattr(CL, "_rays", lambda *a: 1 / 0)
    p, _ = line(s)
    assert "fine" not in p and "not measured" in capsys.readouterr().out


def test_the_first_message_takes_the_longer_numbers():
    l = "- The place rack:A1 takes the right hand to xyz [0.5205, 0.2755, 1.1050], turned as now: tube then stands upright in it"
    m = FT.HAND.search(l)
    assert m and m[2] == "[0.5205, 0.2755, 1.1050]"


def test_a_move_keeps_the_tenths():
    assert HW.shift([0.5205, 0.2755, 1.1050], Q, [0.0, 0.0, 0.0], -1.0) == [0.5205, 0.2755, 1.105]


def test_the_reckoning_of_the_head():
    """An arm without an error of its own, a play of 0.7 mm: outside in 40 of 100 with three roundings to whole millimetres a side, in none with tenths."""
    random.seed(1)
    u = lambda s: sum(random.uniform(-.5, .5) for _ in range(3)) * s                       # noqa: E731
    out = lambda s: sum(math.hypot(u(s), u(s)) > 0.7 for _ in range(20000)) / 20000        # noqa: E731
    assert 0.37 < out(1.0) < 0.43 and out(0.1) == 0.0
