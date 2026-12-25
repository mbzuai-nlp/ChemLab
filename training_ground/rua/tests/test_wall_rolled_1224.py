"""HOST2_WALL_FREE=3 (rua/skills/_wall.py): the hand at the wall is looked at half rolled over too; said of a cap that is to go on a slim vessel."""
import types

import pytest

import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import test_wall_free_1223 as T  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import both_hands as B
from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _levels as LV
from rua.skills import _wall as W

VIAL = dict(wide=0.023, tall=0.0665, cap=(0.0205, 0.0105))


def ask(monkeypatch, v, wide, tall, cap):
    monkeypatch.setenv("HOST2_WALL_FREE", v)
    z, k, paths = T._stand(wide, tall, cap)
    wall = dict(lo=T.BENCH, hi=T.BENCH + tall - 0.003, wide=wide, holder=None)
    r = W.ask(C, B, z, dict(k, rim=k["lo"]), wall, (T.X, T.Y), paths, 600.0)
    return r, W.text("vial", dict(r, wall_is=wall, k=k, xy=[T.X, T.Y], cap_on=False))


@pytest.mark.parametrize("v,pair,rolled", [("0", False, 0), ("1", True, 0), ("2", False, 0), ("3", True, 1)])
def test_the_values(monkeypatch, v, pair, rolled):
    monkeypatch.setenv("HOST2_WALL_FREE", v)
    assert W.on() == pair and len(W.rolled()) == rolled


def test_a_20_ml_vial_has_room_for_both_hands_only_with_one_rolled(monkeypatch):
    r, s = ask(monkeypatch, "1", **VIAL)
    assert not r["pairs"] and r["met"] == r["tried"] > 0 and "the two hands meet in every one" in s
    r, s = ask(monkeypatch, "3", **VIAL)
    i, j, gap, _deg, _who = r["pairs"][0]
    p = r["wall_places"][j]
    assert p["way"] == "rolled" and abs(p["ypr"][2]) == 50.0 and p["hand"] != r["cap_places"][i]["hand"] and gap > 2.0
    assert "pitch_deg 10, roll_deg" in s and "hand has room at the cap and gets there; how many deg the arm turns the cap there in one grip, trunk as looked at: " in s
    q = [r["cap_places"][x] for x in r["beside"]]
    assert p["shape"] == "tip" and 0.030 <= p["z"] - T.BENCH <= 0.042 and _deg >= B.SWING_DEG                                  # by hand: tip 37 mm over the foot
    assert min(r["beside"].values()) < 60 <= max(r["beside"].values()) and f"{max(r['beside'].values())} at yaw_deg" in s       # by hand: 24 to 36 deg in a grip lost the thread again, 104 closed it
    assert i in r["beside"] and all(x["hand"] != p["hand"] for x in q) and {x["ypr"][1] for x in q} >= {15.0, 25.0}


def test_a_2_ml_vial_has_none_so_either(monkeypatch):
    r, _s = ask(monkeypatch, "3", 0.0116, 0.0245, (0.012, 0.006))
    assert not r["pairs"] and r["met"] == r["tried"] > 0


def test_the_rolled_hand_meets_the_wall_where_it_held_by_hand(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "3")
    z = {}
    for w, _p, _r, s, h in W.wall_rows(C, LV, 0.0, 0.063, 0.023, (0.067, 0.0775, 0.0)):
        if w == "rolled":
            z.setdefault(s, []).append(h)
    assert min(z["tip"]) <= 0.037 <= max(z["tip"]) and min(z["nip"]) <= 0.025 <= max(z["nip"])          # tip 37 mm, nip 25 mm over the foot


def test_only_of_a_cap_that_goes_on_and_a_slim_vessel(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "3")
    seen = []
    monkeypatch.setattr(W, "look", lambda sess, d, turns_along=False: seen.append(d) or None)
    for on_, r in ((True, 0.0115), (False, 0.028)):
        assert W.line(types.SimpleNamespace(), "vial", dict(cap=dict(on=on_), r=r)) is None and not seen
    W.line(types.SimpleNamespace(), "vial", dict(cap=dict(on=False), r=0.0115))
    assert len(seen) == 1


def test_how_hard_it_presses_is_said_only_with_a_pair(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "3")
    monkeypatch.setattr(W, "body", lambda sess: B)
    monkeypatch.setattr(W, "text", lambda name, r: "x")
    d = dict(cap=dict(on=False), r=0.0115)
    for pairs, more in (([1], True), ([], False)):
        monkeypatch.setattr(W, "look", lambda sess, d, turns_along=False, p=pairs: dict(pairs=p))
        assert (B.PRESSES in W.line(None, "vial", d)) is more


def test_the_swing_is_reckoned_round_the_cap(monkeypatch):
    """it was asked round the hand's own grasp point, 32 to 44 mm beside the cap"""
    from rua.bodies.unitree_g1d_dex3 import regrip as RG
    z, k, paths = T._stand(0.023, 0.0665, (0.0205, 0.0105))
    c = next(c for c in W.places(T.CL, "cap", (T.X, T.Y), k["wide"], W.cap_rows(T.CL, LV, dict(k, rim=k["lo"]))) if c["shape"] == "nip" and c["ypr"][1] == 25.0)
    asked = []

    class Arc(RG._Arc):
        def __init__(self, ses, side, task, axis, centre):
            asked.append([round(float(v), 4) for v in centre])
            super().__init__(ses, side, task, axis, centre)

        def best(self, sign, need, far=None):
            return [0.0, 1.0], [], None
    monkeypatch.setattr(RG, "_Arc", Arc)
    assert B.in_one_grip(z, c, {}, (T.X, T.Y)) == 57
    assert asked == [[round(T.X, 4), round(T.Y, 4), round(float(c["z"]), 4)]] and abs(float(c["p"][0]) - T.X) + abs(float(c["p"][1]) - T.Y) > 0.02


def test_a_body_that_cannot_be_asked_says_nothing(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "3")
    monkeypatch.setattr(W, "body", lambda sess: types.SimpleNamespace())
    assert W.line(None, "vial", {"cap": {"on": False}, "r": 0.0115}) is None
