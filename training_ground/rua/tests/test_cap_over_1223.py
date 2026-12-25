"""HOST2_CAP_UP_SAID=1 (which way up a loose cap is, in words) and HOST2_CAP_OVER=1 (the hand's place with the cap over the mouth, for the cap as it sits in the fingers); both default 0"""
import math
import sys
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _cap_over as CO
from rua.skills import _facts as F
from rua.skills import _now as N

G1 = pytest.importorskip("rua.bodies.unitree_g1d_dex3.held_over")
UP, DOWN = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)


def test_how_a_cap_lies_in_words():
    assert CO.lies(UP) == CO.lies((0.5, 0.0, math.sqrt(0.75))) == ""
    assert CO.lies(DOWN) == CO.lies((0.1, 0.0, -0.995)) == "open side up"
    assert CO.lies((0.0, -1.0, 0.01)) == "on its side, its open side toward [0.00, 1.00, 0] (left)"                       # its closed end points right
    assert CO.start_words(UP, "left") == ""
    s = CO.start_words(DOWN, None)
    assert s == " It lies open side up. It goes on the mouth only with its open side down."      # the state and no more (12-24 04:55: what follows for a hand is a hint)
    assert CO.start_words(DOWN, "left") == " It is held open side up. It goes on the mouth only with its open side down."
    assert "above" not in CO.start_words((1.0, 0.0, 0.0), None)


@pytest.mark.parametrize("axis,level", [(DOWN, False), ((0.0, -0.98, 0.2), False), ((0.17, 0.0, 0.985), True), (UP, True)])
def test_the_cap_comes_to_the_goal_upright_at_every_turn(axis, level):
    a = np.array(axis) / np.linalg.norm(axis)
    ph, Rh, p, goal = np.array([0.5, 0.1, 1.0]), np.array(HW.rot_ypr(30.0, 20.0, -10.0)), np.array([0.52, 0.11, 0.98]), np.array([0.6, -0.1, 1.1])
    row = G1.places(ph, Rh, p, a, goal, level)
    assert len(row) == 24 and row[0][0] == 0
    for t, D, x, R in row:
        there, up = x + R @ (Rh.T @ (p - ph)), R @ (Rh.T @ a)                                                              # the cap goes where the hand takes it
        assert np.allclose(there, goal, atol=1e-9) and np.allclose(up, G1._rz(t) @ a if level else UP, atol=1e-6) and np.allclose(R, D @ Rh)
    assert np.allclose(row[0][3], Rh) is level or axis == UP


class Bs:
    def __init__(self):
        self.asked = 0


def sess_of(monkeypatch, got, axis):
    """a hand palm down, fingers forward at [0.5, 0.1, 1.0], a cap 10 mm before and 20 mm under it"""
    q = HW.quat(HW.rot_ypr(0.0, 0.0, 0.0))
    s = types.SimpleNamespace(bs=Bs(), reward_mem={}, inner=None, ad=types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"xyz": [0.5, 0.1, 1.0], "quat_xyzw": q, "shape": "pinch"}}}))
    monkeypatch.setenv("HOST2_CAP_OVER", "1")
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.5, 0.1, 1.0])
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])

    def look(bs, h, p, a, goal, paths, level=False, enough=1):
        bs.asked += 1
        return ([(got, None)] if got is not None else []), 24, 0 if got is None else 5
    monkeypatch.setattr(CO, "body", lambda _s: types.SimpleNamespace(look=look, places=G1.places))
    from rua.skills import _wall as W
    monkeypatch.setattr(W, "body", lambda _s: types.SimpleNamespace(paths_of=lambda bs, names: names))
    return s, {"p": [0.51, 0.1, 0.98], "axis": list(axis)}


CFG = types.SimpleNamespace(thread_start_m=0.005)


def test_the_place_named(monkeypatch):
    s, c = sess_of(monkeypatch, 0, UP)
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r == {"xyz": [0.59, 0.0, 1.075], "ypr": None}                                                         # turned as now: the cap's point on the seat, 5 mm over it
    CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert s.bs.asked == 1                                                                                                   # the same hold: not asked twice
    s, c = sess_of(monkeypatch, 90, UP)
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r["xyz"] == [0.6, -0.01, 1.075] and r["ypr"] == [90, 0, 0]
    s.ad.observe = lambda bs: {"hands": {"right": {"xyz": [0.5, 0.1, 1.0], "quat_xyzw": HW.quat(HW.rot_ypr(90.0, 0.0, 0.0)), "shape": "pinch"}}}
    r = CO.hand_at(s, "right", "jar", dict(c, p=[0.5, 0.11, 0.98]), UP, [0.6, 0.0, 1.05], CFG)                              # the hand has turned there since, the cap with it: the same place, not 90 deg further
    assert s.bs.asked == 1 and r == {"xyz": [0.6, -0.01, 1.075], "ypr": None}
    s, c = sess_of(monkeypatch, None, DOWN)
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r == {"none": 24, "room": 0} and "of 24 turns of that hand about the upright axis the hand has room at none" in CO.none_words(r, "right")
    assert CO.hand_at(s, "right", "jar", c, (0.6, 0.0, 0.8), [0.6, 0.0, 1.05], CFG) is None                                 # a container that leans: nothing said
    monkeypatch.setenv("HOST2_CAP_OVER", "0")
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG) is None


def test_from_which_lean_on_the_place_is_named_upright(monkeypatch):
    """HOST2_CAP_UPRIGHT_FROM (deg): a cap leaning 10 deg in the hand: by default its place turned as now, from 5 on with the cap upright; where nothing upright has room, turned as now again"""
    lean = (math.sin(math.radians(10.0)), 0.0, math.cos(math.radians(10.0)))
    for value, want in ((None, None), ("20", None), ("5", [0, -10, 0]), ("30", None)):
        s, c = sess_of(monkeypatch, 0, lean)
        monkeypatch.delenv("HOST2_CAP_UPRIGHT_FROM", raising=False) if value is None else monkeypatch.setenv("HOST2_CAP_UPRIGHT_FROM", value)
        r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
        assert r["ypr"] == want and s.bs.asked == 1, (value, r)
    monkeypatch.setenv("HOST2_CAP_UPRIGHT_FROM", "5")
    s, c = sess_of(monkeypatch, 0, UP)
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)["ypr"] is None                                       # a cap that stands upright in the hand: as before
    s, c = sess_of(monkeypatch, 0, lean)

    def look(bs, h, p, a_, goal, paths, level=False, enough=1):
        bs.asked += 1
        return ([(0, None)] if level else []), 24, 5 if level else 0
    monkeypatch.setattr(CO, "body", lambda _s: types.SimpleNamespace(look=look, places=G1.places))
    for _ in range(2):
        assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)["ypr"] is None
    assert s.bs.asked == 2                                                                                                   # upright, then as it is; the second message asks nothing


def test_how_nearly_top_up(monkeypatch):
    s, c = sess_of(monkeypatch, None, DOWN)
    B = CO.body(s)
    B.over_there = lambda bs, h, p, a, paths: (30.0, HW.rot_ypr(0.0, 0.0, 150.0), 0.1)
    monkeypatch.setattr(CO, "body", lambda _s: B)
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r["best"] == {"lean": 30, "ypr": [0, 0, 150], "higher_mm": 100}
    assert CO.none_words(r, "right").endswith("the nearest to top up found for that hand, its xyz 100 mm higher than now: ypr [0, 0, 150], the cap then leans 30 deg")


def line(**k):
    d = dict(name="jar", on=False, turned=0.0, asked=450.0, closing=True, at=[0.5, 0.1, 1.0], hand="left", seat_mm=25.0, tilt=179.0, of={"tilt": 0.0, "side_mm": 0.0, "how": "upright", "on": "at bench:P1"})
    d.update(k)
    return N._t_cap(d)


def test_the_target_line():
    assert ", tilted 179 deg, 25 mm from its seat" in line()
    assert ", open side up (it goes on with its open side down), 25 mm from its seat" in line(lies="open side up") and "tilted" not in line(lies="open side up").split("; the container")[0]
    assert "goes on" not in line(lies="open side up", closing=False)
    assert "there is no place on the mouth for it" in line(lies="open side up", no_place={"none": 24, "room": 0}) and "no place on the mouth" not in line()


def test_grips_of_a_cap_on_its_side_are_known_for_three_sizes():
    assert all(len(G1.grips_for(w, h)) >= 10 for w, h in ((0.058, 0.027), (0.020, 0.012), (0.0418, 0.0195)))
    assert G1.grips_for(0.007, 0.013) == [] and G1.grips_for(0.090, 0.030) == []                       # an NMR tube's cap that lies flat: the finger ends are thicker than it


@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("axis", [(0.0, 1.0, 0.0), (0.7, -0.7, 0.1), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
def test_the_circle_of_a_grip_keeps_the_grip(hand, axis):
    """at every turn the same place of the hand on the cap: its grip point over the cap's middle toward the closed end, the axis the same way through the hand"""
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    mid, a = np.array([0.5, 0.1, 0.93]), np.array(axis) / np.linalg.norm(axis)
    shape, u, o = G1.grips_for(0.058, 0.027)[0]
    g = np.array(CL.of_hand(CL.grip_from_point(shape), hand))
    row = G1._circle(hand, (shape, u, o), mid, a, 0.058)
    assert len(row) == G1.SPINS and [c["off"] for c in row][:3] == [0, 1, 1]
    for c in row:
        assert np.allclose(c["R"] @ c["R"].T, np.eye(3), atol=1e-9) and np.allclose(c["p"] + c["R"] @ g, mid + 1e-3 * o * a, atol=1e-9)
        assert np.allclose(c["R"].T @ a, [u[0], u[1] if hand == "left" else -u[1], u[2]], atol=2e-4)
    if abs(a[2]) < 0.5:
        assert row[0]["R"][2, 2] == pytest.approx(max(c["R"][2, 2] for c in row), abs=0.03)              # the back of the hand up as far as the grip lets it


def test_only_a_cap_on_its_side_is_asked(monkeypatch):
    asked = []
    B = types.SimpleNamespace(take=lambda bs, mid, a, w, h, over, paths: (asked.append((mid, over)), ({"hand": "left", "shape": "pinch", "grip": np.array([0.5, 0.1, 0.93]), "R": np.eye(3), "then": {"grip": np.array(over), "R": np.eye(3)}}, 352, 19))[1],
                              grips_for=lambda w, h: [1])
    monkeypatch.setattr(CO, "body", lambda _s: B)
    from rua.skills import _wall as W
    from rua.skills.recap import reward as RR
    monkeypatch.setattr(W, "body", lambda _s: types.SimpleNamespace(paths_of=lambda bs, names: names))
    monkeypatch.setattr(RR, "seat", lambda _i, n: ([0.6, 0.0, 1.0], types.SimpleNamespace(cfg=CFG)))
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda _s, v, k=2: [float(c) for c in v])
    monkeypatch.setattr(F, "holder", lambda _s, n: None)
    s = types.SimpleNamespace(reward_mem={}, inner=None, bs=None)

    def item(a):
        a, p = np.array(a, float), np.array([0.5, 0.1, 0.929])
        return {"n": "jar", "axis": UP, "cap": {"on": False, "p": p, "axis": a, "r": 0.029, "h": 0.027, "lo": p, "hi": p + 0.027 * a}}
    r = CO.lying(s, item((0.0, 1.0, 0.0)))
    assert r["hand"] == "left" and r["ypr"] == [0, 0, 0] and r["wide_mm"] == 58 and np.allclose(asked[0][0], [0.5, 0.1135, 0.929]) and np.allclose(asked[0][1], [0.6, 0.0, 1.0185])
    CO.lying(s, item((0.0, 1.0, 0.0)))
    assert len(asked) == 1
    assert CO.lying(s, item(UP)) is None and CO.lying(s, item(DOWN)) is None


def test_the_words_of_a_let_go_and_of_the_missing_degrees(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_UP_SAID", "1")
    s = line(closing=False, over=("hood_pad:P1", 46.2))
    assert ", its lowest point 46 mm over hood_pad:P1" in s
    assert "lies on hood_pad:P1, top up;" in line(closing=False, hand=None, lies_on="on hood_pad:P1", tilt=1.0, top_up=True)
    assert "turned 535 of 540 deg closed (5 deg short of closed)" in line(seated=True, turned=535.0, asked=540.0)
    assert "short of" not in line(seated=True, turned=540.0, asked=540.0) and "short of" not in line(seated=True, turned=0.0) and "short of" not in line(closing=False, on=True, turned=100.0)
    assert [CO.short_of(450.0 - x, 450.0) for x in (0.02, 0.4, 1.2, 5.0, 444.4)] == ["0.1", "0.4", "1", "5", "444"]
    assert "on the thread start, leaning 11 deg on it, turned " in line(seated=True, turned=0.0, asked=450.0, askew=10.6)      # run3 + run4: on after the next turn 2 of 107 so, 52 of 175 under 5 deg
    assert "leaning" not in line(seated=True, turned=0.0, asked=450.0, askew=4.0)
    assert "turned 6 of 450 deg closed (444 deg short of closed)" in line(seated=True, turned=5.6, asked=450.0)      # the two numbers add up
    monkeypatch.setenv("HOST2_CAP_UP_SAID", "0")
    assert "short of" not in line(seated=True, turned=535.0, asked=540.0)


def test_how_nearly_top_up_is_asked_anew_where_the_hand_has_gone_on(monkeypatch):
    s, c = sess_of(monkeypatch, None, DOWN)
    B, n = CO.body(s), []
    B.over_there = lambda bs, h, p, a, paths: n.append(p) or (30.0, HW.rot_ypr(0.0, 0.0, 150.0), 0.0)
    monkeypatch.setattr(CO, "body", lambda _s: B)
    ask = lambda x: (monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.5 + x, 0.1, 1.0]),                                                # noqa: E731
                     CO.hand_at(s, "right", "jar", dict(c, p=[c["p"][0] + x, *c["p"][1:]]), UP, [0.6, 0.0, 1.05], CFG))
    ask(0.0), ask(0.02), ask(0.04)
    assert len(n) == 1
    ask(0.2), ask(0.21)
    assert len(n) == 2 and s.bs.asked == 1                                                                                  # the places over the mouth are not looked at again
