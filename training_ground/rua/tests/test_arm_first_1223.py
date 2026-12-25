"""HOST2_ARM_FIRST: while the other hand holds something the arm alone makes a 'whole' move that it can make; off, or with an empty other hand, everything as before."""
from __future__ import annotations

import types

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.bodies.unitree_g1d_dex3 import session as G
from rua.tests.test_around_h2_1222 import A, B, _Body, box, go

FAR = (0.72, -0.05, 1.12)                                    # the arm alone does not get there, with the waist it does


@pytest.fixture
def body(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_ARM_FIRST", "1")
    return lambda *rows: _Body(None, None, "/World/Robot", objects={}, stations={}).start(rows)


def waist(s):
    W = np.array(s.went)[:, [s.idx[n] for n in s.waist]]
    return float(np.abs(W - W[0]).max())


def run(body, xyz, holds="flask", **kw):
    s = body()
    assert go(s, "right", A)["status"] == "reached"
    s.omass = {holds: 0.1}
    s.holding["left"] = s.gripped["left"] = holds
    p0 = s._hand_meas("left")[0].copy()
    o = go(s, "right", xyz, **kw)
    return s, o, 1e3 * float(np.linalg.norm(s._hand_meas("left")[0] - p0))


def test_the_body_stays_still_where_the_arm_gets_there(body):
    s, o, moved = run(body, B)
    assert o["status"] == "reached" and o["use"] == "arm" and waist(s) == 0.0 and moved == 0.0, (o, waist(s), moved)


def test_a_place_the_arm_does_not_reach_takes_the_body(body):
    s, o, _m = run(body, FAR)
    assert o["status"] == "reached" and o["use"] == "whole" and waist(s) > 0.01, (o, waist(s))


def test_something_in_the_arms_way_leaves_it_to_the_whole_body(body):
    s, o, _m = run(lambda: body(box("/r/wall", -1, (0.42, -0.23, 1.12), (0.20, 0.02, 0.30))), B)
    assert o["use"] == "whole", o


@pytest.mark.parametrize("kw", [{"path": "straight"}, {"push_n": 5.0}])
def test_a_push_and_a_straight_line_as_before(body, kw):
    assert run(body, B, **kw)[1]["use"] == "whole"


def test_off_and_an_empty_other_hand_as_before(body, monkeypatch):
    on = run(body, B, holds=None)
    monkeypatch.setenv("HOST2_ARM_FIRST", "0")
    off, held = run(body, B, holds=None), run(body, B)
    assert np.array(on[0].went).tobytes() == np.array(off[0].went).tobytes() and on[1]["use"] == off[1]["use"] == held[1]["use"] == "whole" and waist(held[0]) > 0.0


@pytest.mark.parametrize("ok,s_ok,way,straight,want", [(True, 1.0, None, False, True), (False, 1.0, None, False, False), (True, 0.6, None, False, False),
                                                       (True, 1.0, AR.Way({}), False, False), (True, 1.0, None, True, False)])
def test_what_the_g1d_asks_first(monkeypatch, ok, s_ok, way, straight, want):
    ses = types.SimpleNamespace(arm={"right": ["a"]}, tgt=None, go_straight=straight, push_level={}, qdict=lambda q: {"a": 0.0}, _seeds=lambda s: [],
                                _ik_model=lambda *a, **k: (ok, {"a": 0.1}, 0.0, 0.0), _plan=lambda *a, **k: (np.zeros((2, 1)), s_ok), _held_speed=lambda s: (0.4, 90.0))
    monkeypatch.setattr(G.AW, "look", lambda *a, **k: way)
    cls = next(c for c in vars(G).values() if isinstance(c, type) and "_arm_will_do" in vars(c))
    assert cls._arm_will_do(ses, types.SimpleNamespace(side="right")) is want
