"""HOST2_WAYS_UP (default 0): the ways named to an empty hand at a pick are looked for further up than the quick look says, and those that close on the thing come before those that close
on its cap (rua/skills/_clear_turn.py ways_in, _near_ways.on_thing)."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _clear_turn as CT, _facts as F, _near_ways as NW
from rua.tests.test_pick_turn_1223 import scene

UP = "HOST2_WAYS_UP"


def ways(monkeypatch, on, sure, fits=None, quick=0.95):
    monkeypatch.setenv(UP, on)
    sess, d, ad = scene(monkeypatch, lambda *a: quick, sure)
    got = CT.ways_in(ad, None, "right", C, lambda k: C.of_hand(C.grip_from_point(k), "right"), [0.6, 0.1, 0.95], 0.03, ("cr", "cr_cap"), 1.03, lambda *a: ["pinch"], CT.TURNS_DEG, fits)
    return got, ad


def test_a_way_the_quick_look_puts_too_low_is_found_further_up(monkeypatch):
    sure = lambda h, a, k, z: a == (0, 15, 0) and z >= 0.957 or a == (30, 0, 0)                                               # noqa: E731
    was, ad0 = ways(monkeypatch, "0", sure)
    assert [w[1] for w in was] == [(30, 0.0, 0.0)]                                                                            # lost, a turned one named instead
    now, ad1 = ways(monkeypatch, "1", sure)
    assert [w[1] for w in now] == [(0, 15.0, 0.0)] and 0.957 <= now[0][3] <= 0.962 and len(ad1.checked) <= CT.UP_ASKED * 5       # five ways without a turn


def test_a_way_that_closes_on_the_cap_is_named_only_when_there_is_no_other(monkeypatch):
    fits = lambda k, a, z: a[1] == 15 and z > 0.96                                                                            # noqa: E731
    got, ad = ways(monkeypatch, "1", lambda *a: True, fits)
    assert [(w[1], w[3] > 0.96) for w in got] == [((0, 15.0, 0.0), True)] and all(c[3] > 0.96 for c in ad.checked)                  # the others are not even asked
    got, _ = ways(monkeypatch, "1", lambda h, a, k, z: a[1] == 0, fits)
    assert got and all(w[1][1] == 0 for w in got)                                                                             # none that fits is clear: as without it
    got, _ = ways(monkeypatch, "0", lambda *a: True, fits)
    assert len(got) > 1                                                                                                       # off: not looked at


def bottle(verb="pick", r=0.0305, on=True):
    return (types.SimpleNamespace(step={"verb_class": verb}),
            {"n": "std_zn_1000", "r": r, "base": [0.7, 0.3, 0.36], "top": [0.7, 0.3, 0.478], "cap": {"on": on, "r": 0.023, "lo": [0.7, 0.3, 0.474], "hi": [0.7, 0.3, 0.491]}})


@pytest.mark.parametrize("ypr,shape,z,held", [((30, 0, 0), "power", 0.459, False), ((30, 0, 0), "pinch", 0.439, False), ((30, 15, 0), "power", 0.451, False),
                                              ((0, 15, 0), "pinch", 0.435, True), ((30, 15, 0), "pinch", 0.435, True), ((0, 15, 0), "power", 0.467, True), ((0, 0, 0), "pinch", 0.455, True)])
def test_the_reckoning_is_what_the_hand_did_at_the_zinc_standard(monkeypatch, ypr, shape, z, held):
    """Lab 2's cabinet, 12-24, each played at least once by hand: held = it came along with the lift; the others had the fingers on the cap."""
    monkeypatch.setenv(UP, "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    sess, d = bottle()
    for hand in ("right", "left"):
        assert NW.on_thing(sess, d, C, hand)(shape, ypr, z) is held
    assert NW.on_thing(sess, d, C, "right")("tip", ypr, z) is None and NW.on_thing(sess, d, C, "right")(shape, (0, 45, 0), z) is None


def test_nothing_is_reckoned_where_it_is_not_known(monkeypatch):
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setenv(UP, "1")
    assert NW.on_thing(*bottle("place"), C, "right") is None and NW.on_thing(*bottle(r=0.015), C, "right") is None and NW.on_thing(*bottle(on=False), C, "right") is None
    assert NW.on_thing(*bottle(), types.SimpleNamespace(__name__="rua.bodies.no_such.closing"), "right") is None
    monkeypatch.setenv(UP, "0")
    assert NW.on_thing(*bottle(), C, "right") is None
