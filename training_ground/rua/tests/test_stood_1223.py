"""HOST2_TURN_KEEPS=1 and a capped vessel that stands in its place: a tube in a rack, lifted 0.2 mm by the finger tips on its cap, does not fall when the hand opens to grip again."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.bodies.unitree_h2plus import regrip as R2
from rua.host2 import stood as SD
from rua.tests.test_last_degrees_1223 import SIDE, _ses, _turn


def _inner(z=0.90, xy=(0.5, 0.1), lean=8.0):
    at = {"tube": [np.array([*xy, z]), lean], "flask": [np.array([0.0, 0.0, 1.0]), 0.0]}
    return types.SimpleNamespace(pose=lambda n: (at[n][0].copy(), at[n][1]), tilt_deg=lambda q: q), at


def test_how_high_over_its_place():
    inner, at = _inner()
    bs = types.SimpleNamespace()
    SD.install(bs, inner, ["tube", "not_there"])
    assert bs.over_place("tube") == 0.0 and bs.over_place("flask") is None and bs.over_place("not_there") is None
    at["tube"][0][2] += 0.0002
    assert bs.over_place("tube") == pytest.approx(0.0002)
    at["tube"][0][0] += 0.02
    assert bs.over_place("tube") is None                                    # carried away
    at["tube"][0][0] -= 0.02
    at["tube"][1] = 30.0
    assert bs.over_place("tube") is None                                    # leans out of its place
    SD.uninstall(bs)
    assert not hasattr(bs, "over_place")


def _raises(side):
    raise RuntimeError("no contacts yet")


@pytest.mark.parametrize("hold,want", [(lambda s: None, 0.0), (lambda s: "flask", 0.0), (lambda s: "tube" if s == "left" else None, None), (lambda s: "tube_cap" if s == "right" else None, None), (_raises, None)])
def test_held_in_the_air_it_stood_nowhere(monkeypatch, hold, want):
    """a verb that begins with the vessel in a hand must not take that height for its place: the hand would open and it would fall"""
    monkeypatch.setenv("HOST2_TURN_KEEPS", "1")
    inner, _ = _inner()
    bs = types.SimpleNamespace(holding=hold, cap_on_thread=lambda c: True)
    SD.install(bs, inner, ["tube"])
    assert bs.over_place("tube") == want
    assert RG.falls(bs, SIDE, "tube", "tube") is (want is None)


@pytest.mark.parametrize("up,shut,want", [(0.0002, True, False), (0.0037, True, False), (0.014, True, True), (0.0002, False, True), (None, True, True)])
def test_what_falls(monkeypatch, up, shut, want):
    monkeypatch.setenv("HOST2_TURN_KEEPS", "1")
    ses = types.SimpleNamespace(over_place=lambda n: up, cap_on_thread=lambda c: shut and c == "tube_cap")
    assert RG.falls(ses, SIDE, "tube", "tube") is want
    assert R2.falls is RG.falls                                              # one rule for both bodies
    assert RG.falls(types.SimpleNamespace(), SIDE, "tube", "tube") is True   # a hand that is told nothing of it: as before
    monkeypatch.setenv("HOST2_TURN_KEEPS", "0")
    assert RG.falls(ses, SIDE, "tube", "tube") is False


@pytest.mark.parametrize("up,grips", [(0.0002, True), (0.05, False)])
def test_the_turn(monkeypatch, up, grips):
    """lab 2, by hand: 0 of 540 deg in five calls, "nothing but this hand carries qtube15_5" """
    monkeypatch.setenv("HOST2_TURN_KEEPS", "1")
    ses, did = _ses(monkeypatch, -20.0, 8.0)
    ses.gripped = lambda s: "tube"
    ses.holding, ses.over_place, ses.cap_on_thread = (lambda s: "tube"), (lambda n: up), (lambda c: True)
    r = _turn(ses, 180)
    assert (r["status"] == "reached") is grips and ("fingers" in did) is grips, (r, did)
    assert grips or "nothing but this hand carries tube" in r["message"]
