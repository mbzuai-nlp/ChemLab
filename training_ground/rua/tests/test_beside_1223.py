"""HOST2_HINGE_BESIDE=2: the [target] line of a hinged part gives its hinge line as it is now.  (1, the reply to a turn: test_turn_hinge_1223.py.)  No simulator."""
import types

import numpy as np
import pytest

from rua.skills.door import beside as B
from rua.skills.door import facts as DF

P = types.SimpleNamespace(slide=False, point=np.array([0.72, -0.622, 0.1]), axis=np.array([0.0, 0.0, 1.0]))


@pytest.fixture(autouse=True)
def frame(monkeypatch):
    from rua.skills import _facts as AF
    monkeypatch.setattr(AF, "at", lambda s, p: [round(float(x), 3) for x in p])
    monkeypatch.setattr(AF, "way", lambda s, d, k=2: [round(float(x), k) + 0.0 for x in d])


@pytest.mark.parametrize("v, one, two", [("0", False, False), ("", False, False), ("1", True, False), ("2", True, True)])
def test_what_each_value_says(monkeypatch, v, one, two):
    monkeypatch.setenv("HOST2_HINGE_BESIDE", v)
    assert B.on() is one and B.on(2) is two and bool(B.goes_round(None, P, 1.0, [0.685, -0.042, 1.0])) is two


def test_the_words(monkeypatch):
    monkeypatch.setenv("HOST2_HINGE_BESIDE", "2")
    d = {"goes": [-1.0, -0.06, 0.0], "value": 0.0, "asked": 1.571}
    r = B.goes_round(None, P, 1.0, [0.685, -0.042, 1.0])
    assert r == {"axis": [0.0, 0.0, 1.0], "through": [0.72, -0.622, 1.0]} and B.goes_round(None, P, -1.0, [0, 0, 1])["axis"] == [0.0, 0.0, -1.0]
    assert DF.now_text(dict(d, round=r)) == DF.now_text(d) + ", right-handed about its hinge line, [0, 0, 1] through [0.720, -0.622, 1.000]"
    assert "hinge line goes through" in DF.now_text(dict(d, hinge=[0.72, -0.622, 1.0])) and "goes through" not in DF.now_text(dict(d, round=r, hinge=[0.72, -0.622, 1.0]))      # said once


def test_a_flap_and_a_sash(monkeypatch):
    monkeypatch.setenv("HOST2_HINGE_BESIDE", "2")
    flap = types.SimpleNamespace(slide=False, point=np.array([0.6, 0.3, 1.1]), axis=np.array([0.0, -1.0, 0.0]))
    assert B.goes_round(None, flap, 1.0, [0.6, -0.02, 1.4]) == {"axis": [0.0, -1.0, 0.0], "through": [0.6, -0.02, 1.1]}
    assert B.goes_round(None, types.SimpleNamespace(slide=True), 1.0, [0, 0, 0]) is None
