"""HOST2_WAY_FIRST: the first way of a held pipette, from beside its stand to over the first mouth, where something stands in it."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _now as N, _tool_words as TW, _way_first as WF

G, TIP, X = [0.70, -0.217, 1.25], [0.70, -0.217, 0.95], [0.60, 0.176, 1.30]
D = {"hand": "left", "loaded": False, "done": 0, "off_mm": 300.0}
TU = NS(verb="pipette", name="tool_pipette10")


@pytest.fixture
def on(monkeypatch):
    for k in ("HOST2_WAY_FIRST", "HOST2_WAY_OUT", "HOST2_WAY_CLEAR"):
        monkeypatch.setenv(k, "1")


def _n(**kw):
    return {"over": True, "what": "draw", "in": "methanol", "hand_at": list(X), "hand_ypr": None, **kw}


def _sess(monkeypatch, r):
    asked = []
    monkeypatch.setattr(TW, "level_of", lambda s, tu, H, a, b, skip=(): asked.append((tuple(a), tuple(b), skip)) or r)
    return NS(reward_mem={}), asked


def test_off_not_asked(monkeypatch):
    s, asked = _sess(monkeypatch, {"up_mm": 100, "thing": "beaker"})
    assert WF.of(s, TU, "left", _n(), D, G, TIP) is None and not asked


def test_the_places_over_what_stands_between(on, monkeypatch):
    s, asked = _sess(monkeypatch, {"up_mm": 150, "thing": "balance"})
    n = _n()
    n["first_way"] = WF.of(s, TU, "left", n, D, G, TIP)
    assert asked == [((0.70, -0.217, 1.30), (0.60, 0.176, 1.30), ("methanol",))]
    assert n["first_way"] == {"thing": "balance", "out": [0.70, -0.217, 1.45], "level": [0.60, 0.176, 1.45], "drop_mm": 150}
    t = WF.words(D, n)
    assert "balance stands in the straight way there" in t and "[0.700, -0.217, 1.450] straight up; [0.600, 0.176, 1.450] level from there, over the middle of the opening; 150 mm straight down" in t


def test_high_enough_already_no_first_place(on, monkeypatch):
    s, _a = _sess(monkeypatch, {"up_mm": 0, "thing": "balance"})
    n = _n()
    n["first_way"] = WF.of(s, TU, "left", n, D, [0.70, -0.217, 1.45], [0.70, -0.217, 1.15])
    assert n["first_way"]["out"] is None and "level with where it is now" in WF.words(D, n)


def test_no_height_clear_is_said(on, monkeypatch):
    s, _a = _sess(monkeypatch, {"up_mm": None, "thing": "hood"})
    n = _n()
    n["first_way"] = WF.of(s, TU, "left", n, D, G, TIP)
    assert "no height up to 200 mm more was found clear of it" in WF.words(D, n) and "[" not in WF.words(D, n)


@pytest.mark.parametrize("d, n", [({"off_mm": 60.0}, {}), ({"loaded": True}, {}), ({"done": 1}, {}), ({}, {"hand_ypr": [0, 0, 0]}), ({}, {"over": False}), ({}, {"cross": {"out": None}})])
def test_not_among_the_arms_of_the_stand_nor_after_a_stroke(on, monkeypatch, d, n):
    s, asked = _sess(monkeypatch, {"up_mm": 100, "thing": "balance"})
    assert WF.of(s, TU, "left", _n(**n), {**D, **d}, G, TIP) is None and not asked


def test_nothing_between_no_word(on, monkeypatch):
    s, _a = _sess(monkeypatch, {"up_mm": 0, "thing": None})
    assert WF.of(s, TU, "left", _n(), D, G, TIP) is None and WF.words(D, _n()) == ""
