"""HOST2_OPEN_NOW, default 0: the holds named for a pick, and the hand as open as it is now (rua/skills/_open_now.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _open_now as ON

D = {"n": "rbf", "base": np.array([0.5, 0.1, 0.9]), "top": np.array([0.5, 0.1, 1.0])}
W = [(0, (0.0, 15.0, 0.0), "tip", 0.95, [0.05]), (0, (0.0, 15.0, 0.0), "nip", 0.96, [0.046]), (30, (30.0, 15.0, 0.0), "tip", 0.95, [0.05])]


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_OPEN_NOW", "1")
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda s: {"open": [0.0, 0.0, 0.0], "tip": [0.0, 0.0, 0.0]})

    def say(room=lambda h, R: False, left=("open", 177.0, None), right=("open", 177.0, None), high=9.0):
        asked = []
        H = {h: {"shape": v[0], "opening_mm": v[1], "holding": v[2], "xyz": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1]} for h, v in (("left", left), ("right", right))}
        ad = NS(observe=lambda bs: {"hands": H}, stands_so=lambda bs, h, x, R: asked.append((h, [round(c, 3) for c in x])) or {"room": room(h, R) or x[2] > high})
        return NS(ad=ad, bs=None), asked
    return say


def test_neither_hand_fits_as_open_as_it_is(lab):
    s, asked = lab()
    assert ON.said(s, D, [("left", W), ("right", W[:1])]) == " As open as both hands are now (177 mm) neither stands clear in any of these ways."
    assert [(h, x[2]) for h, x in asked] == [("left", 0.96), ("left", 0.95), ("left", 0.95), ("right", 0.95)]      # each turn at the highest and the lowest of its heights
    assert ON.said(lab(high=0.955)[0], D, [("left", W)]) == ""                                       # it fits at the higher one only: "none" would not be so


def test_one_that_fits_is_not_spoken_of(lab):
    s, _a = lab(room=lambda h, R: h == "right")
    assert ON.said(s, D, [("left", W), ("right", W)]) == " As open as it is now (177 mm) the left hand stands clear in none of its ways."
    assert ON.said(lab(room=lambda h, R: True)[0], D, [("left", W)]) == ""


def test_no_word_of_a_hand_that_is_not_wide_open_or_holds_something(lab, monkeypatch):
    for v in (("tip", 50.0, None), ("open", 177.0, "vial"), ("open", 90.0, None)):
        s, asked = lab(left=v)
        assert ON.said(s, D, [("left", W)]) == "" and not asked
    s, asked = lab()
    assert ON.said(s, D, [("left", [])]) == ""
    del s.ad.stands_so
    assert ON.said(s, D, [("left", W)]) == ""                                                       # a body that does not say
    monkeypatch.setenv("HOST2_OPEN_NOW", "0")
    assert ON.said(lab()[0], D, [("left", W)]) == ""


def test_a_handles_opening_as_one_value(monkeypatch):
    """The value named is one the look asked (G1-D: pinch 40, 55, 75, 100, 126 mm; power 60, 90, 120, 150, 177); on a bar the narrowest with 20 mm of air beside it."""
    from rua.host2 import first_text as FT
    monkeypatch.setenv("HOST2_OPEN_GAPS", "1")
    w = "fingers down, palm forward (left or right hand): shape pinch at value -0.37 to -0.13 (40 to 55 mm open) or shape power at value 0.36 (120 mm open)"
    assert FT._one_value(w, 16.0) == "fingers down, palm forward (left or right hand): shape pinch, value -0.37 (40 mm open; clear from 40 to 55 mm) or shape power, value 0.36 (120 mm open)"
    assert "shape pinch, value -0.13 (55 mm open; clear from 40 to 55 mm)" in FT._one_value(w, 32.0)          # the furnace's bar: 52 mm at least
    assert "shape pinch, value -0.13 (55 mm open; clear from 40 to 55 mm)" in FT._one_value(w, 39.0)          # none leaves 20 mm: the widest there is
    v = "shape pinch at value 0.19 (75 mm open) or value 0.59 to 1.00 (100 to 126 mm open)"
    assert FT._one_value(v, 16.0) == "shape pinch, value 0.19 (75 mm open; clear at 75 and from 100 to 126 mm)"
    x = "shape power at value -0.32 to 1.00 (60 to 177 mm open)"
    assert FT._one_value(x, 16.0) == "shape power, value -0.32 (60 mm open; clear from 60 to 177 mm)" and FT._one_value(x) == "shape power, value 0.36 (120 mm open; clear from 60 to 177 mm)"      # a wheel: the middle
    monkeypatch.setenv("HOST2_OPEN_GAPS", "0")                                         # a range that may have a hole in it: its end
    assert FT._one_value("shape pinch at value -0.37 to 1.00 (40 to 126 mm open)", 16.0) == "shape pinch, value 1.00 (126 mm open; clear from 40 to 126 mm)"
    monkeypatch.setenv("HOST2_OPEN_GAPS", "1")
    assert FT._bar(["- x", "- Its grip: a box of 99 x 39 x 5 mm centred at [0.6, 0.1, 1.2]"]) == 39.0 and FT._bar(["- a wheel"]) is None
    ls = ["- Its grip: a box of 200 x 16 x 16 mm centred at [0.6, 0.1, 1.2].", "- With its grip point at the middle of its grip a hand touches nothing else there when it is turned so: fingers left, palm forward (left hand): pinch open 40 to 55 mm (value -0.37 to -0.13) (tried: pinch open 40 to 126 mm)."]
    H = {"left": {"shape": "open", "opening_mm": 177.0}}
    say = lambda: next(x for x in FT._clear(list(ls), H) if "stands clear so" in x)      # noqa: E731
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    assert "shape pinch at value -0.37 to -0.13 (40 to 55 mm open)" in say()
    monkeypatch.setenv("HOST2_OPEN_ONE", "1")
    assert "shape pinch, value -0.37 (40 mm open; clear from 40 to 55 mm)" in say() and "stands clear in none of these ways" in say()
