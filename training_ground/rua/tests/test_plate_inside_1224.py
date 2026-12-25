"""a flat plate with no inside in the lab's catalogue is not told an inside (copper oxide k 102, calcination k 232: "its narrowest inside 58 mm across" of a plate of 50 x 35 mm)."""
import inspect
from types import SimpleNamespace as NS

import pytest

from rua.skills import _flat as FL
from rua.skills.scrape import facts as SF

PLACE = {"kind": "release", "cid": "xrd_holder_1", "loads": [1], "z0": 0.931, "z1": 0.935, "r_mm": 31.0, "x": 0.833, "y": 0.2, "rim": 0.928, "inside": "58", "band": (-0.008, 0.012), "floor_mm": 3.0}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_FLAT_FACT", "1")
    monkeypatch.setattr(FL, "_size", lambda sess, d: {"plate": (0.050, 0.035, 0.002), "round": (0.060, 0.060, 0.010), "high": (0.050, 0.035, 0.060)}.get(d["n"]))


def test_which_things(on, monkeypatch):
    guess, known = NS(box=None, source="asset estimate (no catalogue interior)"), NS(box=None, source="catalog profile")
    assert [round(c, 3) for c in FL.no_inside(None, "plate", guess)] == [50.0, 35.0]
    assert FL.no_inside(None, "plate", known) is None and FL.no_inside(None, "plate", NS(box=(0.02, 0.01), source="asset estimate")) is None
    assert all(FL.no_inside(None, n, guess) is None for n in ("round", "high", "not in it", None))
    monkeypatch.setenv("HOST2_FLAT_FACT", "0")
    assert FL.no_inside(None, "plate", guess) is None


def test_the_line():
    a = SF._place_line(dict(PLACE), 1, "the spoon's centre")
    assert a.endswith("Its rim is at z 0.928, its narrowest inside 58 mm across.")                          # all else as before
    assert SF._place_line(dict(PLACE, flat=None), 1, "the spoon's centre") == a
    b = SF._place_line(dict(PLACE, flat=(50.0, 35.0)), 1, "the spoon's centre")
    assert b == a.replace(", its narrowest inside 58 mm across.", "; xrd_holder_1 is 50 x 35 mm: a circle of 31 mm round its axis reaches past it on every side.")
    assert "within 31 mm of its axis" in b
    assert FL.no_inside_words("p", (80.0, 35.0), 31.0) == "; p is 80 x 35 mm: a circle of 31 mm round its axis reaches past it on its two long sides."
    assert FL.no_inside_words("p", (80.0, 70.0), 31.0) == "; p is 80 x 70 mm."


def test_asked_with_the_things_name():
    assert "FL.no_inside(sess, obj, inn)" in inspect.getsource(SF)
