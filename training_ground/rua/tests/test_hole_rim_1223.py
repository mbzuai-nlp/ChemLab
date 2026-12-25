"""HOST2_HOLE_RIM: the rim of a hole, and the holder that reaches higher up round it (rua/skills/_hole_rim.py, _facts.hole_line, _rack_over_hole)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _hole_rim as HR


def walls(*rows, sides=8):
    return lambda mm: [g for a, b, g in rows if a <= mm <= b for _ in range(sides)]


def test_the_pocket_of_a_tray():
    r = HR.rim_mm(walls((0, 13, 0.4)), 32)
    assert r == 13 and HR.words(r, lambda mm: 1.322 + 1e-3 * mm) == " Its rim is 13 mm over the place (z 1.335)."
    assert HR.beside_rim(r, 10) == "; its base is then 3 mm below the rim of the hole" and HR.beside_rim(r, 20).endswith("7 mm above the rim of the hole") and "level with" in HR.beside_rim(r, 13)


def test_the_rim_to_a_millimetre_and_the_first_one():
    assert [HR.rim_mm(walls((0, n, 1.0), (112, 117, 2.0)), 178) for n in (1, 2, 5, 6, 13)] == [1, 2, 5, 6, 13]


def test_no_hole_no_rim_and_a_wall_past_the_thing():
    assert HR.rim_mm(walls(), 60) is None and HR.words(None, float) == "" and HR.beside_rim(None, 10) == ""
    assert HR.rim_mm(walls((0, 60, 1.0), sides=3), 60) is None                              # walls on three sides are no hole
    assert HR.rim_mm(walls((0, 99, 1.0)), 40) is None and HR.rim_mm(walls((50, 60, 1.0)), 90) is None


@pytest.mark.parametrize("sw, rim, deck, said", [("1", 6, 1.117, True), ("0", 6, 1.117, False), ("1", 13, 1.013, False), ("1", None, 1.117, False), ("1", 6, None, False)])
def test_a_deck_over_a_well_is_named_again(sw, rim, deck, said, monkeypatch):
    monkeypatch.setenv(HR.ENV, sw)
    monkeypatch.setattr(HR, "of", lambda *a: rim)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "holder_top", lambda *a: deck and {"name": "rack", "z": deck})
    monkeypatch.setattr(F, "rack_line", lambda *a: "The place is in rack")
    assert F._rack_over_hole(NS(inner=None), {"h": 0.178}, [0.5, 0.0, 1.0], 0.0025, ()) == ("The place is in rack" if said else None)


@pytest.mark.parametrize("sw, more", [("0", ""), ("1", " Its rim is 13 mm over the place (z 1.013).")])
def test_in_the_line_of_a_hole(sw, more, monkeypatch):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    monkeypatch.setenv(HR.ENV, sw)
    monkeypatch.setattr(OB, "T_world_base", lambda i: np.eye(4))
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(CL, "measure", lambda i, T, top, up, r, g, skip_names=(): {"side": [("x", (0.0, "tray") if 1e3 * (g[2] - 1.0) < 13.5 else None)] * 8})
    s = F.hole_line(NS(inner=None), "vial", np.array([0.5, 0.0, 1.0]), 0.0058, 0.032, ())
    assert s == "The place is a hole: just above its floor the wall stands 0 mm from vial's all round; it is at least 10 mm deep (to z 1.010)." + more
    assert F._rim_beside(NS(inner=None), {"spec": {"radius_m": 0.0058}, "h": 0.032, "n": "v"}, [0.5, 0.0, 1.0], 10.0) == ("; its base is then 3 mm below the rim of the hole" if sw == "1" else "")
