"""HOST2_FITS_NEAR: the furnace's bar stands 11 mm in front of its leaf: at its very middle no hand has room, a few millimetres in front of it one has (rua/skills/door/near.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts as AF
from rua.skills.door import facts as DF, near as NR

LEAF, BAR = (np.array([0.626, -0.02, 1.282]), np.eye(3), np.array([0.01, 0.1975, 0.1475])), (np.array([0.579, -0.02, 1.395]), np.eye(3), np.array([0.016, 0.146, 0.016]))


def scene(monkeypatch, clear_to, wide_to=9.0):
    """a room where a hand with the fingers down and the palm forward has room up to x = clear_to, no other has; past x = wide_to with one opening only"""
    asked = []

    def openings(_bs, hand, poses):
        p, R = np.asarray(poses["pinch"][0], float), np.asarray(poses["pinch"][1], float)
        f, m = HW.word([R[i][0] for i in range(3)]), HW.word([-R[i][2] for i in range(3)])
        asked.append((round(float(p[0]), 3), hand, f, m))
        return {"pinch": ([0.040] if p[0] > wide_to + 1e-9 else [0.075, 0.100]) if (f, m) == ("down", "forward") and p[0] <= clear_to + 1e-9 else [], "power": []}
    monkeypatch.setattr(AF, "closing", lambda s: NS(of_hand=lambda g, h: g, grip_from_point=lambda s: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "shape_points", lambda s: {"pinch": [0.0, 0.0, 0.0], "power": [0.0, 0.0, 0.0]})
    monkeypatch.setattr(AF, "tried_mm", lambda s, w: "pinch open 40 to 126 mm")
    monkeypatch.setattr(DF, "outward", lambda P, v: np.array([-1.0, 0.0, 0.0]))
    P = NS(boxes=lambda v: [LEAF, BAR], v0=0.0)
    return NS(ad=NS(openings=openings, hands=lambda bs: ("left", "right"), to_action=lambda bs, p: p), bs=None, _o0=lambda: [0.0, 0.0, 0.0]), P, asked


def test_off_is_as_before(monkeypatch):
    s, P, asked = scene(monkeypatch, 0.575)
    monkeypatch.delenv("HOST2_FITS_NEAR", raising=False)
    seen = []
    L = DF.fits_line(s, P, 0.0, seen)
    assert len(L) == 1 and L[0].startswith("With its grip point at the middle of its grip a hand touches something else there, however far open:") and seen == [] and len(asked) == 14
    monkeypatch.setenv("HOST2_FITS_NEAR", "0")
    assert DF.fits_line(s, P, 0.0) == L


@pytest.mark.parametrize("clear_to, mm, x", [(0.575, 4, 0.575), (0.571, 8, 0.571), (0.564, 16, 0.563)])
def test_the_place_in_front_of_the_bar_with_room_is_named(monkeypatch, clear_to, mm, x):
    s, P, _ = scene(monkeypatch, clear_to)
    monkeypatch.setenv("HOST2_FITS_NEAR", "1")
    seen = []
    a, b = DF.fits_line(s, P, 0.0, seen)
    assert a.startswith("With its grip point at the middle of its grip a hand touches something else there")
    assert b.startswith(f"With its grip point at a point {mm} mm in front of that middle, [{x:.3f}, -0.020, 1.395], a hand touches nothing else there when it is turned so: fingers down, palm forward (left or right hand): pinch open 75 to 100 mm")
    assert "however far open" not in b and b.count(".") and b.endswith(".")
    assert {(h, f, m) for h, f, m, *_ in seen} == {("left", "down", "forward"), ("right", "down", "forward")} and all(abs(r[3][0] - x) < 1e-6 for r in seen)


def test_nothing_near_is_said_of_a_grip_that_has_room_at_its_middle_or_nowhere(monkeypatch):
    monkeypatch.setenv("HOST2_FITS_NEAR", "1")
    s, P, asked = scene(monkeypatch, 0.6)
    seen = []
    assert len(DF.fits_line(s, P, 0.0, seen)) == 1 and len(asked) == 14 and len(seen) == 2
    s, P, asked = scene(monkeypatch, 0.5)
    seen = []
    assert len(DF.fits_line(s, P, 0.0, seen)) == 1 and seen == [] and len(asked) == 14 * 5                    # the middle and four places in front of it


def test_the_place_with_the_most_room_is_named_not_the_first(monkeypatch):
    """12-23 by hand: 4 mm in front one opening was clear (the mover had none), 12 mm in front all of them"""
    monkeypatch.setenv("HOST2_FITS_NEAR", "1")
    s, P, _ = scene(monkeypatch, 0.575, wide_to=0.567)
    seen = []
    assert "at a point 12 mm in front of that middle, [0.567," in DF.fits_line(s, P, 0.0, seen)[1]
    assert seen and all(abs(r[3][0] - 0.567) < 1e-6 for r in seen)


def test_it_is_asked_again_only_when_the_grip_or_the_robot_moved(monkeypatch):
    """the look between the turns (HOST2_HAND_POSE) asks every turn"""
    monkeypatch.setenv("HOST2_FITS_NEAR", "1")
    s, P, asked = scene(monkeypatch, 0.575, wide_to=0.567)
    at = [0.0, 0.0, 0.0]
    s.ad.base_xy_yaw = lambda bs: tuple(at)
    a, b, c = [], [], []
    L = NR.lines(s, BAR, [-1.0, 0.0, 0.0], a)
    n = len(asked)
    assert NR.lines(s, BAR, [-1.0, 0.0, 0.0], b) == L and len(asked) == n and [r[:3] for r in a] == [r[:3] for r in b]
    at[0] = 0.02
    assert NR.lines(s, BAR, [-1.0, 0.0, 0.0], c) == L and len(asked) == 2 * n
    NR.lines(s, BAR, [-1.0, 0.0, 0.0], [], (("down", "forward"),))
    assert len(asked) == 2 * n + 2 * 5                                                       # two hands, one way, four places and the best once more


def test_never_past_the_grips_own_surface():
    assert [d for d, _p in NR.points((BAR[0], BAR[1], np.array([0.006, 0.1, 0.006])), [-1.0, 0.0, 0.0])] == [0.004]
    d, p = NR.points(BAR, [-1.0, 0.0, 0.0])[-1]
    assert d == 0.016 and np.allclose(p, [0.563, -0.02, 1.395])


def test_the_facts_keep_the_push_beside_such_a_hold():
    import inspect
    assert "or len(fits) > 1" in inspect.getsource(DF)
