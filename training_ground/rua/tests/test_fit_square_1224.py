"""HOST2_FIT_SQUARE (default 0): the room a hole that is not round leaves a thing that is not round, as it is turned now and turned to fit (rua/skills/_fit_square.py; the photometer's cell and its cuvettes)."""
import math

import numpy as np
import pytest

from rua.skills import _clear_turn as CT, _facts as F, _fit_square as FQ, _now as N
from rua.tests.test_place_turn_1223 import BLOCKED, facts, sess_of      # noqa: F401 - the hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)

ANG = np.radians(np.arange(0, 360, FQ.STEP))


def square(half):
    return half / np.maximum(np.abs(np.cos(ANG)), np.abs(np.sin(ANG)))


TAB = FQ.table(square(6.25), square(8.0))


def test_the_room_is_the_one_of_a_square_in_a_square():
    for deg in (0, 10, 20, 30, 90, 110):
        t = math.radians(min(deg % 90, 90 - deg % 90))
        assert abs(FQ.turns_of(TAB, deg)["now"] - (8.0 - 6.25 * (math.cos(t) + math.sin(t)))) < 0.12, deg


@pytest.mark.parametrize("yaw,near", [(20, -20), (-20, 20), (110, -20), (70, 20), (179, 1), (-93, 3)])
def test_the_nearest_turn_that_fits_comes_first_and_its_quarter_turns_after(yaw, near):
    r = FQ.turns_of(TAB, yaw)
    assert abs(r["turns"][0] - near) <= 1 and len(r["turns"]) == 4 and abs(r["best"] - 1.75) < 0.05
    assert sorted(round((t - r["turns"][0]) % 360 / 90) for t in r["turns"]) == [0, 1, 2, 3]


def look(monkeypatch, yaw, own=square(6.25), wall=square(8.0)):
    """look() for a thing turned by yaw deg about the upright, its outline and the hole's as given."""
    monkeypatch.setattr(FQ, "_own", lambda s, d: own)
    monkeypatch.setattr(FQ, "_wall", lambda s, d, rest: wall)
    s, c, n = sess_of(), math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    s.ctx = {}
    return FQ.look(s, {"n": "cuv", "R": np.array([[c, -n, 0], [n, c, 0], [0, 0, 1.0]]), "axis": np.array([0, 0, 1.0])}, [0.65, 0.41, 1.0])


def test_said_only_where_a_turn_makes_the_difference(monkeypatch):
    monkeypatch.setenv("HOST2_FIT_SQUARE", "1")
    assert look(monkeypatch, 20)["turns"][0] == -20 and look(monkeypatch, 0) is None and look(monkeypatch, 90) is None and look(monkeypatch, 3) is None
    assert look(monkeypatch, 20, own=None) is None and look(monkeypatch, 20, wall=None) is None           # a round one
    assert look(monkeypatch, 20, wall=square(20.0)) is None                                              # room enough at every turn
    assert look(monkeypatch, 20, wall=square(5.0)) is None                                               # too narrow at every turn (something stands in it)
    monkeypatch.setenv("HOST2_FIT_SQUARE", "0")
    assert look(monkeypatch, 20) is None


def test_the_words_give_both_numbers_and_no_advice(monkeypatch):
    monkeypatch.setenv("HOST2_FIT_SQUARE", "1")
    s = FQ.words("cuvette_qs_1", look(monkeypatch, 20))
    assert s == "as cuvette_qs_1 is turned about the upright now it has 0.1 mm of play to a side in it, turned on by -20 deg 1.7 mm of play to a side"
    assert "it has no room in it" in FQ.words("cuvette_qs_1", look(monkeypatch, 40))
    line = N._t_place({"name": "cuvette_qs_1", "hand": "right", "held": True, "at": [0.5, -0.2, 1.0], "tilt": 0.0, "up_mm": 0.0,
                       "place": {"name": "hach_dr6000:cell", "at": [0.65, 0.41, 1.0], "side_mm": 628.0, "up_mm": 0.0, "tol_mm": [5.0, 10.0], "fit": look(monkeypatch, 20)}})
    assert "0.1 mm of play to a side in the hole that place is, turned on by -20 deg 1.7 mm" in line
    for w in ("should", "better", "try ", "instead", "must"):
        assert w not in s + line


def told(facts, monkeypatch, value, free_from, fit={"now": 0.1, "best": 1.75, "turns": [-20, 70, -110, 160]}):      # noqa: F811, B006
    monkeypatch.setenv("HOST2_FIT_SQUARE", value)
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    monkeypatch.setattr(FQ, "look", lambda *_a: fit if value == "1" else None)
    asked = []

    def beside(inner, bs, ad, n, h, goal, offs, turns=CT.TURNS_DEG):
        asked.append((offs, list(turns)))
        o = next((o for o in offs if len(o) == 3 and o[2] >= free_from - 1e-9), None)
        return {"turn": turns[0], "off": o, "free": True} if o else None
    monkeypatch.setattr(CT, "beside", beside)
    s = sess_of()
    s.ctx = {}
    return facts([{"turn": 0, "free": True}], sess=s), s, asked


def test_the_told_place_of_the_hand_is_the_one_at_which_it_fits(facts, monkeypatch):      # noqa: F811
    s, sess, asked = told(facts, monkeypatch, "1", 0.0)
    assert s.startswith("It stands upright with the right hand at yaw_deg -20, ") and "its base centre is there when that hand's xyz is" in s and asked[0][1] == [-20, 70, -110, 160]
    assert sess.ctx["place_turn"]["ypr"][0] == -20.0 and sess.ctx["place_turn"]["off"] == [0.0, 0.0, 0.0]
    s, sess, _a = told(facts, monkeypatch, "1", 0.003)
    assert "its base centre is 8 mm above its place, at [0.65, 0.41, 1.008], when that hand's xyz is" in s and "At its place itself" not in s and "does not get there" in s
    assert sess.ctx["place_turn"]["off"] == [0.0, 0.0, 0.008]


def test_off_or_fitting_or_no_clear_turn_the_words_are_as_before(facts, monkeypatch):      # noqa: F811
    before = told(facts, monkeypatch, "0", 0.0)[0]
    assert "turned as now it is there" in before
    assert told(facts, monkeypatch, "1", 0.0, fit=None)[0] == before and told(facts, monkeypatch, "1", 9.0)[0] == before
