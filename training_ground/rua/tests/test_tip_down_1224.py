"""HOST2_TIP_DOWN: over the opening and inside were told as two equal places; straight to the one inside from beside or below 0 of 16 came in, the vial knocked over in 13."""
import pytest

from rua.skills import _now as N

D = {"verb": "pipette", "hand": "left", "end": "the tip's end"}
NX = {"what": "release", "in": "vial_2ml_5", "over": True, "words": "over the middle of the opening, 10 mm above the rim", "hand_at": [0.475, -0.292, 1.176], "in_at": [0.475, -0.293, 1.157], "now": "over"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.setenv("HOST2_TIP_DOWN", "1")


def test_the_place_inside_is_told_from_the_one_over_the_opening(monkeypatch):
    t = N._t_tip_more(D, NX)
    assert "from there 19 mm straight down it is in the release place, " in t and "[0.475, -0.293, 1.157]" in t and "it comes into" not in t
    monkeypatch.setenv("HOST2_TIP_DOWN", "0")
    was = N._t_tip_more(D, NX)
    assert "it comes into the release place" in was and "straight down" not in was


def test_not_where_the_two_do_not_stand_over_each_other():
    t = N._t_tip_more(D, dict(NX, in_at=[0.490, -0.293, 1.157]))
    assert "it comes into the release place" in t and "straight down" not in t


def test_the_turn_told_as_clear_has_its_place_inside_too():
    r = {"why": {"why": "goal_inside", "part": "forearm", "thing": "hood", "mm": 12}, "clear": {"turn": 30, "hand_at": [0.46, -0.30, 1.176], "ypr": [30, 0, 90]}}
    t = N._t_tip_more(D, dict(NX, room=r))
    assert "turned 30 deg about the upright to the left the hand stands clear there: at [0.460, -0.300, 1.176], ypr [30, 0, 90], and from there 19 mm straight down it is in the release place" in t


def test_the_way_out_of_a_vessel_is_still_said_and_a_spatula_is_as_before(monkeypatch):
    s = {"in": "bottle_1", "down_mm": 80, "hand_at": [0.5, 0.17, 1.25]}
    assert "still in bottle_1, 80 mm below its rim" in N._t_tip_more(D, dict(NX, still=s))
    sp = dict(D, verb="scrape", end="the spoon's end")
    a = N._t_tip_more(sp, NX)
    monkeypatch.setenv("HOST2_TIP_DOWN", "0")
    assert a == N._t_tip_more(sp, NX) and "straight down" in a
