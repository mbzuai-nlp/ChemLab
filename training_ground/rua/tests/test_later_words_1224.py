"""(17:40: the later turns read together): two sentences of one [target] line that denied each other, found in run6's own lines.
1. HOST2_WAY_FIRST beside the look at the place itself: k 302 turn 12 ("no way to it was found from where it is now"), k 234 turn 3 (the place is inside the hood).
2. HOST2_NARROW_NO beside the lower hold: k 234 turn 19 ("turned as now, it does": what it does was in the sentence before)."""
import copy

import pytest

from rua.skills import _now as N, _way_first as WF

NOW = {'name': 'tool_pipette10_characterization', 'verb': 'pipette', 'hand': 'right', 'carry': 1.0, 'held': True, 'docked': False, 'loaded': False, 'from': 'tube_15ml_3', 'to': 'ts_vial_1', 'done': 0, 'loads': 1, 'spilled': False, 'off_mm': 115.2, 'ml': 4.0, 'at': [0.649, -0.426, 1.013], 'end': "the tip's end", 'lean': {'deg': 4, 'about': [-0.58, 0.81, 0.0]}, 'next': {'what': 'draw', 'in': 'tube_15ml_3', 'way': [-0.188, 0.646, -0.05], 'mouth': {'up_mm': -7.425543992576555, 'off_mm': 661.5719540009038, 'over': [-0.188, 0.646, 0.018]}, 'now': {'ok': False, 'why': ["47 mm above the liquid's surface", '672 mm beside the middle of it (7 at most)'], 'fallen': None}, 'now_first': True, 'over': True, 'hand_at': [0.444, 0.231, 1.355], 'hand_ypr': None, 'words': True, 'in_at': [0.444, 0.231, 1.287], 'room': {'why': {'why': 'in_the_way', 'part': None, 'thing': 'tool_pipette200_characterization, pad_characterization_pad_P1', 'mm': None}}}, 'kind': 'tool'}      # run6, lab 4 k 302, round 7, after turn 12
K = {"thing": "tool_pipette200_characterization", "out": [0.632, -0.415, 1.435], "level": [0.444, 0.231, 1.435], "drop_mm": 80}


def line(why=None, k=K, **room):
    d = copy.deepcopy(NOW)
    d["next"]["first_way"] = k
    if why is not None:
        d["next"]["room"] = dict({"why": why}, **room) if why else None
    return N.text(d)


@pytest.fixture(autouse=True)
def words(monkeypatch):
    monkeypatch.setenv("HOST2_TIP_HAND_AT", "1")


def test_a_clear_way_and_no_way_in_one_move():
    s = line()
    assert "over it the way is clear by these places of the right hand" in s
    assert "the hand stands clear; in one move from where it is now no way to it was found (in the way: tool_pipette200_characterization, pad_characterization_pad_P1)" in s
    for k in (None, dict(K, out=None, level=None)):                      # no clear way told: the words as they were
        assert "the hand stands clear, but no way to it was found from where it is now (in the way: " in line(k=k)


def test_no_way_is_told_to_a_place_that_is_not_to_be_had():
    for why in ({"why": "goal_inside", "part": "right_hand_index_0", "thing": "esco_efa5uduvw", "mm": 22.0}, {"why": "end_of_reach", "part": None, "thing": None, "mm": 79.0}):
        s = line(why)
        assert "stands in the straight way there" not in s and "the way is clear" not in s and "over the opening, turned as now, " in s and s == line(why, k=None)
    assert "the way is clear" in line({})                                # the place is free: the way as before


@pytest.mark.parametrize("v, words", [("0", "it does"), ("1", "the hand has room there")])
def test_the_lower_hold_says_what(monkeypatch, v, words):
    monkeypatch.setenv("HOST2_NARROW_NO", v)
    s = line({"why": "goal_inside", "part": "arm", "thing": "esco_efa5uduvw", "mm": 49.0}, k=None, lower_mm=20)
    assert s.endswith(f"; held 20 mm lower on its handle, turned as now, {words}"), s
