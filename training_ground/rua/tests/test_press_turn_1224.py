"""HOST2_PRESS_TURN (the finger's way against the push, told by the manual and measured in the outcome) and the openings of a stop in the call's own words (HOST2_MOVE_OPEN)."""
import importlib

import pytest

from rua.host2 import hand_words as HW
from rua.host2 import step_session as SS

AXIS = [0.214, 0.0, -0.977]


def _press(monkeypatch, on, ypr, axis=AXIS):
    monkeypatch.setenv("HOST2_PRESS_TURN", on)
    return SS._across({"control": "press", "hand": "left", "axis": axis}, {"hands": {"left": {"quat_xyzw": HW.quat(HW.rot_ypr(*ypr))}}})


def test_a_finger_across_the_push_is_told_with_its_angle(monkeypatch):
    assert _press(monkeypatch, "1", (0, 0, -90)) == ", the finger pointing 78 deg off the way of the push"      # fingers='forward' at a key that looks up
    assert _press(monkeypatch, "1", (0, 78, 90)) == ""                                                            # laid along the push, as press() does by itself
    assert _press(monkeypatch, "0", (0, 0, -90)) == ""
    assert _press(monkeypatch, "1", (0, 0, 0), [0, 0, 0]) == "" and SS._across({"hand": "left"}, {}) == ""


@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_the_manual_says_where_a_named_turn_lets_the_finger_point(monkeypatch, body):
    M = importlib.import_module(f"rua.bodies.{body}.manual")
    said = {}
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_PRESS_TURN", on)
        said[on] = str(M.short("press"))
    more = "; with one it points where the fingers of that orientation point, along axis or not"
    assert "the finger is laid along axis" in said["0"] and more not in said["0"] and said["1"].count(more) == 1 and said["1"].replace(more, "") == said["0"]


STOP = {"status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "left_thumb_2", "depth_mm": 16, "thing": "cabinet"}, "clear_open": {"tip": [0.05], "pinch": [0.055, 0.075]},
        "clear_words": ["tip open 50 mm (value 1.00)", "pinch open 55 to 75 mm (value -0.13 to 0.19)"], "clear_ways": [["fingers down, palm back", ["nip open 46 mm (value 1.00)", "pinch open 40 mm (value -0.37)"]]]}


def test_a_stop_names_the_openings_in_the_words_move_takes(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_OPEN", "0")
    monkeypatch.setattr(SS.TC, "MOVE_OPEN", False)
    old = SS._way(STOP, {"left": {"opening_m": 0.177}})
    assert "in the shape tip open 50 mm (value 1.00) or pinch open 55 to 75 mm (value -0.13 to 0.19)" in old and "palm back: nip open 46 mm (value 1.00) or pinch open 40 mm" in old
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    monkeypatch.setattr(SS.TC, "MOVE_OPEN", True)
    new = SS._way(STOP, {"left": {"opening_m": 0.177}})
    assert "stands clear with shape tip, value 1.00 (50 mm open) or shape pinch, value -0.13 to 0.19 (55 to 75 mm open)" in new
    assert "stands clear with fingers down, palm back, shape nip, value 1.00 (46 mm open) or shape pinch, value -0.37 (40 mm open)" in new
    assert new.split("; there")[0] == old.split("; there")[0]
