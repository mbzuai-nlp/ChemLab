"""HOST2_LEAN_AXIS: the [target] lines of a pick name the top of a thing that leans, and where its axis is from the hand's grip point.  The reading is run6's own: calcination k 260, after turn 12 (turns 10, 11, 13, 14 and 15 closed on nothing)."""
import copy

import pytest

from rua.skills import _lean_axis as LX, _now as NW

NOW = {"name": "autosorb_tube_2", "at": [0.707, -0.244, 0.908], "tilt": 8.651630373795982, "up_mm": 0.0, "side_mm": 5.476908755844759, "hand": None, "held": False, "how": "up", "on": "at characterization_pad:P2", "gap_mm": 0.0,
       "top": [0.721, -0.2, 1.212], "mid": [0.714, -0.222, 1.06], "hands": [{"hand": "right", "grip": [0.7179, -0.2211, 1.1882], "to": [-0.0039, -0.0009, -0.1282], "on": []}], "between": 0.8217, "r": 0.01, "kind": "pick"}


def told(monkeypatch, on="1", **kw):
    monkeypatch.setenv("HOST2_LEAN_AXIS", on)
    return NW.text(dict(copy.deepcopy(NOW), **kw))


def test_the_hand_that_closed_on_nothing_five_times_is_told_the_side(monkeypatch):
    s = told(monkeypatch)
    assert "(z 0.908 to 1.212, its top at [0.721, -0.200, 1.212]); from the right hand's grip point it is [-0.004, -0.001, -0.128]" in s
    assert "; the grip point, where the fingers close, is 7.6 mm outside its wall; it leans: at the height of the right hand's grip point its axis is 2 mm ahead and 18 mm left of that point" in s


def test_at_0_as_it_was(monkeypatch):
    s = told(monkeypatch, "0")
    assert "its top at" not in s and "it leans" not in s and "(z 0.908 to 1.212); from the right" in s
    assert s == told(monkeypatch).replace(", its top at [0.721, -0.200, 1.212]", "").replace("; it leans: at the height of the right hand's grip point its axis is 2 mm ahead and 18 mm left of that point", "")


@pytest.mark.parametrize("kw", [{"tilt": 1.0, "top": [0.716, -0.221, 1.212]}, {"tilt": 0.0, "at": [0.714, -0.222, 0.908], "top": [0.714, -0.222, 1.212]}])
def test_a_thing_that_stands_reads_as_before(monkeypatch, kw):
    kw = {"at": [0.712, -0.223, 0.908], **kw}
    assert told(monkeypatch, **kw) == told(monkeypatch, "0", **kw)


def test_in_a_hand_or_beside_its_length(monkeypatch):
    held = told(monkeypatch, hand="right", held=True)
    assert "its top at" not in held and "it leans" not in held
    monkeypatch.setenv("HOST2_LEAN_AXIS", "1")
    assert LX.beside_grip("left", [0.7, -0.2, 1.3], NOW["at"], NOW["top"], 8.0) == "" == LX.beside_grip("left", [0.7, -0.2, 0.9], NOW["at"], NOW["top"], 8.0)      # over its top, under its foot
    assert LX.beside_grip("left", [0.7145, -0.2, 1.06], NOW["at"], NOW["top"], 8.0) == ""                                                                 # at its middle's height the middle says it
    assert LX.beside_grip("left", [0.721, -0.2, 1.212], NOW["at"], NOW["top"], 8.0).endswith("its axis goes through that point")
