"""HOST2_GRIP_AT_STAND: the start's line "Room for the hand with the tip's end over an opening" tells a lower place on the handle as one to hold the tool by only when the hand has
room there at the tool's stand too, where the grip is made (skills/_tool_room.py over_line)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _tool_room as TR

TIP, LONG, LOW = [0.733, 0.016, 0.992], 0.323, 0.290             # lab 1's hood, the 10 mL pipette: its end in the stand, its held place, the handle's low end
BOTTLE = [0.5, 0.1, 1.093 + LONG]


def sess(free):
    """free(over the bottle or at the stand, z of the grip point, yaw) -> bool"""
    from rua.host2 import hand_words as HW

    def openings(bs, h, poses, tried=None):
        (xyz, R), = poses.values()
        D = np.asarray(R) @ np.asarray(HW.rot(HW.orientation({"fingers": "forward", "palm": "left" if h == "right" else "right"}, [0.0, 0.0, 0.0, 1.0]))).T
        return {"pinch": [0.04] if free("bottle" if abs(xyz[0] - 0.5) < 0.01 else "stand", float(xyz[2]), round(float(np.degrees(np.arctan2(D[1, 0], D[0, 0]))))) else []}
    return NS(ad=NS(openings=openings), bs=None)


@pytest.fixture
def say(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: NS(of_hand=lambda p, h: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(F, "shape_points", lambda s: {"pinch": [0, 0, 0]})
    monkeypatch.setattr(F, "reach_ways", lambda s, p: ({"right": ["palm left"]}, 0.9))
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    return lambda free, **k: TR.over_line(sess(free), LONG, [("bottle", BOTTLE)], "the tip's end", TIP[2], LOW, **k)


SASH = lambda place, z, yaw: (z < 1.40 or yaw == 60) if place == "bottle" else z > 1.30          # noqa: E731  (the stand's ring reaches up to the lower grip)


def test_a_lower_grip_the_stand_leaves_no_room_for_is_not_offered(say, monkeypatch):
    monkeypatch.setenv("HOST2_GRIP_AT_STAND", "1")
    t = say(SASH, tip=TIP)
    assert "there is room at the held place, turned 60 deg about the upright to the left, or when it holds the tool at most 303 mm above the tip's end, but so low the hand has no room at the tool's stand." in t
    assert "z 1.295" not in t


def test_one_the_stand_has_room_for_is_told_as_before(say, monkeypatch):
    free = lambda place, z, yaw: z < 1.40 if place == "bottle" else True                          # noqa: E731
    was = say(free)
    monkeypatch.setenv("HOST2_GRIP_AT_STAND", "1")
    assert say(free, tip=TIP) == was and "at most 303 mm above the tip's end (z 1.295 while it is in its stand)" in was


def test_no_room_anywhere_says_what_it_said(say, monkeypatch):
    monkeypatch.setenv("HOST2_GRIP_AT_STAND", "1")
    assert say(lambda *a: False, tip=TIP).endswith("; neither lower on its handle nor turned about the upright.")
    assert say(lambda *a: True, tip=TIP) is None


def test_without_the_switch_or_with_the_tool_out_of_its_stand_nothing_changes(say, monkeypatch):
    monkeypatch.delenv("HOST2_GRIP_AT_STAND", raising=False)
    was = say(SASH)
    assert say(SASH, tip=TIP) == was and "(z 1.295 while it is in its stand)" in was
    monkeypatch.setenv("HOST2_GRIP_AT_STAND", "1")
    assert say(SASH, tip=None) == was
