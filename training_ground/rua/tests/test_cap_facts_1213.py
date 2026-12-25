"""12-13 (cap cycle round 1213_1311): the operator facts of the hand's reach, the cap seat, the thread rule's placement and the wrist."""
from __future__ import annotations

import math

import pytest

from rua.isaac import step_facts as SF
from rua.xh import facts as F


def test_seat_text_under_the_top():
    t = SF.seat_text("product_754", [1.0, 2.0, 3.0], [0.4, 0.0, 0.2835], -0.008, on=False)
    assert "8 mm under the container's top" in t and "the cap off" in t
    assert "world [1.0, 2.0, 3.0]" in t and "action frame [0.4, 0.0, 0.2835]" in t
    assert "cap's origin is when the cap is on" in t


def test_cap_rule_behaviour_facts():
    L = SF.cap_rule_behaviour_facts(0.075, 20.0, True, 0.005)
    t = " ".join(L)
    assert "does not place that cap" in t and "75 mm or more" in t and "5 mm over the seat" in t
    assert "tilted 20 deg or more" in t and "not in the capture zone" in t and "goes back to 0" in t
    t2 = " ".join(SF.cap_rule_behaviour_facts(0.075, 20.0, False, 0.005))
    assert "gripped or not" in t2 and "does not place" not in t2


def test_wrist_text_room_each_way():
    lo, hi = -2.8973, 2.8973
    t = SF.wrist_text(math.radians(120.0), lo, hi)
    assert "obs['joints']" in t and "panda_joint7" in t and "-166.0 .. 166.0 deg" in t
    assert "Now 120.0 deg: 46 deg left in + and 286 deg left in -" in t
    assert "not the hand's yaw" in t
    assert "Now" not in SF.wrist_text(None, lo, hi)


def test_every_cap_pad_of_the_station_is_a_fact():
    from rua.isaac import step_facts as SF

    a = SF.cap_pad_text("cap_pad_analysis", [1.0, 2.0, 0.9], [0.4, -0.2, 0.03], 1)
    b = SF.cap_pad_text("cap_pad_analysis_1", [1.2, 2.4, 0.9], [0.5, 0.1, 0.03], 2)
    assert "a cap pad (cap_pad_analysis)" in a and "another cap pad (cap_pad_analysis_1)" in b and "[0.5, 0.1, 0.03]" in b


def test_cap_pads_near_the_base_are_stated_first_and_far_ones_counted():
    from rua.isaac import step_facts as SF

    rows = [("cap_pad_analysis", [-23.6, 0.38, 0.857], [0.34, 44.614, 0.0]), ("cap_pad_analysis_11", [-23.6, -44.563, 0.857], [0.34, -0.33, 0.0]),
            ("cap_pad_analysis_2", [-23.6, 4.7, 0.857], [0.34, 48.9, 0.0])]
    L = SF.cap_pad_lines(rows)
    assert len(L) == 2 and "a cap pad (cap_pad_analysis_11)" in L[0] and L[1].startswith("2 more cap pads")
    assert SF.cap_pad_lines(rows[:1]) == ["1 cap pad of this station is further than 1.5 m from the robot's base now (none is nearer)."]
