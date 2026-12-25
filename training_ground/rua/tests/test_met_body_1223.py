"""HOST2_MET_BODY: which piece of the instrument a finger stands on goes by the body the simulator names, not by what is near."""
from __future__ import annotations

import types

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.skills.door import facts as F

TOWARD = "its door_top, edge, 24 mm from the grip's middle (a push on it there moves it toward the asked value)"
BODY, LEAF = "Articulations_Equipment_mt_xpr204e/Geometry/base_link", "Articulations_Equipment_mt_xpr204e/Geometry/base_link/door_top"
HIT = {"body_link": "right_hand_index_1_link", "other": "mt_xpr204e", "other_prim": BODY, "force_n": 31.0}


def told(monkeypatch, on, hits, by="right", link="hand_index_1", near=TOWARD, own="door_top"):
    """after_call at a finger 5 mm from the leaf's edge, which met() calls the leaf."""
    monkeypatch.setenv("HOST2_MET_BODY", on)
    monkeypatch.setattr(F, "moving", lambda s: (types.SimpleNamespace(slide=True), "mt_xpr204e", "door_top", 0.017, 0.150))
    monkeypatch.setattr(F, "met", lambda s, p, m=None, own=False: near if not own else "its door_top, edge, 31 mm from the grip's middle")
    monkeypatch.setattr(F, "pushed", lambda *a: None)
    s = types.SimpleNamespace(step={"instrument": "mt_xpr204e"}, reward_mem={"own_link": own}, bs=None, _o0=lambda: np.zeros(3), ad=types.SimpleNamespace(from_action=lambda b, p: p), _hits=lambda skip_floor: hits)
    return F.after_call(s, None, {"control": "move", "reason": "contact", "contact_by": by, "contact_on": link, "contact_with": "mt_xpr204e", "contact_at": [0.62, 0.04, 1.22]})["contact_part"]


def test_a_finger_on_the_fixed_pane_beside_the_door_is_not_on_the_door(monkeypatch):
    assert told(monkeypatch, "1", [HIT]) == "its fixed body, not its door_top"
    assert told(monkeypatch, "1", [HIT], link="right_hand_index_1_link") == "its fixed body, not its door_top"      # (as the second body names it)
    assert told(monkeypatch, "0", [HIT]).startswith("its door_top, edge")                          # off: as before


@pytest.mark.parametrize("hits, by, link", [
    ([dict(HIT, other_prim=LEAF)], "right", "hand_index_1"),                                        # on the leaf
    ([dict(HIT, force_n=4.0), dict(HIT, other_prim=LEAF, force_n=9.0)], "right", "hand_index_1"),   # on both, more on the leaf
    ([dict(HIT, body_link="right_hand_thumb_2_link")], "right", "hand_index_1"),                    # another finger's contact says nothing of this one
    ([], "right", "hand_index_1"), ([HIT], "body", "torso_link")])
def test_else_the_words_are_as_before(monkeypatch, hits, by, link):
    assert told(monkeypatch, "1", hits, by, link).startswith("its door_top, edge")


def test_the_leaf_itself_far_from_its_boxes_is_still_the_leaf(monkeypatch):
    """54 stops on the stem of the Parr's vent handle read "its lid, not its vent_handle"."""
    on_leaf, near = [dict(HIT, other_prim=LEAF)], "its lid, not its door_top"
    assert told(monkeypatch, "1", on_leaf, near=near) == "its door_top, edge, 31 mm from the grip's middle"
    assert told(monkeypatch, "0", on_leaf, near=near) == near
    assert told(monkeypatch, "1", on_leaf, near="its fixed body, not its door_top").startswith("its door_top, edge")


def test_another_moving_part_is_told_by_its_own_name(monkeypatch):
    other = [dict(HIT, other_prim=BODY + "/door_right")]
    assert told(monkeypatch, "1", other) == "its other door (door_right), not its door_top"
    assert told(monkeypatch, "1", [dict(HIT, other_prim=BODY + "/drop_band")], near="its lid, not its door_top") == "its drop_band, not its door_top"
    grip = "the grip of its other door (door_right), not its door_top"
    assert told(monkeypatch, "1", other, near=grip) == grip                                         # (more is said already)


def test_what_is_no_part_of_the_instrument_or_not_known_changes_nothing(monkeypatch):
    assert told(monkeypatch, "1", [dict(HIT, other="qtube50_2_cap", other_prim="RigidObjects_Labware_qtube50_2_cap")]) == TOWARD
    assert told(monkeypatch, "1", [HIT], own="") == TOWARD


def test_a_piece_known_to_be_the_leaf_has_no_limit_of_distance(monkeypatch):
    box = (np.zeros(3), np.eye(3), np.array([0.01, 0.01, 0.002]))
    P = types.SimpleNamespace(slide=False, v0=0.0, boxes=lambda v: [box], toward=lambda p, s: None, move=lambda c, a: c)
    monkeypatch.setattr(F, "outward", lambda P, v: np.array([0.0, 0.0, 1.0]))
    monkeypatch.setattr(F, "other_piece", lambda s, p, n: "its lid, not its vent_handle")
    s, m = types.SimpleNamespace(_swing_grip=(np.zeros(3), None)), (P, "parr_4591", "vent_handle", 0.0, 1.571)
    p = np.array([0.0, 0.0, -0.04])
    assert F.met(s, p, m) == "its lid, not its vent_handle"
    assert F.met(s, p, m, own=True) == "its vent_handle, inner side, 40 mm from the grip's middle"


def test_the_robots_own_limit_says_on_what_and_where():
    """12-23 22:24: with HOST2_ROBOT_GIVES the reply had lost '(its fixed body, not its door_top) at [..]'."""
    o = {"status": "stopped", "reason": "contact", "hands": {}, "contact_by": "right", "contact_on": "hand_palm", "contact_with": "mt_xpr204e", "contact_part": "its fixed body, not its door_top",
         "contact_at": [0.665, 0.032, 1.224], "robot_gives": {"n": 156.2, "share": 1.17, "why": "tips", "to": "to its right", "along": [-0.55, -0.82, 0.16]}}
    line = SS.say({"control": "move", "hand": "right", "xyz": [0.78, 0.02, 1.25]}, o)
    assert "between the right hand and mt_xpr204e (its fixed body, not its door_top) at [0.665, 0.032, 1.224] the robot itself would tip over to its right" in line
