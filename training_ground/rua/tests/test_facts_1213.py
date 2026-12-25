"""12-13 (round 1213_0406 system faults S5, S8, S10, S3 facts): pure helpers of the operator's facts and truth answers."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from rua.isaac import step_facts as SF
from rua.isaac import truth as TR
from rua.perception import truth_tools as TT


# ---------------------------------------------------------------- S5: instrument-slot place queries
def test_place_query_text_instrument_slot():
    assert SF.place_query_text({"instrument": "mt_xpr204e", "slot": "pan"}) == "place:mt_xpr204e:pan"
    assert SF.place_query_text({"place": "analysis_pad", "position": "P2"}) == "place:analysis_pad:P2"
    assert SF.place_query_text({"place": "thermal_tray"}) == "place:thermal_tray"
    assert "None" not in SF.place_query_text({"instrument": "oven_1", "slot": "shelf_1"})


def test_place_query_loc():
    ins = {"mt_xpr204e", "oven_1"}
    assert TR.place_query_loc("place:mt_xpr204e:pan", ins) == {"instrument": "mt_xpr204e", "slot": "pan"}
    assert TR.place_query_loc("place:analysis_pad:P2", ins) == {"place": "analysis_pad", "position": "P2"}
    assert TR.place_query_loc("place:analysis_pad", ins) == {"place": "analysis_pad"}
    assert TR.place_query_loc("place:None", ins) is None
    assert TR.place_query_loc("vial_a", ins) is None


def test_same_loc_and_occupants():
    assert TR.same_loc({"instrument": "o", "slot": "s1"}, {"instrument": "o", "slot": "s1", "extra": 1})
    assert not TR.same_loc({"instrument": "o", "slot": "s1"}, {"instrument": "o", "slot": "s2"})
    assert TR.same_loc({"place": "p", "position": "P1"}, {"place": "p", "position": "P1"})
    assert not TR.same_loc({"place": "p", "position": "P1"}, {"instrument": "p", "slot": "P1"})
    where = {"a_obj": {"instrument": "o", "slot": "s1"}, "b_obj": {"instrument": "o", "slot": "s1"}, "c_obj": {"place": "pad", "position": "P1"}}
    inner = types.SimpleNamespace(handled=sorted(where), scene=types.SimpleNamespace(cid_of={"a_obj": "a", "b_obj": "b", "c_obj": "c"}),
                                  where=lambda n: (where[n], "", None))
    assert TR.occupants(inner, {"instrument": "o", "slot": "s1"}) == ["a", "b"]
    assert TR.occupants(inner, {"instrument": "o", "slot": "s1"}, skip="a") == ["b"]
    assert TR.occupants(inner, {"instrument": "o", "slot": "s9"}) == []


def test_open_end_convention():
    assert SF.open_end(0.0, 1.57) == "upper"
    assert SF.open_end(-1.57, 0.0) == "lower"
    assert SF.open_end(0.0, 0.3) == "upper"
    assert SF.open_end(None, 1.0) is None


# ---------------------------------------------------------------- S10: grip box axes and stand-off
def test_box_extent_text_has_directions():
    t = SF.box_extent_text([0.024, 0.056, 0.13], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert t == "24 mm along [1.0, 0.0, 0.0], 56 mm along [0.0, 1.0, 0.0], 130 mm along [0.0, 0.0, 1.0]"


def test_standoff_text():
    assert "no separate handle" in SF.standoff_text(None, None)
    assert "does not stand out" in SF.standoff_text(0.0, -0.02)
    assert "free gap of 15 mm" in SF.standoff_text(0.035, 0.015)
    assert "no gap" in SF.standoff_text(0.02, 0.0)


def test_box_axes_and_thickness():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])         # box turned 90 deg about z
    ax = TT.box_axes(R, [0.012, 0.028, 0.065])
    assert ax[0] == {"size_m": 0.024, "axis": [0.0, 1.0, 0.0]} and ax[1]["axis"] == [-1.0, 0.0, 0.0] and ax[2]["size_m"] == 0.13
    assert abs(TT.thickness_along(R, [0.012, 0.028, 0.065], [1.0, 0.0, 0.0]) - 0.056) < 1e-9
    assert TT.box_axes(np.eye(3), [0.01, 0.02, 0.03], frame=R)[0]["axis"] == [0.0, 1.0, 0.0]


def test_handle_standoff_bar_with_gap_and_flush():
    # leaf: 400 x 300 x 20 mm, outer face at y = -0.01 (normal -y, the instrument's centre at +y); a bar 15 mm thick whose back is 25 mm
    # in front of the face
    I = np.eye(3)
    leaf_c, leaf_h, centre = [0.0, 0.0, 0.0], [0.2, 0.01, 0.15], [0.0, 0.3, 0.0]
    bar = TT.handle_standoff([0.0, -0.01 - 0.025 - 0.0075, 0.0], I, [0.06, 0.0075, 0.01], leaf_c, I, leaf_h, centre)
    assert bar["leaf_normal"] == [0.0, -1.0, 0.0]
    assert abs(bar["proud_m"] - 0.04) < 1e-6 and abs(bar["gap_behind_m"] - 0.025) < 1e-6
    flush = TT.handle_standoff([0.0, -0.01 + 0.0075, 0.0], I, [0.06, 0.0075, 0.01], leaf_c, I, leaf_h, centre)
    assert abs(flush["proud_m"]) < 1e-6 and flush["gap_behind_m"] < 0
    assert TT.handle_standoff(leaf_c, I, leaf_h, leaf_c, I, leaf_h, centre) is None


# ---------------------------------------------------------------- S8: noise labels
def test_noise_label_and_ranges():
    assert TT.noise_label(0.0, "rad") == {"value_sigma": 0.0, "noise": "none: the simulator's value"}
    lab = TT.noise_label(0.027, "rad")
    assert lab["value_sigma"] == 0.027 and "0.0270 rad" in lab["noise"]
    near, wide, conf = TT.noisy_ranges(0.5, 0.027, 0.0, 1.57)
    assert near == [0.473, 0.527] and wide == [0.446, 0.554] and conf == "high"
    near, wide, conf = TT.noisy_ranges(0.01, 0.027, 0.0, 1.57)                   # cut to the travel
    assert near[0] == 0.0 and wide[0] == 0.0
    near, wide, conf = TT.noisy_ranges(0.02, 0.0049, 0.0, 0.05)                   # a short slide: +- 1 sigma is > a tenth of it
    assert conf == "low"
    near, wide, conf = TT.noisy_ranges(0.3, 0.0, 0.0, 1.0)
    assert near == wide == [0.3, 0.3] and conf == "high"


def test_truth_part_state_reports_the_noise():
    """part_state with the detector noise: value_sigma and a +-1 sigma range, never a zero-width 'high'."""
    pm = {"instruments": {"oven_1": {"origin_xyz": [1.0, 0.0, 0.0], "yaw_deg": 0.0, "body_boxes": [],
                                     "parts": {"door": {"type": "revolute", "lower": 0.0, "upper": 1.57, "axis": [0, 0, 1],
                                                        "axis_point": [0.2, -0.2, 0.0], "joint": "door_joint",
                                                        "leaf_boxes": [{"c": [0.0, -0.2, 0.2], "R": np.eye(3).tolist(), "h": [0.2, 0.01, 0.2]}],
                                                        "handle": {"c": [-0.15, -0.24, 0.2], "R": np.eye(3).tolist(), "h": [0.01, 0.0075, 0.06]}}}}}}

    def source(q, oracle):
        if q == ["oven_1"]:
            return {"objects": [{"id": "oven_1", "xyz": [1.0, 0.0, 0.0]}]}
        return {"objects": [{"id": "oven_1:door", "joint": "door_joint", "joint_value": 0.4}]}
    loc = TT.TruthPartLocator(pm, source, noise=TT.NOISE_DETECTOR, rng=np.random.default_rng(1))
    cam = {"name": "scene", "K": [[300, 0, 212], [0, 300, 120], [0, 0, 1]],
           "T_w2c": [[0, -1, 0, 0], [0, 0, -1, 0.2], [1, 0, 0, 0.5], [0, 0, 0, 1]]}
    r = loc.part_state("oven_1:door", cam, np.eye(4).tolist())
    assert r["value_sigma"] == 0.027
    if r["value"] is not None:
        assert r["near_best_range"][1] - r["near_best_range"][0] > 0.05
    x = loc.part_xyz("oven_1:door", np.eye(4).tolist(), at=0.4)
    assert len(x["handle_box_axes"]) == 3 and {a["size_m"] for a in x["handle_box_axes"]} == {0.02, 0.015, 0.12}
    assert x["handle_proud_m"] is not None and abs(x["handle_gap_behind_m"] - 0.0225) < 1e-3


# ---------------------------------------------------------------- S3: the count rule's facts
def test_count_rule_facts_state_the_hand_rule():
    L = SF.count_rule_facts(450.0, 360.0, ["the container itself is held by the scene's hold (its GraspAttach)"], True)
    t = " ".join(L)
    # 12-13 (round 1213_1252): the hand's angle, measured against the container (caps.py: ref from the seat pose) - not the cap body's
    assert "HAND's rotation" in t and "RELATIVE TO THE CONTAINER" in t and "cap body's own angle does not enter" in t
    assert "counts in full" not in t
    assert "never goes below 0" in t and "450 deg" in t and "360 deg" in t
    assert "the container itself is held" in t and "survives" in t and "goes back to 0" in t
    assert "cap_count_deg" in t
    assert "the cap's turn relative to it is what counts" not in t


def test_cap_rule_label():
    st = {"cap_on": True, "cap_count_deg": 45.2, "cap_needed_deg": 450.0, "cap_count_sense": "counter-clockwise seen from above (unscrewing)",
          "cap_gripped": True}
    assert TR.cap_rule_label(st) == ("cap count 45 of 450 deg counter-clockwise seen from above (unscrewing); on the thread; gripped by "
                                     "the rule")


@pytest.mark.parametrize("words", ["you should", "try ", "use the", "open the door first", "recipe"])
def test_new_facts_carry_no_advice(words):
    t = " ".join(SF.count_rule_facts(90.0, 90.0, [], False)) + SF.standoff_text(0.03, 0.01) + SF.box_extent_text([0.01] * 3, [[1, 0, 0]] * 3)
    assert words not in t.lower()
    assert math.isfinite(1.0)
