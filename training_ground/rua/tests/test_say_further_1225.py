"""HOST2_SAY_FURTHER (rua/skills/_say_all.py): the free-space line names what stands behind or over the nearest thing of an eighth, and nothing that a hand does not reach."""
import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _say_all as SA
from rua.tests.test_say_all_1223 import BOTTLE, room

BODIES = ("unitree_g1d_dex3", "unitree_h2plus")
RACK = ("tool_rack_fume_hood", 0.597, 0.70, -0.10, 0.10, 0.90, 0.98)                   # 67 mm from the wall, as high as 40 % of the bottle
TWEEZERS = ("tool_tweezers_fume_hood", 0.611, 0.621, -0.005, 0.005, 0.90, 1.08)       # in it, 81 mm from the wall


def line(monkeypatch, boxes, on="1", cold="0"):
    asked = room(monkeypatch, boxes)
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setenv("HOST2_SAY_ALL", "1")
    monkeypatch.setenv("HOST2_SAY_FURTHER", on)
    monkeypatch.setenv("HOST2_COLD_READ", cold)
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(CL, "measure", lambda *a, **k: {"up_c": None, "up_ring": [], "ring_mm": 60.0, "side": []})
    sess = type("S", (), {"inner": None, "ctx": {}, "step": {}})()
    return F.space(sess, "pd_c_10", BOTTLE["top_w"], np.array([0.0, 0.0, 1.0]), BOTTLE["r"], BOTTLE["mid_w"], (), 100.0), asked


@pytest.mark.parametrize("body", BODIES)
def test_the_tweezers_behind_the_rack(monkeypatch, body):
    monkeypatch.setenv("RL_BODY", body)
    before, _ = line(monkeypatch, [RACK, TWEEZERS], on="0")
    after, _ = line(monkeypatch, [RACK, TWEEZERS])
    assert "tool_rack_fume_hood" in before and "tweezers" not in before
    a, b = after.split("; behind or over these, at a height where nothing stands before it: ")
    assert b.startswith("+x 79 mm (tool_tweezers_fume_hood). Above it") and a + ". Above it" + b.split(". Above it")[1] == before      # only added to, nothing else changed


@pytest.mark.parametrize("boxes", [[RACK], [RACK, ("tool_tweezers_fume_hood", 0.611, 0.621, -0.005, 0.005, 0.90, 0.97)],            # no higher than the rack: nothing goes to it
                                   [RACK, ("tool_tweezers_fume_hood", 0.70, 0.71, -0.005, 0.005, 0.90, 1.08)],                        # 170 mm off
                                   [RACK, ("tool_rack_fume_hood", 0.62, 0.66, -0.05, 0.05, 0.90, 1.08)], []])
def test_nothing_is_added(monkeypatch, boxes):
    assert line(monkeypatch, boxes)[0] == line(monkeypatch, boxes, on="0")[0]


def test_from_the_wall_is_measured_alike(monkeypatch):
    assert "+x 81 mm (tool_tweezers_fume_hood)" in line(monkeypatch, [RACK, TWEEZERS], cold="1")[0] and "+x 67 mm (tool_rack_fume_hood)" in line(monkeypatch, [RACK, TWEEZERS], cold="1")[0].replace("+x+y, +x-y, ", "")


def test_without_the_setting_no_ray_goes_further(monkeypatch):
    _, asked = line(monkeypatch, [RACK, TWEEZERS], on="0")
    _, more = line(monkeypatch, [RACK, TWEEZERS])
    assert len(asked) == len(more) and max(x[1] for x in more) == pytest.approx(0.4) and all(b[1] >= a[1] for a, b in zip(asked, more))


def test_each_thing_once_and_where_it_is_nearest():
    near = {"+x": {"a/body": 50.0, "b/body": 90.0}, "+x+y": {"b/body": 80.0, "c/body": 141.0}, "+y": {"a/body": 60.0}}
    side = [("+x", (50.0, "a/body")), ("+x+y", (80.0, "b/body")), ("+y", (60.0, "a/body"))]
    assert SA.further(near, side) == [] and [r[0] for r in SA.further(near, side[:1])] == ["+x+y"] and SA.further_words([]) == ""


def test_a_cap_on_its_vessel_is_one_thing_a_cap_beside_it_two():
    side = [("+x", (48.0, "vial_2ml_2_cap/body")), ("+y", None)]
    assert SA.further({"+x": {"vial_2ml_2_cap/body": 48.0, "vial_2ml_2/body": 49.0}}, side) == []
    assert [r[1][1] for r in SA.further({"+x": {"vial_2ml_2_cap/body": 48.0, "vial_2ml_2/body": 90.0}}, side)] == ["vial_2ml_2/body"]
    assert [r[1][1] for r in SA.further({"+x": {"vial_2ml_2_cap/body": 48.0}, "+y": {"vial_2ml_2/body": 49.0}}, side)] == ["vial_2ml_2/body"]
    assert [r[1][1] for r in SA.further({"+x": {"vial_2ml_2_cap/body": 48.0, "vial_2ml_1/body": 49.0}}, side)] == ["vial_2ml_1/body"]
    assert [r[1][1] for r in SA.further({"+x": {"hs_vial_1/body": 100.0, "hs_vial_1_cap/body": 101.0}}, side)] == ["hs_vial_1/body"]                     # both new: said once


def test_behind_a_thing_that_touches(monkeypatch):
    """a holder at the bottle's foot touches it (0 mm): what stands in it is still named"""
    s, _ = line(monkeypatch, [("Holder", 0.52, 0.60, -0.1, 0.1, 0.90, 0.96), TWEEZERS])
    assert "+x 0 mm (Holder" in s.replace("+x+y, +x-y, +x", "+x") and "(tool_tweezers_fume_hood)" in s
