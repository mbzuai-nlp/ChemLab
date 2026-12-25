"""PLGA's four 10 mL syringe draws with the long needle (room variant needle_c, HOST2_NEEDLE_STEP=1, HOST2_SYRINGE_HAND=1)."""
import json
from pathlib import Path

from rua.host2 import syringe_hand as SH
from rua.host2.labtask import doable as DO

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "rua/host2/room/inventories"
TASK = "l6_lab4_plga_np_size"
RACK, SHARPS = "body needle_rack_prep", "body sharps_prep"


def _inv(variant=None):
    return json.loads((INV / (f"{TASK}.{variant}.json" if variant else f"{TASK}.json")).read_text())


def test_needle_c_is_needle_b_with_the_two_added_things_further_back():
    b, c = _inv("needle_b"), _inv("needle_c")
    at_b, at_c = b["arrange"]["pads_prep"].pop("at"), c["arrange"]["pads_prep"].pop("at")
    assert {k for k in at_b if at_b[k] != at_c.get(k)} == {RACK, SHARPS} and set(at_b) == set(at_c)
    assert c.pop("notes")[:-1] == b.pop("notes")
    assert b == c                                                 # the same answer, things, places


def test_the_two_things_stand_clear_of_every_pad_and_holder():
    """Shown sizes: rack 210 x 110 mm, sharps box 98 x 98 mm; the robot stands at larger x.  Nothing of the bench's own arrangement lies within 60 mm of either."""
    at = _inv("needle_c")["arrange"]["pads_prep"]["at"]
    for name, hx, hy in ((RACK, 0.105, 0.055), (SHARPS, 0.049, 0.049)):
        x, y = at[name][:2]
        for other, q in at.items():
            if other == name or other in (RACK, SHARPS):
                continue
            dx, dy = max(0.0, abs(x - q[0]) - hx), max(0.0, abs(y - q[1]) - hy)
            assert (dx * dx + dy * dy) ** 0.5 >= 0.06, (name, other)
            assert q[0] > x, (name, other)                        # behind everything a hand goes to


def test_the_room_and_its_two_switches_stand_together_in_the_plan():
    plan = dict(l.split("=", 1) for l in (ROOT / "PLAN_ENV").read_text().splitlines() if "=" in l) if (ROOT / "PLAN_ENV").is_file() else {}
    room = f"{TASK}=needle" in plan.get("HOST2_ROOM_INVENTORY", "")
    assert room == (plan.get("HOST2_NEEDLE_STEP") == "1") == (plan.get("HOST2_SYRINGE_HAND") == "1")


def _pip(src, dst):
    return {"verb_class": "pipette", "item": src, "target": dst}


ASKED = [("water_type1_1l_a", "syringe_10ml_1"), ("hs_vial_20ml_1", "syringe_10ml_2"), ("water_type1_1l_a", "syringe_10ml_3"), ("hs_vial_20ml_1", "syringe_10ml_4")]


def test_the_draws_a_hand_has_won_are_asked_and_no_other_syringe():
    """12-25: the plunger slides now and HOST2_SYRINGE_PLUNGER=2 reads the plunger's own way.  Won so by hand, by the plunger itself without air: k 94, 103, 202, 211."""
    f = DO.impossible("unitree_g1d_dex3", TASK)
    for src, dst in ASKED:
        assert f(_pip(src, dst)) is None, (src, dst)
    assert DO.impossible("unitree_g1d_dex3", "l6_lab2_water_panel")(_pip("tube_15ml_1", "syringe_2ml_1"))


def test_where_the_point_is_now_in_words():
    out = SH.now_words({"radial_mm": 853.2, "r_in_mm": 0.0, "under_liquid_mm": 272.3}, "bottle")
    assert out == "not inside bottle, 853.2 mm off its axis" and "liquid" not in out
    assert SH.now_words({"radial_mm": 0.4, "r_in_mm": 46.0, "under_liquid_mm": 8.0}, "bottle").startswith("8.0 mm under the liquid, 0.4 mm off the axis")
    assert SH.now_words({"radial_mm": 0.4, "r_in_mm": 17.0, "under_liquid_mm": -12.5}, "bottle").startswith("12.5 mm over the liquid")
