"""HOST2_MESSAGE_NAMES: r['message'], which the policy prints, names what is in the way as the call's own line does."""
import pytest

from rua.bodies._twohand import worldcontact as WC


def named(raw, owner):
    n = WC.Named(raw)
    n.owner = owner
    return n


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("HOST2_MESSAGE_NAMES", "1")
    monkeypatch.setattr(WC, "OWNER", {"collision_96/geo": {"fridge_4c"}, "collision_7/geo": {"a1", "b2", "c3"}, "Colliders/W1_1": {"L6Room_l6_room"}, "Colliders/cav_drawn_W1": {"L6Room_l6_room"}})


@pytest.mark.parametrize("out, want", [
    ({"message": "at the goal the head would be 58 mm inside Colliders/cav_drawn_hoodstand_1; it stopped clear of it"}, "at the goal the head would be 58 mm inside the bench or another fixed part of the room; it stopped clear of it"),
    ({"message": "in the way: Colliders/W1_1, mt_xpr204e, Colliders/cav_drawn_W1; no way around was found"}, "in the way: the bench or another fixed part of the room, mt_xpr204e; no way around was found"),
    ({"message": "went around collision_96/geo, pad_x_P3 (+0.06 m)"}, "went around fridge_4c, pad_x_P3 (+0.06 m)"),
    ({"message": "in the way: collision_7/geo; no way around was found"}, "in the way: a fixed part there; no way around was found"),
    ({"message": "the left arm met Geometry/base_link (largest force on: wrist_pitch): 15.4 N", "contact_with": named("Geometry/base_link", "mt_xpr204e")}, "the left arm met mt_xpr204e (largest force on: wrist_pitch): 15.4 N"),
    ({"message": "at the goal the held hs vial 20ml 1 would be 35 mm inside base_link/pan", "goal_inside": {"part": "held hs_vial_20ml_1", "thing": named("base_link/pan", "mt_xpr204e")}},
     "at the goal the held hs_vial_20ml_1 would be 35 mm inside mt_xpr204e"),
    ({"message": "reached: 0.3 mm / 0.0 deg from the goal"}, "reached: 0.3 mm / 0.0 deg from the goal"),
    ({"message": "went around acid_2pct_bench, L6Room_l6_room/L6/Colliders/l6flat_cav_drawn_W1_9000_0, Colliders/W1_1 (+0.33 m)"}, "went around acid_2pct_bench, the bench or another fixed part of the room (+0.33 m)")])
def test_the_message(monkeypatch, out, want):
    assert WC.said({"calls": [dict(out)]})["calls"][0]["message"] == want
    monkeypatch.setenv("HOST2_MESSAGE_NAMES", "0")
    assert WC.said(dict(out))["message"] == out["message"]


def test_nothing_else_of_the_answer_changes():
    out = {"message": "", "status": "reached", "went_around": [named("collision_96/geo", "fridge_4c")], "n": 3.5}
    assert WC.said(out) == {"message": "", "status": "reached", "went_around": ["fridge_4c"], "n": 3.5}
