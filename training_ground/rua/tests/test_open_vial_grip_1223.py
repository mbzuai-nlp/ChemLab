"""an open 2 ml vial is not handed over in the grip it falls out of (5 lost of 6, open; 0 of 4 with the cap on)."""
from rua.host2.labtask import assist as AS

KIND = "labware.agilent_vial_2ml_screw"


def ids(cap_on):
    return [g["id"] for g in AS.grips_for("unitree_g1d_dex3", KIND, cap_on)]


def test_an_open_vial_keeps_a_grip_for_each_hand_without_the_weak_one():
    got = ids(False)
    assert "vial2_tip_left" not in got and "vial2_tip_left_open" in got and "vial2_tip_right_open" in got, got


def test_a_closed_vial_is_handed_as_before():
    assert "vial2_tip_left" in ids(True) and "vial2_tip_left_open" not in ids(True)
