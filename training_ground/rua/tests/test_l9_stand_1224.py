"""HOST2_L9_STAND: the place from which lab 3's furnace flap is opened: named only while the switch is 1, for opening alone, and far enough from the rule's place to be taken."""
import pytest

from rua.host2.labtask import stand_clear as ST

B, DOOR, RULE = "unitree_g1d_dex3", ("nabertherm_l9", "door"), (0.608, -0.020)      # RULE: where the hinge line passes when the robot stands at the place of the rule (v_m 0.21, u_m 0)
OTHERS = ("HOST2_DOOR_STANDS5", "HOST2_DOOR_STANDS6", "HOST2_TURN_LED", "HOST2_IC_STAND", "HOST2_SHUT_STANDS", "HOST2_RIGHT_LEAF")


@pytest.mark.parametrize("others", ["0", "1"])
def test_the_row_stands_only_with_its_switch(monkeypatch, others):
    for n in OTHERS:
        monkeypatch.setenv(n, others)
    monkeypatch.delenv("HOST2_L9_STAND", raising=False)
    before = {w: ST.proven(B, w) for w in ("open", "shut")}
    assert ST.proven(B, "open", DOOR) is None
    monkeypatch.setenv("HOST2_L9_STAND", "1")
    assert ST.proven(B, "open", DOOR) == (0.577, -0.005)
    assert ST.proven(B, "shut", DOOR) is None
    after = {w: ST.proven(B, w) for w in ("open", "shut")}
    assert after["shut"] == before["shut"] and {k: v for k, v in after["open"].items() if k != "nabertherm_l9:door"} == before["open"]


def test_it_is_a_place_the_robot_goes_to(monkeypatch):
    """_door() leaves the robot where it is when the row asks for less than 3 cm both ways."""
    monkeypatch.setenv("HOST2_L9_STAND", "1")
    left, back = ST.to_bring(RULE, ST.proven(B, "open", DOOR), 0.0, 0.0)
    assert back == pytest.approx(-0.031) and left == pytest.approx(-0.015) and abs(back) >= 0.03
