"""HOST2_SHUT_STANDS2: the place from which the standards cabinet is shut: named only while the switch is 1, for shutting alone, taken from the place that loses and not from the one that holds."""
import pytest

from rua.host2.labtask import stand_clear as ST

B, DOOR = "unitree_g1d_dex3", ("standards_cabinet", "door")
OTHERS = ("HOST2_DOOR_STANDS5", "HOST2_DOOR_STANDS6", "HOST2_TURN_LED", "HOST2_IC_STAND", "HOST2_L9_STAND", "HOST2_SHUT_STANDS", "HOST2_RIGHT_LEAF")
WALKED, OWN = (0.863, 0.145), (0.863, -0.155)            # where the hinge line passes when the step begins: after the walk, and after the robot has put a bottle back by itself (lab 2 ICP, k 86)


@pytest.mark.parametrize("others", ["0", "1"])
def test_the_row_stands_only_with_its_switch(monkeypatch, others):
    for n in OTHERS:
        monkeypatch.setenv(n, others)
    monkeypatch.delenv("HOST2_SHUT_STANDS2", raising=False)
    before = {w: ST.proven(B, w) for w in ("open", "shut")}
    assert ST.proven(B, "shut", DOOR) is None
    monkeypatch.setenv("HOST2_SHUT_STANDS2", "1")
    assert ST.proven(B, "shut", DOOR) == (0.863, 0.150)
    after = {w: ST.proven(B, w) for w in ("open", "shut")}
    assert after["open"] == before["open"] and {k: v for k, v in after["shut"].items() if k != "standards_cabinet:door"} == before["shut"]


def test_the_robot_goes_there_from_the_place_that_loses_and_stays_at_the_one_that_holds(monkeypatch):
    """_door() leaves the robot where it is when the row asks for less than 3 cm both ways."""
    monkeypatch.setenv("HOST2_SHUT_STANDS2", "1")
    want = ST.proven(B, "shut", DOOR)
    left, back = ST.to_bring(WALKED, want, 0.0, 0.0)
    assert abs(left) < 0.03 and abs(back) < 0.03
    left, back = ST.to_bring(OWN, want, 0.0, 0.0)
    assert left == pytest.approx(-0.305) and abs(back) < 0.03
