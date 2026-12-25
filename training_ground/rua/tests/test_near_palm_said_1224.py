"""HOST2_NEAR_PALM_SAID (rua/skills/_near_ways.palm_said): a turn on its side is said in move()'s own words too."""
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _near_ways as NW

T = " a hand stands clear at: Left hand: yaw_deg 0, pitch_deg 0, roll_deg -90: tip at z 1.494, nip at z 1.494. Right hand: yaw_deg 60, pitch_deg 0, roll_deg 90: nip open 25 to 60 mm at z 1.645; yaw_deg 30, pitch_deg 15, roll_deg 0: tip at z 1.5."


@pytest.mark.parametrize("val", [None, "0"])
def test_off_is_as_before(monkeypatch, val):
    monkeypatch.delenv("HOST2_NEAR_PALM_SAID", raising=False) if val is None else monkeypatch.setenv("HOST2_NEAR_PALM_SAID", val)
    assert NW.palm_said(T) == T and NW.palm_said("") == ""


def test_on_names_the_palm_of_the_turns_on_their_side_only(monkeypatch):
    monkeypatch.setenv("HOST2_NEAR_PALM_SAID", "1")
    s = NW.palm_said(T)
    assert "Left hand: fingers forward, palm right, yaw_deg 0, pitch_deg 0, roll_deg -90: tip at z 1.494" in s and "; yaw_deg 30, pitch_deg 15, roll_deg 0: tip at z 1.5" in s and s.count("fingers ") == 1 and "Right hand: yaw_deg 60, pitch_deg 0, roll_deg 90: nip" in s and NW.palm_said("") == ""
    import re
    assert re.sub(r"fingers [a-z-]+, palm [a-z-]+, ", "", s) == T


def test_the_words_are_those_that_move_understands(monkeypatch):
    R = HW.rot_ypr(0.0, 0.0, -90.0)
    assert [round(float(R[i][0])) for i in range(3)] == [1, 0, 0] and [round(float(-R[i][2])) for i in range(3)] == [0, -1, 0]      # fingers +x, palm -y = right


def test_the_opening_still_joins_the_angles(monkeypatch):
    from rua.host2 import first_text as FT
    monkeypatch.setenv("HOST2_NEAR_PALM_SAID", "1"); monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    t = "Left hand: yaw_deg 0, pitch_deg 0, roll_deg -90: tip open 40 to 51 mm (value 0.50 to 1.00) at z 1.494"
    assert "palm right, yaw_deg 0, pitch_deg 0, roll_deg -90, shape tip, value 0.50 to 1.00" in FT.opening_words(NW.palm_said(t))


@pytest.mark.parametrize("yaw,said", [(0, True), (45, True), (90, True), (-90, True), (30, False), (60, False), (65, False)])
def test_the_words_stand_only_where_they_alone_are_the_same_turn(monkeypatch, yaw, said):
    monkeypatch.setenv("HOST2_NEAR_PALM_SAID", "1")
    for roll in (90, -90):
        s = NW.palm_said(f"yaw_deg {yaw}, pitch_deg 0, roll_deg {roll}: tip at z 1.494")
        assert ("fingers" in s) is said
        if said:
            f, p = s.split(", ")[:2]; q = HW.turned(None, f.split(" ", 1)[1], p.split(" ", 1)[1])
            assert abs(sum(a * b for a, b in zip(q, HW.quat(HW.rot_ypr(yaw, 0, roll))))) > 0.9996
