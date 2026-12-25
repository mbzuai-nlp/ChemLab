"""HOST2_CAP_BEHIND (default 0): nothing beside a container or before it serves for its open cap: the places behind it are asked the same questions (flat, a hand's room, one hand reaches it
and the mouth).  Before, the old rule then laid the cap straight behind, whatever the reach: 0.86 m from the robot in the hood of lab 4's sensitiser task, "out of reach" for both hands at the recap."""
import pytest

from rua.host2.labtask import cap_spot as CS
from rua.tests.test_cap_spot_1223 import gap, lab  # noqa: F401  (the bench of the test)


def crowd(lab, x0=0.50, back=0.95):
    """the bottle at x0; before it and on both sides tall things stand close, behind it the bench is free up to `back`"""
    lab.poses["b1"] = ((x0, 0.0, 0.90), (0, 0, 0, 1))
    lab.boxes[0] = (0.30, back, -1.2, 1.2, 0.90, "/room/bench")
    lab.boxes += [(0.30, x0 - 0.05, -1.2, 1.2, 1.05, "/env_0/front"), (x0 - 0.05, x0 + 0.03, 0.05, 1.2, 1.05, "/env_0/left"), (x0 - 0.05, x0 + 0.03, -1.2, -0.05, 1.05, "/env_0/right")]


def test_off_nothing_behind_is_asked(lab, monkeypatch):
    crowd(lab)
    for v in (None, "0"):
        monkeypatch.delenv(CS.BEHIND, raising=False) if v is None else monkeypatch.setenv(CS.BEHIND, v)
        s, no = CS.find(lab.port, "b1", "bottle")
        assert s is None and "behind" not in no and no["looked"] == no["not_flat"] + no["walled"] + no["deep"] + no["no_room"] + no["reach"]


def test_behind_it_where_nothing_else_serves(lab, monkeypatch):
    crowd(lab)
    monkeypatch.setenv(CS.BEHIND, "1")
    s, no = CS.find(lab.port, "b1", "bottle")
    assert no is None and s[1].endswith("behind it") and s[0][0] > 0.52 and gap(s[0], 0.50) >= 0.03 and s[0][2] == pytest.approx(0.902)


def test_a_place_beside_it_comes_first_as_before(lab, monkeypatch):
    was = CS.find(lab.port, "b1", "bottle")
    monkeypatch.setenv(CS.BEHIND, "1")
    assert CS.find(lab.port, "b1", "bottle") == was and "behind" not in was[0][1]


def test_never_where_no_hand_gets(lab, monkeypatch):
    crowd(lab)
    monkeypatch.setenv(CS.BEHIND, "1")
    monkeypatch.setattr(CS, "one_hand", lambda tab, stands, cap, mouth: cap[0] < 0.55)
    s, no = CS.find(lab.port, "b1", "bottle")
    assert s is None and no["behind"]["reach"] > 0
