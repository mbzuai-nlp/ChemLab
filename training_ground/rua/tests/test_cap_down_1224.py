"""HOST2_CAP_DOWN_AT=1: the hand's place with the loose cap it holds on the bench under it (rua/skills/_cap_down.py)."""
from rua.skills import _cap_down as CD
from rua.tests.test_cap_over_1223 import line


def test_place_is_straight_down_by_the_air(monkeypatch):
    assert CD.place((0.8451, -0.09, 1.05), 116.2) == [0.845, -0.09, 0.934]
    monkeypatch.delenv("HOST2_CAP_DOWN_AT", raising=False)
    assert not CD.on()
    monkeypatch.setenv("HOST2_CAP_DOWN_AT", "1")
    assert CD.on()


def test_said_behind_the_height_and_only_with_a_place(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_UP_SAID", "1")
    s = line(closing=False, over=("hood_pad:P1", 116.2), over_at=[0.845, -0.09, 0.934])
    assert ", its lowest point 116 mm over hood_pad:P1 (on it with the left hand at [0.845, -0.090, 0.934], turned as now)" in s
    a = line(closing=False, over=("hood_pad:P1", 116.2))
    assert "its lowest point 116 mm over hood_pad:P1" in a and "on it with" not in a
    assert "on it with" not in line(closing=False, over=None, over_at=[0.8, 0.0, 0.9])


class _Look:
    """a session whose move() finds what it is told to find"""
    def __init__(self, r):
        self.ad = self.bs = self
        self.reward_mem, self.asked, self.r = {}, [], r

    def hand_pose(self, hand):
        return (0.5, 0.1, 1.10), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def would(self, bs, hand, xyz, R):
        self.asked.append(xyz)
        return self.r


def test_no_room_is_what_the_move_finds_there(monkeypatch):
    s = _Look({"free": False, "why": "goal_inside", "part": "palm", "thing": "esco_efa5uduvw", "mm": 25.2})
    assert CD.no_room(s, "left", 104.0, "hood_pad:P1") == {"part": "palm", "thing": "esco_efa5uduvw", "mm": 25.2}
    assert abs(s.asked[0][2] - 1.0) < 1e-9 and s.asked[0][:2] == [0.5, 0.1]      # 4 mm over the place
    CD.no_room(s, "left", 104.0, "hood_pad:P1")
    assert len(s.asked) == 1                                                    # asked once
    assert CD.no_room(_Look({"free": True, "why": None}), "left", 104.0) is None
    assert CD.no_room(_Look({"free": False, "why": "in_the_way", "thing": "x"}), "left", 104.0) is None
    assert CD.no_room(_Look({"free": False, "why": "goal_inside", "part": "index", "thing": "hood_pad", "mm": 6.0}), "left", 104.0, "hood_pad:P1") is None      # the bench itself
    assert CD.no_room(_Look(dict(s.r)), "left", 104.0, "esco_efa5uduvw")["part"] == "palm"      # over the hood's own floor its wall counts
    assert CD.no_room(_Look({"free": False, "why": "IK_UNREACHABLE", "mm": 30.0}), "left", 104.0) == {"part": None, "thing": None, "mm": None}


def test_no_room_is_said_in_place_of_the_place(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_UP_SAID", "1")
    k = dict(closing=False, over=("hood_pad:P1", 116.2), over_at=[0.845, -0.09, 0.934])
    s = line(**k, over_no={"part": "palm", "thing": "esco_efa5uduvw", "mm": 25.2})
    assert "116 mm over hood_pad:P1 (the left hand, turned as now, has no room to set it down there: its palm would stand 25 mm inside esco_efa5uduvw)" in s and "0.934" not in s
    assert "the arm does not get there)" in line(**k, over_no={"part": None, "thing": None, "mm": None})
    assert "on it with the left hand at [0.845, -0.090, 0.934]" in line(**k, over_no=None)
