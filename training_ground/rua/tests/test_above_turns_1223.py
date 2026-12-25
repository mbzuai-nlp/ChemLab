"""HOST2_ABOVE_TURNS, default 0: where no turn of the hand is clear at a place and none as it is held over it either, the heights over it are asked for the turns the line lists too
(rua/skills/_facts.py hand_at; bench_pad:P4 with a 1 l bottle: clear by -30 deg from 30 mm on, not as it is held)."""
import pytest

from rua.skills import _clear_turn as CT, _facts as F
from rua.tests.test_place_turn_1223 import NONE, facts, sess_of      # noqa: F401 - hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)


@pytest.fixture
def over(facts, monkeypatch):                     # noqa: F811
    def say(held=None, turned=None, on="1", **k):
        asked = []

        def beside(inner, bs, ad, n, h, g, offs, turns=CT.TURNS_DEG):
            asked.append((len(offs[0]), tuple(turns)))
            return None if len(offs[0]) == 2 else held if tuple(turns) == (0,) else turned
        monkeypatch.setattr(CT, "beside", beside)
        monkeypatch.setenv("HOST2_ABOVE_TURNS", on)
        s = sess_of()
        s.ctx = {}
        return facts(NONE, sess=s, **k), asked, s.ctx
    return say


AT_90 = {"turn": 90, "off": (0.0, 0.0, 0.03), "free": True}
HELD = {"turn": 0, "off": (0.0, 0.0, 0.045), "free": True}


def test_another_turn_is_named_with_its_height_and_pose(over):
    s, asked, _ = over(turned=AT_90)
    assert s.endswith("With its base centre 30 mm above that point the hand stands clear at yaw_deg 90, pitch_deg 5, roll_deg 0: that hand's xyz is then [0.65, 0.31, 1.08].")
    assert asked == [(3, (0,)), (3, tuple(CT.TURNS_DEG[1:]))]
    for w in ("should", "better", "try ", "instead", "must"):
        assert w not in s


def test_at_0_and_where_the_hand_as_held_gets_there_nothing_changes(over):
    s0, asked, c0 = over(turned=AT_90, on="0")
    assert "above that point" not in s0 and asked == [(3, (0,))]
    s1, asked, c1 = over(held=HELD, turned=AT_90)
    assert asked == [(3, (0,))] and "45 mm above that point the hand stands clear as it is turned now" in s1
    assert (s1, c1) == over(held=HELD, on="0")[::2]


def test_a_turn_without_a_way_never_takes_the_place_of_the_hand_as_held(over):
    stuck, held = dict(AT_90, free=False), dict(HELD, free=False)
    assert "45 mm above that point the hand stands clear as it is turned now" in over(held=held, turned=stuck)[0]
    assert "30 mm above that point the hand stands clear at yaw_deg 90" in over(held=held, turned=AT_90)[0]
    s = over(turned=stuck)[0]
    assert "30 mm above that point the hand stands clear at yaw_deg 90" in s and "no way to it was found from where it is now" in s
    assert over(turned=None)[0] == over(turned=None, on="0")[0]


def test_the_target_line_names_the_same_turn(over, monkeypatch):
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    stop = over(turned=AT_90)[2]["place_turn"]["stop"]
    assert "30 mm" in stop and "[0.65, 0.31, 1.08" in stop.replace("0.650", "0.65").replace("0.310", "0.31") and "yaw_deg 90, pitch_deg 5, roll_deg 0" in stop and "turned as now" not in stop
