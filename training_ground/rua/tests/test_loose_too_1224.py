"""HOST2_LOOSE_TOO (default 0): the told place of a held thing is asked for what stands loose there too (rua/skills/_loose_too.py; the NMR rack: told 8 mm inside its middle deck)."""
import pytest

from rua.skills import _clear_turn as CT, _loose_too as LT, _tenths as TE
from rua.tests.test_place_turn_1223 import BLOCKED, facts, sess_of      # noqa: F401 - the hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)


@pytest.fixture
def say(facts, monkeypatch):                      # noqa: F811
    def f(value="1", clear_from=0.0, turns_clear=(), wall=0.7):
        """clear_from: from this height (m) on the hand, turned as now, stands clear of all; turns_clear: the turns clear at the place itself; wall: the hole's play (mm), None: open round it"""
        monkeypatch.setenv("HOST2_LOOSE_TOO", value)
        monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
        monkeypatch.setattr(TE, "play", lambda *_a: wall)
        monkeypatch.setattr(LT, "clear", lambda s, d, h, goal, turn: clear_from <= 0.0 or turn in turns_clear)

        def beside(inner, bs, ad, n, h, goal, offs, turns=CT.TURNS_DEG):
            for o in offs:
                for t in turns:
                    if (t == 0 and o[2] >= clear_from - 1e-9) or (t in turns_clear and o[2] == 0.0):
                        return {"turn": t, "off": o, "free": True}
        monkeypatch.setattr(CT, "beside", beside)
        s = sess_of()
        s.ctx, s.ad.stands_clear = {}, lambda *_a: True
        return facts([{"turn": 0, "free": True}], sess=s), s
    return f


def test_a_deck_in_the_way_the_place_told_is_the_one_over_it(say):
    s, sess = say(clear_from=0.004)
    assert s.startswith("It stands upright with the right hand at yaw_deg ") and "its base centre is 8 mm above its place, at [0.65, 0.41, 1.008], when that hand's xyz is" in s and "does not get there" in s
    assert sess.ctx["place_turn"]["off"] == [0.0, 0.0, 0.008]                       # the [target] line is told the same place
    for w in ("should", "better", "try ", "instead", "must"):
        assert w not in s


def test_else_a_turn_that_is_clear_at_the_place_itself(say):
    s, sess = say(clear_from=9.0, turns_clear=(60,))
    assert "its base centre is there when that hand's xyz is" in s and "above its place" not in s and "yaw_deg 60" in s


def test_as_before_where_it_is_clear_or_open_round_it_or_nothing_is_better_or_off(say):
    before = say(value="0", clear_from=0.004)[0]
    assert "turned as now it is there" in before
    assert say(clear_from=0.0)[0] == before and say(clear_from=0.004, wall=None)[0] == before and say(clear_from=9.0)[0] == before


def test_asked_so_much_lower_than_told_as_the_look_lets_pass():
    assert LT.TOUCH_M == 0.004 and min(LT.UP_M) > LT.TOUCH_M and max(LT.UP_M) <= 0.015
