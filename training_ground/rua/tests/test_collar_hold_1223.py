"""HOST2_AUTOSORB_HOLD (rua/host2/collar_hold.py): a tight collar keeps its tube in the port.  No simulator."""
import math

import pytest

from rua.host2 import collar as CL
from rua.host2 import collar_hold as CH


class Follow:
    """The holder's fields the rule reads (occupant_follow.OccupantFollow)."""

    def __init__(self, seated=()):
        self.slots = [{"iid": CL.IID, "slot": {"name": f"analysis{n}"}, "occupant": None} for n in range(3)] + [{"iid": "other", "slot": {"name": "analysis0"}, "occupant": None}]
        self.joints, self._was_held, self.seated, self.hand = {}, set(), set(seated), set()

    def _seat(self, s, name, handover=False):
        return ((self.slots.index(s), name) in self.seated, {})

    def _held(self, name):
        return name in self.hand


def at(*turns):
    return lambda follow, s, n: 2 * math.pi * turns[n]


@pytest.fixture
def hold(monkeypatch):
    monkeypatch.setenv(CL.ENV, "2")
    monkeypatch.setenv(CH.ENV, "1")


def test_off_by_default_and_without_the_collars(monkeypatch):
    monkeypatch.delenv(CH.ENV, raising=False)
    monkeypatch.setenv(CL.ENV, "2")
    assert not CH.on() and CH.facts_line() == ""
    monkeypatch.setenv(CH.ENV, "1")
    assert CH.on()
    monkeypatch.setenv(CL.ENV, "0")
    assert not CH.on()


def test_the_judged_readings_lie_on_their_sides(hold):
    assert CH.clamps(0.0) and CH.clamps(CL.SAME_RAD) and not CH.clamps(CL.LOOSE_RAD) and not CH.clamps(CL.LOOSE_RAD - 0.5)
    assert 0.0 < CH.FREE_RAD < CL.LOOSE_RAD


def test_port_names(hold):
    assert [CH.port_of(n) for n in ("analysis0", "analysis2", "tube_1", "tube_3", "slot_analysis1", "outgas0", "", None)] == [0, 2, 0, 2, 1, None, None, None]


def test_a_tube_hanging_under_a_tight_collar_is_kept_and_under_a_loose_one_given(hold):
    f = Follow()
    f.joints["t1"] = {"slot": 0, "on": True}
    assert CH.keeps(f, "t1", at(0.0, 1.0, 1.0)) and CH.keeps(f, "t1", at(0.49, 0, 0))
    assert not CH.keeps(f, "t1", at(0.5, 0, 0)) and not CH.keeps(f, "t1", at(1.0, 0, 0))
    f.joints["x"] = {"slot": 3, "on": True}                # another instrument's slot of the same name
    assert not CH.keeps(f, "x", at(0.0, 0.0, 0.0))


def test_a_held_tube_is_clamped_only_when_the_collar_is_screwed_down_on_it(hold):
    f = Follow(seated={(1, "t2")})
    f._was_held.add("t2")
    assert not CH.keeps(f, "t2", at(0, 0.0, 0))            # came under a collar that was tight all the time: not clamped
    CH._note(f, "t2", at(0, 1.0, 0))                       # seen in the seat with the collar free
    assert not CH.keeps(f, "t2", at(0, 1.0, 0))            # still free
    assert CH.keeps(f, "t2", at(0, 0.2, 0)) and "t2" not in f._was_held
    f.seated.clear()
    CH._note(f, "t2", at(0, 1.0, 0))                       # taken out of the seat while free: forgotten
    f.seated.add((1, "t2"))
    assert not CH.keeps(f, "t2", at(0, 0.2, 0))


def test_the_wrap_answers_not_held_only_for_a_kept_tube(hold, monkeypatch):
    class C(Follow):
        pass

    assert CH.wrap(C) and not CH.wrap(C)
    monkeypatch.setattr(CH, "_angle", at(0.0, 1.0, 1.0))
    f = C()
    f.joints["t1"], f.joints["t2"] = {"slot": 0, "on": True}, {"slot": 1, "on": True}
    assert not f._held("t1")                               # no hand: the build's answer
    f.hand |= {"t1", "t2", "beaker"}
    assert f._held("t1") is False and f._held("t2") is True and f._held("beaker") is True
    monkeypatch.setenv(CH.ENV, "0")
    assert f._held("t1") is True


def test_the_wrap_keeps_the_builds_answer_when_the_rule_fails(hold, monkeypatch, capsys):
    class C(Follow):
        pass

    CH.wrap(C)

    def boom(*a):
        raise RuntimeError("no joint")

    monkeypatch.setattr(CH, "_angle", boom)
    f = C()
    f.joints["t1"] = {"slot": 0, "on": True}
    f.hand.add("t1")
    assert f._held("t1") is True and f._held("t1") is True
    assert capsys.readouterr().out.count("collar hold: no answer") == 1


def test_the_collars_facts_say_it_only_when_on(hold, monkeypatch):
    g = CL.gesture(0, CL.LOOSE_RAD)
    assert "clamps the tube" in CL.facts(g)[0] and f"{CH.FREE_RAD:.4f} rad" in CL.facts(g)[0]
    monkeypatch.setenv(CH.ENV, "0")
    assert "clamps" not in CL.facts(g)[0]
