"""HOST2_HOLD_WHY: why a gripped thing does not count as in the hand, in the numbers the rule itself reads.  No simulator."""
import types

import pytest

from rua.skills import _hold_why as HW
from rua.skills import _in_hand as IH
from rua.skills import _now as N


def watch(rows, alone=True, had=False, clear=True, at_end=False, push=0.0):
    w = object.__new__(IH.HoldWatch)
    w.n, w.rows, w.alone, w.had, w.at_end, w.names = "t", [(0.05 * i, *r) for i, r in enumerate(rows)], alone, had, at_end, ("t", "t_cap")
    w.sess, w._read, w._at = None, lambda: rows[-1], lambda: [0.0, 0.0, 1.0]
    w._clear, w.push = lambda: clear, lambda: [0.0, push, 0.0]
    return w


YES = (True, True, True)


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setenv(HW.ENV, "1")
    monkeypatch.setattr(IH, "beside", lambda s, n, f, less_m=0.001, by_m=0.003: ["rack_a", "rack_a"] if less_m < 0 else [])


def test_each_reading_by_its_own_number():
    assert HW.of(None, watch([YES] * 10)) is None                              # it counts: nothing to say
    d = HW.of(None, watch([(True, True, False)] * 7 + [YES] * 3))
    assert d == {"free": 0.3, "by": ["rack_a"]} and HW.words(d) == "; in that 0.5 s rack_a touched it 70 % of the time"
    d = HW.of(None, watch([(True, False, True)] * 8 + [(False, False, True)] * 2))
    assert HW.words(d) == "; in that 0.5 s the hand that grips it carried more than half of its weight 0 % of the time"
    d = HW.of(None, watch([(False, False, True)] * 6 + [YES] * 4))
    assert HW.words(d) == "; in that 0.5 s a hand gripped it 40 % of the time and the hand that grips it carried more than half of its weight 40 % of the time"
    assert "less than 5 mm" in HW.words(HW.of(None, watch([YES] * 10, clear=False)))
    assert HW.words(HW.of(None, watch([YES] * 7 + [(False, True, True)] * 3, at_end=True))) == "; at the end of it no hand gripped it"
    assert HW.words(None) == ""


def line(w, monkeypatch):
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "t", "base": [0.0, 0.0, 1.07], "tilt": 0.0, "held": True, "where": None, "cap": None})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, it: "left")
    return N._stands(N._thing(types.SimpleNamespace(inner=None, ctx={"hold_watch": w}, reward_mem={("now0", "t"): [0.0, 0.0, 1.0]}), "t"))


def test_the_line_of_slot_46(monkeypatch):
    rows = [(True, True, False)] * 6 + [YES] * 4
    old = "gripped by the left hand, not in it as this step counts it (last 0.5 s), 70 mm above where it stood"
    assert line(watch(rows), monkeypatch) == old + "; in that 0.5 s rack_a touched it 60 % of the time"
    monkeypatch.setenv(HW.ENV, "0")
    assert line(watch(rows), monkeypatch) == old                                # default: word for word as before
    monkeypatch.setenv(HW.ENV, "1")
    monkeypatch.setattr(IH, "beside", lambda s, n, f, less_m=0.001, by_m=0.003: ["rack_a"])
    assert line(watch(rows, push=0.4), monkeypatch) == old + "; still touches: rack_a (0.40 N)"      # what touches it now is said as before
