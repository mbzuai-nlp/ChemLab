"""HOST2_CAP_REGRIP_WORD (rua/host2/held_loss.py alone): a turn on a cap that the arm's joints ended says again that it was asked for in one grip, unless the hand would let something fall."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import held_loss as HL
from rua.host2 import step_session as SS
from rua.skills import _now as NW


def lab(monkeypatch, thing, on=True):
    monkeypatch.setattr(NW, "_thing", lambda s, n: dict(thing, name=n))
    return NS(inner=NS(cap_on=lambda n: on))


@pytest.mark.parametrize("thing, on, falls", [
    ({"held": False, "hand": None}, True, False),                       # stands in its clamp: the hand may open
    ({"held": True, "hand": "right"}, True, False),                     # in the other hand
    ({"held": True, "hand": "left"}, True, True),                       # in this hand
    ({"held": True, "hand": None}, True, True),                         # in a hand that is not named: nothing is said
    ({"held": False, "hand": "left", "by_cap": True}, True, True),      # lifted by its cap
    ({"held": False, "hand": None}, False, True),                       # the cap is off the thread: it would fall
])
def test_who_carries_a_cap(monkeypatch, thing, on, falls):
    s = lab(monkeypatch, thing, on)
    monkeypatch.setenv("HOST2_CAP_REGRIP_WORD", "0")
    assert HL.alone(s, "tube_cap", "left") is True                      # as before
    monkeypatch.setenv("HOST2_CAP_REGRIP_WORD", "1")
    assert HL.alone(s, "tube_cap", "left") is falls
    assert HL.alone(s, "tube", "left") is True                          # a vessel in the hand: as before


def test_a_reading_that_fails_leaves_the_words_as_they_were(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_REGRIP_WORD", "1")
    assert HL.alone(NS(inner=None), "tube_cap", "left") is True


def test_the_sentence():
    act = {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 90}
    ref = {"status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": 0.0, "message": "x"}
    assert "in one grip: regrip was False" in SS.say(act, dict(ref)) and "regrip" not in SS.say(act, dict(ref, carries="tube_cap"))
    import inspect

    from rua.host2 import session
    assert '_HL.alone(self, had[a["hand"]], a["hand"])' in inspect.getsource(session)
