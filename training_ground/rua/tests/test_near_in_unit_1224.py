"""HOST2_NEAR_IN_UNIT (rua/skills/_near_ways.py wanted): "beside it there are only N mm .. a hand stands clear at .." also for a thing held in an instrument, where one hand has room and
the other has not."""
import pytest

from rua.skills import _near_ways as NW

FREE = "It reaches from z 1.0 to 1.1; how low an open hand's grip point gets there before the hand itself touches the surface it stands on (z 1.0): palm down: tip 1.05."
HELD = "It reaches from z 1.339 to 1.647; how low an open hand's grip point gets there before the hand itself touches what stands round it (z 1.402): fingers forward, palm left or right: tip 1.475."
RACK = "Lowest height of a hand's grip point there, coming straight down, open and while it closes on it, before the hand itself touches anything round it: tip 1.05."


@pytest.mark.parametrize("val", [None, "0"])
def test_off_is_as_before(monkeypatch, val):
    monkeypatch.delenv("HOST2_NEAR_IN_UNIT", raising=False) if val is None else monkeypatch.setenv("HOST2_NEAR_IN_UNIT", val)
    assert NW.wanted(FREE) and not NW.wanted(HELD) and not NW.wanted(RACK) and not NW.wanted(None)


def test_on_takes_the_held_thing_too_and_no_rack(monkeypatch):
    monkeypatch.setenv("HOST2_NEAR_IN_UNIT", "1")
    assert NW.wanted(FREE) and NW.wanted(HELD) and not NW.wanted(RACK) and not NW.wanted(None) and not NW.wanted("")


def test_the_words_are_the_ones_the_facts_write():
    import inspect

    from rua.skills import _facts as F

    s = inspect.getsource(F._low_line)
    assert "what stands round it" in s and "before the hand itself touches" in s
