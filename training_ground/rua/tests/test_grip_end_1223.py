"""HOST2_GRIP_END_FACT: a pick's live line names a grip point past the thing's end and a digit that presses under 1 N (rua/skills/_grip_end.py)."""
import pytest

from rua.skills import _grip_end as GE
from rua.skills import _now as NW


def d(g=(0.5, 0.1, 1.02), on=(["thumb 2", 4.0], ["index 1", 3.0]), r=0.006, hand="left", top=(0.5, 0.1, 1.032)):
    return {"name": "vial", "at": [0.5, 0.1, 1.0], "top": list(top), "mid": [0.5, 0.1, 1.016], "tilt": 0.0, "r": r, "hand": hand, "hands": [{"hand": "left", "grip": list(g), "on": [list(x) for x in on]}]}


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(GE.ENV, "1")


def test_nothing_to_say_of_a_good_grip():
    assert GE.of(d(), "tip") is None and GE.words(None) == ""


def test_past_the_top_and_past_the_base():
    assert GE.words(GE.of(d(g=(0.5, 0.1, 1.036)), "tip")) == "; the hand's grip point is 4 mm past its top end"
    assert GE.words(GE.of(d(g=(0.5, 0.1, 0.998)), "nip")) == "; the hand's grip point is 2 mm past its base end"
    k = GE.of(d(top=(0.532, 0.1, 1.0), g=(0.535, 0.1, 1.004)), "tip")                      # lying along x: past its end along its own axis, not over it
    assert k["past_mm"] == pytest.approx(3.0) and k["end"] == "top"


def test_the_digit_that_presses_least():
    assert GE.words(GE.of(d(on=(["thumb 2", 4.0], ["index 1", 0.62], ["palm", 0.4])), "tip")) == "; index 1 presses on it with 0.6 N"
    assert GE.of(d(on=(["thumb 2", 0.6],)), "tip") is None                                  # one digit alone: not known what else holds it
    assert GE.words(GE.of(d(g=(0.5, 0.1, 1.036), on=(["thumb 2", 0.9], ["index 1", 3.0])), "pinch")) == "; the hand's grip point is 4 mm past its top end; thumb 2 presses on it with 0.9 N"


def test_only_small_things_between_fingertips_in_a_hand_and_with_the_switch(monkeypatch):
    bad = d(g=(0.5, 0.1, 1.036))
    assert GE.of(bad, "tip") and GE.of(bad, "power") is None and GE.of(dict(bad, r=0.028), "tip") is None and GE.of(dict(bad, hand=None), "tip") is None and GE.of(dict(bad, top=None), "tip") is None
    monkeypatch.setenv(GE.ENV, "0")
    assert GE.of(bad, "tip") is None


def test_in_the_line_of_a_pick(monkeypatch):
    monkeypatch.setattr(NW, "_stands", lambda x: "in the left hand, 60 mm above where it stood")
    x = d(g=(0.5, 0.1, 1.036))
    assert NW._t_pick(x).endswith("(z 1.000 to 1.032)")
    x["grip_end"] = GE.of(x, "tip")
    assert NW._t_pick(x).endswith("; the hand's grip point is 4 mm past its top end")
