"""HOST2_TAKE_FACTS: a swirl's facts say of the hold what a pick's say."""
import types

import pytest

from rua.skills import _apart_grip as AG, _taking as TK


def sess(v):
    return types.SimpleNamespace(step={"verb_class": v})


@pytest.mark.parametrize("value,verb,want", [("0", "pick", True), ("1", "pick", True), ("0", "swirl", False), ("1", "swirl", True), ("1", "uncap", False), ("1", "pour", False), ("1", "place", False)])
def test_which_steps_begin_with_taking_up(monkeypatch, value, verb, want):
    monkeypatch.setenv(TK.ENV, value)
    assert TK.takes(sess(verb)) is want
    assert TK.takes(types.SimpleNamespace(step=None)) is False


def test_the_slopes_stay_in_a_swirl_with_their_meaning(monkeypatch):
    monkeypatch.setenv(AG.ENV, "1")
    s = "It reaches from z 0.905 to 0.982; how low an open hand's grip point gets there: fingers forward, palm down: tip 0.935 (slope 62)."
    monkeypatch.setenv(TK.ENV, "0")
    assert AG.behind(sess("swirl"), "v", {}, s) == s.replace(" (slope 62)", "")
    assert AG.behind(sess("pick"), "v", {}, s) == s + " " + AG.words()
    monkeypatch.setenv(TK.ENV, "1")
    assert AG.behind(sess("swirl"), "v", {}, s) == s + " " + AG.words()
    assert AG.behind(sess("uncap"), "v", {}, s) == s.replace(" (slope 62)", "")
