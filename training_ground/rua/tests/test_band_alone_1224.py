"""HOST2_BAND_ALONE: a tube in the Ignite's clip: "none. At no height: palm left or right: nip and tip", and run6 took it so, 2 of 2."""
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _band as GB

LOWS = {(s, w): 1.20 for s in GB.SHAPES for w, *_ in C.WAYS}
RING = {"name": "ignite", "sides": 13, "of": 16, "z": 1.181}


def _say(lows, ring=RING):
    return GB.standing_words(C, "t_1", 1.179, 110.0, 17.0, lows, C.between_fingers, ring=ring)


def test_none_is_not_said_for_what_stands_round_it(monkeypatch):
    monkeypatch.setenv("HOST2_BAND_ALONE", "0")
    assert ": none. At no height" in _say(LOWS)
    monkeypatch.setenv("HOST2_BAND_ALONE", "1")
    s = _say(LOWS)
    assert ": none" not in s and "palm left or right: " in s and "nip 1.17" in s and "These are heights at t_1 alone; ignite stands round it on 13 of 16 sides, up to z 1.181." in s
    assert "alone; what stands round it reaches up to z 1.150." in _say(LOWS, {"z": 1.15})


def test_heights_asked_with_the_hand_in_a_rack_stay(monkeypatch):
    """those were measured with the hand there: "at no height" is true"""
    monkeypatch.setenv("HOST2_BAND_ALONE", "1")
    assert ": none. At no height" in _say(LOWS, None)


@pytest.mark.parametrize("lows, ring", [(None, None), ({k: 1.08 for k in LOWS}, None), ({k: 1.08 for k in LOWS}, RING)])
def test_where_nothing_was_cut_word_for_word_as_before(monkeypatch, lows, ring):
    monkeypatch.setenv("HOST2_BAND_ALONE", "0")
    was = _say(lows, ring)
    monkeypatch.setenv("HOST2_BAND_ALONE", "1")
    assert _say(lows, ring) == was and "alone" not in was
