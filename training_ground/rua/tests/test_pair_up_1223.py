"""HOST2_PAIR_UP=1: a closed vessel up in the air between the thumb on its glass and a finger on its cap is said to be in that hand, not "in no hand, hanging in the rack"."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import cap_and_glass as CG
from rua.skills import _facts as F, _now as NW


@pytest.fixture
def sess(monkeypatch):
    pair = {"right": {"each_on": ["nmr_tube_3", "nmr_tube_3_cap"], "one_piece": "nmr_tube_3"}}
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "nmr_tube_3", "base": [0.4, 0.0, 1.041], "tilt": 1.0, "held": False, "where": None, "cap": {"on": True}})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, it: None)
    monkeypatch.setattr(F, "holder", lambda s, n: None)
    monkeypatch.setattr(CG, "each_on", lambda s, h: pair.get(h, {}))
    monkeypatch.setattr(NW, "_on", lambda s, n, w: ("", s.gap))
    monkeypatch.setattr(NW, "_kept_by", lambda s, n: ["holder_hood_nmr_clean"])
    monkeypatch.setattr(NW, "_called", lambda k: str(k))
    from rua.skills import _reward as RW
    monkeypatch.setattr(RW, "standing", lambda i, n: "leaning")
    monkeypatch.setenv("HOST2_AIR_SAYS", "1")
    monkeypatch.delenv("HOST2_ONE_WORD", raising=False)
    w = NS(n="nmr_tube_3", had=False, alone=False, ALONE_N=0.3, carried=lambda: False, touched=lambda: True, push=lambda: (0.3, 0.4), by=lambda: ["holder_hood_nmr_clean"])
    return NS(reward_mem={("now0", "nmr_tube_3"): [0.4, 0.0, 0.943]}, inner=NS(), ctx={"hold_watch": w}, gap=98.0, pair=pair)


def line(sess):
    return NW._stands(NW._thing(sess, "nmr_tube_3"))


def test_off_word_for_word(sess, monkeypatch):
    monkeypatch.delenv("HOST2_PAIR_UP", raising=False)
    assert line(sess) == "in no hand, leaning on or hanging in holder_hood_nmr_clean, 98 mm of air under its lowest point, tilt 1 deg"


def test_up_between_glass_and_cap_it_is_in_the_hand_and_the_rack_is_named(sess, monkeypatch):
    monkeypatch.setenv("HOST2_PAIR_UP", "1")
    assert line(sess) == "gripped by the right hand, not in it as this step counts it (last 0.5 s), 98 mm above where it stood; still touches: holder_hood_nmr_clean (0.50 N)"


def test_standing_or_of_another_vessel_nothing_changes(sess, monkeypatch):
    monkeypatch.setenv("HOST2_PAIR_UP", "1")
    sess.gap = 0.0
    assert NW._thing(sess, "nmr_tube_3")["hand"] is None                                  # it stands: the state's own words are enough, as before
    sess.gap, sess.pair["right"]["one_piece"] = 98.0, "nmr_tube_4"
    assert line(sess).startswith("in no hand")
