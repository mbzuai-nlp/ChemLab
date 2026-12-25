"""HOST2_RACK_OUT=1: how far a thing must rise until its base is out of what it stands in, at the start and while a hand has it up."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _now as NW, _rack_out as RO

RIM = {"name": "holder_hood_nmr_clean", "z": 1.060}


@pytest.fixture
def sess(monkeypatch):
    monkeypatch.setenv("HOST2_RACK_OUT", "1")
    return NS(ctx={})


def thing(**k):
    return dict({"name": "nmr_tube_3", "at": [0.457, -0.085, 0.993], "up_mm": 50.0, "side_mm": 1.0, "hand": "right", "held": False}, **k)


def test_off_nothing_is_said_or_kept(monkeypatch):
    monkeypatch.delenv("HOST2_RACK_OUT", raising=False)
    s = NS(ctx={})
    assert RO.first(s, "nmr_tube_3", RIM, 0.943) == "" and s.ctx == {} and RO.still(s, thing()) is None and RO.words(None) == ""


def test_the_first_message_has_the_rise_and_the_turns_after_it_what_is_left(sess):
    assert RO.first(sess, "nmr_tube_3", RIM, 0.943) == ", 117 mm over its base"
    assert RO.words(RO.still(sess, thing())) == "; its base is still 67 mm below the top of holder_hood_nmr_clean"
    assert RO.still(sess, thing(at=[0.45, -0.085, 1.0605], up_mm=117.5)) is None                         # out
    assert RO.still(sess, thing(hand=None)) is None and RO.still(sess, thing(up_mm=0.5)) is None         # no hand has it; it has not risen
    assert RO.still(sess, thing(side_mm=60.0)) is None and RO.still(sess, thing(name="nmr_tube_4")) is None


def test_it_stands_in_the_pick_s_own_line(sess):
    d = thing(tilt=1.0, mid=[0.457, -0.085, 1.085], top=[0.457, -0.085, 1.176], only_gripped=True, touches=["holder_hood_nmr_clean"], push_n=0.81)
    old = NW._t_pick(dict(d))
    RO.first(sess, "nmr_tube_3", RIM, 0.943)
    d["still_in"] = RO.still(sess, d)
    assert NW._t_pick(d) == old + "; its base is still 67 mm below the top of holder_hood_nmr_clean"


def test_both_lines_of_the_holder_carry_it():
    import inspect

    from rua.skills import _facts as F
    assert "_RO.first(sess, cid, rim, z0)" in inspect.getsource(F.low_in_rack) and "_RO.first(sess, cid, rim, z0)" in inspect.getsource(F.low_by_hand)
