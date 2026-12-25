"""HOST2_LOOSE_TURN, default 0: a put-down whose thing stands in no hand (beside the balance's pan): the turns about the vertical are asked as for a pick, in the start text and in a refusal."""
import importlib.util
import pathlib
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import session as HS
from rua.skills import _clear_turn as CT
from rua.skills import _facts as F

_s = importlib.util.spec_from_file_location("pick_turn_1223", pathlib.Path(__file__).with_name("test_pick_turn_1223.py"))
PT = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PT)


def refused(monkeypatch, loose, cls="place", held=None, tilt=0.0, p=(0.647, 0.411, 1.030), sure=lambda h, a, k, z: a[0] == 90, pick="1"):
    sess, d, ad = PT.scene(monkeypatch, lambda *a: 1.0, sure, on=pick)
    d.update(held=held, tilt=tilt)
    monkeypatch.setenv("HOST2_LOOSE_TURN", loose)
    monkeypatch.setattr(F, "item", lambda s, c: d)
    me = types.SimpleNamespace(ctx={"container": "cr"}, step={"verb_class": cls}, ad=ad, bs=None, inner=sess.inner, _shapes_for=HS.TwoHandSession._shapes_for, _in_body_frame=lambda fn: fn())
    r = HS.TwoHandSession._clear_ways(me, "right", list(p), C, lambda s: C.of_hand(PT.P[s], "right"), 0.0)      # a put-down has no width of its own (_thing_wide)
    return r, getattr(me, "_turns_asked", False)


def test_the_turn_is_named_for_a_put_down_whose_thing_stands_in_no_hand(monkeypatch):
    r, asked = refused(monkeypatch, "1")
    assert asked == "60 or 90" and r and all(w.startswith("yaw_deg 90") for w, _s in r)


@pytest.mark.parametrize("kw", [dict(loose="0"), dict(loose="1", held="right"), dict(loose="1", tilt=80.0), dict(loose="1", cls="press"), dict(loose="1", p=(0.60, 0.411, 1.03)), dict(loose="1", pick="0")])
def test_as_before_when_off_in_a_hand_lying_at_another_step_or_not_at_the_thing(monkeypatch, kw):
    assert refused(monkeypatch, **kw) == ([], False)


def test_none_at_any_turn_was_asked(monkeypatch):
    assert refused(monkeypatch, "1", sure=lambda *a: False) == ([], "60 or 90")


def test_the_start_text_asks_only_then(monkeypatch):
    d = dict(held=None, tilt=1.0)
    monkeypatch.setattr(F, "item", lambda s, c: d)
    monkeypatch.setenv("HOST2_PICK_TURN", "1")
    me = types.SimpleNamespace(ctx={"container": "cr"}, step={"verb_class": "place"})
    for v, got in (("0", None), ("", None), ("1", d)):
        monkeypatch.setenv("HOST2_LOOSE_TURN", v)
        assert CT.loose(me) is got


def test_it_says_which_turns_were_asked(monkeypatch):
    """60 and 90 deg only at a put-down, and the sentence says so; a pick keeps its 30, 60 and 90."""
    sess, d, ad = PT.scene(monkeypatch, lambda *a: 1.0, lambda h, a, k, z: abs(a[0]) == 30)
    monkeypatch.setattr(F, "item", lambda s, c: d)
    sess.ctx = {"container": "cr"}
    for cls, on, words in (("place", "1", "60 or 90"), ("pick", "1", None), ("place", "0", None)):
        monkeypatch.setenv("HOST2_LOOSE_TURN", on)
        sess.step = {"verb_class": cls}
        sess.__dict__.pop("_turned_in", None)
        s = F.low_turned(sess, "crucible_2", d)
        assert (f"nor turned about the vertical by {words} deg" in s and "yaw_deg 30" not in s) if words else "yaw_deg 30" in s
    assert CT.asked_words(CT.TURNS_DEG) == "30, 60 or 90" and CT.asked_words(CT.LOOSE_TURNS_DEG, "") == "60, 90"
