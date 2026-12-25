"""HOST2_LEFT_BEHIND (rua/host2/left_behind.py): a lift that leaves the gripped thing standing says so."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import left_behind as LB
from rua.host2 import step_session as SS


def sess(grip="tube", hold=None):
    s = NS(bs=None, g={"left": grip, "right": None}, h={"left": hold, "right": None}, p={"left": [0.5, 0.1, 1.0], "right": [0.5, -0.1, 1.0]})
    s.ad = NS(gripped=lambda bs, h: s.g[h], holding=lambda bs, h: s.h[h], grasp_w=lambda bs, h: s.p[h], hands=lambda bs: ("left", "right"))
    return s


MOVE = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.1]}


@pytest.mark.parametrize("now, up, want", [((None, None), 0.1, "tube"), (("tube", None), 0.1, None), ((None, "tube"), 0.1, None), (("tube_cap", None), 0.1, None), ((None, None), 0.01, None)])
def test_left_behind(now, up, want, monkeypatch):
    monkeypatch.setenv(LB.ENV, "1")
    s = sess()
    was = LB.before(s, MOVE)
    s.g["left"], s.h["left"] = now
    s.p["left"] = [0.5, 0.1, 1.0 + up]
    assert LB.after(s, MOVE, was) == want


def test_only_a_move_of_a_hand_that_grips_and_only_with_the_switch(monkeypatch):
    monkeypatch.setenv(LB.ENV, "1")
    assert LB.before(sess(), dict(MOVE, control="hand")) is None and LB.before(sess(grip=None), MOVE) is None and LB.before(sess(hold="tube"), MOVE) is None and LB.after(sess(), MOVE, None) is None
    monkeypatch.setenv(LB.ENV, "0")
    assert LB.before(sess(), MOVE) is None


def test_the_line():
    out = {"control": "move", "status": "reached", "left_behind": "tube"}
    assert SS.say(MOVE, out).endswith("; tube, which the left hand's fingers gripped when this call began, did not come with it")
    assert "did not come" not in SS.say(MOVE, {"control": "move", "status": "reached"})


def test_a_grip_on_a_thing_that_stands_says_which_digits_and_what_share(monkeypatch):
    s = sess()
    s.step, s.bs = {"verb_class": "pick"}, NS(lifted_share=lambda n: 0.04)
    a, out = {"control": "hand", "hand": "left", "shape": "nip", "value": -1}, {"control": "hand", "status": "stopped", "stopped_on": {"thumb": "tube", "index": "tube_cap", "middle": "rack"}}
    monkeypatch.setenv(LB.ENV, "0")
    assert LB.grip(s, a, out) is None
    monkeypatch.setenv(LB.ENV, "1")
    out["grip"] = LB.grip(s, a, out)
    assert out["grip"] == {"thing": "tube", "on": ["thumb", "index"], "share": 0.04, "counted": True}
    part = LB.grip(s, dict(a, value=-0.4), out)                             # closed part of the way: the count was not made there
    assert part["counted"] is False and LB.grip_words({"grip": part}) == " (thumb, index on it): the hand has 4 % of its weight now"
    t = SS.say(a, dict(out, fingers_stopped={"thumb": True}, hands={"left": {"gripped": "tube"}}))
    assert ("its fingers grip tube, which something else still carries (thumb, index on it): the hand has 4 % of its weight now; in earlier runs 312 of 636 straight lifts from "
            "a grip with 2 digits on the thing left it behind") in t
    assert "the hand has all of its weight now, and something else still presses on it; in earlier runs" in LB.grip_words({"grip": dict(out["grip"], share=1.0)})      # (the scint vial in the box: 2 of 5)
    assert LB.grip(s, a, dict(out, holding="tube")) is None and LB.grip(s, dict(a, control="fingers"), out) is None
    s.step = {"verb_class": "uncap"}                                       # a cap on its thread stands too
    assert LB.grip(s, a, out) is None
