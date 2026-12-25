"""HOST2_FALLEN_START (a step that begins with its thing lying says in its first message how a hand stands clear across it) and HOST2_PLACE_LOOSE (a put-down that begins with its
thing in no hand has a pick's lines on that thing).  No simulator."""
import types

import pytest

from rua.skills import _facts as F
from rua.skills import _fallen as FL
from rua.skills import _now as NW
from rua.skills import _place_loose as PL
from rua.tests.test_fallen_1223 import Lab


# ------------------------------------------------------------------------------------------------ HOST2_FALLEN_START
@pytest.mark.parametrize("kind", ["place", "pick", "uncap", "recap"])
def test_the_openings_second_reading_says_what_the_first_found(monkeypatch, kind):
    monkeypatch.setenv(FL.ENV_START, "1")
    lab = Lab(monkeypatch, kind=kind)
    lab.sess.n_prims = 0
    q = lambda d: d if kind in ("place", "pick") else d["of"]                                                # noqa: E731
    a = lab.reading()                                                                                        # _reward.at("start"): nobody reads it
    n = len(lab.looks)
    b = lab.reading()                                                                                        # .. and the one the first message is made of
    assert q(a)["upright"] and q(b)["upright"] == q(a)["upright"] and len(lab.looks) == n                    # the same words, no second look
    assert "clear across it as it lies: the left hand" in NW.text(b) or kind in ("uncap", "recap") and "clear across it" in FL.text(b)
    lab.sess.n_prims = 1                                                                                     # the robot has done something: said once for each resting place, as before
    assert "upright" not in q(lab.reading()) and len(lab.looks) == n


def test_not_for_a_thing_that_was_moved_nor_when_nothing_was_found(monkeypatch):
    monkeypatch.setenv(FL.ENV_START, "1")
    lab = Lab(monkeypatch)
    lab.sess.n_prims = 0
    lab.reading()
    lab.sess.reward_mem["fallen"]["looks"] = FL.MOST
    lab.top = [0.76, -0.04, 0.915]                                                                           # it lies otherwise and is not looked at any more
    assert "upright" not in lab.reading()
    lab = Lab(monkeypatch)
    monkeypatch.setattr(FL, "seen", lambda *a: None)
    lab.sess.n_prims = 0
    assert lab.reading()["upright"] is None and "upright" not in lab.reading()


@pytest.mark.parametrize("prims", [0, None])
def test_off_or_a_body_without_the_count_is_as_before(monkeypatch, prims):
    if prims is None:
        monkeypatch.setenv(FL.ENV_START, "1")
    else:
        monkeypatch.delenv(FL.ENV_START, raising=False)
    lab = Lab(monkeypatch)
    if prims is not None:
        lab.sess.n_prims = prims
    assert "upright" in lab.reading() and "upright" not in lab.reading()


# ------------------------------------------------------------------------------------------------ HOST2_PLACE_LOOSE
def test_the_lines_are_a_picks_in_its_order(monkeypatch):
    import numpy as np
    seen = []
    for n in ("low_line", "reach_line", "front_line", "item_space"):
        monkeypatch.setattr(F, n, lambda sess, *a, n=n, **k: seen.append((n, a)) or f"<{n}>")
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    d = {"n": "cr", "base": np.array([0.5, 0.3, 0.9]), "top": np.array([0.5, 0.3, 0.94]), "cap": None, "held": None, "tilt": 0.0}
    assert PL.lines("s", "crucible_1", d) == ["<low_line>", "<reach_line>", "<front_line>", "<item_space>"]
    assert seen[1][1][1] == "its middle" and seen[1][1][0][2] == pytest.approx(0.92) and seen[2][1][1:] == (pytest.approx(0.94), "crucible_1", ("cr", "cr_cap"))
    src = (F.__file__, open(F.__file__).read())[1]
    pick = src[src.index("def pick(sess, ctx, args):"):src.index("def shape_points(")]
    for call in ("low_line, sess, cid, d", 'reach_line, sess, c, "its middle"', 'front_line, sess, c, at(sess, top)[2], cid, (d["n"], f"{d[\'n\']}_cap")', "item_space, sess, cid, d"):
        assert call in pick                                                                                  # the same calls a pick makes
    order = [pick.index(k) for k in ("low_line, sess", "reach_line, sess", "front_line, sess", "item_space, sess")]
    assert order == sorted(order)


@pytest.mark.parametrize("env, held, hand, got", [("1", None, None, True), ("0", None, None, False), ("", None, None, False), ("1", "right", None, False), ("1", None, "left", False)])
def test_only_when_it_is_on_and_no_hand_has_the_thing(monkeypatch, env, held, hand, got):
    monkeypatch.setenv(PL.ENV, env)
    monkeypatch.setattr(F, "hand_of", lambda s, d: hand)
    assert PL.of(types.SimpleNamespace(), {"held": held}) is got


def test_the_place_asks_for_them_and_not_twice_for_the_turns():
    src = open(F.__file__).read()
    place = src[src.index("def place(sess, ctx, args):"):]
    place = place[:place.index("\ndef ")]
    assert "_PLO.of(sess, d)" in place and "_PLO.lines(sess, cid, d)" in place and place.count("low_turned(") == 1
    from rua.rl_lab import fleet
    s = fleet.start_script()
    assert "HOST2_PLACE_LOOSE=${HOST2_PLACE_LOOSE:-0}" in s and "HOST2_FALLEN_START=${HOST2_FALLEN_START:-0}" in s
