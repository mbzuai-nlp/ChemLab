"""HOST2_SWIRL_HOLDER=1: a swirl's first message says what the vessel stood in and how high that reaches round it."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _rare as RA

TUBE = dict(n="tube_15ml_1", base=[0.5, 0.03, 0.991], top=[0.5, 0.03, 1.111], h=0.11, r=0.0085, tilt=0.5, cap=None, held=True, hand="right")


@pytest.fixture
def sess(monkeypatch):
    asked = []
    monkeypatch.setattr(F, "rack_line", lambda s, d, rest, r, skip: (asked.append((list(np.round(rest, 3)), r, skip)), "The place is in holder_4, which reaches up to z 0.972 round it, 62 mm over the place.")[1])
    return NS(reward_mem={}, asked=asked)


def test_off_says_nothing(sess, monkeypatch):
    monkeypatch.delenv("HOST2_SWIRL_HOLDER", raising=False)
    assert RA.holder(sess, {"stood": {("now0", "t"): [0.5, 0.03, 0.91]}}, "t", dict(TUBE)) is None and not sess.asked


def test_begun_in_the_hand_the_place_is_where_it_stood(sess, monkeypatch):
    monkeypatch.setenv("HOST2_SWIRL_HOLDER", "1")
    s = RA.holder(sess, {"stood": {("now0", "t"): [0.5, 0.03, 0.91]}}, "t", dict(TUBE))
    assert s == "That place is in holder_4, which reaches up to z 0.972 round it, 62 mm over the place."
    assert sess.asked == [([0.5, 0.03, 0.91], 0.0085, ("tube_15ml_1", "tube_15ml_1_cap"))]


def test_standing_it_is_asked_where_it_is_and_unknown_is_unsaid(sess, monkeypatch):
    monkeypatch.setenv("HOST2_SWIRL_HOLDER", "1")
    RA.holder(sess, {}, "t", dict(TUBE, held=False, hand=None, base=[0.5, 0.03, 0.91]))
    assert sess.asked[-1][0] == [0.5, 0.03, 0.91]
    assert RA.holder(sess, {}, "t", dict(TUBE)) is None                                    # in the hand, nobody knows from where
    monkeypatch.setattr(F, "rack_line", lambda *a: None)                                   # it stood on the open bench
    assert RA.holder(sess, {}, "t", dict(TUBE, held=False, hand=None)) is None


def test_the_line_stands_in_the_first_message(sess, monkeypatch):
    from rua.skills.swirl import facts as SF

    monkeypatch.setenv("HOST2_SWIRL_HOLDER", "1")
    monkeypatch.setattr(SF, "step_facts", lambda *a: ["old first", "A swirl counts .."])
    monkeypatch.setattr(F, "item", lambda *a: dict(TUBE))
    monkeypatch.setattr(F, "item_line", lambda *a, **k: "it is in the hand")
    monkeypatch.setattr(F, "held_line", lambda *a: "it turns with the hand")
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    sess.inner = NS(pose=lambda n: ([0.5, 0.03, 0.991], None))
    w = NS(held0=False, begun_held=True, rest_xy=(0.5, 0.03), n="tube_15ml_1")
    L = RA.swirl(sess, {"swirl_watch": w, "container": "t", "stood": {("now0", "t"): [0.5, 0.03, 0.91]}}, None)
    assert L[2].startswith("It stood with its body at x 0.500") and L[3].startswith("That place is in holder_4") and L[4] == "A swirl counts .."
    monkeypatch.setenv("HOST2_SWIRL_HOLDER", "0")
    assert len(RA.swirl(sess, {"swirl_watch": w, "container": "t"}, None)) == 4
