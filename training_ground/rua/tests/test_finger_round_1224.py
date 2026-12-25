"""HOST2_FINGER_ROUND: behind the place of the straight finger the start text says how far the arm goes round the hinge line from there."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from rua.skills.door import far as FAR
from rua.skills.door import finger_at as FA

ROW = {"hand": "left", "xyz": [0.268, 0.008, 1.099], "fingers": [1.0, 0.0, 0.0], "palm": [0.0, 0.0, -1.0], "in_mm": 15}


@pytest.fixture
def sess(monkeypatch):
    asked = []
    ad = SimpleNamespace(follows=lambda bs, h, x, R, c, k, deg, **kw: (asked.append((h, list(x), round(deg, 1), kw)), 77.4)[1], comes_so=lambda bs, h, x, R: {"j": 1.0})
    monkeypatch.setattr(FAR, "frame", lambda _s, _P: (np.zeros(3), np.array([0.0, 1.0, 0.0])))
    monkeypatch.setattr(FA, "places", lambda _s, _c, _n: [ROW])
    monkeypatch.setenv("HOST2_FINGER_AT", "1")
    return SimpleNamespace(ad=ad, bs=None, asked=asked)


def test_only_with_its_switch_and_for_a_hinge(sess, monkeypatch):
    m = (SimpleNamespace(slide=False), 0.0, math.pi / 2)
    plain = FA.said(sess, None, None, m)
    assert plain.endswith("that hand's xyz [0.268, 0.008, 1.099].") and not sess.asked
    monkeypatch.setenv("HOST2_FINGER_ROUND", "1")
    assert FA.said(sess, None, None) == plain == FA.said(sess, None, None, (SimpleNamespace(slide=True), 0.0, 0.1))
    s = FA.said(sess, None, None, m)
    assert s.endswith("that hand's xyz [0.268, 0.008, 1.099]; from there the arm's joints with column and waist go round the hinge line 77 deg toward the asked value (the room not counted).")
    assert sess.asked[-1][:3] == ("left", ROW["xyz"], 90.0) and "q_from" not in sess.asked[-1][3]


def test_from_the_joints_the_mover_comes_with(sess, monkeypatch):
    monkeypatch.setenv("HOST2_FINGER_ROUND", "1")
    monkeypatch.setenv("HOST2_HELD_ASKED", "1")
    FA.said(sess, None, None, (SimpleNamespace(slide=False), 0.0, math.pi / 2))
    assert sess.asked[-1][3]["q_from"] == {"j": 1.0}
