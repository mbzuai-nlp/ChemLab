"""HOST2_FINGER_IN: how far in from the near edge of a side the end of the straight finger is (rua/skills/door/finger_at.py)."""
import inspect

import numpy as np

from rua.skills.door import finger_at as FA
from rua.skills.door import shutfits as SF
from rua.tests.test_finger_at_1224 import DOWN, SIDE, body, sess  # noqa: F401 - the fixture

STRIP = [np.asarray(SIDE) + [dx, dy, 0.0] for dx in (-0.004, 0.0, 0.004) for dy in (-0.09, 0.0, 0.09)]            # 180 x 8 mm, the finger comes along x


def test_said_only_with_the_switch(body, monkeypatch):  # noqa: F811
    plain = FA.said(sess(), SIDE, DOWN, None, STRIP)
    assert plain == FA.said(sess(), SIDE, DOWN) and "nearest to the hand" not in plain
    monkeypatch.setenv("HOST2_FINGER_IN", "1")
    s = FA.said(sess(), SIDE, DOWN, None, STRIP)
    assert s.count(", the finger's end 19 mm in from its edge nearest to the hand, that side being 8 mm deep along the finger") == 2 and s.replace(", the finger's end 19 mm in from its edge nearest to the hand, that side being 8 mm deep along the finger", "") == plain
    assert FA.said(sess(), SIDE, DOWN) == plain                                        # a caller that does not know the strip


def test_less_room_less_deep(body, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_FINGER_IN", "1")
    first = FA.places(sess(), SIDE, DOWN, STRIP)[0]["xyz"][0]
    s = sess(room=lambda hand, xyz, R, shape: xyz[0] < first - 0.002)                  # 15 mm past the middle there is no room, 8 mm there is
    assert {r["past_edge_mm"] for r in FA.places(s, SIDE, DOWN, STRIP)} == {12}


def test_the_side_s_points_are_handed_over():
    assert "[q[0] for q in same])" in inspect.getsource(SF.under_lines)
