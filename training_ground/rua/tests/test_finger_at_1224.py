"""HOST2_FINGER_AT (rua/skills/door/finger_at.py): where a hand's point is when the end of its straight finger is at the side of a part that is free to a finger."""
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts as AF
from rua.skills.door import finger_at as FA
from rua.skills.door import shutfits as SF

SIDE, DOWN = [0.336, -0.021, 1.119], [0.0, 0.0, -1.0]            # the FT-IR's band, lab 1 campaign k 383


def sess(room=lambda hand, xyz, R, shape: True, busy=()):
    asked = []

    def stands_so(bs, hand, xyz, R, shape="open", open_m=None):
        asked.append((hand, [float(x) for x in xyz], shape))
        return {"room": room(hand, xyz, R, shape), "part": None}
    ad = NS(to_action=lambda bs, p: np.asarray(p, float), stands_so=stands_so, hands=lambda bs: ["left", "right"])
    return NS(ad=ad, bs=None, _o0=lambda: [0.0, 0.0, 0.0], observe=lambda: {"state": {"hands": {h: {"holding": "a vial"} for h in busy}}}, asked=asked)


@pytest.fixture(autouse=True)
def body(monkeypatch):
    pytest.importorskip("rua.bodies.unitree_g1d_dex3.closing")
    from rua.bodies.unitree_g1d_dex3 import closing as C
    monkeypatch.setattr(AF, "closing", lambda s: C)
    monkeypatch.setenv("HOST2_FINGER_AT", "1")
    return C


def end_of(C, r):
    q = HW.orientation({"fingers": r["fingers"], "palm": r["palm"]}, [0.0, 0.0, 0.0, 1.0])
    return np.asarray(HW.shift(r["xyz"], q, C.of_hand(C.finger_end(), r["hand"])), float)


def test_the_finger_s_end_is_there_when_the_point_is_where_it_says(body):
    rows = FA.places(sess(), SIDE, DOWN)
    assert [r["hand"] for r in rows] == ["right", "left"]                             # nearest side first, one place a hand
    for r in rows:
        d = end_of(body, r) - np.asarray(SIDE)
        assert d == pytest.approx([1e-3 * r["in_mm"], 0.0, -FA.OVER_M[0]], abs=2e-3) and r["in_mm"] == 15
    assert abs(rows[0]["xyz"][1] - rows[1]["xyz"][1]) == pytest.approx(2 * 0.0285, abs=2e-3)      # to either side of it: the finger is not over the hand's middle


def test_the_sentence_names_the_hands_and_the_simulator_s_places(body):
    s = FA.said(sess(), SIDE, DOWN)
    assert s.startswith(" A hand in shape point has room with the end of its straight finger there: the right hand, fingers forward, palm down, that hand's xyz [0.2")
    assert "; the left hand, fingers forward, palm down, that hand's xyz [0.2" in s and s.endswith("].")


def test_a_hand_that_holds_something_is_not_named_and_no_room_says_nothing(body):
    assert "left hand" not in FA.said(sess(busy=("left",)), SIDE, DOWN)
    s = sess(room=lambda *a: False)
    assert FA.said(s, SIDE, DOWN) == "" and {a[2] for a in s.asked} == {"point"} and len(s.asked) <= 2 * FA.LOOKS


def test_not_with_the_end_only_at_the_middle(body):
    """3 of 3 slid off with 0 mm past the middle: no such place is asked or named."""
    s = sess(room=lambda hand, xyz, R, shape: False)
    FA.places(s, SIDE, DOWN)
    assert min(FA.IN_M) >= 0.008 and min(a[1][0] for a in s.asked) > SIDE[0] + 0.008 - body.finger_end()[0] - 2e-3


def test_a_side_that_looks_at_the_robot_or_a_body_without_the_finger_says_nothing(body, monkeypatch):
    assert FA.said(sess(), SIDE, [-1.0, 0.0, 0.0]) == ""
    monkeypatch.setattr(AF, "closing", lambda s: NS())
    assert FA.said(sess(), SIDE, DOWN) == ""
    monkeypatch.setattr(AF, "closing", lambda s: None)
    assert FA.said(sess(), SIDE, DOWN) == ""


def test_off_is_off_and_the_side_s_line_asks_for_it(monkeypatch):
    monkeypatch.delenv("HOST2_FINGER_AT")
    s = sess()
    assert FA.said(s, SIDE, DOWN) == "" and not s.asked
    assert "FA.said(sess, near[0], n" in inspect.getsource(SF.under_lines)
