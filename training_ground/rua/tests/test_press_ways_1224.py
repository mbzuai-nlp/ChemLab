"""HOST2_WAYS_PRESS and HOST2_SIDE_PINCH (the finds): a hold named for a 23 mm vial on the balance's pan is one at which thumb and finger both press; no pinch from the side on it."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.host2.session import TwoHandSession as TH
from rua.skills import _band as GB
from rua.skills import _facts as F
from rua.skills import _press_ways as PW
from rua.tests.test_pick_turn_1223 import scene


def _vial(monkeypatch, v, sure=lambda *a: True, quick=lambda h, a, k: 1.030):
    monkeypatch.setenv("HOST2_WAYS_PRESS", v)
    sess, d, ad = scene(monkeypatch, quick, sure)
    sess.step = {"verb_class": "pick"}
    p = lambda z: np.array([0.647, 0.411, z])          # noqa: E731
    d.update(r=0.0115, base=p(1.012), top=p(1.089), cap={"on": True, "lo": p(1.069), "hi": p(1.089), "r": 0.0115, "h": 0.020})
    return sess, d, ad


def _named(sess, d, h="right"):
    return {(w[1], w[2]): w[3] for w in F.turned_in(sess, d, h)[1]}


def _limit(d, shape, ypr, h="right"):
    return 1.069 - 1e-3 * GB.high(C, shape, GB._up_of(ypr, h), 23.0, 57.0)


def test_every_named_hold_is_one_where_both_press(monkeypatch):
    only = lambda h, a, k, z: a[0] in (60, 90) and a[2] == 0          # noqa: E731
    was, now = _named(*_vial(monkeypatch, "0", only)[:2]), _named(*_vial(monkeypatch, "1", only)[:2])
    d = _vial(monkeypatch, "1", only)[1]
    over = [k for k, z in was.items() if k[1] in ("tip", "nip") and z > _limit(d, k[1], k[0]) + 1e-3]
    assert over and now                                                                # as it was some stood over that height
    assert all(z <= _limit(d, k[1], k[0]) + 1e-3 for k, z in now.items() if k[1] in ("tip", "nip"))
    assert any(k[0][1] == 15 for k in now) and ((90, 0, 0), "tip") not in now           # the level tip's line from thumb to finger is steep: not beside a better one


def test_a_steep_one_is_named_when_there_is_no_other_and_none_pressing_as_before(monkeypatch):
    lone = lambda h, a, k, z: a == (90, 0, 0) and k == "tip"          # noqa: E731
    sess, d, _ = _vial(monkeypatch, "1", lone)
    now = _named(sess, d)
    assert list(now) == [((90, 0, 0), "tip")] and now[((90, 0, 0), "tip")] <= _limit(d, "tip", (90, 0, 0)) + 1e-3
    high = lambda h, a, k, z: a == (90, 0, 0) and k == "tip" and z > 1.060          # noqa: E731
    q = lambda h, a, k: 1.062          # noqa: E731
    assert _named(*_vial(monkeypatch, "1", high, q)[:2]) == _named(*_vial(monkeypatch, "0", high, q)[:2]) != {}


def test_a_crucible_and_another_verb_as_before(monkeypatch):
    sess, d, _ = _vial(monkeypatch, "1")
    assert PW.limits(sess, d, C, "right") is not None
    assert PW.limits(sess, dict(d, r=0.0225), C, "right") is None
    sess.step = {"verb_class": "place"}
    assert PW.limits(sess, d, C, "right") is None


@pytest.mark.parametrize("v", ["0", "1"])
def test_no_pinch_from_the_side_on_a_thin_thing(monkeypatch, v):
    monkeypatch.setenv("HOST2_SIDE_PINCH", v)
    side, down = HW.rot_ypr(0.0, 0.0, 90.0), HW.rot_ypr(0.0, 15.0, 0.0)
    assert ("pinch" in TH._shapes_for(C, 0.023, side)) is (v == "0") and "power" in TH._shapes_for(C, 0.023, side) and "pinch" in TH._shapes_for(C, 0.056, side)
    assert "pinch" in TH._shapes_for(C, 0.023, side, False)                             # a cap: as it was
    assert "pinch" not in TH._shapes_for(C, 0.023, down) and {"tip", "nip"} <= set(TH._shapes_for(C, 0.023, down))
    s = "x: tip and nip close on a thing 23 mm across any way round; power and pinch only with the palm left or right: their two fingers stand 31 mm apart, side by side"
    t = PW.said(s, C, 0.023)
    assert (t == s) if v == "0" else "; power only with the palm left or right (a pinch from the side ends beside a thing this thin): their two fingers stand 31 mm" in t
    assert PW.said(s, C, 0.056) == s
    words = GB.standing_words(C, "x", 0.982, 77.0, 23.0, None, C.between_fingers)
    assert ("pinch" in words) is (v == "0")


def test_the_line_does_not_deny_a_level_tip_with_the_fingers_forward(monkeypatch):
    """With the fingers forward only the level tip has room: not counted, so it must not read "no hand stands clear with the fingers forward" without saying of which holds."""
    sure = lambda h, a, k, z: a == (0, 0, 0) and k == "tip" or a[0] == 90 and a[1] == 15          # noqa: E731
    sess, d, _ = _vial(monkeypatch, "1", sure)
    s = F.low_turned(sess, "v_1", d)
    assert "With its grip point on v_1 where thumb and finger both press on its side, the line between the two at most 45 deg off level, no hand stands clear with the fingers forward" in s and "yaw_deg 90, pitch_deg 15" in s
    sess, d, _ = _vial(monkeypatch, "0", lambda h, a, k, z: a[0] == 90 and a[1] == 15)
    assert "(from its middle to 4 mm under its top) no hand stands clear" in F.low_turned(sess, "v_1", d)


def test_a_hand_with_no_way_that_presses_says_so(monkeypatch):
    """12-24 19:45, k 24 in the room: the left hand's only ways lay higher than both digits press; the line said "where thumb and finger both press" of them too."""
    sess, d, _ = _vial(monkeypatch, "1", lambda h, a, k, z: k == "nip" and a[0] == 90 and a[1] == (0 if h == "left" else 15), lambda h, a, k: 1.075 if h == "left" else 1.030)
    s = F.low_turned(sess, "v_1", d)
    left, right = s.split("Left hand: ")[1].split("Right hand: ")
    assert "yaw_deg 90, pitch_deg 0" in left and "(higher than thumb and finger both press on its side)" in left and "higher than" not in right
    assert PW.higher_all(sess, d["n"], [("left", [1]), ("right", [1])]) == " Those of the left hand are higher than thumb and finger both press on its side."
    assert PW.higher_all(sess, d["n"], [("left", []), ("right", [1])]) == ""


def test_the_second_question_keeps_the_limit(monkeypatch):
    """_way_told.with_way asks the turned holds when move() finds no way to those named: with the same limit; ways as they were keep what is said of them."""
    sess, d, _ = _vial(monkeypatch, "1", lambda *a: True)
    f, key, first = PW.limits(sess, d, F.closing(sess), "right"), (d["n"], "right"), [1]
    seen = []
    ask = lambda press: seen.append(press) or ([] if press is None else [2])             # noqa: E731
    sess._press_said = {key: -1}
    assert PW.wider(sess, key, first, f, lambda q: q(ask)) == [2] and seen[0] is not None and sess._press_said[key] == 2
    sess._press_said = {key: -1}
    assert PW.wider(sess, key, first, f, lambda q: (q(ask), first)[1]) is first and sess._press_said[key] == -1
    assert PW.ask(f, lambda press: [], sess, key, last=False) == []
