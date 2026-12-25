"""HOST2_FALLEN_STRAIGHT and HOST2_FALLEN_FEW (skills/_fallen.py): which hold of a lying thing is named, and after how many looks a hand is given up."""
import pytest

from rua.host2.labtask import mishapstart as MI
from rua.skills import _fallen as FL, _near_ways as NW, _now
from rua.tests.test_fallen_1223 import Lab

T = MI.across([0.7, 0.05, 0.9], [0.7, -0.06, 0.9])                                    # lies along y: straight across is 0
ON = dict(HOST2_FALLEN_STRAIGHT="1")


def row(turn):
    return (turn, (turn, 0.0, 0.0), "nip", 0.913, [0.026, 0.04])


def lab(mp, clear, needs=0.05, **kw):
    """clear: the turns at which a hand stands clear across the thing"""
    w = Lab(mp, needs={"left": needs, "right": needs}, **kw)
    w.asked = []
    mp.setattr(MI, "ways", lambda sess, h, mid, wide, skip, turns=None, under=0.0: w.asked.append((h, tuple(turns))) or [row(t) for t in turns if NW.counted(lambda: t in clear)])
    return w


def test_off_the_turns_are_asked_as_before(monkeypatch):
    monkeypatch.delenv(FL.ENV_STRAIGHT, raising=False)
    assert T == (0.0, 20.0, -20.0) and FL.stages(T) == [T]


def test_nearer_ones_before_20_deg(monkeypatch):
    monkeypatch.setenv(FL.ENV_STRAIGHT, "1")
    assert FL.stages(T) == [(0.0,), (7.0, -7.0, 14.0, -14.0), (20.0, -20.0)]
    b = MI.across([0, 0, 0], [1, 0.0, 0])                                                                     # lies along x: 90 and -90 are both straight
    assert FL.stages(b)[0] == (90.0, -90.0) and all(abs(t) <= 91 for g in FL.stages(b) for t in g) and FL.stages(()) == [()]
    for y in range(0, 180, 7):                                                                               # each turn of before is asked still, once
        import math
        a = MI.across([0, 0, 0], [math.cos(math.radians(y)), math.sin(math.radians(y)), 0])
        g = [t for s in FL.stages(a) for t in s]
        assert set(a) <= set(g) and len(g) == len(set(g))


@pytest.mark.parametrize("on, clear, yaw, stages", [("1", (0, 7, 20), 0, 1), ("1", (7, 20), 7, 2), ("1", (20,), 20, 3), ("0", (7, 20), 20, 1)])
def test_the_one_nearest_to_straight_is_named(monkeypatch, on, clear, yaw, stages):
    monkeypatch.setenv(FL.ENV_STRAIGHT, on)
    w = lab(monkeypatch, clear)
    x = w.reading()["upright"]["hands"]["left"]
    assert x["way"].startswith(f"yaw_deg {yaw},") and len({t for h, t in w.asked if h == "left"}) == stages


def test_a_nearer_one_that_cannot_have_it_upright_gives_way(monkeypatch):
    monkeypatch.setenv(FL.ENV_STRAIGHT, "1")
    w = lab(monkeypatch, (0, 14))
    monkeypatch.setattr(MI, "rights", lambda sess, h, rows, *a: None if rows[0][0] == 0 else {"from_m": 0.05, "way": rows[0], "tall_m": 0.11})
    assert w.reading()["upright"]["hands"]["left"]["way"].startswith("yaw_deg 14,")
    w = lab(monkeypatch, (0,))
    monkeypatch.setattr(MI, "rights", lambda *a: None)
    x = w.reading()["upright"]["hands"]["left"]
    assert x["way"].startswith("yaw_deg 0,") and x["from_mm"] is None and "clear at no height" in FL.words({"where": "at its place", "tall_mm": 110, "hands": {"left": x}})


def test_when_the_looks_are_used_up_nothing_is_said_of_what_was_not_asked(monkeypatch):
    monkeypatch.setenv(FL.ENV_STRAIGHT, "1")
    monkeypatch.setenv(FL.ENV_FEW, "3")
    w = lab(monkeypatch, ())
    d = w.reading()
    assert not (d.get("upright") or {}).get("hands") and "not clear" not in _now.text(d) and "neither hand" not in _now.text(d)
    monkeypatch.setenv(FL.ENV_FEW, "0")
    assert "neither hand is clear" in _now.text(lab(monkeypatch, ()).reading())                             # all asked: said
    monkeypatch.setenv(FL.ENV_FEW, "7")
    assert "neither hand is clear" in _now.text(lab(monkeypatch, ()).reading())                             # 7 turns, 7 times no: all asked
    monkeypatch.setenv(FL.ENV_FEW, "4")                                                                       # a grip was found, the height not asked through: the grip alone
    w = lab(monkeypatch, (0,))
    monkeypatch.setattr(MI, "rights", lambda *a: [NW.counted(lambda: False) for _ in range(9)] and None)
    s = _now.text(w.reading())
    assert "the left hand with its grip point at" in s and "no height" not in s and "turned upright" not in s


def test_a_neck_not_asked_through_is_not_called_not_clear_either(monkeypatch):
    monkeypatch.setenv(FL.ENV_STRAIGHT, "0")
    w = lab(monkeypatch, ())
    monkeypatch.setattr(FL, "narrow", lambda sess, it: (0.8, 0.03))
    n = {"i": 0}

    def ways(sess, h, mid, wide, skip, turns=None, under=0.0):                                                  # at the neck 9 grips are asked, at the middle 2: all no
        n["i"] += 1
        return [r for r in [NW.counted(lambda: False) for _ in range(9 if wide == 0.03 else 2)] if r]
    monkeypatch.setattr(MI, "ways", ways)
    monkeypatch.setenv(FL.ENV_FEW, "4")
    assert "neither hand" not in _now.text(w.reading()) and n["i"] == 4
    monkeypatch.setenv(FL.ENV_FEW, "20")
    w.sess.reward_mem.clear()
    w.sess.reward_mem[("now0", "t1")] = [0.5, 0.2, 0.9]
    assert "neither hand is clear" in _now.text(w.reading())


def test_the_height_at_which_the_digits_meet_is_asked_when_the_looks_are_used_up(monkeypatch):
    """a pose taken after the last look kept its lowest clear height, 8 mm under the axis, without a word"""
    from types import SimpleNamespace as NSP

    from rua.skills import _facts as F
    asked = []
    monkeypatch.setattr(FL, "height", lambda sess, h, r, z, wide, inner=False: z + 0.002)
    monkeypatch.setattr(F, "closing", lambda sess: NSP(of_hand=lambda p, h: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.0, 0.0, 0.0]})
    monkeypatch.setattr(NW, "body_on", lambda: True)
    monkeypatch.setattr(MI, "way_there", lambda *a: True)
    ad = NSP(openings=lambda bs, h, at: {"nip": [0.046]}, stands_so=lambda *a: asked.append(1) or {"room": True}, open_words=lambda k, v: f"{k} open", TRIED_MM={"nip": [22, 46]})
    with NW.noes(1) as f:
        NW.counted(lambda: False)                                                                               # the only look is used up
        x = FL.take(NSP(ad=ad, bs="bs"), "left", [(0.0, (0.0, 0.0, 0.0), "nip", 0.892, [0.046])], [0.7, 0.0, 0.9], 30.0, 0.023)
    assert x["at"][2] == 0.902 and "slips" not in x and asked and not f.cut


def test_the_count(monkeypatch):
    assert NW.counted(lambda: True) and not NW.counted(lambda: False)                                        # outside of noes(): asked, nothing counted
    with NW.noes(2) as f:
        got = [NW.counted(lambda v=v: v) for v in (True, False, True, False, True, True)]
    assert got == [True, False, True, False, False, False] and f.cut and f.asked == 4 and not NW._FEW
    with NW.noes(0) as f:
        assert not any(NW.counted(lambda: False) for _ in range(99)) and not f.cut
    with pytest.raises(ValueError), NW.noes(1):
        raise ValueError
    assert not NW._FEW


def test_the_other_ways_keep_their_name():
    assert "ways" in NW.few.__code__.co_varnames                                                              # few() of this file is the choice of the ways that are named
