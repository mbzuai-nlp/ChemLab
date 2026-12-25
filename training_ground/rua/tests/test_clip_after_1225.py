"""HOST2_CLIP_AFTER (rua/skills/_hang_reach.py, _seat_reach.py, _let_go.py): the Ignite's tube clips: how far the hand can open there, and the clip's own numbers after the tube is let go."""
import re
import pytest

from rua.host2 import cell_fit as CF
from rua.skills import _hang_reach as HR, _let_go as LG
from rua.tests.test_hang_reach_1224 import TO, WORDS, said  # noqa: F401 - said: the fixture
from rua.tests.test_let_go_1223 import sess, thing
from rua.tests.test_doors6_1223 import ses  # noqa: F401
from rua.tests.test_seat_reach_1224 import lab  # noqa: F401
from rua.tests.test_top_ways_turned_1223 import vial  # noqa: F401
from types import SimpleNamespace as NS


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(HR.ENV, "1")
    monkeypatch.setenv(HR.AFTER, "1")


def test_let_go_the_numbers_stay(said, on, monkeypatch):  # noqa: F811
    monkeypatch.setattr(HR, "holds", lambda inner, n: False)
    s = said(held=None)
    assert "; the clip does not hold it now; the clip " + WORDS + "7.5 mm beside and 3 mm over that now" in s, s
    monkeypatch.setattr(HR, "holds", lambda inner, n: True)
    s = said(held=None)
    assert "; the clip holds it" in s and "takes hold" not in s
    monkeypatch.setattr(HR, "holds", lambda inner, n: None)                # the build does not say: the numbers alone
    s = said(held=None)
    assert WORDS in s and "not hold it now" not in s
    s = said()                                                             # in a hand: the line as it was
    assert WORDS in s and "holds it now" not in s and "the clip holds" not in s and "not hold it now" not in s


def test_off_as_before(said, monkeypatch):  # noqa: F811
    monkeypatch.setenv(HR.ENV, "1")
    monkeypatch.delenv(HR.AFTER, raising=False)
    assert "the clip" not in said(held=None)
    monkeypatch.delenv(HR.ENV, raising=False)
    monkeypatch.setenv(HR.AFTER, "1")
    assert not HR.after() and "the clip" not in said(held=None)


def test_elsewhere_as_before(said, on):  # noqa: F811
    assert "the clip" not in said(to={"instrument": "agilent_gc8890b", "slot": "vial"}, held=None)


def test_who_holds_it(monkeypatch):
    f = NS(slots=[{"iid": "other"}, {"iid": HR.IIDS[0]}], joints={"a": {"on": True, "slot": 1}, "b": {"on": False, "slot": 1}, "c": {"on": True, "slot": 0}})
    monkeypatch.setattr(CF, "holder_of", lambda inner: f)
    assert [HR.holds(None, n) for n in "abcd"] == [True, False, False, False]
    monkeypatch.setattr(CF, "holder_of", lambda inner: None)
    assert HR.holds(None, "a") is None


def test_a_clip_is_no_flat_place(on, monkeypatch, vial, ses):  # noqa: F811
    monkeypatch.setenv(LG.ENV, "1")
    s = sess(monkeypatch, ses, vial)
    clip = dict(tol_mm=[40.0, 25.0], reach={"what": "clip", "side": 5.0})
    d = thing(**clip)
    LG.add(s, d)
    assert "; with the right hand there its fingers have room up to tip open " in LG.text(d)
    d = thing(tol_mm=[40.0, 25.0])                                         # a pad of the same width: nothing, as before
    LG.add(s, d)
    assert LG.text(d) == ""
    monkeypatch.setenv(HR.AFTER, "0")
    d = thing(**clip)
    LG.add(s, d)
    assert LG.text(d) == ""


def test_what_the_hand_touches_now(vial, ses):  # noqa: F811
    """HOST2_LET_GO_TOUCH: a hand that leans on a thing beside the place as it holds the vial: from which opening on it is off the vial, and that the shape open meets something"""
    import numpy as np

    from rua.bodies.unitree_g1d_dex3 import closing as C, let_go as BL
    from rua.host2 import hand_words as HW

    R = np.asarray(HW.rot_ypr(20, 8, -1))
    g = np.asarray([0.393, 0.066, 1.352]) - R @ np.asarray(C.of_hand(C.grip_from_point("tip"), "right"))
    clear = BL.room(ses, "right", g, R, "tip", 0.013)
    for d in np.arange(0.0, 0.06, 0.002):                                  # forward until a finger stands in the sampler as it is
        at = g + R @ np.array([d, 0.0, 0.0])
        if BL.room(ses, "right", at, R, "tip", 0.013)["mm"] is None:
            break
    else:
        pytest.skip("the hand meets nothing on that line")
    r = BL.room(ses, "right", at, R, "tip", 0.013, touching=True)
    assert r["mm"] is None and r["touch"] and not r["open"]
    same = BL.room(ses, "right", g, R, "tip", 0.013, touching=True)        # it touches nothing: the same answer as before
    assert {k: v for k, v in same.items() if k not in ("off", "way")} == clear


@pytest.mark.parametrize("near", ([], ["/w/cytiva"]))
def test_what_is_met_before_it_is_off(monkeypatch, vial, ses, near):  # noqa: F811
    """a finger that meets something at an opening before the one at which the hand is off the thing is said, also where the hand touches something as it is"""
    from rua.bodies.unitree_g1d_dex3 import let_go as BL, spec as S

    wide = {}
    monkeypatch.setattr(BL.S, "shape_joint_q", lambda h, sh, t: {"mm": 177.0 if sh == "open" else round(1e3 * wide[t])})
    monkeypatch.setattr(BL.S, "aperture_to_t", lambda sh, m: wide.setdefault(m, m) and m)
    monkeypatch.setattr(BL, "_touched", lambda *a: (None, near))
    monkeypatch.setattr(BL, "bodies", lambda s, names: [7])
    for first, want in ((20, [20, "/w/syringe"]), (22, [22, "/w/syringe"]), (28, None)):
        def clear(s, h, q, x, R, own, only=None, w=None):
            return (q["mm"] > 21, None) if only == [7] else (q["mm"] < first, "/w/syringe")
        monkeypatch.setattr(BL, "_clear", clear)
        r = BL.room(ses, "right", [0, 0, 0], None, "tip", 0.017, touching=True)
        assert r["off"] == 22 and r["way"] == want and not r["open"], (first, r)
        assert "way" not in BL.room(ses, "right", [0, 0, 0], None, "tip", 0.017)


def opens(monkeypatch, ses, vial, r, on=True, **more):  # noqa: F811
    from rua.bodies.unitree_g1d_dex3 import let_go as BL

    monkeypatch.setenv(LG.ENV, "1")
    monkeypatch.setenv("HOST2_LET_GO_TOUCH", "1" if on else "0")
    s, asked = sess(monkeypatch, ses, vial), []
    monkeypatch.setattr(BL, "room", lambda *a, **k: asked.append(k) or r)
    d = dict(thing(), place={k: v for k, v in thing(side_mm=0.4, up_mm=1.0)["place"].items() if k not in ("hand_at", "hand_ypr")}, **more)
    LG.add(s, d)
    return LG.text(d), asked


def test_the_words_where_it_touches(monkeypatch, vial, ses):  # noqa: F811
    r = {"mm": None, "most": 51, "met": "/w/cytiva", "touch": ["/w/cytiva"], "off": 24, "open": False, "open_met": "/w/syringe_10ml_4"}
    t, asked = opens(monkeypatch, ses, vial, r)
    assert asked == [{"touching": True}] and t.startswith("; the right hand stands against cytiva there; from tip open 24 mm (value ") and t.endswith(
        " on it is off vial_2ml_1; in the shape open (177 mm) one of its fingers meets syringe_10ml_4"), t
    assert opens(monkeypatch, ses, vial, dict(r, mm=20, touch=None))[0].startswith("; from tip open 24 mm")      # room, but less than it takes to let go
    t = opens(monkeypatch, ses, vial, dict(r, mm=16, touch=None, way=[20, "/w/syringe_10ml_4"]))[0]                  # and a finger meets something before that
    assert " on it is off vial_2ml_1, but at tip open 20 mm (value " in t and ") already one of its fingers meets syringe_10ml_4; in the shape open (177 mm)" in t, t
    t = opens(monkeypatch, ses, vial, dict(r, way=[21, "/w/cytiva"]))[0]                                        # the thing it stands against already: no second meeting, how much nearer
    assert " on it is off vial_2ml_1 (at tip open 21 mm (value " in t and ") it is 1 mm nearer to cytiva than now); in the shape open" in t and "already" not in t, t
    assert opens(monkeypatch, ses, vial, dict(r, open=True))[0] == ""       # the shape open goes there: nothing to say
    assert opens(monkeypatch, ses, vial, dict(r, off=None))[0] == ""        # at no opening off it: nothing is known
    assert "has room up to" in opens(monkeypatch, ses, vial, {"mm": 40, "most": 51, "met": "/w/a", "open": False, "open_met": "/w/a", "off": 24})[0].replace("have", "has")
    assert "tip open 24 mm" in opens(monkeypatch, ses, vial, r, held=False)[0]      # in the hand, and the clip touches it too: the lab's held() says no
    t, asked = opens(monkeypatch, ses, vial, r, on=False, held=False)
    assert not asked and t == ""
    t, asked = opens(monkeypatch, ses, vial, dict(r), on=False)
    assert asked == [{}] and t == ""                                        # 0: as before


def test_own_line(monkeypatch, vial, ses):  # noqa: F811
    """HOST2_LET_GO_TOUCH=2: the same facts as a line of their own behind the [target] line, the openings as the calls that make them"""
    from rua.bodies.unitree_g1d_dex3 import let_go as BL
    from rua.host2 import step_session as SS

    def said(r, two="2", **more):
        monkeypatch.setenv(LG.ENV, "1")
        monkeypatch.setenv("HOST2_LET_GO_TOUCH", two)
        s = sess(monkeypatch, ses, vial)
        monkeypatch.setattr(BL, "room", lambda *a, **k: r)
        d = dict(thing(), place={k: v for k, v in thing(side_mm=0.4, up_mm=1.0)["place"].items() if k not in ("hand_at", "hand_ypr")}, **more)
        LG.add(s, d)
        return LG.text(d), LG.line(d)

    r = {"mm": None, "most": 51, "met": "/w/cytiva", "touch": ["/w/cytiva"], "off": 24, "open": False, "open_met": "/w/syringe_10ml_4"}
    t, l = said(r)
    assert t == "" and re.fullmatch(r"\n\[opening\] vial_2ml_1 is at its place, the right hand on it and against cytiva: from hand\('right', 'tip', -?[\d.]+\) \(24 mm\) on it is off vial_2ml_1; at "
                                    r"hand\('right', 'open'\) \(177 mm\) one of its fingers meets syringe_10ml_4", l), l
    assert "; at hand('right', 'tip', " in said(dict(r, mm=16, touch=None, way=[20, "/w/syringe_10ml_4"]))[1] and "(20 mm) already one of its fingers meets syringe_10ml_4; at hand('right', 'open')" in said(dict(r, mm=16, touch=None, way=[20, "/w/syringe_10ml_4"]))[1]
    assert "(21 mm) it is 1 mm nearer to cytiva than now; at hand('right', 'open')" in said(dict(r, way=[21, "/w/cytiva"]))[1]
    room = {"mm": 40, "most": 51, "met": "/w/a", "open": False, "open_met": "/w/a", "off": 24}
    t, l = said(room)
    assert t == "" and "its fingers have room up to hand('right', 'tip', " in l and "(40 mm); opened further, or at hand('right', 'open') (177 mm), one meets a" in l, l
    assert ", all the way; at hand('right', 'open') (177 mm) one meets a" in said(dict(room, mm=51))[1]
    for two in ("0", "1"):
        assert said(r, two)[1] == "" == said(room, two)[1] and "[opening]" not in said(r, two)[0]
    assert "stands against cytiva there" in said(r, "1")[0] and said(dict(r, open=True)) == ("", "") == said(dict(r, off=None))
    # still on its way: the words stay in the [target] line, which names that place
    monkeypatch.setenv("HOST2_LET_GO_TOUCH", "2")
    d = thing()
    LG.add(sess(monkeypatch, ses, vial), d)
    assert LG.line(d) == ""
    # the driver: behind the [target] line, dated with it, kept with it, and never an error for a reading without a place
    monkeypatch.setattr("rua.skills._now.text", lambda now: "vial_2ml_1: in the right hand")
    now = dict(thing(), place={"opens": dict(off="x", met="syringe_10ml_4", touch=None, way=None, line=1, calls=["hand('right', 'tip', -0.1) (24 mm)"], open_mm=177)})
    m = SS.target_line(now)
    assert m.startswith("[target] vial_2ml_1: in the right hand\n[opening] vial_2ml_1 is at its place, the right hand on it: from hand('right', 'tip', -0.1) (24 mm) on it is off vial_2ml_1; at")
    assert "\n[opening after turn 3] vial_2ml_1" in SS.dated("[robot calls]\n1. x\n" + m, 3) and "\n[target after turn 3] vial" in SS.dated("[robot calls]\n1. x\n" + m, 3)
    assert SS.target_line({"kind": "x"}) == "[target] vial_2ml_1: in the right hand" and LG.line(None) == "" == LG.line({"place": None})


def test_touch_is_asked_only_at_the_place(monkeypatch, vial, ses):  # noqa: F811
    from rua.bodies.unitree_g1d_dex3 import let_go as BL

    monkeypatch.setenv(LG.ENV, "1")
    monkeypatch.setenv("HOST2_LET_GO_TOUCH", "1")
    s, asked = sess(monkeypatch, ses, vial), []
    monkeypatch.setattr(BL, "room", lambda *a, **k: asked.append(k))
    LG.add(s, thing())                                                     # still on its way
    assert asked == [{}]
