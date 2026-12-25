"""HOST2_GRIP_APART (rua/skills/_apart_grip.py): how much higher the finger presses than the thumb.  No simulator."""
from types import SimpleNamespace as NS

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _apart_grip as A, _facts as F

TUBE = dict(base=[0.6, -0.3, 0.903], top=[0.6, -0.3, 1.007], r=0.0148, cap=None, tilt=0.0, held=False)


def sess(monkeypatch, cls="pick", closing=C):
    monkeypatch.setattr(F, "closing", lambda _s: closing)
    return NS(step={"verb_class": cls})


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv(A.ENV, raising=False)
    s = sess(monkeypatch)
    assert A.behind(s, "qtube50_1", dict(TUBE), "as it was") == "as it was" and A.behind(s, "x", dict(TUBE), None) is None


@pytest.mark.parametrize("shape, pitch, wide, recorded, tol", [      # medians of recorded closings (run3, run4)
    ("tip", 0, 30, 35, 8), ("nip", 0, 30, 22, 4), ("nip", 15, 30, 6, 3), ("nip", 0, 17, 16, 4), ("nip", 15, 17, 3, 3), ("tip", 15, 17, 1, 4), ("tip", 0, 23, 36, 9), ("tip", 0, 5, 22, 4), ("tip", 15, 5, -1, 3)])
def test_geometry_meets_the_records(shape, pitch, wide, recorded, tol):
    assert abs(A.apart(C, shape, C.up_in_hand(pitch, 0.0), wide) - recorded) <= tol


def test_the_slope():
    assert [A.slope(C, s, C.up_in_hand(p, r), w) for s, p, r, w in (("tip", 0.0, 0.0, 5.0), ("tip", 0.0, 90.0, 5.0), ("tip", 15.0, 0.0, 30.0), ("nip", 0.0, 90.0, 5.0))] == [78, -13, 15, None]      # (nip from the side: its thumb misses 5 mm)


def test_the_sentence(monkeypatch):
    monkeypatch.setenv(A.ENV, "1")
    t = A.behind(sess(monkeypatch), "qtube50_1", dict(TUBE), "- palm down: nip 0.950 (slope 38).")
    assert t == "- palm down: nip 0.950 (slope 38). slope: how many deg off level the line from the thumb's touch to the finger's is (minus: the finger lower)."      # no way of the hand, no counts
    assert A.behind(sess(monkeypatch), "x", dict(TUBE), "- low.") == "- low." and A.behind(sess(monkeypatch), "x", dict(TUBE), None) is None
    assert A.behind(sess(monkeypatch, "place"), "x", dict(TUBE), "nip 0.952 (slope 42), tip 1.0 (slope -8).") == "nip 0.952, tip 1.0."


def test_of_which_things(monkeypatch):
    zz, pr = [(0.950, "nip"), (0.941, "tip")], [0.0, 0.0]
    monkeypatch.setenv(A.ENV, "0")
    assert A.say(C, dict(TUBE), zz, pr, 29.6) is None
    monkeypatch.setenv(A.ENV, "1")
    assert A.say(C, dict(TUBE), zz, pr, 29.6) == "nip 0.950 (slope 39), tip 0.941 (slope 55)"
    for d, w in ((dict(TUBE, held=True), 29.6), (dict(TUBE, tilt=80.0), 29.6), (dict(TUBE, r=0.0225, top=[0.6, -0.3, 0.939]), 45.0), (dict(TUBE), 80.0)):      # held; lies; a crucible (45 wide, 36 tall); too wide
        assert A.say(C, d, zz, pr, w) is None
    assert A.say(NS(), dict(TUBE), zz, pr, 29.6) is None                                     # a body whose closing is not worked out


def test_a_fault_does_not_end_the_opening(monkeypatch, capsys):
    monkeypatch.setenv(A.ENV, "1")
    assert A.say(NS(meets=lambda *a: 1 / 0, up_in_hand=C.up_in_hand), dict(TUBE), [(1.0, "nip")], [0.0, 0.0], 29.6) is None and "apart_grip" in capsys.readouterr().out


def test_the_lists_themselves(monkeypatch):
    """A thing on a surface, and a tube in a clamp or rack: the slope stands behind each height; without the slopes the line is as it was."""
    import re

    from rua.tests.test_thin_fact_1223 import rack

    low = lambda h, k, w, part: 1.03      # noqa: E731
    for k in ("HOST2_LOW_RANGE", "HOST2_ALONG_FACT", "HOST2_RACK_YAW", "HOST2_GRIP_BAND"):
        monkeypatch.delenv(k, raising=False)
    for kw in (dict(part="1"), dict(part="0"), dict(on="0")):
        monkeypatch.setenv(A.ENV, "0")
        was = rack(monkeypatch, low, **kw)
        monkeypatch.setenv(A.ENV, "1")
        s = rack(monkeypatch, low, **kw)
        assert "slope" not in was and re.search(r"palm left or right: nip 1.030, tip 1.030 \(slope -?\d+\)", s), s      # (nip from the side: its thumb misses the tube, no number)
        assert re.sub(r" \(slope -?\d+\)", "", s) == was
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda _s: C)
    monkeypatch.setattr(F, "ring_top", lambda _s, d: 0.90)
    monkeypatch.setattr(F, "holder_top", lambda *a: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    for k in ("HOST2_TOP_WAYS", "HOST2_PICK_TURN_NEAR", "HOST2_LOW_AS_NOW"):
        monkeypatch.delenv(k, raising=False)
    s0, d = NS(step={"verb_class": "pick"}), dict(TUBE, n="qtube50_1")
    s = F.low_line(s0, "qtube50_1", d)
    assert "(slope 5" in s and s.count("slope: how many") == 1
    monkeypatch.setenv(A.ENV, "0")
    assert re.sub(r" \(slope -?\d+\)", "", s).startswith(F.low_line(s0, "qtube50_1", d))


def test_one_line_with_the_band(monkeypatch):
    """the numbers stand in a list (and in the joined one); behind it only what they mean and the counts."""
    from rua.skills import _band as B, _low_now as LN

    s, d = sess(monkeypatch), dict(TUBE, h=0.104, n="qtube50_1")
    monkeypatch.setattr(F, "at", lambda _s, p: [float(x) for x in p])
    for k in ("HOST2_LOW_RANGE", "HOST2_LOW_AS_NOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(B.ENV, "1")
    monkeypatch.setenv(A.ENV, "0")
    alone = B.behind(s, "qtube50_1", d, "- low.")
    assert "slope" not in alone
    monkeypatch.setenv(A.ENV, "1")
    both = A.behind(s, "qtube50_1", d, B.behind(s, "qtube50_1", d, "- low."))
    assert "palm down: nip 0.987 (slope 39)" in both and both.count("slope: how many deg off level") == 1
    assert len(both) - len(alone) < 400
    import re
    assert re.sub(r" \(slope -?\d+\)", "", both).startswith(alone)                            # a words themselves are as they were
    monkeypatch.setenv("HOST2_LOW_RANGE", "1")
    assert LN.span(s, C, d, [(0.960, "nip"), (0.930, "power")], "pitch 15") == "nip 0.960 to 0.999 (slope 12), power from 0.930"
    monkeypatch.setenv(A.ENV, "0")
    assert LN.span(s, C, d, [(0.960, "nip"), (0.930, "power")], "pitch 15") == "nip 0.960 to 0.999, power from 0.930"


def test_the_line_of_every_turn(monkeypatch):
    from rua.skills import _band as B

    q = ([0.6, -0.3, 0.903], [0.6, -0.3, 1.007], 30.0, 0.0, "right", [0.6, -0.3, 0.98], [1.0, 0.0], tuple(C.up_in_hand(15.0, 0.0)), ["nip"])
    monkeypatch.setenv(A.ENV, "0")
    off = B.measured(C, *q)
    assert "slope" not in off and "slope" not in B.text(dict(band=dict(off, whose="its")))
    monkeypatch.setenv(A.ENV, "1")
    t = B.text(dict(band=dict(B.measured(C, *q), whose="its")))
    assert "nip at z 0.99" in t and "or lower (now 0.980; slope there: nip 11)" in t
