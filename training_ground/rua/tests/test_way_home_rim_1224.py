"""HOST2_WAY_CLEAR=2 (an earlier check for a find): a pipette let out with its end on or just over a rim: the way home begins straight up, as from inside the vessel."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _now as NW, _tool_words as TW
from rua.tests.test_tip_hand_at_1223 import case, frames, sess, tool  # noqa: F401 (frames: the fixture)


def still(monkeypatch, value, up, off=0.0, verb="pipette", what="back"):
    monkeypatch.setenv("HOST2_WAY_OUT", "1")
    monkeypatch.setenv("HOST2_WAY_CLEAR", value)
    d, n = case(what=what, done=1)
    n.pop("over")
    t = tool()
    t.phase, t.verb = (lambda k, w: NS(holder=NS(cid="nmr_tube_4"), mouth={"up_mm": up, "off_mm": off})), verb
    n["in"] = None
    NW.tip_more(sess([0.40, -0.10, 1.30]), t, "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    return n.get("still"), NW._t_still(d, n)


def test_on_the_rim_straight_up_is_told_first(monkeypatch):
    k, w = still(monkeypatch, "2", 0.0)
    assert k["hand_at"] == [0.4, -0.1, 1.31] and w.startswith("; the tip's end is 0 mm above the rim of nmr_tube_4; it is 10 mm above that rim, straight up, with the right hand at [0.400, -0.100, 1.310]")
    k, w = still(monkeypatch, "2", 4.0)
    assert k["hand_at"][2] == pytest.approx(1.306) and "is 4 mm above the rim" in w


@pytest.mark.parametrize("a", [dict(value="1", up=0.0), dict(value="2", up=10.0), dict(value="2", up=0.0, off=4.0), dict(value="2", up=0.0, verb="scrape"), dict(value="2", up=0.0, what="release")])
def test_else_as_before(monkeypatch, a):
    assert still(monkeypatch, **a) == (None, "")


def test_inside_it_the_words_are_as_before(monkeypatch):
    one, two = still(monkeypatch, "1", -8.0), still(monkeypatch, "2", -8.0)
    assert one == two and "is still in nmr_tube_4, 8 mm below its rim" in one[1]


@pytest.mark.parametrize("value, z", [("1", 1.34), ("2", 1.37)])
def test_the_place_past_a_thing_is_asked_to_its_own_end(monkeypatch, value, z):
    """12-24 22:22, ester 210: the way past the hot plate ends 10 mm beside its corner; the rays end 50 mm short of a place."""
    import numpy as np

    monkeypatch.setenv("HOST2_WAY_OUT", "1")
    monkeypatch.setenv("HOST2_WAY_CLEAR", value)
    a, to, off = np.array([0.0, 0.0, 1.33]), np.array([0.30, 0.0, 1.33]), np.array([0.0, 0.0, 0.327])

    def between(s, name, p, q, off, up, skip=(), only=None):                             # a low thing at 0.10 to 0.12, its corner at 0.15 to 0.17 is 30 mm higher
        m, d = float(np.linalg.norm(q - p)), (q - p) / float(np.linalg.norm(q - p))
        seen = lambda x0, x1: any(x0 <= (p + d * u)[0] <= x1 for u in np.arange(TW.ENDS_M, m - TW.ENDS_M, 0.003))      # noqa: E731
        hit = [x0 for x0, x1, top in ((0.10, 0.12, 1.0), (0.15, 0.17, 1.03)) if p[2] - 0.327 - 0.012 + up < top and seen(x0, x1)]
        return ("ika_plate", abs(min(hit) - p[0]) / m) if hit else None
    monkeypatch.setattr(TW, "between", between)
    monkeypatch.setattr(TW, "no_room", lambda *a, **k: "")
    r = TW.past_it(NS(bs=NS(_finder=NS(goal_only=False))), {"g": [0.0, 0.0, 1.33], "tip": [0.0, 0.0, 1.003]}, "tool", a, to, (), 1.33)
    assert r["thing"] == "ika_plate" and r["z"] == pytest.approx(z), r
