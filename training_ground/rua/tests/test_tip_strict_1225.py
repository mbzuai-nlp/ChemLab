"""HOST2_TIP_LINE=3: the last 20 mm into a vial.  Model, ester 238: the plan turned the whole body, the head came near the hood's sash, and the way found round the sash led the tip through the vial's rim."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.tests import test_tip_line_1224 as L  # noqa: E402
from rua.tests.test_tip_line_1224 import _as_run6  # noqa: E402,F401

OVER, IN, INNER = (0.001, 0.0, 0.010), (0.0, 0.0, -0.009), 0.0045


def _met(monkeypatch, value, near):
    """The plan meets something with another part of the robot (near: it only comes near it), no line out of the mouth is found, and the way found round it comes 12 mm beside the middle through the glass."""
    monkeypatch.setenv("HOST2_TIP_LINE", value)
    monkeypatch.setattr(AR, "LEAVE_M", 0.001)
    was, n = AR.Finder._hits, []

    def hits(self, mv, sc, X, table, works, ask=None):
        hit, l, p, gives = was(self, mv, sc, X, table, works, ask)
        n.append(1)
        return (hit if near and len(n) % 2 else np.array([len(X) // 2])), l, p, gives

    def search(self, mv, sc, joints, X, goals, *a, **k):
        side, P, R = goals[0]
        y, ok = mv.solve(X[-1][None], [self.b["palms"][side]], [((P + [0.012, 0.0, 0.002])[None], R[None])], np.ones(X.shape[1]), iters=80)
        assert ok[0]
        return np.stack([X[0], y[0], X[-1]]), {}
    monkeypatch.setattr(AR.Finder, "_hits", hits)
    monkeypatch.setattr(AR.Finder, "_search", search)
    monkeypatch.setattr(AR.Finder, "_mouth_out", lambda self, *a: None)


@pytest.mark.parametrize("near", [True, False])
def test_the_fault_with_2_and_the_arm_alone_with_3(monkeypatch, near):
    _met(monkeypatch, "2", near)
    w, off = L._ask(INNER, OVER, IN)
    assert w is not None and off > INNER                     # through the glass
    monkeypatch.undo()
    _as(monkeypatch)
    _met(monkeypatch, "3", near)
    w, off = L._ask(INNER, OVER, IN)
    assert w.info["way"] == "straight, by the arm alone" and "went_around" not in w.info and off < INNER - L.TIP_R, (w.info, off)


def _as(monkeypatch):
    for k, v in (("HOST2_LAND_FROM_ABOVE", "1"), ("HOST2_FINE_LINES", "1"), ("HOST2_PIPETTE_BARE", "1"), ("HOST2_LINE_TRUE", "1"), ("HOST2_THIN_HELD", "2"), ("HOST2_HOLE_AXIS", "0")):
        monkeypatch.setenv(k, v)


def test_where_the_arm_alone_cannot_a_way_through_the_rim_is_never_run(monkeypatch):
    _met(monkeypatch, "3", False)
    monkeypatch.setattr(AR.Finder, "_arm_alone", lambda self, *a: None)
    ways, was = [], AR.Finder.way
    monkeypatch.setattr(AR.Finder, "way", lambda self, *a, **k: (ways.append(was(self, *a, **k)), ways[-1])[1])
    L._ask_way(INNER, OVER, IN)
    assert ways[0].Q is None and ways[0].info["way"] == "none found" and ways[0].info["in_the_way"]          # it says what is in the way, and stays


def test_out_of_a_mouth_no_way_is_refused(monkeypatch):
    """A tip that is in a vessel is never shut in: out of it the way goes as with 2, whatever it meets."""
    _met(monkeypatch, "3", False)
    monkeypatch.setattr(AR.Finder, "_arm_alone", lambda self, *a: None)
    w, _off = L._ask(INNER, IN, (0.020, 0.0, 0.012))
    assert w is not None and w.Q is not None


def test_and_a_plan_that_only_comes_near_something_goes_as_planned(monkeypatch):
    _met(monkeypatch, "3", True)
    monkeypatch.setattr(AR.Finder, "_arm_alone", lambda self, *a: None)
    w, off = L._ask(INNER, OVER, IN)
    assert w is None and off < INNER - L.TIP_R


@pytest.mark.parametrize("a,b", [(L.ASIDE, IN), (IN, L.ASIDE), (IN, (0.0, 0.0, 0.010)), (OVER, IN)])
def test_a_free_or_a_long_move_is_as_with_2(monkeypatch, a, b):
    got = []
    for v in ("2", "3"):
        monkeypatch.setenv("HOST2_TIP_LINE", v)
        w, off = L._ask(INNER, a, b)
        got.append((None if w is None else (w.info.get("way"), len(w.Q)), round(off, 5)))
    assert got[0] == got[1]


def test_the_arm_alone_meets_nothing_either(monkeypatch):
    """The arm's own straight way is looked at like any other: where a part of the arm sinks 4 mm into something half way it is not taken."""
    _met(monkeypatch, "3", False)
    was, pairs, got = AR.Finder._arm_alone, AR.Scene.pairs, []

    def sinks(self, X, *a, **k):
        D = np.array(pairs(self, X, *a, **k))
        D[len(D) // 2, np.nonzero(~self.is_held)[0][-1], ~self.own] = -0.004
        return D

    def alone(self, *a):
        got.append(was(self, *a))
        with monkeypatch.context() as m:
            m.setattr(AR.Scene, "pairs", sinks)
            got.append(was(self, *a))
        return None
    monkeypatch.setattr(AR.Finder, "_arm_alone", alone)
    L._ask_way(INNER, OVER, IN)
    assert got[0] is not None and got[1] is None
