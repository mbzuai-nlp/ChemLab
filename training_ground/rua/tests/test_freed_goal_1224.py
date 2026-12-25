"""HOST2_FREED_GOAL: an empty hand whose fingers something holds back is judged at the goal with the opening it was told."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import freed as FG  # noqa: E402
from rua.tests.test_around_1222 import A, B, BENCH, K, ROOT, box, finder, solve, swing, with_hand_at  # noqa: E402

NAMES = [n for n in (f"left_hand_{x}_joint" for x in ("index_0", "index_1", "middle_0", "middle_1")) if n in K.joints]


def _case(monkeypatch, v, now, order, rows=None, held=None):
    monkeypatch.setenv("HOST2_FREED_GOAL", v)
    F = finder(rows or [BENCH, box("/r/board", -1, (0.72, 0.12, 0.895), (0.60, 0.10, 0.11))])           # free under straight fingers, not under curled ones
    q = with_hand_at(F, "left", A)
    q.update({n: now for n in NAMES})
    J = F.b["arms"]["left"]
    x, g, R = solve(F, q, "left", B, J)
    asked = []

    def ask(q_, to_):
        asked.append(to_)
        return F.way(J, q_, swing(np.array([q[n] for n in J]), x), [("left", g, R)], ROOT, q_to=to_)
    to = {n: order for n in NAMES}
    w = ask(q, to)
    return w, FG.again(F.b, w, q, to, held or {"left": None, "right": None}, ask), asked


def test_curled_now_opening_goes(monkeypatch):
    w, w2, asked = _case(monkeypatch, "1", -1.2, 0.0)
    assert w is not None and "left_hand" in w.info["goal_inside"]["part"]
    assert (w2 is None or not w2.goals and not w2.info.get("goal_inside")) and asked[1] == {}


@pytest.mark.parametrize("v, now, order, held", [("0", -1.2, 0.0, None), ("1", 0.0, -1.2, None), ("1", -1.2, 0.0, {"left": "vial", "right": None})])
def test_else_the_first_word_stands(monkeypatch, v, now, order, held):
    w, w2, asked = _case(monkeypatch, v, now, order, held=held)
    assert w is not None and w.info.get("goal_inside") and w2 is w and len(asked) == 1


def test_a_goal_that_is_inside_when_open_too_stays_refused(monkeypatch):
    w, w2, asked = _case(monkeypatch, "1", -1.2, 0.0, rows=[BENCH, box("/r/board", -1, (0.62, 0.12, 0.89), (0.60, 0.10, 0.21))])
    assert w is not None and w2 is w and len(asked) == 2


def test_a_second_word_without_a_way_does_not_count(monkeypatch):
    """with neither goals nor goal_inside, but no way found either"""
    import types
    w, w2, _asked = _case(monkeypatch, "1", -1.2, 0.0)
    none = types.SimpleNamespace(Q=None, goals=[], info={"in_the_way": ["board"], "way": "none found"})
    F, to = finder([BENCH]), {n: 0.0 for n in NAMES}
    q = with_hand_at(F, "left", A)
    q.update({n: -1.2 for n in NAMES})
    assert FG.again(F.b, w, q, to, {"left": None, "right": None}, lambda q_, to_: none) is w
