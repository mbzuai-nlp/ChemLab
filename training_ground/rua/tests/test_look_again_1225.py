"""HOST2_LOOK_AGAIN: the way finder's search once more, from other samples, where a held thing's goal has room and no way there was found.  No simulator."""
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from rua.bodies._twohand import around as AR

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("v, n", [(None, 0), ("0", 0), ("2", 2), ("9", 4), ("x", 0), ("-1", 0)])
def test_value(monkeypatch, v, n):
    monkeypatch.delenv("HOST2_LOOK_AGAIN", raising=False)
    if v is not None:
        monkeypatch.setenv("HOST2_LOOK_AGAIN", v)
    assert AR.look_again() == n


def test_the_first_search_is_as_before():
    """the first search keeps its samples: what was found before is found in the same way"""
    assert inspect.signature(AR.Finder._search).parameters["seed"].default == 0
    s = inspect.getsource(AR.Finder._search)
    assert "default_rng(seed)" in s and "default_rng(0)" not in s


def test_host_up_and_note():
    import json

    assert re.search(r"HOST2_LOOK_AGAIN=\$\{HOST2_LOOK_AGAIN:-\d\}", (ROOT / "rua/rl_lab/host_up.sh").read_text())


def _carried(monkeypatch, wins=(1,), short=False, inside=False):
    """a bottle in the hand, a board in its way; the search itself is replaced: from the samples `wins` it finds the way it really finds, from others none -> (Finder, go's arguments, the samples asked)"""
    T = pytest.importorskip("rua.tests.test_around_1222")
    low = T.box("/r/board", -1, (0.62, 0.25, 0.82), (0.60, 0.02, 0.20))
    F = T.finder([T.BENCH, low, T.rod("/r/bottle/glass", 0, (0.40, 0.38, 0.93), 0.02, 0.20)], ["/r/bottle"])
    q = T.with_hand_at(F, "left", T.A)
    mv = T.mover(F, q, F.b["arms"]["left"])
    p, R = mv.at(mv.fk(np.array([[q[n] for n in F.b["arms"]["left"]]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    real, asked = F._search, []

    def search(mv, sc, joints, X, goals, Ds, held, lever, info, *a, seed=0):
        asked.append(seed)
        if seed in wins:
            return real(mv, sc, joints, X, goals, Ds, held, lever, info, *a)
        if inside:
            info["goal_inside"] = {"part": "left_hand_palm_link", "thing": "board", "depth_mm": 30}
        if short:
            info["way"] = "part of it"
            return X[:2], {}
        info["way"] = "none found"
        return None, {}
    monkeypatch.setattr(F, "_search", search)
    return T, F, q, dict(held={"left": ["/r/bottle"]}, palm_w={"left": (R[0], p[0])}), asked


def _went(w):
    return w is not None and w.Q is not None and not w.goals and "way" not in w.info


@pytest.mark.parametrize("short", [False, True])
def test_a_way_from_other_samples_is_taken(monkeypatch, short):
    T, F, q, kw, asked = _carried(monkeypatch, wins=(0,))
    monkeypatch.setenv("HOST2_LOOK_AGAIN", "2")
    w, *_ = T.go(F, q, "left", T.B, **kw)
    if not _went(w):
        pytest.skip("this made-up room has no way for the bottle")
    assert asked == [0]                                       # found at once: nothing is looked for again
    for on, wins, ends, seeds in (("0", (1,), False, [0]), ("2", (1,), True, [0, 1]), ("2", (2,), True, [0, 1, 2]), ("2", (), False, [0, 1, 2])):
        T, F, q, kw, asked = _carried(monkeypatch, wins=wins, short=short)
        monkeypatch.setenv("HOST2_LOOK_AGAIN", on)
        w, *_ = T.go(F, q, "left", T.B, **kw)
        assert asked == seeds and _went(w) is ends, (on, wins, asked, w and w.info)


def test_not_for_an_empty_hand_nor_a_goal_without_room(monkeypatch):
    monkeypatch.setenv("HOST2_LOOK_AGAIN", "2")
    T, F, q, kw, asked = _carried(monkeypatch, wins=(), inside=True)
    T.go(F, q, "left", T.B, **kw)
    assert asked == [0]
    T, F, q, kw, asked = _carried(monkeypatch, wins=())
    T.go(F, q, "left", T.B)
    assert set(asked) <= {0}
