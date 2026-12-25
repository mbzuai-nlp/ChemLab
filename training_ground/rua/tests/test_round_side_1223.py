"""HOST2_ROUND_SIDE (a thin tube's collision model is round, not eight flat strips) and HOST2_LOST_SEEN (the word a call returns names what slipped out of a hand)."""
import math

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.host2.room import round_sides as RS


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv("HOST2_ROUND_SIDE", raising=False)
    assert RS.mode() == 0 and RS.install(None, {"round_ends": ["nmr_tube_*"], "items": {"nmr_tube_1": {}}}) == {}
    monkeypatch.setenv("HOST2_ROUND_SIDE", "1")
    assert RS.mode() == 1 and RS.install(None, {"items": {"x": {}}}) == {} and RS.install(None, None) == {}


@pytest.mark.parametrize("n, off_mm", [(8, 0.19), (RS.STRIPS, 0.022)])
def test_the_ring_is_round(n, off_mm):
    """How far a flat of the ring stands inside the circle of a 5 mm tube: 0.19 mm with the build's eight strips, 0.02 with 24."""
    P = np.array(RS.strip(3, n, 1.9e-3, 2.5e-3, 0.156, 0.170))
    assert P.shape == (8, 3) and np.allclose(np.hypot(P[:, 0], P[:, 1]), np.tile([1.9e-3] * 2 + [2.5e-3] * 2, 2)) and set(P[:, 2]) == {0.156, 0.170}
    mid = 0.5 * (P[2] + P[3])
    assert 1e3 * (2.5e-3 - math.hypot(mid[0], mid[1])) == pytest.approx(off_mm, abs=0.01)


def test_the_strips_meet_and_the_faces_close():
    a, b = (np.array(RS.strip(i, RS.STRIPS, 1.9e-3, 2.5e-3, 0.0, 1.0)) for i in (0, 1))
    assert np.allclose(a[[1, 3]], b[[0, 2]])                                               # no gap between neighbours
    edges = {}
    for f in RS.FACES:
        for i, j in zip(f, f[1:] + f[:1]):
            edges[(i, j)] = edges.get((i, j), 0) + 1
    assert all(v == 1 and edges.get((j, i)) == 1 for (i, j), v in edges.items())            # a closed box, every face turned the same way


def test_only_its_side_is_taken():
    spans = [("wall", 0.002, 0.170), ("rim", 0.170, 0.178), ("foot", 0.0, 0.002)]
    assert RS.tall(spans, 0.178) == ["wall"]


def out(**kw):
    return SS.Outcome({"control": "move", "status": "reached", "message": "reached: 0.1 mm / 0.0 deg from the goal", **kw})


def test_the_returned_word(monkeypatch):
    monkeypatch.delenv("HOST2_LOST_SEEN", raising=False)
    gone = out(left_hand={"right": "nmr_tube_2"})
    assert repr(gone) == "{'control': 'move', 'status': 'reached'}"
    monkeypatch.setenv("HOST2_LOST_SEEN", "1")
    assert repr(gone) == "{'control': 'move', 'status': 'reached', 'no_longer_held': 'nmr_tube_2'}"
    assert repr(out()) == "{'control': 'move', 'status': 'reached'}"
    assert "no_longer" not in repr(out(left_hand={"right": "nmr_tube_2"}, left_on={"nmr_tube_2": "in the clamp"}))      # set down: it stands somewhere
