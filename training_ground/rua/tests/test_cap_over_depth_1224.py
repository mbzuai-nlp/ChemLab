"""HOST2_CAP_OVER=1: "there is no place on the mouth for it" is not said of places a move goes to.

Played in slot 71 (run6's code): the cap of a 20 mL vial in the nip over its own vial: 0 of 24 turns of the hand were clear by 0 mm, 24 of 24 free by move()'s own look, which lets 4 mm of overlap pass."""
import types

import numpy as np
import pytest

HO = pytest.importorskip("rua.bodies.unitree_g1d_dex3.held_over")


def _asked(monkeypatch, clear_at):
    seen = []

    def held(ses, hand, row, paths, enough, most=999, gap=HO.GAP_M):
        seen.append(gap)
        ix = [i for i, mm in enumerate(clear_at) if 1e-3 * mm >= gap]
        return ix[:enough], len(ix)
    monkeypatch.setattr(HO, "_held", held)
    ses = types.SimpleNamespace(hand_pose=lambda hand: (np.zeros(3), np.eye(3)))
    return HO.look(ses, "right", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], (), level=True), seen


def test_a_clear_place_goes_first(monkeypatch):
    (got, of, room), seen = _asked(monkeypatch, [-3.0] * 5 + [0.0] + [-9.0] * 18)
    assert got[0][0] == HO.TURNS[5] and of == 24 and room == 1 and seen == [0.0]


def test_what_a_move_lets_pass_is_a_place(monkeypatch):
    (got, _of, room), seen = _asked(monkeypatch, [-3.0] * 24)
    assert got[0][0] == HO.TURNS[0] and room == 24 and seen == [0.0, -HO.MOVE_LETS_M]


def test_deeper_is_none(monkeypatch):
    (got, of, room), _seen = _asked(monkeypatch, [-6.0] * 24)
    assert got == [] and of == 24 and room == 0


def test_the_depth_is_the_moves_own():
    from rua.bodies.unitree_g1d_dex3 import around as A
    assert HO.MOVE_LETS_M == pytest.approx(getattr(A, "GOAL_DEEP_M", None) or __import__("rua.bodies._twohand.around", fromlist=["x"]).GOAL_DEEP_M)
