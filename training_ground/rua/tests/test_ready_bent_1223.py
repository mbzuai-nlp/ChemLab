"""HOST2_READY_BENT: the G1-D's ready pose takes a place with a bent elbow first; an item stays at its full height; nothing bent = as before."""
from __future__ import annotations

import types

import numpy as np
import pytest

from rua.host2 import bodies as BD

G1D = next(c for c in vars(BD).values() if isinstance(c, type) and c.__name__.startswith("G1"))
LO, HI = -1.047, 2.094


def first(monkeypatch, bend, on="1", held=None, lift=0.0, blocked=()):
    """The ready pose of the left arm on a stand-in whose elbow at (x, z) is bend(x, z) degrees from its end -> (height told, x, z) of the pose it ends with."""
    monkeypatch.setenv("HOST2_READY_BENT", on)
    names = [f"{s}_{j}" for s in BD.SIDES for j in ("a_joint", "elbow_joint")]
    J, tried = {n: i for i, n in enumerate(names)}, {}
    ses = types.SimpleNamespace(J=J, names=names, q=np.zeros(4), tgt=np.zeros(4), lo=np.array([-3, LO] * 2), hi=np.array([3, HI] * 2), RA=np.eye(3), oA=np.zeros(3),
                                palm={s: s for s in BD.SIDES}, arm={s: [f"{s}_a_joint", f"{s}_elbow_joint"] for s in BD.SIDES}, grasp_local=np.zeros(3), f_mat=None, f_obj=None, shape={})
    ses.holding = lambda s: held if s == "left" else None
    ses.gripped = ses.holding
    ses.link_pose = lambda link: (np.eye(3), np.zeros(3))
    ses.to_action = lambda p: p
    ses.hand_pose = lambda s: (np.array([0.2, 0.24, 1.0]), np.eye(3))
    ses._model_pose = lambda now, s, l: (np.zeros(3), np.eye(3), None, None)
    ses._goal_rotation = lambda s, a, R: np.eye(3)
    ses._seeds = lambda s: []

    def ik(tasks, joints, now, seeds=()):
        t = tasks[0]
        if t.side == "right":
            return False, {}, 1.0, 1.0
        key = len(tried) + 1.0
        tried[key] = (round(float(t.p1[0]), 2), round(float(t.p1[2]), 2))
        return True, {"left_a_joint": key, "left_elbow_joint": LO + np.radians(bend(*tried[key]))}, 0.0, 0.0
    ses._ik_model = ik
    ses.robot = types.SimpleNamespace(write_joint_state_to_sim_index=lambda position, velocity: setattr(ses, "q", position[0].numpy()))
    ses._step = lambda n: None
    ses._outside = lambda *a: np.zeros(3)
    at = lambda: tried.get(round(float(ses.q[0]), 0))
    ses._world_pairs = lambda held: [{"link": "left_palm", "other": "/r/box", "force_n": 5.0, "depth_mm": 1.0}] if at() in blocked else []
    ad = types.SimpleNamespace(**{k: getattr(G1D, k) for k in dir(G1D) if k.startswith("READY_") or k.endswith("_STEPS")}, S=types.SimpleNamespace(
        shape_joint_q=lambda *a: {}, CARRY_X_TRY_M=(0.2,), CARRY_Y_M=0.24, HOLD_SUPPORT_N=1.0), SM=types.SimpleNamespace(_Task=lambda side, l, p0, R0, p1, R1: types.SimpleNamespace(side=side, p1=p1)))
    out = G1D.ready_pose(ad, ses, lambda *a: [], lambda n: (0, 0, G1D.READY_ITEM_LOW_M - lift), lambda: None)
    return (out["hands"]["left"], *(at() or (None, None)))


straight_up_high = lambda x, z: 14.0 if x > 0.25 else 3.0 if z > 1.02 else 20.0


def test_as_before_when_off(monkeypatch):
    assert first(monkeypatch, straight_up_high, on="0") == (1.15, 0.22, 1.15)


def test_the_place_with_a_bent_elbow_at_the_same_height(monkeypatch):
    assert first(monkeypatch, straight_up_high) == (1.15, 0.28, 1.15)


def test_the_next_lower_one_when_something_is_in_the_way(monkeypatch):
    assert first(monkeypatch, straight_up_high, blocked={(0.28, 1.15), (0.28, 1.10), (0.28, 1.05)})[1:] == (0.22, 1.0)


def test_nothing_bent_is_as_before(monkeypatch):
    assert first(monkeypatch, lambda x, z: 3.0) == (1.15, 0.22, 1.15)


@pytest.mark.parametrize("bend,want", [(lambda x, z: 14.0 if x > 0.25 else 3.0, (1.1, 0.28)), (lambda x, z: 3.0 if z > 1.06 else 20.0, (1.1, 0.22))])
def test_a_held_item_stays_at_its_full_height(monkeypatch, bend, want):
    h, x, _z = first(monkeypatch, bend, held="flask", lift=0.10)
    assert (h, x) == want
