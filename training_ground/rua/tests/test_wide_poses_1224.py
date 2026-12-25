"""HOST2_WIDE_POSES (rua/bodies/_twohand/around.py _poses): where no arm posture with the hand at its goal is clear, they are looked for once more over the trunk's whole range."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.bodies.unitree_g1d_dex3 import around as G1, kin as KM, spec as S


def finder(near, wide, body=None):
    f, seen = object.__new__(AR.Finder), []
    f.b = {"torso_wide": ((("a", "b"), (0.0, 0.2)), (("c",), (-1.0, 0.0, 1.0)))} if body is None else body
    f._poses_of = lambda J, G, w=False: seen.append(w) or (wide if w else near)
    return f, seen


J = lambda **k: NS(**{**dict(fixed=False, keep=False, arm=np.array([False, False, False, True]), tim={}, G=None, at={"a": 0, "b": 1, "c": 2, "d": 3}, x0=np.array([0.1, 0.1, 0.3, 0.7]),
                             mv=NS(lo=np.full(4, -0.5), hi=np.full(4, 0.5))), **k})
NO, YES = ("near", 0, 0, False), ("wide", 0, 0, True)


@pytest.mark.parametrize("val", [None, "0"])
def test_off_is_the_one_look_of_before(monkeypatch, val):
    monkeypatch.delenv("HOST2_WIDE_POSES", raising=False) if val is None else monkeypatch.setenv("HOST2_WIDE_POSES", val)
    f, seen = finder(NO, YES)
    assert f._poses(J(), None) is NO and seen == [False]


def test_the_wide_look_only_where_the_near_one_found_nothing_clear(monkeypatch):
    monkeypatch.setenv("HOST2_WIDE_POSES", "1")
    f, seen = finder(("near", 0, 0, True), YES)
    assert f._poses(J(), None)[0] == "near" and seen == [False]
    f, seen = finder(NO, YES)
    assert f._poses(J(), None) is YES and seen == [False, True]
    f, seen = finder(NO, ("wide", 0, 0, False))
    assert f._poses(J(), None) is NO                                              # nothing clear there either: the words of before


def test_not_when_the_trunk_must_stay(monkeypatch):
    monkeypatch.setenv("HOST2_WIDE_POSES", "1")
    for j, body in ((J(fixed=True), None), (J(keep=True), None), (J(arm=np.ones(4, bool)), None), (J(), {})):      # a press, the other hand held still, the arm alone, a body without a range
        f, seen = finder(NO, YES, body)
        assert f._poses(j, None) is NO and seen == [False]


def test_not_for_a_stand_in_of_the_goal(monkeypatch):
    monkeypatch.setenv("HOST2_WIDE_POSES", "1")
    f, seen = finder(NO, YES)
    assert f._poses(J(), ["a place 25 mm away"]) is NO and seen == [False]          # the hand itself does not fit at the goal: its answer stays, and costs what it cost


def test_the_range_moves_the_trunk_alone_and_stays_in_the_limits():
    f, _ = finder(NO, YES)
    T = np.array(f._wide(J()))
    assert T.shape == (6, 4) and (T[:, 3] == 0.5).all() and (T[:, 0] == T[:, 1]).all() and sorted(set(T[:, 2])) == [-0.5, 0.0, 0.5]


def test_the_first_bodys_range_lies_inside_its_joints():
    b = G1.body_of(KM.Kin(), KM.ROOT)
    n = 1
    for js, v in b["torso_wide"]:
        n *= len(v)
        for j in js:
            assert j in b["torso"] and b["limits"][j][0] <= min(v) and max(v) <= b["limits"][j][1] + 1e-9
    assert n == 225 and {j for js, _v in b["torso_wide"] for j in js} == set(b["torso"]) and S.WAIST_YAW_JOINT in b["torso"]
