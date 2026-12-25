"""HOST2_STILL_HAND: the hand that a move keeps stays where it is all along a planned way round something (both bodies' way finder)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_around_1222 as T  # noqa: E402

AR = T.AR


def start(F):
    """Both hands in front."""
    q = T.with_hand_at(F, "right", (0.42, -0.30, 1.10))
    J = F.b["arms"]["left"]
    x, _g, _R = T.solve(F, q, "left", (0.40, 0.25, 1.10), J)
    q.update(zip(J, x))
    return q


def moved(F, q, joints, W, side="left"):
    p, R = T.mover(F, q, joints).at(T.mover(F, q, joints).fk(W), *F.b["palms"][side])
    return 1e3 * float(np.linalg.norm(p - p[0], axis=1).max())


def ask(F, q):
    """The left hand from A to B past the wall, body and both arms moving; the right hand is kept."""
    joints = list(F.b["torso"]) + F.b["arms"]["left"] + F.b["arms"]["right"]
    g = np.asarray(T.B, float) - [0, 0, T.Z0]
    R, mv, x0 = T.palm_down("left"), T.mover(F, q, joints), np.array([q[n] for n in joints])
    keep = mv.at(mv.fk(x0[None]), *F.b["palms"]["right"])
    for turn in (0.25, -0.25, 0.15, -0.15):                  # the body turned, both hands solved
        s = x0.copy()
        s[joints.index(T.S.WAIST_YAW_JOINT)] = turn
        x1, ok = mv.solve(s[None], [F.b["palms"]["left"], F.b["palms"]["right"]], [(g[None], R[None]), keep], np.where(np.arange(len(joints)) < 4, 50.0, 1.0), iters=300)
        if ok[0]:
            break
    assert ok[0]
    return F.way(joints, q, T.swing(x0, x1[0], 8), [("left", g, R)], T.ROOT, limit_s=6.0, keep=True), joints


def test_the_kept_hand_stays_on_a_way_around(monkeypatch):
    got = {}
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_STILL_HAND", v)
        F = T.finder([T.BENCH, T.WALL])
        q = T.with_hand_at(F, "left", T.A)
        J = F.b["arms"]["right"]
        q.update(zip(J, T.solve(F, q, "right", (0.38, -0.30, 1.10), J)[0]))
        w, joints = ask(F, q)
        assert w is not None and w.Q is not None and w.info.get("went_around"), w and w.info
        got[v] = moved(F, q, w.joints, w.Q, "right")
        assert np.allclose(w.Q[0], [q[n] for n in w.joints]) and np.abs(np.diff(w.Q, axis=0)).max() < 0.3 and (np.diff(w.cum) >= 0).all()
    assert got["0"] > 5.0 and got["1"] < 2.0, got


def test_no_solution_leaves_the_way_as_it_was():
    F = T.finder([T.BENCH])
    q = start(F)
    joints = list(F.b["torso"]) + F.b["arms"]["left"] + F.b["arms"]["right"]
    x0 = np.array([q[n] for n in joints])
    x1 = x0.copy()
    x1[joints.index(T.S.WAIST_YAW_JOINT)] += 2.4             # the body turned right away from where the hand is
    paths, off = F.kept(T.mover(F, q, joints), T.swing(x0, x1, 40), "left")
    assert paths == [] and off > 0.1


def test_a_way_that_takes_it_off_its_place_says_so(monkeypatch):
    """(the arm has no solution on the way: the way is gone all the same, and the outcome of the move has how far)"""
    from rua.bodies.unitree_g1d_dex3 import around as AW

    monkeypatch.setenv("HOST2_STILL_HAND", "1")
    monkeypatch.setattr(AR.Finder, "kept", lambda *a: ([], 0.031))
    F = T.finder([T.BENCH, T.WALL])
    q = T.with_hand_at(F, "left", T.A)
    J = F.b["arms"]["right"]
    q.update(zip(J, T.solve(F, q, "right", (0.38, -0.30, 1.10), J)[0]))
    w, _j = ask(F, q)
    assert w.Q is not None and AW.tell({"status": "reached"}, w)["other_hand_off_mm"] == 31


def test_where_the_arm_alone_cannot_the_body_gives_way(monkeypatch):
    """The waist turns 0.5 rad and back on the way while the right hand is to stay: out of the arm's reach, but not of the whole body's: both hands on their places."""
    F = T.finder([T.BENCH])
    q = start(F)
    J = F.b["arms"]["left"]
    q.update(zip(J, T.solve(F, q, "left", (0.48, 0.25, 1.05), J)[0]))      # the arm nearly stretched
    joints = list(F.b["torso"]) + F.b["arms"]["left"] + F.b["arms"]["right"]
    mv, x0 = T.mover(F, q, joints), np.array([q[n] for n in joints])
    W = np.repeat(x0[None], 41, 0)
    W[:, joints.index(T.S.WAIST_YAW_JOINT)] -= 0.5 * np.sin(np.linspace(0, np.pi, 41))
    paths, off = F.kept(mv, W, "left")
    assert off > 0.1 and paths, off
    for Z in paths:
        assert moved(F, q, joints, Z) < 2.0 and np.allclose(Z[0], W[0]) and np.allclose(Z[-1], W[-1])
    g, h = (mv.at(mv.fk(X), *F.b["palms"]["right"])[0] for X in (W, paths[-1]))
    assert np.linalg.norm(g - h, axis=1).max() < 0.002                      # the hand that goes is where the way had it
