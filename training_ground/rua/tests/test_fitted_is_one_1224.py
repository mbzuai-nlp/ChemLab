"""HOST2_FITTED_IS_ONE: what still touches a thing in the hand is not the piece fitted on it, but what touches that piece (rua/skills/_in_hand.py with_it, beside)."""
import sys
import types

import pytest

from rua.skills import _in_hand as IH

FLASK, TUBE, REACTOR, BENCH = "rbf_50ml_1", "reflux_tube_1", "radleys_mya4", "bench"
POSE = {FLASK: ([0.0, 0.0, 1.0], (0.0, 0.0, 0.0, 1.0)), TUBE: ([0.0, 0.0, 1.2], (0.0, 0.0, 0.0, 1.0))}


def room(monkeypatch, near, fitted=(TUBE,)):
    """near: {thing whose surroundings are asked: the bodies found there}"""
    def overlap(half, at, q, cb, _any):
        n = min(POSE, key=lambda k: abs(POSE[k][0][2] - at[2]))
        for k in near[n]:
            cb(types.SimpleNamespace(collision=f"/World/envs/env_0/{k}/collider"))
    px = types.ModuleType("omni.physx"); px.get_physx_scene_query_interface = lambda: types.SimpleNamespace(overlap_box=overlap)      # noqa: E702
    monkeypatch.setitem(sys.modules, "omni", types.ModuleType("omni")); monkeypatch.setitem(sys.modules, "omni.physx", px)      # noqa: E702
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "_local_corners", lambda i, n: [[-0.02, -0.02, -0.05], [0.02, 0.02, 0.05]])
    scene = {k: types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path=f"/World/envs/env_.*/{k}")) for k in (FLASK, TUBE, f"{FLASK}_cap")}
    inner = types.SimpleNamespace(env=types.SimpleNamespace(scene=scene), pose=lambda n: POSE[n])
    return types.SimpleNamespace(inner=inner, bs=types.SimpleNamespace(fitted=lambda n: fitted if n == FLASK else ()), _key_of_path=lambda h: h.split("/")[4])


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("HOST2_FITTED_IS_ONE", "1")


def test_the_reactor_is_named_not_the_flask_s_own_tube(monkeypatch):
    """run6 slot 7, acetanilide k 127: only the tube is near the flask, the tube leans on the reactor"""
    s = room(monkeypatch, {FLASK: [FLASK, TUBE, "robot_left_hand"], TUBE: [TUBE, FLASK, REACTOR]})
    assert IH.beside(s, FLASK, [0.0, 0.0, 5.8]) == [REACTOR]
    monkeypatch.setenv("HOST2_FITTED_IS_ONE", "0")
    assert IH.beside(s, FLASK, [0.0, 0.0, 5.8]) == [TUBE]


def test_each_name_once_the_thing_s_own_first(monkeypatch):
    s = room(monkeypatch, {FLASK: [BENCH, REACTOR, TUBE], TUBE: [REACTOR]})
    assert IH.beside(s, FLASK, [0.0, 0.0, 1.0]) == [BENCH, REACTOR]


def test_nothing_fitted_or_a_body_without_the_rule_is_as_before(monkeypatch):
    s = room(monkeypatch, {FLASK: [TUBE, REACTOR], TUBE: [BENCH]}, fitted=())
    assert IH.beside(s, FLASK, [0.0, 0.0, 1.0]) == [TUBE, REACTOR]
    s.bs = types.SimpleNamespace()
    assert IH.beside(s, FLASK, [0.0, 0.0, 1.0]) == [TUBE, REACTOR]
    s.bs = types.SimpleNamespace(fitted=lambda n: ("gone_from_the_room",))
    assert IH.beside(s, FLASK, [0.0, 0.0, 1.0]) == [TUBE, REACTOR]
