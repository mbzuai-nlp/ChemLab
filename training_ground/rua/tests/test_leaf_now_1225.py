"""12-25: a door the helper has just set stands open for the body that is put down next (rua/host2/labtask/assist.py, HOST2_LEAF_NOW).  PhysX' own poses follow a written joint only at the next
step: at the X-ray cabinet's sample stage the body was put down 0.0 m back, in the open leaf, at 4 first starts of 4, and the plate could not be handed over; at the next start of the same episode 0.2 m back."""
import types

import pytest

from rua.host2.labtask import assist as AS


def _run(monkeypatch, doors, pushed=None):
    import torch

    log, leaf = [], types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.tensor([[0.0]])), seen=0.0)

    def hold(s):
        log.append(f"still {s:g}")
        leaf.seen = float(leaf.data.joint_pos[0, 0])               # PhysX' own pose: only now
        if pushed is not None and log.count("still 0.005") == 1:
            leaf.data.joint_pos[0, 0] = pushed
    inner = types.SimpleNamespace(env_index=0, dt=0.005, scene=types.SimpleNamespace(containers={}), hold=hold)
    port = types.SimpleNamespace(_inner=lambda: inner, body=[None, None, "xrd"])

    class Hold:
        def __init__(self, _p):
            pass
        __enter__ = lambda s: s  # noqa: E731
        __exit__ = lambda s, *a: False  # noqa: E731

    def write(_inner, art, ids, vals):
        log.append("door set")
        leaf.data.joint_pos[0, 0] = vals[0]

    def set_door(_port, spec):
        write(inner, leaf, [0], [spec["to"]])
        return {"ok": True, "unit": "xrd", "joints": {"door_joint": spec["to"]}, "_ids": [0], "_vals": [spec["to"]], "_art": leaf}
    net = {"station": "xrd", "doors": {("xrd", None): {"to": 1.53}} if doors else {}, "own": [], "valves": {}, "lines": {}, "items": {}, "caps": {}, "held": None}
    for n, f in dict(_Hold=Hold, _write_joints=write, set_door=set_door, ready_pose=lambda _p: {"arrival": "ready"}, net=lambda _s: net, hands_hold=lambda _p: [], _how=lambda *a: "",
                     stand=lambda *a: (log.append(f"body down, leaf seen at {leaf.seen:.2f}"), {"ok": True})[1], put_back=lambda *a, **k: {"items": [], "parts": []}, _walk_pose=lambda _p: None,
                     verify=lambda _p, _n, out, _h: {"done": True, "why_not": None}).items():
        monkeypatch.setattr(AS, n, f)
    AS._apply(port, [{"verb_class": "door"}], None, None, 0.2)
    return log


@pytest.fixture(autouse=True)
def _first(monkeypatch):
    monkeypatch.setenv(AS.DOORS_FIRST, "1")


def test_the_body_sees_the_open_leaf(monkeypatch):
    monkeypatch.setenv(AS.LEAF_NOW, "1")
    assert _run(monkeypatch, True)[:3] == ["door set", "still 0.005", "body down, leaf seen at 1.53"]


def test_a_leaf_pushed_in_that_step_is_set_again(monkeypatch):
    monkeypatch.setenv(AS.LEAF_NOW, "1")
    assert _run(monkeypatch, True, pushed=1.2)[:3] == ["door set", "still 0.005", "door set"]


def test_no_door_no_step(monkeypatch):
    monkeypatch.setenv(AS.LEAF_NOW, "1")
    assert _run(monkeypatch, False)[0].startswith("body down")


def test_off_is_as_it_was(monkeypatch):
    monkeypatch.delenv(AS.LEAF_NOW, raising=False)
    assert _run(monkeypatch, True)[:2] == ["door set", "body down, leaf seen at 0.00"]
