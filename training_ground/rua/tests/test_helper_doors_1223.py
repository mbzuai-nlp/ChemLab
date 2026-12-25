"""12-23: the helper sets a door before it puts the body down, and once more when it has moved (rua/host2/labtask/assist.py, HOST2_DOORS_FIRST).  Seen in run2: of 42 fridge openings that a try had
left ajar, 14 did not stay at 90 deg, because the body was put down in the leaf; the text world then refused the command."""
import types

import pytest

from rua.host2.labtask import assist as AS


class _Leaf:
    """A door joint and what pushes it: push(event) -> the value it takes."""

    def __init__(self, at, push):
        import torch

        self.data, self.push, self.log = types.SimpleNamespace(joint_pos=torch.tensor([[at]])), push, []

    def happen(self, what):
        self.log.append(what)
        v = self.push(what, float(self.data.joint_pos[0, 0]))
        if v is not None:
            self.data.joint_pos[0, 0] = v


def _run(monkeypatch, at, push, holding=()):
    leaf = _Leaf(at, push)
    inner = types.SimpleNamespace(env_index=0, scene=types.SimpleNamespace(containers={}), hold=lambda s: leaf.happen(f"still {s:.1f}"))
    port = types.SimpleNamespace(_inner=lambda: inner, body=[None, None, "fridge_4c"])

    class Hold:
        def __init__(self, _p):
            pass
        __enter__ = lambda s: s  # noqa: E731
        __exit__ = lambda s, *a: False  # noqa: E731

    def write(_inner, art, ids, vals):
        leaf.log.append("door set")
        leaf.data.joint_pos[0, 0] = vals[0]

    def set_door(_port, spec):
        write(inner, leaf, [0], [spec["to"]])
        return {"ok": True, "unit": "fridge_4c", "joints": {"door_joint": spec["to"]}, "_ids": [0], "_vals": [spec["to"]], "_art": leaf}

    def ready(_p):
        leaf.happen("arms up")
        return {"arrival": "ready"}
    net = {"station": "fridge_4c", "doors": {("fridge_4c", None): {"to": 1.5708}}, "own": [], "valves": {}, "lines": {}, "items": {}, "caps": {}, "held": None}
    for n, f in dict(_Hold=Hold, _write_joints=write, set_door=set_door, ready_pose=ready, net=lambda _s: net, hands_hold=lambda _p: list(holding), _how=lambda *a: "",
                     stand=lambda *a: (leaf.happen("body down"), {"ok": True})[1], put_back=lambda *a, **k: {"items": [], "parts": []}, _walk_pose=lambda _p: leaf.happen("arms tucked"),
                     verify=lambda _p, _n, out, _h: {"done": all(d["ok"] for d in out["doors"].values()), "why_not": None}).items():
        monkeypatch.setattr(AS, n, f)
    return AS._apply(port, [{"verb_class": "door"}], None, None, 0.2), leaf


def test_the_door_first_then_the_body(monkeypatch):
    monkeypatch.setenv(AS.DOORS_FIRST, "1")
    # a leaf in the way of the body coming down is pushed off, and pushes the body off its place
    out, leaf = _run(monkeypatch, 0.8, lambda what, v: 1.75 if what == "body down" and 0.3 < v < 1.4 else None)
    assert out["done"] and leaf.log[:2] == ["door set", "body down"] and leaf.log.count("door set") == 1
    d = out["doors"]["fridge_4c:door"]
    assert d["ok"] and d["now"] == [1.5708] and not [k for k in d if k.startswith("_")]


def test_a_door_the_arms_moved_is_set_once_more_and_watched(monkeypatch):
    monkeypatch.setenv(AS.DOORS_FIRST, "1")
    out, leaf = _run(monkeypatch, 0.8, lambda what, v: 1.72 if what == "arms up" else None)
    assert out["done"] and out["arrival"] == "ready" and leaf.log[-2:] == ["door set", "still 0.4"]
    assert out["doors"]["fridge_4c:door"]["set_again"] == [["hands as they are", [1.72]]]


@pytest.mark.parametrize("holding,done", [((), True), (("vial",), False)])
def test_a_hand_that_stands_in_the_leaf_is_tucked_only_when_empty(monkeypatch, holding, done):
    monkeypatch.setenv(AS.DOORS_FIRST, "1")
    up = {"now": False}

    def push(what, v):
        up["now"] = {"arms up": True, "arms tucked": False}.get(what, up["now"])
        return 1.72 if up["now"] else None
    out, leaf = _run(monkeypatch, 0.8, push, holding)
    assert out["done"] is done and ("arms tucked" in leaf.log) is done and out["arrival"] == ("tucked" if done else "ready")
    if not done:                                       # said, not hidden: as before
        assert "did not stay" in out["doors"]["fridge_4c:door"]["why_not"]


def test_off_is_as_it_was(monkeypatch):
    monkeypatch.delenv(AS.DOORS_FIRST, raising=False)       # default 0
    out, leaf = _run(monkeypatch, 0.8, lambda what, v: 1.72 if what == "arms up" else None)
    assert not out["done"] and leaf.log[:2] == ["body down", "door set"] and leaf.log.count("door set") == 1
