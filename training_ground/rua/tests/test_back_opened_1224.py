"""A cap that lay open when the verb began and counts on now is opened before the helper puts it back (HOST2_BACK_OPENED)."""
from types import SimpleNamespace as NS

import pytest
import torch

from rua.host2.labtask import assist as AS

LAY, SEAT = (8.05, 1.0, 0.90), (8.0, 1.0, 0.95)


def world(monkeypatch, now_on, cap_at):
    """One cell and its lid, which lay at LAY when the verb began.  -> port, snap, what happened."""
    seen, on, pose = [], [now_on], {"cell_1": [8.0, 1.0, 0.91, 0, 0, 0, 1], "cell_1_cap": [*cap_at, 0, 0, 0, 1]}
    data = {n: NS(data=NS(root_link_pose_w=torch.tensor([p], dtype=torch.float64))) for n, p in pose.items()}

    class Scene(dict):
        env_origins, rigid_objects = [(0.0, 0.0, 0.0)], data
    monkeypatch.setattr(AS, "_god", lambda: (NS(_write_pose=lambda _i, n, p, q: seen.append(("back", n))), None, NS(_detach=lambda *a: None, _seat=lambda *a: None)))
    monkeypatch.setattr(AS, "_body_xy", lambda _p: (8.0, 0.5))
    monkeypatch.setattr(AS, "_parts", lambda _i: [])
    sc = NS(on=on, set_value=lambda v: (seen.append((v.value["action"], v.env_ids)), on.__setitem__(0, v.value["action"] == "close")))
    inner = NS(env_index=0, dt=0.01, hold=lambda s: seen.append(("step", s)), P=lambda k: sc if k == "cell_1/ScrewCap" else None, env=NS(scene=Scene(data)), scene=NS(containers={"cell_a": "cell_1"}))
    snap = {"poses": {"cell_1": pose["cell_1"], "cell_1_cap": [*LAY, 0, 0, 0, 1]}, "parts": {}, "caps_on": {"cell_a": False}}
    return NS(_inner=lambda: inner), snap, seen


@pytest.mark.parametrize("value", [None, "0"])
def test_as_it_was_without_the_switch(monkeypatch, value):
    monkeypatch.delenv(AS.BACK_OPENED, raising=False) if value is None else monkeypatch.setenv(AS.BACK_OPENED, value)
    port, snap, seen = world(monkeypatch, True, SEAT)
    out = AS.put_back(port, snap)
    assert seen == [("back", "cell_1_cap"), ("step", 0.01)] and set(out) == {"items", "parts"}


def test_a_cap_that_came_on_is_opened_first(monkeypatch):
    monkeypatch.setenv(AS.BACK_OPENED, "1")
    port, snap, seen = world(monkeypatch, True, SEAT)
    out = AS.put_back(port, snap)
    assert seen == [("open", [0]), ("step", 0.01), ("back", "cell_1_cap"), ("step", 0.01)] and out["opened_first"] == ["cell_a"]


@pytest.mark.parametrize("change", ["off now", "on before", "its own", "far away", "closed by the helper"])
def test_other_caps_are_left_alone(monkeypatch, change):
    monkeypatch.setenv(AS.BACK_OPENED, "1")
    port, snap, seen = world(monkeypatch, change != "off now", SEAT if change != "on before" else LAY)
    own = ()
    if change == "on before":
        snap["caps_on"]["cell_a"] = True
    elif change == "its own":
        own = {"cell_1", "cell_1_cap"}
    elif change == "far away":
        monkeypatch.setattr(AS, "_body_xy", lambda _p: (30.0, 0.5))
    elif change == "closed by the helper":
        snap["poses"].pop("cell_1_cap")
    out = AS.put_back(port, snap, own_items=own)
    assert not [s for s in seen if s[0] == "open"] and "opened_first" not in out


def test_the_snapshot_says_which_caps_are_on(monkeypatch):
    port, _snap, _seen = world(monkeypatch, True, SEAT)
    for v, want in (("0", False), ("1", True)):
        monkeypatch.setenv(AS.CAP_BACK, "0"), monkeypatch.setenv(AS.BACK_OPENED, v)
        s = AS.snapshot(port)
        assert ("caps_on" in s) == want and (not want or s["caps_on"] == {"cell_a": True})
