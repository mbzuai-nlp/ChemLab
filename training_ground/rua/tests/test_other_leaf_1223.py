"""(HOST2_OTHER_LEAF, rua/host2/labtask/leaves.py): once a cupboard's door verb is judged done, the helper brings the other leaf to the same state.  No simulator."""
import contextlib
import json
import re
import types
from pathlib import Path

import pytest
import torch

from rua.host2.labtask import assist as AS, executor as EX, host_side as HS, leaves as LV, run as LR

ROOT = Path(__file__).resolve().parents[2]
U, NAMES = "flammables_cabinet", ["shelf_joint", "door_left_joint", "door_right_joint"]


class Art:
    joint_names = NAMES

    def __init__(self, left, right, lim=3.142, stuck=False):
        self.data = types.SimpleNamespace(joint_pos=torch.tensor([[0.3, left, right]]), joint_pos_limits=torch.tensor([[[0.0, 1.0], [0.0, lim], [0.0, lim]]]))
        self.stuck, self.writes = stuck, []


def scene(monkeypatch, art, held=()):
    """A port with these leaves; a stuck leaf is pushed back to 0.4 rad by every step (something stands in its way)."""
    def write(inner, a, ids, vals):
        a.writes.append((list(ids), [round(v, 4) for v in vals]))
        for i, v in zip(ids, vals):
            a.data.joint_pos[0, i] = v

    def hold(_s):
        if art.stuck and float(art.data.joint_pos[0, 2]) > 0.5:
            art.data.joint_pos[0, 2] = 0.4
    monkeypatch.setattr(AS, "_write_joints", write)
    monkeypatch.setattr(AS, "_mirror_told", lambda inner, key, j, v: told.append((key, j, round(v, 4))))
    monkeypatch.setattr(AS, "_Hold", lambda port: contextlib.nullcontext())
    monkeypatch.setattr(AS, "hands_hold", lambda port: list(held))
    monkeypatch.setattr(AS, "_walk_pose", lambda port: {})
    told = []
    inner = types.SimpleNamespace(hold=hold, env_index=0)
    port = types.SimpleNamespace(Q=types.SimpleNamespace(submit=lambda f, timeout=None: f()), _inner=lambda: inner, _articulation=lambda n: (art, U) if n == U else None, told=told)
    return port


def row(verb="open-door", target=1.562, **g):
    return {"n": 1, "id": "t/v1/door", "verb_class": "door", "verb": verb, "instrument": U, "station": U, "gesture": dict({"kind": "swing", "part": "door", "joint": None, "target": target}, **g)}


def test_off_it_does_nothing(monkeypatch):
    monkeypatch.delenv("HOST2_OTHER_LEAF", raising=False)
    a = Art(1.55, 0.0)
    assert LV.follow(scene(monkeypatch, a), row()) is None and not a.writes
    from rua.rl_lab import fleet

    s = fleet.start_script()                              # host_up.sh; in a frozen version the live repo's (conftest.py)
    assert "HOST2_OTHER_LEAF=${HOST2_OTHER_LEAF:-0}" in s


def test_open_and_shut_the_other_leaf_only(monkeypatch):
    monkeypatch.setenv("HOST2_OTHER_LEAF", "1")
    a = Art(1.53, 0.0)
    p = scene(monkeypatch, a)
    r = LV.follow(p, row())
    assert r["ok"] and r["was"] == {"door_right_joint": 0.0} and r["now"] == {"door_right_joint": 1.562} and a.writes == [([2], [1.562])]
    assert float(a.data.joint_pos[0, 1]) == pytest.approx(1.53) and p.told == [(U, "door_right_joint", 1.562)]      # the judged leaf stays where the hand left it
    a.data.joint_pos[0, 1] = 0.01
    r = LV.follow(p, row("close-door", 0.0, joint="door_left_joint"))
    assert r["ok"] and r["now"] == {"door_right_joint": 0.0} and float(a.data.joint_pos[0, 1]) == pytest.approx(0.01)
    n = len(a.writes)
    assert LV.follow(p, row("close-door", 0.0))["already"] and len(a.writes) == n                          # it stands there: nothing is set


def test_only_a_storage_verb_that_names_no_leaf(monkeypatch):
    monkeypatch.setenv("HOST2_OTHER_LEAF", "1")
    p = scene(monkeypatch, Art(1.5, 0.0))
    for r in (row("instrument"), row(part="door_left"), row(part="door_right", joint="door_right_joint"), dict(row(), verb_class="valve"), row(target=None)):
        assert LV.follow(p, r) is None
    assert LV.peers(["door_joint", "drawer_joint"], row()) == []                                         # one leaf
    assert LV.follow(types.SimpleNamespace(), row()) is None                                             # a stand-in scene


def test_a_leaf_that_something_stops_goes_back(monkeypatch):
    monkeypatch.setenv("HOST2_OTHER_LEAF", "1")
    a = Art(1.5, 0.1, stuck=True)
    r = LV.follow(scene(monkeypatch, a, held=["bottle"]), row())
    assert not r["ok"] and "did not stay" in r["why_not"] and r["now"] == {"door_right_joint": 0.1} and "arrival" not in r      # what is held is not tucked away
    p = scene(monkeypatch, Art(1.5, 0.0))
    p._inner = lambda: 1 / 0
    assert LV.follow(p, row())["ok"] is False                                                            # said, never raised: the verdict stands


def routes(tmp_path, port, readout):
    R = HS.LabTaskRoutes.__new__(HS.LabTaskRoutes)
    R.EP, R.port = {"sess": types.SimpleNamespace(close=lambda: {"readout": dict(readout)}, log=[])}, lambda: port
    return R, {"open": row(), "verbs": [], "dir": str(tmp_path), "task": "t", "ep": "e"}


def test_only_after_the_verdict_and_only_when_done(monkeypatch, tmp_path):
    monkeypatch.setenv("HOST2_OTHER_LEAF", "1")
    a = Art(0.7, 0.0)
    R, lt = routes(tmp_path, scene(monkeypatch, a), {"success": False, "code": "DOOR_SHORT"})
    e = R._end_open(lt, "end_verb")
    assert "other_leaf" not in e and not a.writes                                                        # not done: the helper does the verb as before, both leaves
    a = Art(1.55, 0.0)
    R, lt = routes(tmp_path, scene(monkeypatch, a), {"success": True, "code": "OK"})
    e = R._end_open(lt, "end_verb")
    assert e["verdict"]["success"] and e["other_leaf"]["now"] == {"door_right_joint": 1.562}
    assert json.loads((tmp_path / "verbs.jsonl").read_text().splitlines()[-1])["other_leaf"]["ok"]


def test_the_driver_keeps_it_beside_the_verdict():
    v = {"success": True, "code": "OK", "other_leaf": {"ok": True, "joints": {"door_right_joint": 1.562}}}
    ex = EX.LabTaskExecutor(runner=types.SimpleNamespace(run=lambda spec, ctx: dict(v), near=None), on_fail="assist")
    ex.ex, ex.ahead = types.SimpleNamespace(station=U), {"specs": [], "mirror": []}
    r = ex._run(types.SimpleNamespace(step=1, t_lab_s=0.0), {"verb": "open-door", "args": [U]}, [dict(row(), k=1, instruction="Open the door")])
    e = ex.trace[-1]["verbs"][0]
    assert r.ok and e["verdict"]["success"] and e["other_leaf"]["ok"] and "assist" not in e and not e.get("assisted") and ex.assists["other_leaf"] == 1 and ex.assists["after_fail"] == 0
    h = LR.HostRunner(types.SimpleNamespace(post=lambda p, b: {"ep": "e", "verb_class": "door", "already": {"part": "p", "value": 1.6}, "other_leaf": v["other_leaf"]}), lambda s: None)
    h.ep, h.near = "e", None
    assert h.run({"k": 1, "verb_class": "door"}, None)["other_leaf"]["ok"]


def test_no_list_and_no_sentence_changes(monkeypatch):
    from rua.rl_lab import fleet as F
    for t in ("l6_lab4_sensitiser_qc_photoox", "l6_lab5_parr_hydrogenation"):
        assert F.verbs_file(t, {"HOST2_HAND_PARTS": "1"}) == F.verbs_file(t, {"HOST2_HAND_PARTS": "1", "HOST2_OTHER_LEAF": "1"})
    for f in ("rua/host2/labtask/expand.py", "rua/rl_lab/fleet.py", "rua/skills/door/judge.py", "rua/skills/door/facts.py"):
        assert not re.search("OTHER_LEAF", (ROOT / f).read_text())
