"""HOST2_SLOT_BATCH - the slot rules' stand-in hand reads once per physics state; a physics step or an
articulation write reads again; proof mode reads every time and compares; the answer is the closed test of the reads."""
from __future__ import annotations

import types

import pytest
import torch


class _Data:
    def __init__(self, owner):
        self.o = owner

    @property
    def target_pos_w(self):
        self.o.reads["ee"] += 1
        return torch.zeros((1, 1, 3))

    @property
    def joint_pos(self):
        self.o.reads["jp"] += 1
        return self.o.q.clone()


class _Art:
    def __init__(self, reads, q):
        self.reads, self.q = reads, q
        self.data = _Data(self)

    def write_joint_state_to_sim(self, q):
        self.q = q.clone()

    def write_data_to_sim(self):
        pass


def _sa(robot, ee):
    return types.SimpleNamespace(_ee=ee, _robot=robot, _grip_ids=[1, 2], cfg=types.SimpleNamespace(gripper_closed_m=0.075))


@pytest.fixture()
def F6(monkeypatch):
    from rua.host2 import fastpaths_perf6 as F6
    from rua.host2 import fastpaths_rules as F4

    monkeypatch.setitem(F4.CLOCK, "on", True)
    monkeypatch.setitem(F4.CLOCK, "steps", 0)
    monkeypatch.setitem(F6.P6, "slot_batch", {"on": False, "shadow": False, "calls": 0, "read": 0, "kept": 0, "compared": 0,
                                             "mismatches": 0, "art_hooks": 0})
    monkeypatch.setitem(F6._HC, "memo", {})
    return F6, F4


def _env(robot):
    return types.SimpleNamespace(scene=types.SimpleNamespace(articulations={"robot": robot}))


def test_once_per_physics_state(F6, monkeypatch):
    F6, F4 = F6
    reads = {"ee": 0, "jp": 0}
    robot = _Art(reads, torch.tensor([[0.0, 0.1, 0.1]]))
    monkeypatch.setattr(_Art, "write_joint_state_to_sim", _Art.write_joint_state_to_sim)
    assert F6.install_slot_batch(_env(robot), "1")["slot_batch"] == "on"
    A = types.SimpleNamespace(_t=lambda v: v)
    sas = [_sa(robot, robot) for _ in range(25)]
    got = [F6.hand_closed(s, A) for s in sas]
    assert got == [False] * 25 and reads == {"ee": 1, "jp": 1}
    robot.write_joint_state_to_sim(torch.tensor([[0.0, 0.01, 0.01]]))      # an articulation write: read again
    assert F6.hand_closed(sas[0], A) is True and reads["jp"] == 2
    assert F6.hand_closed(sas[1], A) is True and reads["jp"] == 2
    F4.CLOCK["steps"] += 2                                                   # a physics step: read again
    robot.q = torch.tensor([[0.0, 0.1, 0.1]])
    assert F6.hand_closed(sas[2], A) is False and reads["jp"] == 3
    robot.write_data_to_sim()                                                # drive targets only: not a reason to read
    assert F6.hand_closed(sas[3], A) is False and reads["jp"] == 3


def test_shadow_reads_and_compares(F6):
    F6, F4 = F6
    reads = {"ee": 0, "jp": 0}
    robot = _Art(reads, torch.tensor([[0.0, 0.1, 0.1]]))
    F6.install_slot_batch(_env(robot), "shadow")
    A = types.SimpleNamespace(_t=lambda v: v)
    for _ in range(5):
        F6.hand_closed(_sa(robot, robot), A)
    B = F6.P6["slot_batch"]
    assert reads["jp"] == 5 and B["compared"] == 4 and B["mismatches"] == 0
    robot.q = torch.tensor([[0.0, 0.0, 0.0]])                               # changed behind the counters: proof mode sees it
    F6.hand_closed(_sa(robot, robot), A)
    assert B["mismatches"] == 1


def test_off_and_no_clock(F6):
    F6, F4 = F6
    robot = _Art({"ee": 0, "jp": 0}, torch.zeros((1, 3)))
    assert F6.install_slot_batch(_env(robot), "0")["slot_batch"] == "off"
    F4.CLOCK["on"] = False
    assert "not installed" in F6.install_slot_batch(_env(robot), "1")["slot_batch"]
    assert F6.P6["slot_batch"]["on"] is False


def test_setting_default_off_and_documented():
    from pathlib import Path

    from rua.host2 import fastpaths as FP

    assert FP.SETTINGS["slot_batch"][:3] == ("HOST2_SLOT_BATCH", "0", "0")
    root = Path(__file__).resolve().parents[2]
    assert "HOST2_SLOT_BATCH" in (root / "rua/host2/env_host2.sh").read_text()
    assert "HOST2_SLOT_BATCH" in (root / "rua/host2/SPEED.md").read_text()
