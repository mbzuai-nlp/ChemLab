"""The scene write's cap bookkeeping for caps it can change only (rua/host2/capwrite.py) against the lab build's own wrapper."""
import sys
import types

import pytest

from rua.host2 import capwrite
from rua.tests import test_rest_skip_1219 as lab

torch = lab.torch


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for setting in ("HOST2_FAST", "HOST2_FAST_SHADOW", "HOST2_CAP_WRITE"):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setattr(capwrite, "STATS", dict.fromkeys(capwrite.STATS, 0))
    monkeypatch.setattr(capwrite, "NOTES", [])
    monkeypatch.setattr(capwrite, "_GIVEN", {})
    original = set(sys.modules)
    yield
    for k in set(sys.modules) - original:
        if k.startswith("lab_cw_"):
            del sys.modules[k]


class CapRest:
    def __init__(self, log):
        self.log = log

    def sync(self, jcaps, CLm, hstate):
        self.log.append(("sync", [str(s.cfg.cap) for s in jcaps]))


def _world(monkeypatch, tag, setting, n_caps=6, caprest=True):
    """The build's own install_cap_substep_writes on stand-in bodies; its simulator setters are recorders."""
    monkeypatch.setenv("HOST2_CAP_WRITE", setting)
    _A, C, _RS = lab._lab(lab.NEW, tag)
    _GF, CL = lab._emb(tag + "_emb")
    env = lab._env(1)
    log, pins, sems, conts, caps, holds = [], set(), [], [], [], []
    for i in range(n_caps):
        cont, cap = lab._Body([0.5 * i, 0.0, 1.0], 1), lab._Body([0.5 * i, 0.0, 1.1], 1)
        hold = lab._Hold(cont, 1)
        cont.semantic_list.append(hold)
        cont.permanent_wrench_composer = lab._Composer()
        env.scene[f"c{i}"], env.scene[f"c{i}_cap"] = cont, cap
        env.semantic_manager.full_semantic_predicates[f"c{i}/GraspAttach"] = hold
        cfg = C.ScrewCapCfg()
        cfg.cap, cfg.seat_pos, cfg.verbose = f"c{i}_cap", (0.0, 0.0, 0.1), False
        s = C.ScrewCap(env, cfg, cont, f"c{i}/ScrewCap")
        s.init()
        env.semantic_manager.full_semantic_predicates[f"c{i}/ScrewCap"] = s
        sems.append(s), conts.append(cont), caps.append(cap), holds.append(hold)
    env.scene.write_data_to_sim = lambda: log.append(("scene write",))
    monkeypatch.setattr(CL, "_screw_caps", lambda env: list(sems))
    monkeypatch.setattr(CL, "_cap_hold_damping", lambda sem, i: 0.1)
    monkeypatch.setattr(CL, "_thread_engaged", lambda sem: (torch.zeros_like(sem.on), torch.zeros(sem.on.shape)))
    for nm in ("_set_cap_joint", "_set_cap_hold", "_set_cap_joint_anchor"):
        monkeypatch.setattr(CL, nm, lambda sem, *a, _nm=nm, **kw: log.append((_nm, str(sem.cfg.cap), a, tuple(sorted(kw.items())))))
    monkeypatch.setattr(CL, "_CAPREST", CapRest(log) if caprest else None)
    pinned = lambda name, e=0: (name, int(e)) in pins            # noqa: E731
    assert CL.install_cap_substep_writes(env, pinned) == n_caps
    out = capwrite.install(env)
    return env, CL, sems, conts, caps, holds, pins, log, out


def _script(env, sems, conts, caps, holds, pins, steps=120):
    for n in range(steps):
        if n == 10:
            sems[1].on[0] = False                               # uncapped in place (in-place change of the same tensor)
        if n == 14:
            caps[1].pose[0, 2] = 1.05                           # ... and sunk under the thread start: the thread stop writes it
        if n == 20:
            sems[1].on = torch.ones((1,), dtype=torch.bool)     # on again, a new tensor (as the rule rebinds it)
        if n == 30:
            sems[2].held = torch.ones((1,), dtype=torch.bool)   # the hand grips cap 2
        if n == 36:
            sems[2].held = torch.zeros((1,), dtype=torch.bool)
        if n == 40:
            holds[3].held[0] = True                             # container 3 in the hand: the drive, no lock
        if n == 46:
            holds[3].held[0] = False
        if n == 50:
            pins.add(("c4", 0))                                 # a clamp pins container 4
        if n == 56:
            pins.clear()
        if n == 70:
            sems[5].on[0] = False
            sems[5].held = torch.ones((1,), dtype=torch.bool)
        if n == 80:
            sems[5].on[0] = True
            sems[5].held = torch.zeros((1,), dtype=torch.bool)
        env.scene.write_data_to_sim()


def _run(monkeypatch, tag, setting, **kw):
    env, CL, sems, conts, caps, holds, pins, log, out = _world(monkeypatch, tag, setting, **kw)
    _script(env, sems, conts, caps, holds, pins)
    f = capwrite._locate(env.scene.write_data_to_sim, "chemlab_embodied/clamps.py")[0]
    cells = dict(zip(f.__code__.co_freevars, f.__closure__))
    ids = {id(s): str(s.cfg.cap) for s in sems}
    state = lambda d: sorted((ids[k[0]],) + tuple(k[1:]) + (repr(v),) for k, v in d.items())    # noqa: E731
    assert cells["jcaps"].cell_contents == sems                 # the lab's list is its whole list again after every call
    return (log, state(cells["jstate"].cell_contents), state(cells["hstate"].cell_contents),
            [(lab._bits(b.pose), lab._bits(b.vel), list(b.writes)) for b in conts + caps]), out


def test_equal_to_the_lab_wrapper_and_caps_left_out(monkeypatch):
    ref, out0 = _run(monkeypatch, "lab_cw_ref", "0")
    assert out0 == {"cap_write": "off"}
    assert any(e[0] == "_set_cap_hold" for e in ref[0]) and any(e[0] == "_set_cap_joint" and e[1] == "c1_cap" for e in ref[0])
    assert any(w for b in ref[3][6:] for w in b[2])              # the thread stop wrote a cap
    got, out = _run(monkeypatch, "lab_cw_on", "1")
    assert out == {"cap_write": "on", "caps": 6}
    assert got == ref
    s = capwrite.STATS
    assert s["writes"] == 120 and s["caps_seen"] == 720 and s["caps_left_out"] > 600 and s["all_left_out"] > 60
    assert not s["fallbacks"] and not s["mismatches"], capwrite.NOTES
    assert all(e[1] == [f"c{i}_cap" for i in range(6)] for e in got[0] if e[0] == "sync")      # the cap rest part: all caps, always


def test_proof_mode_and_a_wrong_answer_is_seen(monkeypatch):
    ref, _ = _run(monkeypatch, "lab_cw_ref2", "0")
    got, out = _run(monkeypatch, "lab_cw_sh", "shadow")
    assert out["cap_write"] == "shadow" and got == ref
    assert capwrite.STATS["compared"] > 600 and capwrite.STATS["mismatches"] == 0, capwrite.NOTES
    monkeypatch.setattr(capwrite._Writer, "_quiet", lambda self, sem, js, hs, pinned: True)
    got, _ = _run(monkeypatch, "lab_cw_sh2", "shadow")
    assert got == ref                                            # the lab's code is the one kept
    assert capwrite.STATS["mismatches"] > 0


def test_off_for_another_build_and_idempotent(monkeypatch):
    env, CL, sems, *_rest, out = _world(monkeypatch, "lab_cw_idem", "1")
    assert out["cap_write"] == "on"
    top = env.scene.write_data_to_sim
    assert capwrite.install(env) == {"cap_write": "already"} and env.scene.write_data_to_sim is top
    monkeypatch.setattr(capwrite, "_KNOWN", "0" * 64)
    env2, *_r2, out2 = _world(monkeypatch, "lab_cw_other", "1")
    assert out2 == {"cap_write": "another lab build: off"}
    assert not getattr(env2.scene.write_data_to_sim, "_cap_write", False)
    plain = types.SimpleNamespace(scene=types.SimpleNamespace(write_data_to_sim=lambda: None))
    assert capwrite.install(plain) == {"cap_write": "no cap substep part in this scene"}


def test_without_the_cap_rest_part(monkeypatch):
    ref, _ = _run(monkeypatch, "lab_cw_ref3", "0", caprest=False)
    got, _ = _run(monkeypatch, "lab_cw_on3", "1", caprest=False)
    assert got == ref and capwrite.STATS["caps_left_out"] > 600 and not capwrite.STATS["mismatches"]
