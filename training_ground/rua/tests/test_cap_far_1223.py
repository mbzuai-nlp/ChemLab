"""HOST2_CAP_FAR: caps that lie off their container, away from the thread's zone, are left out of the scene write's cap walks; everything the lab's own code (the build's clamps.py,
its real thread stop and thread joint) would do or keep stays the same."""
import math
import random
import types

import pytest

from rua.host2 import cap_thread, capwrite
from rua.tests import test_capwrite_1221 as T
from rua.tests.test_capwrite_1221 import isolated  # noqa: F401  (the fixture)

torch, lab = T.torch, T.lab


def _quat(rng, most):
    a, h = rng.uniform(0, 2 * math.pi), rng.uniform(0, most) / 2
    return [math.sin(h) * math.cos(a), math.sin(h) * math.sin(a), 0.0, math.cos(h)]


def _run(monkeypatch, tag, write, far, seed=3, steps=400):
    monkeypatch.setenv("HOST2_CAP_FAR", far)
    env, CL, sems, conts, caps, holds, pins, log, out = T._world(monkeypatch, tag, write)
    real = lab._emb(tag + "_real")[1]
    monkeypatch.setattr(CL, "_thread_engaged", real._thread_engaged)                     # the lab's own, not the stand-in of the older test
    f = capwrite._locate(env.scene.write_data_to_sim, "chemlab_embodied/clamps.py")[0]
    cells = dict(zip(f.__code__.co_freevars, f.__closure__))
    ids = {id(s): str(s.cfg.cap) for s in sems}
    rng, marks = random.Random(seed), []
    for n in range(steps):
        i = rng.randrange(6)
        s, cont, cap = sems[i], conts[i], caps[i]
        kind = rng.randrange(9)
        if kind == 0:                                       # off and laid down far away
            s.on[0], s.twist[0] = False, 0.0
            cap.pose[0, :3] = torch.tensor([0.5 * i + rng.uniform(0.08, 0.4), rng.uniform(-0.3, 0.3), rng.uniform(0.9, 1.1)])
        elif kind == 1 and not bool(s.on[0]):               # over the mouth, in the zone or at its edge
            cap.pose[0, :3] = cont.pose[0, :3] + torch.tensor([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.1 + rng.uniform(-0.01, 0.07)])
        elif kind == 2 and not bool(s.on[0]):               # on the thread with a turn counted: the joint catches it
            s.twist[0] = -rng.uniform(0.2, 6.0)
            cap.pose[0, :3] = cont.pose[0, :3] + torch.tensor([0.0, 0.0, 0.1 + rng.uniform(0.0, 0.004)])
        elif kind == 3:                                     # on again
            s.on = torch.ones((1,), dtype=torch.bool)
        elif kind == 4:                                     # the container tilts or is carried away under a cap that stays
            cont.pose[0, 3:7] = torch.tensor(_quat(rng, 1.2))
        elif kind == 5:
            cont.pose[0, :3] = torch.tensor([0.5 * i + rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 1.0])
            cont.pose[0, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        elif kind == 6:
            s.held = torch.tensor([rng.random() < 0.5])
        elif kind == 7:
            s._blocked = torch.tensor([rng.random() < 0.3])
        elif kind == 8:
            holds[i].held[0] = rng.random() < 0.5
        for _ in range(rng.randrange(1, 4)):
            env.scene.write_data_to_sim()
        marks.append([(None if getattr(x, "_eb_thr_eng", None) is None else x._eb_thr_eng.tolist(), None if getattr(x, "_eb_r2750_exc", None) is None else x._eb_r2750_exc.tolist()) for x in sems])
    state = lambda d: sorted((ids[k[0]],) + tuple(k[1:]) + (repr(v),) for k, v in d.items())    # noqa: E731
    return (log, state(cells["jstate"].cell_contents), state(cells["hstate"].cell_contents), [(lab._bits(b.pose), lab._bits(b.vel), list(b.writes)) for b in conts + caps], marks), out


@pytest.mark.parametrize("seed", [3, 4, 5, 6, 7, 8])
def test_equal_to_the_lab_with_loose_caps_everywhere(monkeypatch, seed):
    ref, _ = _run(monkeypatch, f"lab_cw_far_ref{seed}", "0", "0", seed)
    assert any(e[0] == "_set_cap_joint" for e in ref[0]) and any(w for b in ref[3][6:] for w in b[2])          # joints were switched and the thread stop wrote
    assert any(m[0] == [True] for ms in ref[4] for m in ms)                                                    # a thread joint held a cap
    got, _ = _run(monkeypatch, f"lab_cw_far_on{seed}", "1", "1", seed)
    s = capwrite.STATS
    assert got == ref and s["far_left_out"] > 200 and not s["fallbacks"] and not s["mismatches"], (dict(s), capwrite.NOTES)


def test_off_as_before_and_proof_mode(monkeypatch):
    ref, _ = _run(monkeypatch, "lab_cw_far_r", "0", "0")
    got, _ = _run(monkeypatch, "lab_cw_far_0", "1", "0")
    assert got == ref and capwrite.STATS["far_left_out"] == 0
    got, _ = _run(monkeypatch, "lab_cw_far_s", "shadow", "1")
    assert got == ref and capwrite.STATS["far_left_out"] > 200 and capwrite.STATS["mismatches"] == 0, capwrite.NOTES
    monkeypatch.setattr(capwrite._Writer, "_loose", lambda self, sem, sid, js, hs: True)                       # a wrong answer is seen
    _run(monkeypatch, "lab_cw_far_w", "shadow", "1")
    assert capwrite.STATS["mismatches"] > 0


def test_a_cap_the_thread_may_catch_goes_through_the_lab(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_FAR", "1")
    env, CL, sems, conts, caps, *_r = T._world(monkeypatch, "lab_cw_far_v", "1")
    monkeypatch.setattr(CL, "_thread_engaged", lab._emb("lab_cw_far_v_real")[1]._thread_engaged)
    sems[2].on[0] = False
    caps[2].pose[0, :3] = torch.tensor([1.3, 0.0, 1.0])
    for _ in range(3):
        env.scene.write_data_to_sim()
    far = lambda: capwrite.STATS["far_left_out"]             # noqa: E731
    n = far()
    assert n == 1                                            # from the third write on: the lab has walked it twice
    row = types.SimpleNamespace(z=None, back=0.0)
    monkeypatch.setitem(cap_thread._HELD, id(sems[2]), row)  # a cap of the open verb
    for twist, back, z, more in ((0.0, 0.0, None, 1), (-math.radians(150), 0.0, None, 1), (-math.radians(200), 0.0, None, 0), (-math.radians(200), math.radians(60), None, 1), (0.0, 0.0, 0.002, 0)):
        sems[2].twist[0], row.back, row.z = twist, back, z
        env.scene.write_data_to_sim()
        n += more
        assert far() == n, (twist, back, z)


def test_the_hold_of_the_open_verb_does_nothing_for_a_cap_left_out():
    """cap_thread.Row.hold, the only thing around the lab's thread joint: below CATCH_DEG it gives back what the lab says and keeps nothing"""
    sem = types.SimpleNamespace(on=torch.tensor([False]), _blocked=torch.tensor([False]), twist=torch.tensor([-math.radians(150)]))
    row = cap_thread.Row.__new__(cap_thread.Row)
    row.sem, row.e, row.back, row.z = sem, 0, 0.0, None
    eng, rest = torch.tensor([False]), torch.tensor([0.005])
    assert row.hold(eng, rest) == (eng, rest) and row.z is None
