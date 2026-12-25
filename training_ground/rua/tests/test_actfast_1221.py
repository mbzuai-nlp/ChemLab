"""The instruments' drive step from a plan kept per articulation (setting act_fast; rua/host2/fastpaths_rest.py install_actuators)
against the per-group step it stands for."""
import copy
import types

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("isaaclab.actuators.actuator_pd")

from rua.host2 import fastpaths_rest as FR  # noqa: E402

OUT_D = ("computed_torque", "applied_torque", "gear_ratio", "soft_joint_vel_limits")
OUT_A = ("_joint_pos_target_sim", "_joint_vel_target_sim", "_joint_effort_target_sim")


def _per_group(self):                                          # the per-group step (Isaac Lab's, as the build runs it), in torch
    for act in self.actuators.values():
        ji = act.joint_indices
        D = self._data
        ca = types.SimpleNamespace(joint_positions=D.joint_pos_target[:, ji], joint_velocities=D.joint_vel_target[:, ji],
                                   joint_efforts=D.joint_effort_target[:, ji])
        ca = act.compute(ca, joint_pos=D.joint_pos[:, ji], joint_vel=D.joint_vel[:, ji])
        for src, dst in ((ca.joint_positions, self._joint_pos_target_sim), (ca.joint_velocities, self._joint_vel_target_sim),
                         (ca.joint_efforts, self._joint_effort_target_sim), (act.computed_effort, D.computed_torque),
                         (act.applied_effort, D.applied_torque), (getattr(act, "gear_ratio", None), D.gear_ratio),
                         (act.velocity_limit, D.soft_joint_vel_limits)):
            if src is not None:
                dst.numpy()[:, ji.numpy()] = src.numpy()


def _install(monkeypatch, setting):
    class A:
        device = "cpu"

    A._apply_actuator_model = _per_group
    monkeypatch.delenv("HOST2_FAST", raising=False)
    monkeypatch.delenv("HOST2_FAST_SHADOW", raising=False)
    monkeypatch.setenv("HOST2_ACT_FAST", setting)
    for k, v in FR._AM.items():
        monkeypatch.setitem(FR._AM, k, False if k == "done" else ("off" if k == "fast_mode" else 0))
    FR.install_actuators(A)
    return A


def _make(A, groups, n=1, seed=1, gear=(), no_vel_limit=()):
    rnd = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=rnd)  # noqa: E731
    J = 1 + max(j for g in groups for j in g)
    a = object.__new__(A)
    D = types.SimpleNamespace(joint_pos_target=r(n, J), joint_vel_target=r(n, J), joint_effort_target=r(n, J), joint_pos=r(n, J),
                              joint_vel=r(n, J) * 1e-12, computed_torque=torch.zeros(n, J), applied_torque=torch.zeros(n, J),
                              gear_ratio=torch.ones(n, J), soft_joint_vel_limits=torch.zeros(n, J))
    a.__dict__.update(_data=D, _ALL_JOINT_INDICES=torch.arange(J), _joint_pos_target_sim=torch.zeros(n, J),
                      _joint_vel_target_sim=torch.zeros(n, J), _joint_effort_target_sim=torch.zeros(n, J))
    acts = {}
    for i, g in enumerate(groups):
        act = object.__new__(pd.ImplicitActuator)
        k = len(g)
        act.__dict__.update(_joint_indices=torch.tensor(list(g)), stiffness=r(n, k).abs() * 100, damping=r(n, k).abs(),
                            effort_limit=r(n, k).abs(), velocity_limit=None if i in no_vel_limit else r(n, k).abs(),
                            computed_effort=torch.zeros(n, k), applied_effort=torch.zeros(n, k))
        if i in gear:
            act.gear_ratio = r(n, k).abs() + 1.0
        acts[f"g{i}"] = act
    a.__dict__["actuators"] = acts
    return a


def _same(x, y):
    for k in OUT_D:
        assert getattr(x._data, k).numpy().tobytes() == getattr(y._data, k).numpy().tobytes(), k
    for k in OUT_A:
        assert getattr(x, k).numpy().tobytes() == getattr(y, k).numpy().tobytes(), k
    for n in x.actuators:
        for k in ("computed_effort", "applied_effort"):
            p, q = getattr(x.actuators[n], k), getattr(y.actuators[n], k)
            assert p.shape == q.shape and p.dtype == q.dtype and p.numpy().tobytes() == q.numpy().tobytes(), (n, k)


def _move(a, seed):
    rnd = torch.Generator().manual_seed(seed)
    D = a._data
    for k in ("joint_pos_target", "joint_vel_target", "joint_effort_target", "joint_pos", "joint_vel"):
        getattr(D, k).copy_(torch.randn(*getattr(D, k).shape, generator=rnd) * (50.0 if k == "joint_pos" else 1.0))


LAYOUTS = {
    "scattered groups": ((0, 2, 5), (1, 3, 4, 6)),
    "runs out of order": ((3, 4, 5, 6), (0, 1, 2)),
    "joint order": ((0, 1, 2), (3, 4), (5, 6)),
    "one group": ((0, 1, 2, 3),),
    "one group, shuffled": ((2, 0, 3, 1),),
    "six groups": ((0,), (5, 6), (1, 2), (9, 10, 11), (3, 4), (7, 8)),
}


@pytest.mark.parametrize("name", list(LAYOUTS))
@pytest.mark.parametrize("n", [1, 3])
def test_equal_to_the_per_group_step(monkeypatch, name, n):
    A = _install(monkeypatch, "1")
    assert FR._AM["fast_mode"] == "on"
    x = _make(A, LAYOUTS[name], n=n, gear=(0,), no_vel_limit=(1,))
    y = copy.deepcopy(x)
    for step in range(6):
        if step:
            _move(x, 10 + step), _move(y, 10 + step)
        if step == 3:                                          # gains changed in place, as a gain write does
            for a in (x, y):
                a.actuators["g0"].stiffness.mul_(0.5)
                a.actuators["g0"].effort_limit.fill_(0.01)
        A._apply_actuator_model(x)
        _per_group(y)
        _same(x, y)
    assert FR._AM["fast"] == 6 and FR._AM["fast_plans"] == 1 and FR._AM["fused"] == 0


def test_replaced_buffers_and_gains_are_found_again(monkeypatch):
    A = _install(monkeypatch, "1")
    x = _make(A, LAYOUTS["scattered groups"])
    y = copy.deepcopy(x)
    A._apply_actuator_model(x), _per_group(y)
    for a in (x, y):                                           # new objects: a target buffer, an output buffer, a gain, a limit
        a._data.joint_pos_target = a._data.joint_pos_target.clone() + 1.0
        a._data.computed_torque = torch.zeros_like(a._data.computed_torque)
        a.actuators["g1"].damping = a.actuators["g1"].damping.clone() * 3.0
        a.actuators["g0"].velocity_limit = a.actuators["g0"].velocity_limit.clone() + 2.0
    A._apply_actuator_model(x), _per_group(y)
    _same(x, y)
    assert FR._AM["fast"] == 2 and FR._AM["fast_plans"] == 2


def test_other_articulations_take_the_path_before(monkeypatch):
    A = _install(monkeypatch, "1")
    x = _make(A, ((0, 2), (3, 4)))                            # joint 1 has no group
    y = copy.deepcopy(x)
    for _ in range(2):
        A._apply_actuator_model(x), _per_group(y)
        _same(x, y)
    assert FR._AM["fast"] == 0 and FR._AM["fast_not_for"] == 1 and FR._AM["fused"] == 2
    z = _make(A, LAYOUTS["joint order"])
    z._data.gear_ratio = z._data.gear_ratio.double()           # another dtype: the path before
    w = copy.deepcopy(z)
    A._apply_actuator_model(z), _per_group(w)
    _same(z, w)
    assert FR._AM["fast"] == 0 and FR._AM["fused"] == 3


def test_proof_mode_compares_and_sees_a_difference(monkeypatch):
    A = _install(monkeypatch, "shadow")
    assert FR._AM["fast_mode"] == "shadow"
    x = _make(A, LAYOUTS["six groups"], gear=(2,))
    y = copy.deepcopy(x)
    for step in range(4):
        _move(x, 30 + step), _move(y, 30 + step)
        A._apply_actuator_model(x), _per_group(y)
        _same(x, y)
    assert FR._AM["fast_compared"] == 4 and FR._AM["fast_mismatches"] == 0

    def bent(self):                                            # the code before leaves something else: it is seen (and is what stays)
        _per_group(self)
        self._data.applied_torque[0, 0] += 1.0

    monkeypatch.setenv("HOST2_ACT_FAST", "shadow")
    C = type("C", (), {"device": "cpu", "_apply_actuator_model": bent})
    for k in FR._AM:
        monkeypatch.setitem(FR._AM, k, False if k == "done" else ("off" if k == "fast_mode" else 0))
    FR.install_actuators(C)
    z = _make(C, LAYOUTS["joint order"])
    C._apply_actuator_model(z)
    assert FR._AM["fast_compared"] == 1 and FR._AM["fast_mismatches"] == 1


def test_off_by_setting(monkeypatch):
    A = _install(monkeypatch, "0")
    assert FR._AM["fast_mode"] == "off"
    x = _make(A, LAYOUTS["joint order"])
    y = copy.deepcopy(x)
    A._apply_actuator_model(x), _per_group(y)
    _same(x, y)
    assert FR._AM["fast"] == 0 and FR._AM["fused"] == 1
