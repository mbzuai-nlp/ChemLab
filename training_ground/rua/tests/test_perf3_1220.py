"""rua/host2/fastpaths_rest.py - the deferred / kept answers give exactly what the code before gives.

  * sensor marks: a sensor told its marks when it is read gives the same time fields, bit for bit, as one told at every mark (the
    same update function; reads, eager updates, full and partial resets in between); a class whose code touches the time fields is
    never deferred;
  * rigid object clocks: the replayed clock equals the step-by-step sum at every read, through sets;
  * the cap hold's joined test by NumPy views: rua/tests/test_host2_fastpaths_1219.py (proof mode compares it with the torch test);
  * cap rest angles: kept only while both bodies' raw poses are the same bits, compared with the lab's function;
  * rigid object writes: a composer that changes a flag puts its object back in the loop.
"""
import random
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


# ---------------------------------------------------------------------------------------------------------------- sensor marks
def _sensor_mod(monkeypatch):
    sb = pytest.importorskip("isaaclab.sensors.sensor_base")
    wp = pytest.importorskip("warp")
    from rua.host2 import fastpaths_rest as FR

    SB = sb.SensorBase
    for k in ("update", "_update_outdated_buffers", "reset"):
        monkeypatch.setattr(SB, k, SB.__dict__[k])
    monkeypatch.setitem(FR._SB, "done", False)
    monkeypatch.setitem(FR._SB, "U0", None)
    monkeypatch.setitem(FR._SB, "cls", {})
    return SB, wp, FR


def _make(SB, wp, cls):
    x = object.__new__(cls)
    x.cfg = types.SimpleNamespace(update_period=0.0)
    x._device, x._is_initialized, x._is_visualizing, x._num_envs = "cpu", True, False, 2
    x._is_outdated = wp.ones(2, dtype=wp.bool, device="cpu")
    x._timestamp = wp.zeros(2, dtype=wp.float32, device="cpu")
    x._timestamp_last_update = wp.zeros(2, dtype=wp.float32, device="cpu")
    x._ALL_ENV_MASK = wp.array([True, True], dtype=wp.bool, device="cpu")
    x.reads = 0
    return x


def _fields(x):
    return tuple(a.numpy().tobytes() for a in (x._timestamp, x._timestamp_last_update, x._is_outdated))


def test_sensor_marks_give_the_eager_fields(monkeypatch):
    SB, wp, FR = _sensor_mod(monkeypatch)

    class Plain(SB):                                         # touches no time field itself
        @property
        def data(self):
            self._update_outdated_buffers()
            return self.reads

        def _update_buffers_impl(self, env_mask=None):
            self.reads += 1

        def _initialize_impl(self):
            pass

        def _invalidate_initialize_callback(self, event):
            pass

    U0 = SB.update
    rnd = random.Random(3)
    sensors = {f"s{i}": _make(SB, wp, Plain) for i in range(3)}
    twins = {k: _make(SB, wp, Plain) for k in sensors}
    M = FR.SensorMarks()
    for step in range(400):
        dt = rnd.choice([1 / 120, 1 / 60, 0.005, 2 / 120 + 1e-9])
        M.mark(dt, sensors)
        for t in twins.values():
            U0(t, dt, False)
        r = rnd.random()
        k = rnd.choice(list(sensors))
        if r < 0.15:
            assert sensors[k].data == twins[k].data
        elif r < 0.18:
            sensors[k].reset()
            twins[k].reset()
        elif r < 0.21:
            m = wp.array([True, False], dtype=wp.bool, device="cpu")
            sensors[k].reset(env_mask=m)
            twins[k].reset(env_mask=m)
        elif r < 0.23:
            sensors[k].update(0.01)
            twins[k].update(0.01)
        if step % 50 == 0:
            for kk in sensors:
                sensors[kk].data
                twins[kk].data
                assert _fields(sensors[kk]) == _fields(twins[kk])
    for kk in sensors:
        assert sensors[kk].data == twins[kk].data and _fields(sensors[kk]) == _fields(twins[kk])
    assert FR.R["sensor_marks"]["lazy"] == 3 and FR.R["sensor_marks"]["dropped"] > 0 and FR.R["sensor_marks"]["replayed"] > 0


def test_a_sensor_class_that_reads_the_time_is_told_at_once(monkeypatch):
    SB, wp, FR = _sensor_mod(monkeypatch)

    class Reads(SB):
        @property
        def data(self):
            return float(self._timestamp.numpy()[0])

        def _update_buffers_impl(self, env_mask=None):
            pass

        def _initialize_impl(self):
            pass

        def _invalidate_initialize_callback(self, event):
            pass

    s = {"a": _make(SB, wp, Reads)}
    M = FR.SensorMarks()
    for _ in range(5):
        M.mark(0.01, s)
    assert M.eager and not M.lazy and abs(s["a"].data - 0.05) < 1e-6


# ---------------------------------------------------------------------------------------------------------------- rigid clocks
def test_rigid_clock_replay_equals_the_step_sum():
    from rua.host2 import fastpaths_rest as FR

    class Data:
        def __init__(self):
            self._sim_timestamp = 0.0

        def update(self, dt):
            self._sim_timestamp += dt

    lazy, eager = Data(), Data()
    lc = FR._lazy_class(Data)
    v = lazy.__dict__.pop("_sim_timestamp")
    lazy.__class__ = lc
    L = []
    lazy.__dict__.update(_h3_ts=v, _h3_L=L, _h3_at=0)
    rnd = random.Random(5)
    for i in range(3000):
        dt = rnd.choice([1 / 120, 0.005, 1 / 7])
        L.append(dt)
        eager.update(dt)
        if rnd.random() < 0.05:
            assert lazy._sim_timestamp == eager._sim_timestamp
        if rnd.random() < 0.01:
            lazy._sim_timestamp = eager._sim_timestamp = 0.0
        if rnd.random() < 0.02:
            lazy.update(0.3)                                  # an eager update through the property
            eager.update(0.3)
    assert lazy._sim_timestamp == eager._sim_timestamp and isinstance(lazy, Data)


# ---------------------------------------------------------------------------------------------------------------- cap rest angles
def test_cap_rest_angle_kept_only_for_the_same_pose_bits(monkeypatch):
    import sys

    from rua.host2 import fastpaths_rest as FR

    rnd = random.Random(7)
    poses = np.zeros((4, 7), dtype=np.float32)
    poses[:, 6] = 1.0
    calls = {"n": 0}

    def pure(sem):
        q1, q2 = poses[sem.c][3:], poses[sem.k][3:]
        return float(np.arctan2(q2[2], q2[3]) - np.arctan2(q1[2], q1[3]))

    def angle0(sem, env_i=0):
        calls["n"] += 1
        return pure(sem)

    seen = []

    class CapRest:
        def sync(self, jcaps, CLm, hstate):
            seen.append([CLm._cap_joint_angle_deg(s, 0) for s in jcaps])

    CL = types.ModuleType("x.chemlab_embodied.clamps")
    CL._cap_joint_angle_deg, CL._CAPREST = angle0, CapRest()
    monkeypatch.setitem(sys.modules, "x.chemlab_embodied.clamps", CL)
    objs = [object() for _ in range(4)]

    class P:
        def __init__(self, env):
            self.rows = {(id(o), 0): i for i, o in enumerate(objs)}
            self.view = True

        def read(self):
            return poses.copy()

    monkeypatch.setattr(FR, "Poses", P)
    monkeypatch.delenv("HOST2_FAST_SHADOW", raising=False)
    assert FR.install_caprest_memo(None)["caprest_memo"] == "on"
    sems = [types.SimpleNamespace(parent_asset=objs[0], _cap=objs[1], c=0, k=1), types.SimpleNamespace(parent_asset=objs[2], _cap=objs[3], c=2, k=3)]
    for i in range(200):
        if rnd.random() < 0.3:
            j = rnd.randrange(4)
            poses[j, 3:] = np.float32(rnd.random()), 0, np.float32(rnd.random()), np.float32(rnd.random())
        CL._CAPREST.sync(sems, CL, {})
        assert seen[-1] == [pure(s) for s in sems]
    assert FR.R["caprest"]["kept"] > 0 and calls["n"] < 400
    assert CL._cap_joint_angle_deg(sems[0]) == pure(sems[0])  # outside a sync: the lab's function


# ---------------------------------------------------------------------------------------------------------------- composer flags
def test_a_touched_composer_puts_its_object_back(monkeypatch):
    wc = pytest.importorskip("isaaclab.utils.wrench_composer")
    from rua.host2 import fastpaths_rest as FR

    monkeypatch.setattr(wc.WrenchComposer, "__setattr__", wc.WrenchComposer.__setattr__)
    monkeypatch.setitem(FR._SB, "wc", False)
    FR._composer_patch()
    c = object.__new__(wc.WrenchComposer)
    dirty = set()
    c.__dict__["_h3_touch"] = (dirty, 7)
    c.other = 1
    assert not dirty
    c._active = False
    assert dirty == {7}
    dirty.clear()
    c._pf_clean = True
    assert dirty == {7}
    o = types.SimpleNamespace(_instantaneous_wrench_composer=types.SimpleNamespace(_active=False, _dirty=False),
                              _permanent_wrench_composer=types.SimpleNamespace(_active=False))
    o._instantaneous_wrench_composer._pf_clean = True
    assert FR._quiet(o)
    o._permanent_wrench_composer._active = True
    assert not FR._quiet(o)


def test_perf3_code_names_no_robot():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "rua/host2/fastpaths_rest.py").read_text().lower()
    words = ("unitree", "g1d", "g1_d", "g1-d", "h2plus", "h2_plus", "h2 plus", "dex3", "franka", "panda")
    assert not [w for w in words if w in text]


# ---------------------------------------------------------------------------------------------------------------- actuators
def test_fused_implicit_actuators_match_the_per_group_step(monkeypatch):
    pd = pytest.importorskip("isaaclab.actuators.actuator_pd")
    from rua.host2 import fastpaths_rest as FR

    class A:                                                   # the articulation class: only its actuator step is used
        device = "cpu"

    def per_group(self):                                       # the build's exact per-group step (perf_profile.apply_model), in torch
        for act in self.actuators.values():
            ji = act.joint_indices
            D = self._data
            ca = types.SimpleNamespace(joint_positions=D.joint_pos_target[:, ji], joint_velocities=D.joint_vel_target[:, ji],
                                       joint_efforts=D.joint_effort_target[:, ji])
            ca = act.compute(ca, joint_pos=D.joint_pos[:, ji], joint_vel=D.joint_vel[:, ji])
            if ji == slice(None) or ji is None:
                ji = self._ALL_JOINT_INDICES
            for src, dst in ((ca.joint_positions, self._joint_pos_target_sim), (ca.joint_velocities, self._joint_vel_target_sim),
                             (ca.joint_efforts, self._joint_effort_target_sim), (act.computed_effort, D.computed_torque),
                             (act.applied_effort, D.applied_torque), (getattr(act, "gear_ratio", None), D.gear_ratio),
                             (act.velocity_limit, D.soft_joint_vel_limits)):
                if src is not None:
                    dst.numpy()[:, ji.numpy()] = src.numpy()

    A._apply_actuator_model = per_group
    monkeypatch.setitem(FR._AM, "done", False)
    monkeypatch.delenv("HOST2_FAST_SHADOW", raising=False)
    FR.install_actuators(A)
    fused = A._apply_actuator_model
    rnd = torch.Generator().manual_seed(1)

    def make():
        a = object.__new__(A)
        n, J = 2, 7
        r = lambda *s: torch.randn(*s, generator=rnd)  # noqa: E731
        D = types.SimpleNamespace(joint_pos_target=r(n, J), joint_vel_target=r(n, J), joint_effort_target=r(n, J), joint_pos=r(n, J),
                                  joint_vel=r(n, J) * 1e-12, computed_torque=torch.zeros(n, J), applied_torque=torch.zeros(n, J),
                                  gear_ratio=torch.ones(n, J), soft_joint_vel_limits=torch.zeros(n, J))
        a.__dict__.update(_data=D, _ALL_JOINT_INDICES=torch.arange(J), _joint_pos_target_sim=torch.zeros(n, J),
                          _joint_vel_target_sim=torch.zeros(n, J), _joint_effort_target_sim=torch.zeros(n, J))
        acts = {}
        for name, ji in (("a", torch.tensor([0, 2, 5])), ("b", torch.tensor([1, 3, 4, 6]))):
            act = object.__new__(pd.ImplicitActuator)
            k = len(ji)
            act.__dict__.update(_joint_indices=ji, stiffness=r(n, k).abs() * 100, damping=r(n, k).abs(), effort_limit=r(n, k).abs(),
                                velocity_limit=r(n, k).abs(), computed_effort=torch.zeros(n, k), applied_effort=torch.zeros(n, k))
            acts[name] = act
        a.__dict__["actuators"] = acts
        return a

    x = make()
    import copy

    y = copy.deepcopy(x)
    fused(x)
    per_group(y)
    for k in ("computed_torque", "applied_torque", "gear_ratio", "soft_joint_vel_limits"):
        assert getattr(x._data, k).numpy().tobytes() == getattr(y._data, k).numpy().tobytes(), k
    for k in ("_joint_pos_target_sim", "_joint_vel_target_sim", "_joint_effort_target_sim"):
        assert getattr(x, k).numpy().tobytes() == getattr(y, k).numpy().tobytes(), k
    for n in ("a", "b"):
        assert x.actuators[n].applied_effort.numpy().tobytes() == y.actuators[n].applied_effort.numpy().tobytes()
    assert FR._AM["fused"] + FR._AM["fast"] >= 1               # (12-21: setting act_fast, default on, takes the call when it can)
