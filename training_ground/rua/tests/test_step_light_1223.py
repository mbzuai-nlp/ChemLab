"""HOST2_STEP_LIGHT (rua/host2/steplight.py) and HOST2_ARM_FAST (rua/bodies/unitree_g1d_dex3/armfast.py) give the same bits as the code before."""
import types

import numpy as np
import pytest

from rua.host2 import steplight as SL


class Arr:
    """A CPU warp array as far as steplight looks at it."""

    def __init__(self, a):
        self.a = np.ascontiguousarray(np.asarray(a, np.float32))

    ptr = property(lambda s: s.a.__array_interface__["data"][0])

    def numpy(self):
        return self.a


class Data:
    device = "cpu"

    def __init__(self, n):
        self._sim_timestamp, self.v = 0.0, Arr(np.zeros((1, n)))
        self._previous_joint_vel, self._joint_acc = Arr(np.zeros((1, n))), types.SimpleNamespace(data=Arr(np.zeros((1, n))), timestamp=0.0)
        self.kernel = 0

    joint_vel = property(lambda s: s.v)

    @property
    def joint_acc(self):
        b = self._joint_acc
        if b.timestamp < self._sim_timestamp:
            self.kernel += 1
            b.data.a[:] = (self.v.a - self._previous_joint_vel.a) / np.float32(self._sim_timestamp - b.timestamp)
            self._previous_joint_vel.a[:] = self.v.a
            b.timestamp = self._sim_timestamp
        return b.data

    def update(self, dt):
        self._sim_timestamp += dt
        self.joint_acc


@pytest.fixture(autouse=True)
def _clean():
    yield
    SL.MODE.update({p: "0" for p in SL.PARTS})
    SL.install_acc(Data)


def test_modes():
    assert SL.modes("0") == SL.modes("") == {p: "0" for p in SL.PARTS}
    assert set(SL.modes("1").values()) == {"1"} and set(SL.modes("shadow").values()) == {"shadow"}
    assert SL.modes("acc,drives") == {"acc": "1", "slots": "0", "drives": "1", "stick": "0"} and SL.modes("slots,shadow")["slots"] == "shadow"


def test_acc_same_bits_and_no_kernel():
    a, b, rng = Data(7), Data(7), np.random.default_rng(0)
    old = Data.update
    vs = rng.normal(size=(50, 1, 7)).astype(np.float32)
    for v in vs:
        a.v.a[:] = v
        old(a, 1 / 120)
    SL.MODE["acc"] = "1"
    SL.install_acc(Data)
    for i, v in enumerate(vs):
        b.v.a[:] = v
        if i == 20:
            b.v = Arr(v)                                     # the buffer is another one from here on
        b.update(1 / 120)
    assert b.kernel == 0 and a.kernel == 50 and a._sim_timestamp == b._sim_timestamp and a._joint_acc.timestamp == b._joint_acc.timestamp
    assert a._joint_acc.data.a.tobytes() == b._joint_acc.data.a.tobytes() and a._previous_joint_vel.a.tobytes() == b._previous_joint_vel.a.tobytes()
    SL.MODE["acc"] = "0"
    SL.install_acc(Data)
    assert Data.update is old


def _bridge():
    class Host:
        def __init__(self):
            self.values, self.asked = {"door": 0.0, "lid": 1.0, "big": list(range(9))}, []

        def read(self, state_ids=None, evaluator=True):
            self.asked.append(state_ids)
            if state_ids and any(s not in self.values for s in state_ids):
                return {"status": "rejected"}
            return {"status": "succeeded", "observations": {k: {"value": v} for k, v in self.values.items() if state_ids is None or k in state_ids}}

    class Bridge:
        def __init__(self):
            self.env, self._mutations, self._read_cache, self.hosts = types.SimpleNamespace(common_step_counter=0), 0, {}, [Host()]

        def observations(self, env_id, evaluator=True):
            key = (self.env.common_step_counter, self._mutations)
            c = self._read_cache.get((env_id, evaluator))
            if c is None or c[0] != key:
                c = self._read_cache[(env_id, evaluator)] = (key, self.hosts[env_id].read(evaluator=evaluator).get("observations", {}))
            return c[1]

        def read_slot(self, env_id, state_id, evaluator=True):
            e = self.observations(env_id).get(state_id)
            return None if e is None else e.get("value")
    return Bridge


@pytest.mark.parametrize("mode", ["1", "shadow"])
def test_slots_ask_for_what_is_used(mode):
    B = _bridge()
    SL.MODE["slots"] = mode
    n0 = SL.STATS["slots"]["mismatches"]
    SL.install_slots(B)
    b = B()
    h = b.hosts[0]
    for k in range(30):
        b.env.common_step_counter = k
        h.values["door"] = 0.1 * k
        assert b.read_slot(0, "door") == 0.1 * k and b.read_slot(0, "nothing") is None
        if k > 10:
            assert b.read_slot(0, "lid") == 1.0
        if k == 15:
            h.values["door"] = 9.0
            b._mutations += 1                                # an order to the instrument within the step
            assert b.read_slot(0, "door") == 9.0
        if k == 20:
            b._read_cache.clear()
            assert b.read_slot(0, "door") == 0.1 * k and b.read_slot(0, "lid") == 1.0
        if k == 25:
            del h.values["lid"]                              # no longer reported
            b.env.common_step_counter = 100
            assert b.read_slot(0, "lid") is None and b.read_slot(0, "door") == 0.1 * k
            h.values["lid"] = 1.0
    assert SL.STATS["slots"]["mismatches"] == n0 and ["door"] in h.asked


def test_a_resting_drive_is_left_out_only_while_nothing_changed():
    n = 3
    D = types.SimpleNamespace(joint_pos_target=Arr(np.ones((1, n))), joint_vel_target=Arr(np.zeros((1, n))), joint_effort_target=Arr(np.zeros((1, n))))
    P, V = Arr(np.ones((1, n))), Arr(np.zeros((1, n)))
    view = types.SimpleNamespace(get_dof_position_targets=lambda: P, get_dof_velocity_targets=lambda: V)
    art = types.SimpleNamespace(_data=D, root_view=view, _joint_pos_target_sim=Arr(np.ones((1, n))), _joint_vel_target_sim=Arr(np.zeros((1, n))), _joint_effort_target_sim=Arr(np.zeros((1, n))))
    key = ("k",)
    drive = types.SimpleNamespace(previous=key)
    s = SL.Still(drive, art, key)
    assert s.holds(drive, art)
    for x in (D.joint_pos_target, D.joint_vel_target, D.joint_effort_target, P, V):       # the wish, or what PhysX has
        was = x.a.copy()
        x.a[0, 1] += 1e-6
        assert not s.holds(drive, art)
        x.a[:] = was
        assert s.holds(drive, art)
    drive.previous = None                                    # a wrench on it, or a command that went through
    assert not s.holds(drive, art)
    art._joint_pos_target_sim.a[0, 0] = 5.0                  # the staged command is not the wish: never short
    assert SL.Still(drive, art, key).key is None


@pytest.mark.parametrize("mode", ["1", "shadow"])
def test_stick_is_left_out_only_at_its_fixed_point(mode):
    """A stand-in friction rule with the same state: spring target, friction as written, slip."""
    import torch

    n = 4
    D = types.SimpleNamespace(joint_pos=Arr(np.ones((1, n))), joint_vel=Arr(np.zeros((1, n))), joint_pos_target=Arr(np.ones((1, n))))
    art, runs = types.SimpleNamespace(data=D), []

    def f0(art, rec):
        ids, st = rec[0], rec[3]
        runs.append(1)
        q = torch.from_numpy(D.joint_pos.a)[:, ids]
        if "k0" not in st:
            st.update(k0=1, tgt=q.clone(), fw=torch.ones_like(q), slip=torch.zeros(len(ids), dtype=torch.bool), rest=torch.zeros(len(ids)), switches=0)
        if st.pop("sync", False):
            st["tgt"] = q.clone()
        f = 1.0 - (q - st["tgt"]).abs()
        if bool(((f - st["fw"]).abs() > 0.005).any()):
            st["fw"][:] = f
            st["fwrites"] = st.get("fwrites", 0) + 1
        st["tgt"] = torch.where(st["slip"], q, st["tgt"])
        D.joint_pos_target.a[:, ids] = st["tgt"].numpy()

    mod = types.SimpleNamespace(stick_step3=f0)
    SL.MODE["stick"] = mode
    SL.install_stick(mod)
    rec, bad = ([1, 2], None, None, {}, None), SL.STATS["stick"]["mismatches"]
    go = lambda k: [mod.stick_step3(art, rec) for _ in range(k)]
    go(6)
    rest = len(runs)
    go(10)
    assert len(runs) == (rest if mode == "1" else rest + 10) and (mode != "1" or rest <= 3)
    for change in (lambda: D.joint_pos.a.__setitem__((0, 1), 1.1), lambda: rec[3].__setitem__("sync", True), lambda: D.joint_pos_target.a.__setitem__((0, 2), 3.0),
                   lambda: D.joint_vel.a.__setitem__((0, 1), 0.2)):
        k = len(runs)
        change()
        go(1)
        assert len(runs) == k + 1
        go(5)
        assert D.joint_pos_target.a[0, 1:3].tobytes() == rec[3]["tgt"].numpy().tobytes()
    assert SL.STATS["stick"]["mismatches"] == bad


def test_arm_solver_same_bits():
    from rua.bodies.unitree_g1d_dex3 import armfast as AF, kin as KM, session as SM

    if AF.MODE != "0":
        pytest.skip("the code before is not there")
    s = object.__new__(SM.Session)
    K = s.K = KM.Kin()
    names = [n for n, j in K.joints.items() if j["type"] != "fixed"]
    s.J, s.lo, s.hi = {n: i for i, n in enumerate(names)}, np.array([K.joints[n]["lo"] for n in names]), np.array([K.joints[n]["hi"] for n in names])
    s.palm = {x: f"{x}_hand_palm_link" for x in ("left", "right")}
    s.arm = {x: [n for n in names if n.startswith(x) and n in K.ancestors(s.palm[x])] for x in s.palm}
    torso = [n for n in names if n in K.ancestors(s.palm["left"]) and not n.startswith("left")]
    s.pAc, s.RAc, at, rng, hit = np.array([0.01, 0.003, 0.2]), KM.rot_axis((0, 0, 1.0), 0.01), np.array([0.09, 0.0, 0.0]), np.random.default_rng(5), 0
    for i in range(14):
        q0 = {a: float(rng.uniform(max(l, -1.0), min(h, 1.0))) if h > l else 0.0 for a, l, h in zip(names, s.lo, s.hi)}
        sides = ("left", "right") if i % 7 == 0 else ("left",) if i % 2 else ("right",)
        ts = []
        for sd in sides:
            R = KM.rotvec_to_mat(rng.uniform(-1, 1, 3))
            ts.append(SM._Task(sd, at, np.zeros(3), R, np.array([rng.uniform(0.2, 0.6), rng.uniform(0, 0.4) * (1 if sd == "left" else -1), rng.uniform(0.7, 1.3)]), R))
        joints = torso + [n for sd in sides for n in s.arm[sd]]
        a = s._ik_model(ts, joints, q0, iters=60, seeds=s._seeds(set(sides)))
        b = AF.ik_model(s, ts, joints, q0, 60, s._seeds(set(sides)))
        hit += a[0]
        assert AF.equal(a, b)
        T, F = K.fk(a[1], [s.palm[sides[0]]])
        assert AF._bits(K.fk(a[1], [s.palm["left"]])) == AF._bits(AF.fk(K, a[1], [s.palm["left"]]))
        pt = T[s.palm[sides[0]]][1] + 0.05
        assert K.jac(F, s.palm[sides[0]], pt, joints).tobytes() == AF.jac(K, F, s.palm[sides[0]], pt, joints).tobytes()
    assert 0 < hit < 14


def test_finger_touch_same_answer():
    from rua.bodies.unitree_g1d_dex3 import armfast as AF, session as SM

    rng, s = np.random.default_rng(2), object.__new__(SM.Session)
    links = {x: {f: [f"{x}_{f}_{i}" for i in range(3)] for f in ("thumb", "index", "middle")} for x in ("left", "right")}
    names = [l for x in links.values() for ls in x.values() for l in ls] + ["palm"]
    s.finger_links, s.si, s.obj_names = links, {l: i for i, l in enumerate(names)}, ["vial", "vial_cap", "beaker", "flask", "flask_cap", "rack"]
    s.fitted = lambda name: []
    old = SM.Session._finger_on
    new, seen = AF.finger_on(old), 0
    for i in range(300):
        m = np.where(rng.random((len(names), 6, 1)) < (0.02, 0.2, 0.0)[i % 3], rng.normal(size=(len(names), 6, 3)) * 5.0, -0.0)
        s.f_mat, s.f_obj = m, rng.normal(size=(6, 3)) * (0.01 if i % 2 else 3.0)
        for side in links:
            for o in s.obj_names:
                a, b = old(s, side, o), new(s, side, o)
                seen += any(a.values())
                assert AF._bits(a) == AF._bits(b)
    assert seen > 100
