"""HOST2_STEP_LIGHT2 (rua/host2/steplight2.py): every part gives what the code before gives, bit for bit; the proof mode sees a wrong answer; off = the
code before itself."""
import importlib
import math
import random
import sys
import types

import numpy as np
import pytest

from rua.host2 import steplight2 as L
from rua.tests import test_rest_skip_1219 as lab

torch = lab.torch


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(L, "MODE", {p: "0" for p in L.PARTS})
    monkeypatch.setattr(L, "STATS", {p: dict(done=0, plain=0, compared=0, mismatches=0) for p in L.PARTS})
    monkeypatch.setattr(L, "NOTES", [])
    L._VIEWS.clear(), L._TV.clear(), L._L.clear()
    original = set(sys.modules)
    yield
    for k in set(sys.modules) - original:
        if k.startswith(("lab_rs_", "lab_l2_")):
            del sys.modules[k]


def test_modes():
    assert set(L.modes("0").values()) == {"0"} and set(L.modes("1").values()) == {"1"} and set(L.modes("shadow").values()) == {"shadow"}
    m = L.modes("scan,seat,shadow")
    assert m["scan"] == m["seat"] == "shadow" and m["launch"] == "0"


# ---- the slot rule: the build's own attachments.py -----------------------------------------------------------------------------------
@pytest.mark.parametrize("memo", [False, True])
def test_scan_is_the_labs(memo, capsys):
    A, _C, RS = lab._lab(lab.NEW, "lab_l2_slot")
    RS.set_mode("off")
    if memo:
        from rua.host2 import fastpaths as F
        F.SCAN["on"] = True
        A.SlotAttach._scan_slots = F._scan_memo(A.SlotAttach._scan_slots)
    f0 = A.SlotAttach._scan_slots
    want, _ = lab._slot_run(A, 1)
    for mode in ("1", "shadow"):
        L.MODE["scan"] = mode
        L.install_scan(A.SlotAttach, A)
        L.install_scan(A.SlotAttach, A)                      # twice is once
        assert A.SlotAttach._scan_slots._sl2_orig is f0
        got, _ = lab._slot_run(A, 1)
        assert got == want, mode
    s = L.STATS["scan"]
    assert s["done"] > 100 and s["plain"] > 20 and s["compared"] == s["done"] and s["mismatches"] == 0 and not L.NOTES, (s, L.NOTES)
    L.MODE["scan"] = "0"
    L.install_scan(A.SlotAttach, A)
    assert A.SlotAttach._scan_slots is f0


def test_scan_near_the_edge_and_tilted():
    """Items on and around the edge of what a slot takes, slots and items at any tilt: never [] where the lab names a slot."""
    A, _C, RS = lab._lab(lab.NEW, "lab_l2_edge")
    RS.set_mode("off")
    L.MODE["scan"] = "shadow"
    L.install_scan(A.SlotAttach, A)
    env, inst, items, rules = lab._slot_world(A, 1)
    rng, named = random.Random(5), 0
    for n in range(3000):
        r, i = rules[n % 2], rng.randrange(8)
        q = torch.tensor([rng.gauss(0, 1) for _ in range(4)])
        inst[n % 2].pose[0, 3:7] = q / q.norm()
        r.__dict__.pop("_scan_pose", None)
        k = rng.randrange(4)
        sp, sq = r._all_slot_poses()
        c = float(r._capture[k])
        u = torch.tensor([rng.gauss(0, 1) for _ in range(3)])
        q2 = torch.tensor([rng.gauss(0, 1) for _ in range(4)])
        pos = (sp[0, k] + u / u.norm() * rng.uniform(0.0, 3.2 * c + 0.05)).view(1, 3)
        name = r.object_names[i % len(r.object_names)]
        named += bool(r._scan_slots(i % len(r.object_names), r.cfg.objects[name], pos, (q2 / q2.norm()).view(1, 4), torch.tensor([True])))
    s = L.STATS["scan"]
    assert named > 100 and s["compared"] > 200 and s["mismatches"] == 0 and not L.NOTES, (named, s, L.NOTES)


def test_scan_blocked_refused_and_a_wrong_answer():
    A, _C, RS = lab._lab(lab.NEW, "lab_l2_blk")
    RS.set_mode("off")
    L.MODE["scan"] = "1"
    L.install_scan(A.SlotAttach, A)
    env, inst, items, rules = lab._slot_world(A, 1)
    r, far = rules[0], torch.tensor([[5.0, 5.0, 5.0]])
    q, yes = torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.tensor([True])
    spec = r.cfg.objects[r.object_names[1]]
    assert r._scan_slots(1, spec, far, q, yes) == [] and L.STATS["scan"]["done"] == 1
    r._blocked[0, 1] = 2
    assert r._scan_slots(1, spec, far, q, yes) == [2]
    r._blocked[0, 1] = -1
    r._seat_refused.add((0, 1, 3, "stand"))
    assert r._scan_slots(1, spec, far, q, yes) == [3]
    r._seat_refused.clear()
    r._capture[0] = 20.0                                     # a slot's reach changes
    assert 0 in r._scan_slots(1, spec, far, q, yes)
    r._capture[0] = 0.02
    assert r._scan_slots(1, spec, far, q, yes) == []
    assert r._scan_slots(1, spec, far * float("nan"), q, yes) == r._scan_slots._sl2_orig(r, 1, spec, far * float("nan"), q, yes)


# ---- the caps: the build's own caps.py -----------------------------------------------------------------------------------------------
def test_seat_is_the_labs(capsys):
    _A, C, RS = lab._lab(lab.NEW, "lab_l2_cap")
    f0 = C.ScrewCap.seat_pose_w
    want, _ = lab._cap_run(C, 1)
    for mode in ("1", "shadow"):
        L.MODE["seat"] = mode
        L.install_seat(C.ScrewCap)
        got, _ = lab._cap_run(C, 1)
        assert got == want, mode
    s = L.STATS["seat"]
    assert s["done"] > 100 and s["compared"] == s["done"] and s["mismatches"] == 0 and not L.NOTES, (s, L.NOTES)
    L.MODE["seat"] = "0"
    L.install_seat(C.ScrewCap)
    assert C.ScrewCap.seat_pose_w is f0


def test_seat_is_not_given_away_and_follows_one_bit():
    _A, C, _RS = lab._lab(lab.NEW, "lab_l2_cap2")
    L.MODE["seat"] = "1"
    L.install_seat(C.ScrewCap)
    env, conts, caps, sems, pins = lab._cap_world(C, 1)
    f0, s = C.ScrewCap.seat_pose_w._sl2_orig, sems[1]
    p, q = s.seat_pose_w()
    p += 1.0
    q *= 0.0                                                 # the caller may write into what it was given
    assert all(torch.equal(a, b) for a, b in zip(s.seat_pose_w(), f0(s)))
    conts[1].pose[0, 0] = float(np.nextafter(np.float32(conts[1].pose[0, 0]), np.float32(9)))
    assert all(torch.equal(a, b) for a, b in zip(s.seat_pose_w(), f0(s)))
    s._seat_pos[2] += 0.01
    assert all(torch.equal(a, b) for a, b in zip(s.seat_pose_w(), f0(s)))


# ---- what the moving parts of instruments carry: the build's own occupant_follow.py ----------------------------------------------------
class _Art:
    def __init__(self, n):
        self.X = torch.zeros((1, n, 7))
        self.X[..., 6] = 1.0
        self.data = types.SimpleNamespace()
        a = self

        class D:
            body_link_pose_w = property(lambda s: a.X)
            body_link_pos_w = property(lambda s: a.X[..., :3])
            body_link_quat_w = property(lambda s: a.X[..., 3:7])
            body_lin_vel_w = body_link_lin_vel_w = property(lambda s: torch.zeros(a.X.shape[:2] + (3,)))
            body_ang_vel_w = body_link_ang_vel_w = property(lambda s: torch.zeros(a.X.shape[:2] + (3,)))
        self.data = D()


def _follow(tag):
    d = lab.BUILDS / lab.NEW / lab.EMB
    if not (d / "occupant_follow.py").exists():
        pytest.skip("the lab build is not on this machine")
    for name, path in ((tag, []), (tag + ".chemlab_embodied", [str(d)])):
        m = types.ModuleType(name)
        m.__path__ = path
        sys.modules[name] = m
    X = types.ModuleType(tag + ".chemlab_embodied.crosswalk")
    X.asset_spec = lambda a: {"vial": {"height_m": 0.04, "base_offset_m": 0.02}, "tube": {"height_m": 0.12, "base_offset_m": 0.0}}[a]
    sys.modules[X.__name__] = sys.modules[tag + ".chemlab_embodied"].crosswalk = X
    return importlib.import_module(tag + ".chemlab_embodied.occupant_follow")


def _follow_world(O):
    arts = [_Art(3), _Art(2)]
    arts[1].X[0, :, 0] = 2.0
    f = O.OccupantFollow.__new__(O.OccupantFollow)
    names = [f"c{i}" for i in range(7)]
    bodies = {n: lab._Body([0.3 * i, 1.0, 1.0], 1) for i, n in enumerate(names)}
    sc = lab._Scene(bodies)
    sc._articulations, sc._rigid_objects, sc._sensors, sc._extras = {"i0": arts[0], "i1": arts[1]}, bodies, {}, {}
    sc.env_origins = torch.zeros((1, 3))
    rules = {}
    for r in range(2):
        rules[f"i{r}/SlotAttach"] = types.SimpleNamespace(object_names=names[r:], slot_names=["a", "b", "z"], attached=torch.full((1, 7), -1), _blocked=torch.full((1, 7), -1),
                                                          _api_detach=set())
    f.env = types.SimpleNamespace(scene=sc, semantic_manager=types.SimpleNamespace(full_semantic_predicates=rules))
    f.scene = types.SimpleNamespace(containers={n: n for n in names[:6]}, assets={n: "tube" if i % 3 == 0 else "vial" for i, n in enumerate(names)})
    f.ex, f.e, f._fc, f.joints, f.syncs, f.log, f._was_held = types.SimpleNamespace(), 0, None, {}, {}, [], set()
    f.slots = [{"iid": f"i{a}", "art": arts[a], "body": b, "link": f"l{b}", "p_link": (0.0, 0.0, 0.1), "up_link": (0.0, 0.0, 1.0), "occupant": None, "hang": h,
                "slot": {"name": n, "kind": "hole"}} for a, b, n, h in ((0, 1, "a", False), (0, 2, "b", True), (1, 0, "a", False), (1, 1, "b", False))]
    f.hand = set()
    return f, arts, bodies, rules


def _follow_run(O, seed, steps=1500):
    f, arts, bodies, rules = _follow_world(O)
    C, rng, out = type(f), random.Random(seed), []

    def on(self, k, name, why, pose=None):
        self.joints[name] = {"on": True, "slot": k, "rel": O._mv(O._mt(self._link(self.slots[k])[1]), O._sub(tuple(bodies[name].pose[0, :3].tolist()), self._link(self.slots[k])[0]))}
        self.slots[k]["occupant"] = name
        out.append(("on", k, name, repr(why)))
        self._slot_attach_let_go(name, self.slots[k]["iid"], self.slots[k]["slot"]["name"])

    old = {n: vars(C)[n] for n in ("_joint_on", "_joint_off", "_held", "_seat_capture") if n in vars(C)}

    def off(self, name, why):                                # (the lab's own less the USD joint)
        self.joints[name]["on"] = False
        self.slots[self.joints[name]["slot"]]["occupant"] = None
        if self._fc is not None:
            self._fc.clear()
        out.append(("off", name, why))

    C._joint_on, C._joint_off, C._held, C._seat_capture = on, off, lambda self, name: name in self.hand, lambda self, k, name: None
    try:
        for t in range(steps):
            n = rng.choice(list(bodies))
            k = rng.randrange(12) % 10 if rng.random() < 0.8 else 0
            if k == 0:                                       # at a seat, or a little beside it
                s = rng.choice(f.slots)
                p = s["art"].X[0, s["body"], :3] + torch.tensor([rng.uniform(-.012, .012), rng.uniform(-.012, .012), 0.1 + rng.uniform(-.02, .03)])
                bodies[n].pose[0, :3] = p + torch.tensor([0.0, 0.0, 0.0 if f.scene.assets[n] == "tube" else 0.02])
                bodies[n].pose[0, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
            elif k == 1:
                bodies[n].pose[0, :3] = torch.tensor([rng.uniform(0, 2), 1.0, 1.0])
            elif k == 2:                                     # an instrument's part moves
                a = rng.choice(arts)
                a.X[0, rng.randrange(a.X.shape[1]), :3] += torch.tensor([rng.uniform(-.01, .01), 0.0, 0.0])
            elif k == 3:
                f.hand ^= {n}
            elif k == 4:
                f.scene.containers.pop(n, None) if n in f.scene.containers else f.scene.containers.update({n: n})
            elif k == 5:
                bodies[n].vel[0, 0] = rng.choice((0.0, 0.2))
            elif k == 6:
                f.scene.assets[n] = rng.choice(("tube", "vial"))
            elif k == 7:
                for r in rules.values():
                    if n in r.object_names:
                        r.attached[0, r.object_names.index(n)] = rng.choice((-1, 0, 1))
            elif k == 8:
                f.slots[rng.randrange(4)]["hang"] = rng.random() < 0.5
            for _ in range(rng.randrange(1, 4)):
                f.update()
            out.append((sorted((n_, j["slot"], j["on"]) for n_, j in f.joints.items()), [s["occupant"] for s in f.slots], sorted(f._was_held),
                        [(sorted(r._api_detach), r._blocked.tolist()) for r in rules.values()], len(f.log)))
            for r in rules.values():
                r._api_detach.clear()
    finally:
        for n_ in ("_joint_on", "_joint_off", "_held", "_seat_capture"):
            setattr(C, n_, old[n_]) if n_ in old else delattr(C, n_)
    return out


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_follow_is_the_labs(seed, capsys):
    O = _follow("lab_l2_follow")
    want = _follow_run(O, seed)
    assert sum(1 for e in want if e[0] == "on") > 4
    for mode in ("1", "shadow"):
        L.MODE["follow"] = mode
        L.install_follow(O.OccupantFollow)
        assert _follow_run(O, seed) == want, mode
    s = L.STATS["follow"]
    assert s["done"] > 1000 and s["compared"] > 1000 and s["mismatches"] == 0 and not L.NOTES, (s, L.NOTES)
    L.MODE["follow"] = "0"
    L.install_follow(O.OccupantFollow)
    assert not hasattr(O.OccupantFollow._scan_prep, "_sl2_orig")


def test_follow_proof_mode_sees_a_wrong_answer(monkeypatch, capsys):
    O = _follow("lab_l2_follow2")
    f, arts, bodies, rules = _follow_world(O)
    monkeypatch.setattr(O.OccupantFollow, "_held", lambda self, n: False)
    L.MODE["follow"] = "shadow"
    L.install_follow(O.OccupantFollow)
    f.update()
    f.update()
    assert L.STATS["follow"]["compared"] and not L.STATS["follow"]["mismatches"]
    for m in f.__dict__["_sl2_far"]:                         # the memory says 'none in reach' of a container that stands in a seat
        g, o, p, a = f._sl2_far[m]
        bodies[m].pose[0, :3] = arts[0].X[0, 1, :3] + torch.tensor([0.0, 0.0, 0.1])
        f._sl2_far[m] = (g, o, lab.torch.Tensor.numpy(bodies[m].pose).tobytes(), a)
        break
    monkeypatch.setattr(O.OccupantFollow, "_joint_on", lambda self, *a: None)
    f.update()
    assert L.STATS["follow"]["mismatches"] == 1


# ---- kernels ---------------------------------------------------------------------------------------------------------------------------
def test_launch_gives_the_same_arrays():
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    wp.init()

    @wp.kernel(module="unique")
    def axpy(a: wp.array(dtype=wp.float32), k: wp.float32, n: wp.int32, out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = a[i] * k + wp.float32(n)

    l0 = wp.launch
    try:
        for mode in ("1", "shadow"):
            L._L.clear()
            L.STATS["launch"].update(done=0, plain=0, compared=0, mismatches=0)
            L.MODE["launch"] = mode
            L.install_launch(wp)
            L.install_launch(wp)
            assert wp.launch._sl2_orig is l0
            a, o = [wp.array(np.arange(5, dtype=np.float32) + j, device="cpu") for j in range(2)], wp.zeros(5, dtype=wp.float32, device="cpu")
            t = torch.arange(5, dtype=torch.float32)
            for n in range(30):
                x, k, m = a[n % 2], float(n % 3), n % 2
                x.numpy()[:] += 1.0                          # new numbers in the same array
                wp.launch(axpy, dim=5, inputs=[x, k, m], outputs=[o], device="cpu")
                assert np.array_equal(o.numpy(), x.numpy() * np.float32(k) + m)
            wp.launch(axpy, dim=3, inputs=[a[0], 7.0, 1], outputs=[o], device="cpu")                                   # fewer
            assert np.array_equal(o.numpy()[:3], a[0].numpy()[:3] * 7 + 1) and o.numpy()[4] != a[0].numpy()[4] * 7 + 1
            wp.launch(axpy, dim=0, inputs=[a[0], 7.0, 1], outputs=[o], device="cpu")
            assert wp.launch(axpy, dim=5, inputs=[a[0], 7.0, 1], outputs=[o], device="cpu", record_cmd=True) is not None  # asked for by the caller: as before
            wp.launch(axpy, dim=5, inputs=[wp.from_torch(t), 2.0, 0], outputs=[o], device="cpu")
            assert np.array_equal(o.numpy(), t.numpy() * 2)
            s = L.STATS["launch"]
            assert (s["done"] if mode == "1" else s["compared"]) >= 20 and s["mismatches"] == 0, s
            tape = wp.Tape()
            with tape:                                       # a tape records: as before
                wp.launch(axpy, dim=5, inputs=[a[0], 2.0, 0], outputs=[o], device="cpu")
            assert len(tape.launches) == 1
    finally:
        L.MODE["launch"] = "0"
        L.install_launch(wp)
    assert wp.launch is l0


def test_another_warp_is_left_alone(monkeypatch):
    wp = types.SimpleNamespace(launch=types.FunctionType((lambda *a, **k: 7).__code__, {"__name__": "lab_l2_warp"}))
    wp.launch.__module__ = "lab_l2_warp"
    sys.modules["lab_l2_warp"] = m = types.ModuleType("lab_l2_warp")
    m.runtime = types.SimpleNamespace(tape=None)             # (no _apic_capture)
    l0 = wp.launch
    L.MODE["launch"] = "1"
    with pytest.raises(AttributeError):
        L.install_launch(wp)
    assert wp.launch is l0


# ---- the rest ----------------------------------------------------------------------------------------------------------------------------
def test_world_and_hits():
    b = {f"b{i}": lab._Body([i, 0.0, 1.0], 1) for i in range(4)}
    rob = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=torch.zeros((1, 5)), root_link_pose_w=torch.zeros((1, 7)), root_link_pos_w=torch.zeros((1, 3))))
    sc = lab._Scene({**b, "robot": rob})
    sc.env_origins = torch.tensor([[1.0, 0.0, 0.0]])

    class Raw:
        rows = {(id(b["b1"]), 0): 0, (id(b["b3"]), 0): 1}

        def read(self):
            return np.concatenate([np.concatenate((b[k].pose.numpy(), b[k].vel.numpy()), axis=1) for k in ("b1", "b3")]).view(np.int32)

    sc._host2_rule_raw = Raw()

    class Ex:
        env, calls = types.SimpleNamespace(scene=sc), 0

        def _diverged_now(self):
            Ex.calls += 1
            names = self._div_names = getattr(self, "_div_names", None) or list(b) + ["robot"]
            for k in names:
                p = sc[k].data.root_link_pos_w[0] - sc.env_origins[0]
                if not torch.isfinite(p).all() or p.norm() > 100.0:
                    return k
            return None if torch.isfinite(rob.data.joint_pos).all() else "robot joints"

    f0 = Ex._diverged_now
    for mode in ("1", "shadow"):
        L.MODE["world"] = mode
        L.install_world(Ex, types.SimpleNamespace(DIVERGED_M=100.0, ROBOT="robot"))
        x = Ex()
        for k, v in ((None, 0), ("b1", 101.5), ("b3", float("nan")), ("b2", 101.5), ("b0", float("inf")), ("b1", 100.999995), ("j", float("nan")), (None, 0)):
            if k == "j":
                rob.data.joint_pos[0, 2] = v
            elif k:
                was = b[k].pose.clone()
                b[k].pose[0, 0] = v
            assert x._diverged_now() == f0(x), (mode, k, v)
            if k == "j":
                rob.data.joint_pos[0, 2] = 0.0
            elif k:
                b[k].pose[:] = was
        assert L.STATS["world"]["mismatches"] == 0 and not L.NOTES, L.NOTES
    assert L.STATS["world"]["done"] and L.STATS["world"]["compared"]

    class S:
        calls = 0

        def _key_of_path(self, path):
            S.calls += 1
            if getattr(self, "_keys_by_path", None) is None:
                self._keys_by_path = [("/w/a", "a")]
            return next((k for p, k in self._keys_by_path if path == p or path.startswith(p + "/")), None)

    L.MODE["hits"] = "1"
    L.install_hits(S)
    s = S()
    assert [s._key_of_path(p) for p in ("/w/a/b", "/w/a/b", "/w/ab", "/w/ab")] == ["a", "a", None, None] and S.calls == 2
    s._keys_by_path = [("/w/ab", "z")]                       # another list: asked anew
    assert s._key_of_path("/w/ab") == "z" and s._key_of_path("/w/a/b") is None


@pytest.mark.parametrize("pad_stop,carry", [(False, False), (True, True), (False, True), (True, False)])
def test_joined(pad_stop, carry):
    st, caps = {}, []
    z = lambda: torch.zeros((1,), dtype=torch.bool)          # noqa: E731
    for _ in range(4):
        s = types.SimpleNamespace(_cap=1, _ee=1, _robot=1, _grip_ids=[1], _grip=z(), on=torch.ones((1,), dtype=torch.bool))
        caps.append(s)
        st[id(s)] = {"on": z(), "still": z(), "latched": z(), "stop_set": z(), "stop": 1, "ucarry": z(), "prev_on": torch.ones((1,), dtype=torch.bool), "uc_said": False}

    def before(cs):                                          # the plain meaning of fastpaths.joined_np
        for s in cs:
            d = st.get(id(s))
            if d is None or s._cap is None or s._ee is None or s._robot is None or s._grip_ids is None:
                return False, False
            if pad_stop and (d.get("stop_set") is None or d.get("stop") is None):
                return False, False
            if carry and (d.get("prev_on") is None or d.get("ucarry") is None or d["prev_on"].shape != s.on.shape or d["ucarry"].shape != s.on.shape):
                return False, False
        for s in cs:
            d = st[id(s)]
            if any(bool(x.any()) for x in [s._grip, d["on"], d["still"], d["latched"]] + ([d["stop_set"]] if pad_stop else []) + ([d["ucarry"]] if carry else [])):
                return False, False
        return True, (not carry) or all(not st[id(s)]["uc_said"] and torch.equal(st[id(s)]["prev_on"], s.on) for s in cs)

    f, rng, seen = L.joined(st, pad_stop, carry, before), random.Random(2), set()
    for n in range(1500):
        L.MODE["joined"] = ("1", "shadow", "0")[n % 3]
        s = rng.choice(caps)
        d, k = st[id(s)], rng.choice(("on", "still", "latched", "stop_set", "ucarry", "prev_on", "_grip", "son", "uc_said", "none", "calm", "calm", "calm", "calm"))
        v = rng.random() < 0.3
        if k == "calm":
            for x in caps:
                x._grip, x._cap = z(), 1
                st[id(x)].update(on=z(), still=z(), latched=z(), stop_set=z(), ucarry=z(), prev_on=x.on.clone(), uc_said=False, stop=1)
        elif k in ("_grip", "son"):
            a = "on" if k == "son" else k
            if rng.random() < 0.5:
                getattr(s, a)[0] = v                         # in place
            else:
                setattr(s, a, torch.tensor([v]))             # another tensor
        elif k == "uc_said":
            d[k] = v
        elif k == "none":
            rng.choice((lambda: setattr(s, "_cap", None), lambda: d.update(stop=None), lambda: d.update(prev_on=None), lambda: d.update(stop_set=None)))()
        elif d[k] is not None:
            if rng.random() < 0.5:
                d[k][0] = v
            else:
                d[k] = torch.tensor([v])
        got = f(caps)
        assert got == before(caps), (n, k)
        seen.add(got)
    j = L.STATS["joined"]
    assert j["done"] > 200 and j["compared"] > 200 and j["mismatches"] == 0 and len(seen) >= (3 if carry else 2), (j, seen)


def test_names_no_robot():
    t = open(L.__file__).read().lower()
    assert not any(w in t for w in ("unitree", "g1d", "dex3", "franka", "_h2"))
