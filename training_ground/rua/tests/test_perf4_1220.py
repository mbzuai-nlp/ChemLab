"""rua/host2/fastpaths_rules.py against the lab's own slot rule.  The scripted scene of test_rest_skip_1219 (a hand that
picks items up, carries them, sets them into slots; pushes; an instrument and a slot that move; API detach; resets; 1 and 2 envs) is
run through the build without the rest skip, and through the build with it plus this file's batched 'has the item moved' test and
slot pose memo - on and in proof mode.  Every state the rule keeps, every write and every printed line has to be the same at every
step, bit for bit; proof mode counts 0 differences; a forged raw row is caught."""
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rua.tests import test_rest_skip_1219 as T  # noqa: E402 - the scene and the build loader of the rest-skip test


class _FakeRaw:
    """fastpaths_rules.Raw over the test scene's bodies (their pose / velocity tensors are what the 'simulator' holds)."""

    def __init__(self, bodies, n):
        self.bodies = bodies
        self.rows = {}
        for b in bodies:
            for e in range(n):
                self.rows[(id(b), e)] = len(self.rows)
        self.view = True
        self.forge = None

    def read(self):
        tr = np.concatenate([b.pose.numpy() for b in self.bodies]).astype(np.float32)
        ve = np.concatenate([b.vel.numpy() for b in self.bodies]).astype(np.float32)
        X = np.concatenate((tr, ve), axis=1).view(np.int32).copy()
        if self.forge is not None:
            self.forge(X)
        return X


def _install(F4, A, RS, raw, shadow):
    b0 = getattr(RS.begin, "_h4_orig", None) or RS.begin
    RS.begin = F4._begin(RS, b0, raw, shadow)
    f0 = A.SlotAttach.__dict__["_all_slot_poses"]
    f0 = getattr(f0, "_h4_orig", f0)
    A.SlotAttach._all_slot_poses = F4._slot_pose_memo(f0, shadow)
    return b0, f0


def _reset_stats(RS, F4):
    for k, v in RS.STATS.items():
        RS.STATS[k] = [] if isinstance(v, list) else (None if k == "first_mismatch" else 0)
    for d in F4.R4.values():
        if isinstance(d, dict):
            for k in d:
                d[k] = 0
    F4.R4["first_mismatch"] = None
    F4.R4["notes"].clear()


def _run(A, n, hold_only, raw_box, before=None):
    world = {}
    orig = T._slot_world

    def world_hook(A_, n_, g):
        env, inst, items, rules = orig(A_, n_, g)
        world["raw"] = _FakeRaw(items + inst, n_)
        raw_box["raw"] = world["raw"]
        return env, inst, items, rules

    T._slot_world = world_hook
    try:
        return T._slot_run(A, n, grasp_hold_only=hold_only, before=before)
    finally:
        T._slot_world = orig


@pytest.mark.parametrize("n,hold_only", [(1, False), (2, False), (1, True)])
def test_batched_moved_test_and_slot_pose_memo_leave_what_the_lab_leaves(n, hold_only, capsys):
    from rua.host2 import fastpaths_rules as F4

    A0, _C0, _none = T._lab(T.OLD, "lab_rs_old")
    A1, _C1, RS = T._lab(T.NEW, "lab_rs_new")
    want, _r = T._slot_run(A0, n, grasp_hold_only=hold_only)
    said0 = capsys.readouterr().out
    box = {}

    class _Proxy:                                    # the raw view is made per scene; the test's begin reads the current one
        rows = property(lambda s: box["raw"].rows)
        view = True

        def read(self):
            return box["raw"].read()

    for mode, shadow in (("on", False), ("shadow", True)):
        _reset_stats(RS, F4)
        b0, f0 = _install(F4, A1, RS, _Proxy(), shadow)
        RS.set_mode("on")
        try:
            got, _rules = _run(A1, n, hold_only, box)
        finally:
            RS.begin, A1.SlotAttach._all_slot_poses = b0, f0
            RS.set_mode("off")
        said = capsys.readouterr().out
        for t, (a, b) in enumerate(zip(want, got)):
            assert a == b, (mode, t, [k for x, y in zip(a, b) if isinstance(x, dict) for k in x if x[k] != y[k]])
        assert said == said0, mode
        st = F4.report()
        assert st["moved_test"]["mismatches"] == 0 and st["slot_poses"]["mismatches"] == 0, st
        if shadow:
            assert st["moved_test"]["compared"] > 100 and st["slot_poses"]["compared"] > 100, st
            assert st["moved_test"]["batched"] == 0
        else:
            assert st["moved_test"]["batched"] > 100 and st["slot_poses"]["kept"] > 100, st
            assert RS.report()["skipped"] > 0.6 * RS.report()["pairs"], RS.report()


def test_proof_mode_catches_a_forged_raw_row():
    """A raw row forged to read 'not moved' for an item that moved is reported by the proof mode."""
    from rua.host2 import fastpaths_rules as F4

    A1, _C1, RS = T._lab(T.NEW, "lab_rs_new")
    _reset_stats(RS, F4)
    box = {}

    class _Proxy:
        rows = property(lambda s: box["raw"].rows)
        view = True

        def read(self):
            return box["raw"].read()

    b0, f0 = _install(F4, A1, RS, _Proxy(), True)
    RS.set_mode("on")
    keep = {}

    def before(t, rules):
        raw = box["raw"]
        if t == 2:
            keep["row"] = raw.read()[raw.rows[(id(rules[0]._objects[1]), 0)]].copy()
        if t == 3:                                    # item 1 is pushed at t 3; the forged read keeps its old row
            r = raw.rows[(id(rules[0]._objects[1]), 0)]
            raw.forge = lambda X: X.__setitem__(r, keep["row"])
        if t == 4:
            raw.forge = None

    try:
        _run(A1, 1, False, box, before=before)
    finally:
        RS.begin, A1.SlotAttach._all_slot_poses = b0, f0
        RS.set_mode("off")
    st = F4.report()
    assert st["moved_test"]["mismatches"] >= 1 and st["first_mismatch"] is not None, st


def test_perf4_code_names_no_robot():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "host2" / "fastpaths_rules.py").read_text().lower()
    for w in ("g1", "h2", "unitree", "franka", "dex3", "panda"):
        assert w not in src, w


def test_clock_counts_steps_and_writes_and_keeps_each_callee():
    from rua.host2 import fastpaths_rules as F4

    class _Rigid:
        def write_root_pose_to_sim_index(self, x, render=None):
            return ("pose", x)

        def write_data_to_sim(self):
            return "data"

    class _Sim:
        def step(self, render=False):
            return ("step", render)

    sim = _Sim()
    env = types.SimpleNamespace(sim=sim, scene=types.SimpleNamespace(rigid_objects={"a": _Rigid()}))
    F4._hook_clock(env)
    c0 = dict(F4.CLOCK)
    assert sim.step(render=False) == ("step", False) and F4.CLOCK["steps"] > c0["steps"]
    o = env.scene.rigid_objects["a"]
    assert o.write_root_pose_to_sim_index(1) == ("pose", 1) and o.write_data_to_sim() == "data" and F4.CLOCK["writes"] > c0["writes"]
    F4._hook_clock(env)                                   # idempotent
    assert sim.step(render=True) == ("step", True)


# ---- verb snapshot memo (setting snap_reuse) ----------------------------------------------------------------------------------------
class _Art:
    def __init__(self):
        self.data = types.SimpleNamespace(root_link_pose_w=torch.zeros((1, 7)), joint_pos=torch.zeros((1, 3)))


class _Inner:
    """An executor as rua/isaac/checks.snapshot reads it: handled, where(), pose(), tilt_deg(), held()."""

    def __init__(self, art):
        self.art, self.handled, self.calls, self.boom = art, ["a", "b", "c"], 0, set()
        self.env = types.SimpleNamespace(scene=types.SimpleNamespace(rigid_objects={}, articulations={"inst": art}))

    def where(self, n):
        self.calls += 1
        if n in self.boom:
            raise RuntimeError("no pose")
        j = float(self.art.data.joint_pos[0, 0])
        return ({"station": "bench", "spot": n}, f"{n} on the bench at {j:.3f}", {})

    def pose(self, n):
        return torch.tensor([1.0, 2.0, float(self.art.data.joint_pos[0, 1])]), torch.tensor([0.0, 0.0, 0.0, 1.0])

    def tilt_deg(self, q):
        return 0.0

    def held(self, n):
        return n == "c" and float(self.art.data.joint_pos[0, 2]) > 0.5


def _snap_setup(monkeypatch, shadow=False):
    from rua.host2 import fastpaths_rules as F4
    from rua.host2 import scene as SC
    from rua.isaac import checks as CH

    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])
    if shadow:
        monkeypatch.setenv("HOST2_FAST_SHADOW", "1")
    s0 = getattr(CH.snapshot, "_h4_orig", CH.snapshot)
    monkeypatch.setattr(CH, "snapshot", s0)
    for k in F4.SNAP:
        F4.SNAP[k] = 0 if k != "on" else False
    F4.R4["first_mismatch"] = None
    F4.install_snapshot_memo()
    return F4, CH, s0


def test_snapshot_memo_gives_the_labs_entries_and_works_anew_on_any_change(monkeypatch):
    F4, CH, s0 = _snap_setup(monkeypatch)
    art = _Art()
    inner = _Inner(art)
    a = CH.snapshot(inner, skip=["a"])
    assert a == s0(_Inner(art), skip=["a"]) and inner.calls == 2
    b = CH.snapshot(inner, skip=["b"])                       # nothing changed: a and c kept, only a worked out
    assert b == s0(_Inner(art), skip=["b"]) and inner.calls == 3 and F4.SNAP["kept"] == 1
    b["a"]["pos"][0] = 99.0                                   # a caller's change does not reach the kept entry
    assert CH.snapshot(inner) == s0(_Inner(art))
    for k in (0, 1, 2):                                       # one changed number anywhere in the scene: every entry anew
        art.data.joint_pos[0, k] = 0.7 + k
        n0 = inner.calls
        assert CH.snapshot(inner) == s0(_Inner(art)) and inner.calls == n0 + 3
    inner.boom.add("b")
    art.data.joint_pos[0, 0] = 5.0
    e1 = CH.snapshot(inner)
    n0 = inner.calls
    assert "error" in e1["b"] and "error" in CH.snapshot(inner)["b"] and inner.calls == n0 + 1   # an entry that raised is asked again
    inner.boom.clear()
    F4.SNAP["on"] = False
    n0 = inner.calls
    assert CH.snapshot(inner) == s0(_Inner(art)) and inner.calls == n0 + 3       # off: the lab's snapshot


def test_snapshot_memo_proof_mode(monkeypatch):
    F4, CH, s0 = _snap_setup(monkeypatch, shadow=True)
    art = _Art()
    inner = _Inner(art)
    for k in range(6):
        if k == 3:
            art.data.joint_pos[0, 1] = 0.25
        assert CH.snapshot(inner) == s0(_Inner(art))
    assert F4.SNAP["compared"] >= 9 and F4.SNAP["mismatches"] == 0, F4.SNAP
    memo = inner.__dict__["_h4_snap"][1]                     # a forged kept entry is reported
    memo["a"]["text"] = "somewhere else"
    CH.snapshot(inner)
    assert F4.SNAP["mismatches"] == 1 and F4.R4["first_mismatch"]["snapshot"] == "a"


# ---- an earlier check: where() far-target filter ----------------------------------------------------------------------------------------------
def test_where_filter_gives_the_labs_answer(monkeypatch):
    import math
    import random
    import sys as _sys

    from rua.host2 import fastpaths_rules as F4

    class _T:
        def __init__(self, k, rw, kind, rot=None, tol=None):
            self.key, self.rest_w, self.kind, self.item_rot_w = k, rw, kind, rot
            self.grasp = {"seat_tol_m": tol} if tol else {}

    X = types.SimpleNamespace(asset_spec=lambda a: {"base_offset_m": 0.01, "radius_m": 0.02})

    class Ex:                                   # the lab's walk, in its shape: best within tolerance, else nearest on the level
        def __init__(self, pos, tilt, held, targets):
            self.P, self.tilt, self.h, self.T = pos, tilt, held, targets
            self.scene = types.SimpleNamespace(assets={n: n for n in pos})
            self.walked = 0

        def held(self, o):
            return self.h.get(o, False)

        def pose(self, o):
            return self.P[o], (0.0, 0.0, 0.0, 1.0)

        def tilt_deg(self, q):
            return self.tilt

        def _candidate_targets(self, o):
            return list(self.T)

        def where(self, obj):
            if self.held(obj):
                return "gripper"
            p, q = self.pose(obj)
            pw = tuple(float(c) for c in p)
            base_z = pw[2] - X.asset_spec(obj)["base_offset_m"]
            best = None
            for t in self._candidate_targets(obj):
                self.walked += 1
                dh = math.dist(pw[:2], t.rest_w[:2])
                dz = abs(base_z - t.rest_w[2])
                tol = 0.055 if t.kind == "pad" else 0.04
                if t.item_rot_w is not None and t.grasp.get("seat_tol_m"):
                    tol = t.grasp["seat_tol_m"] * 2.0
                if dh < tol and dz < 0.025 and (best is None or dh < best[1]):
                    best = (t, dh)
            if best:
                return best[0].key, round(best[1], 6)
            near = [(t, math.dist(pw[:2], t.rest_w[:2])) for t in self._candidate_targets(obj) if abs(base_z - t.rest_w[2]) < 0.025]
            near = [x for x in near if x[1] < 0.30]
            return (min(near, key=lambda x: x[1])[0].key, "near") if near else None

    mod = types.ModuleType("fake.chemlab_embodied.executor")
    mod.Ex, mod.X = Ex, X
    for k in list(_sys.modules):                  # another test's executor module: not this test's
        if k.endswith("chemlab_embodied.executor"):
            monkeypatch.delitem(_sys.modules, k)
    monkeypatch.setitem(_sys.modules, "fake.chemlab_embodied.executor", mod)
    w_lab = Ex.where
    try:
        assert F4.install_where_filter()["where_filter"] in ("on", "shadow")
        rnd = random.Random(5)
        for trial in range(300):
            T = [_T(f"t{i}", (rnd.uniform(-2, 2), rnd.uniform(-2, 2), rnd.choice((0.9, 0.91, 0.93, 1.2))),
                    rnd.choice(("pad", "seat")), rot=rnd.choice((None, 1)), tol=rnd.choice((None, 0.2))) for i in range(60)]
            pos = {"a": (rnd.uniform(-2, 2), rnd.uniform(-2, 2), rnd.choice((0.91, 0.92, 1.21)))}
            for tilt, held in ((3.0, False), (20.0, False), (3.0, True)):
                ex = Ex(pos, tilt, {"a": held}, T)
                assert ex.where("a") == w_lab(ex, "a"), trial
                assert "_candidate_targets" not in ex.__dict__
        assert F4.WHEREF["filtered"] > 0 and F4.WHEREF["kept_targets"] < F4.WHEREF["targets"]
    finally:
        Ex.where = w_lab
        F4.WHEREF["on"] = False


def test_cap_turn_memo_is_the_hand_interfaces_turn_angle(monkeypatch):
    import numpy as np

    from rua.host2 import bodies as B
    from rua.host2 import session as S

    rnd = np.random.default_rng(3)

    def rot(v):
        th = float(np.linalg.norm(v))
        k = v / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

    class Ad(B.HandBody):
        HANDS = ("left", "right")

        def __init__(self):
            self.R = {h: rot(rnd.normal(size=3)) for h in self.HANDS}

        def grasp_pose_w(self, ses, hand):
            return np.zeros(3), self.R[hand], self.R[hand][:, 0]

    ad = Ad()
    ch = S.CapHand.__new__(S.CapHand)
    ch.ad, ch.bs = ad, None
    monkeypatch.setattr(S.CapHand, "TURN_MEMO", True)
    for _ in range(200):
        h = rnd.choice(ad.HANDS)
        Rl = rot(rnd.normal(size=3))
        k = rnd.normal(size=3)
        k = k / np.linalg.norm(k)
        got = ch._turn(7, h, k, Rl, ad.grasp_pose_w(None, h)[1])
        assert np.asarray(got, float).tobytes() == np.asarray(ad.turn_angle(None, h, k, Rl), float).tobytes()

    class Own(Ad):
        def turn_angle(self, ses, hand, axis_w, R0):
            return 1.25

    ch.ad = Own()
    assert ch._turn(7, "left", np.array([0.0, 0.0, 1.0]), np.eye(3), np.eye(3)) == 1.25     # a body's own turn_angle: asked as before


def test_candidate_list_is_the_labs_list(monkeypatch):
    """the candidate list (layout + instrument part kept, carrier walk on poses read once) is the lab's list, object by object."""
    import math
    import random
    import sys as _sys

    from rua.host2 import fastpaths_rules as F4

    rnd = random.Random(11)

    class T:
        def __init__(self, k):
            self.key, self.rest_w = k, (rnd.uniform(-1, 1), rnd.uniform(-1, 1), 0.9)

    class Sc:
        def __init__(self):
            self._target_cache = {}
            self.lays = {s: types.SimpleNamespace(station=s, items={f"{s}_pad:P{i}": types.SimpleNamespace(kind=rnd.choice(("pad", "clamp", "rack")))
                                                                     for i in range(6)}) for s in ("bench", "hood")}
            self.instruments = ["ika", "mt"]
            self.containers = {f"c{i}": f"o{i}" for i in range(12)}
            self.cid_of = {v: k for k, v in self.containers.items()}
            self.start_targets = {"c1": T("start")}
            self.current_locs = {}
            self.made = 0

        def target(self, loc, cid=None):
            ck = repr(sorted(loc.items())) + "|" + str(cid)
            if loc.get("on"):
                ck += "|" + repr(self.current_locs.get(loc["on"]))
            if ck not in self._target_cache:
                self.made += 1
                self._target_cache[ck] = None if rnd.random() < 0.2 else T(ck)
            return self._target_cache[ck]

        def cap_pad(self, st):
            return self.target({"cap_pad": st})

        def extra_candidates(self, cid):
            return [self.target({"seat": cid})]

    class Ex:
        def __init__(self, sc, P, held):
            self.scene, self.P, self.H = sc, P, held
            self.world = types.SimpleNamespace(bridges={"ika": types.SimpleNamespace(slots={"a": 1, "b": 2}), "mt": None})

        def pose(self, o):
            return self.P[o], (0.0, 0.0, 0.0, 1.0)

        def held(self, o):
            return self.H.get(o, False)

        def where(self, o):
            return ({"place": "p", "o": o}, "", {})

        def _candidate_targets(self, obj):          # the lab's lines (executor._candidate_targets)
            sc = self.scene
            cid = sc.cid_of.get(obj)
            out = []
            for lay in sc.lays.values():
                for k, it in lay.items.items():
                    if it.kind in ("pad", "clamp"):
                        place, pos = k.split(":")
                        t = sc.target({"place": place, "position": pos}, cid)
                        if t is not None:
                            out.append(t)
            if self.world is not None:
                for iid in sc.instruments:
                    br = self.world.bridges.get(iid)
                    for s in (getattr(br, "slots", {}) or {}):
                        t = sc.target({"instrument": iid, "slot": s}, cid)
                        if t is not None:
                            out.append(t)
            st = sc.start_targets.get(cid)
            if st is not None:
                out.append(st)
            out += self._on_carrier_targets(obj, cid)
            for lay in sc.lays.values():
                out.append(sc.cap_pad(lay.station))
            out += list(sc.extra_candidates(cid))
            out += _sys.modules["fake2.chemlab_embodied.where_places"].world_place_targets(self, cid)
            return out

        def _on_carrier_targets(self, obj, cid):      # the lab's lines
            sc = self.scene
            if self.__dict__.get("_on_guard") or cid is None:
                return []
            p, _ = self.pose(obj)
            out = []
            self._on_guard = True
            try:
                for ocid, oname in sc.containers.items():
                    if ocid == cid or oname == obj or self.held(oname):
                        continue
                    op, _ = self.pose(oname)
                    if math.dist((float(p[0]), float(p[1])), (float(op[0]), float(op[1]))) > 0.08 or float(op[2]) >= float(p[2]):
                        continue
                    cloc = self.where(oname)[0]
                    locs = sc.current_locs
                    had, keep = ocid in locs, locs.get(ocid)
                    locs[ocid] = dict(cloc)
                    try:
                        t = sc.target({"on": ocid}, cid)
                    finally:
                        if had:
                            locs[ocid] = keep
                        else:
                            locs.pop(ocid, None)
                    if t is not None:
                        out.append(t)
            finally:
                self._on_guard = False
            return out

    mod = types.ModuleType("fake2.chemlab_embodied.executor")
    mod.Ex, mod.WHERE_ON_NOW = Ex, True
    wp = types.ModuleType("fake2.chemlab_embodied.where_places")
    wp.world_place_targets = lambda ex, cid: [ex.scene.target({"wp": i}, cid) for i in range(3)]
    monkeypatch.setitem(_sys.modules, "fake2.chemlab_embodied.executor", mod)
    monkeypatch.setitem(_sys.modules, "fake2.chemlab_embodied.where_places", wp)
    base = Ex._candidate_targets

    def sync_wrap(f):                                 # the sync part's wrapper shape: the lab's list, then its own order
        def _candidate_targets(self, obj):
            out = f(self, obj)
            return sorted(out, key=lambda t: str(getattr(t, "key", "")))[::-1]

        _candidate_targets._phys1214_sync = True
        return _candidate_targets

    Ex._candidate_targets = sync_wrap(base)
    c_lab = sync_wrap(base)
    for k in list(_sys.modules):
        if k.endswith("chemlab_embodied.executor") and not k.startswith("fake2"):
            monkeypatch.delitem(_sys.modules, k)
    F4.CLOCK["on"] = True
    try:
        assert F4.install_candidates()["candidates"] in ("on", "shadow")
        sc = Sc()
        for rnd_round in range(40):
            P = {o: (rnd.uniform(0, 0.15), rnd.uniform(0, 0.15), rnd.uniform(0.8, 1.0)) for o in sc.containers.values()}
            H = {o: rnd.random() < 0.2 for o in P}
            F4.CLOCK["steps"] += 1
            ex = Ex(sc, P, H)
            for _pass in range(2):                   # the second pass: nothing changed - the kept parts are used
                for o in P:
                    ours = ex._candidate_targets(o)
                    lab = c_lab(ex, o)
                    assert [id(t) for t in ours] == [id(t) for t in lab]
        assert getattr(Ex._candidate_targets, "_phys1214_sync", False)      # the wrapper stays; the lab's list inside it is ours
        assert F4.CANDS["static_kept"] > 0 and F4.CANDS["poses_kept"] > 0
    finally:
        Ex._candidate_targets = base
        F4.CANDS["on"] = False
        F4.CLOCK["on"] = False
