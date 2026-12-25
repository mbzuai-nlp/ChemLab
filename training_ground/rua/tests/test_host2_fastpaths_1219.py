"""host2's exact idle fast path of the lab's cap hold (rua/host2/fastpaths.py), on the lab's own cap_hold.install with
a small stand-in scene: the state the lab's drive leaves and the state the fast path leaves are the same, step by step, and a cap
that is gripped / held / released takes the lab's path."""
from rua import where as WH
import importlib
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]


def _cap_hold():
    """The lab's cap_hold module of the default build (skipped when the build is not on this machine)."""
    root = Path(WH.SNAPSHOT.parent)      # where the launcher keeps its builds
    for base in [root / WH.SNAPSHOT.name / "matterix_root/source/matterix_tasks"]:
        f = base / "matterix_tasks" / "chemlab_embodied" / "cap_hold.py"
        if f.exists():
            return f
    return None


class _Data:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Obj:
    def __init__(self, data):
        self.data = data
        self.writes = 0

    def write_root_link_velocity_to_sim_index(self, **kw):
        self.writes += 1

    def write_joint_position_limit_to_sim_index(self, **kw):
        self.writes += 1


def _scene(n_caps=3):
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    class ScrewCap:  # the name cap_hold.install looks for
        pass

    sems = {}
    for i in range(n_caps):
        s = ScrewCap()
        s.cfg = types.SimpleNamespace(cap=f"cap{i}", capture_radial_m=0.01, capture_axial_m=0.03, capture_tilt_rad=0.35)
        s._cap = _Obj(_Data(root_link_pos_w=torch.tensor([[0.1 * i, 0.0, 1.0]]), root_link_quat_w=q.clone()))
        s._robot = _Obj(_Data(joint_pos=torch.tensor([[0.04, 0.04]]), joint_pos_target=torch.tensor([[0.04, 0.04]]),
                              joint_pos_limits=torch.tensor([[[0.0, 0.04], [0.0, 0.04]]])))
        s._ee = _Obj(_Data(target_pos_w=torch.tensor([[[0.1 * i, 0.0, 1.2]]]), target_quat_w=q.clone().unsqueeze(1)))
        s._grip_ids = [0, 1]
        s._grip = torch.zeros((1,), dtype=torch.bool)
        s.on = torch.ones((1,), dtype=torch.bool)
        s._blocked = torch.zeros((1,), dtype=torch.bool)
        s.parent_asset = None
        s.seat_pose_w = lambda i=i: (torch.tensor([[0.1 * i, 0.0, 1.0]]), q.clone())
        sems[f"cap{i}"] = s
    sc = types.SimpleNamespace(write_data_to_sim=lambda: None)
    env = types.SimpleNamespace(scene=sc, semantic_manager=types.SimpleNamespace(full_semantic_predicates=sems), physics_dt=1 / 120,
                                num_envs=1, device="cpu")
    return env, list(sems.values())


@pytest.fixture()
def lab(monkeypatch):
    f = _cap_hold()
    if f is None:
        pytest.skip("the lab build is not on this machine")
    pytest.importorskip("isaaclab.utils.math")
    pkg = types.ModuleType("_caphold_pkg")
    pkg.__path__ = [str(f.parent)]
    monkeypatch.setitem(sys.modules, "_caphold_pkg", pkg)
    gf = types.ModuleType("_caphold_pkg.grip_force")
    gf._sems = lambda env, name: []
    gf._cap_pads_contact = lambda ga, sem, need: torch.zeros_like(need)
    monkeypatch.setitem(sys.modules, "_caphold_pkg.grip_force", gf)
    spec = importlib.util.spec_from_file_location("_caphold_pkg.cap_hold", f)
    m = importlib.util.module_from_spec(spec)
    # the module file is run under its build path name, so the fast path finds it by its file name
    spec.loader.exec_module(m)
    return m


def _run(lab, monkeypatch, shadow):
    from rua.host2 import fastpaths as FP

    for k in ("calls", "fast", "full", "compared", "mismatches", "writes_in_idle", "installed"):
        FP.STATE[k] = 0
    FP.STATE["first_mismatch"] = None
    monkeypatch.setenv("HOST2_FAST_SHADOW", "1" if shadow else "0")
    env, sems = _scene()
    assert lab.install(env)["caps"] == 3
    env.scene.write_data_to_sim()                       # the lab's first call makes each cap's state
    rep = FP.install(env)
    assert rep["cap_hold"] == ("shadow" if shadow else "fast"), rep
    for _ in range(4):
        env.scene.write_data_to_sim()
    return FP, env, sems


def test_idle_caps_take_the_fast_path_and_leave_the_labs_state(lab, monkeypatch):
    FP, env, sems = _run(lab, monkeypatch, shadow=True)
    r = FP.report()
    assert r["compared"] >= 9 and r["mismatches"] == 0 and r["writes_in_idle"] == 0, r   # (the first call after install fills prev_on)
    sems[0].on = torch.zeros((1,), dtype=torch.bool)    # a cap comes off with no hand on it: still idle, 'prev_on' follows
    sems[2].on[0] = False                               # ... and one changed in place
    for _ in range(3):
        env.scene.write_data_to_sim()
    r = FP.report()
    assert r["compared"] >= 18 and r["mismatches"] == 0 and r["writes_in_idle"] == 0, r
    FP2, env2, sems2 = _run(lab, monkeypatch, shadow=False)
    r2 = FP2.report()
    assert r2["fast"] >= 9 and r2["mismatches"] == 0, r2
    assert all(s._cap.writes == 0 and s._robot.writes == 0 for s in sems2)


def test_a_gripped_cap_takes_the_labs_path(lab, monkeypatch):
    FP, env, sems = _run(lab, monkeypatch, shadow=False)
    full0 = FP.report()["full"]
    sems[1].on = torch.zeros((1,), dtype=torch.bool)    # off its container, the hand closed on it: the lab's hold starts
    sems[1]._cap.data.root_link_pos_w = torch.tensor([[0.1, 0.0, 1.2]])
    sems[1]._grip = torch.ones((1,), dtype=torch.bool)
    for _ in range(3):
        env.scene.write_data_to_sim()
    assert FP.report()["full"] - full0 == 3
    assert env.__dict__["_eb_cap_hold_log"]["started"] == 1


def test_off_switch_and_no_cap_hold(monkeypatch):
    from rua.host2 import fastpaths as FP

    env = types.SimpleNamespace(scene=types.SimpleNamespace(write_data_to_sim=lambda: None))
    assert FP.install(env)["cap_hold"] == "no cap hold in this scene"
    monkeypatch.setenv("HOST2_FAST", "0")
    out = FP.install(env)
    assert "cap_hold" not in out and "reach_memo" not in out
    assert out["settings"] == {"drive_sleep": "0", "idle_batch": "0", "idle_skip": "0", "lab_every": "1", "hand_read_near_m": "0", "reach_cache": "0", "rest_skip": "0", "where_cache": "0", "rest_watch": "0", "batch": "0", "rule_batch": "0", "cap_touch_once": "0", "cap_idle_one": "0", "snap_reuse": "0", "cap_turn_memo": "0", "where_filter": "0", "cap_defer": "0", "cap_write": "0", "act_fast": "0", "asset_sleep": "0", "snap_delta": "0", "room_keep": "0", "slot_batch": "0", "cap_far": "0", "step_light": "0", "step_light2": "0", "force_rest": "0", "marks_at_once": "0", "all_off": True}
    monkeypatch.delenv("HOST2_FAST")
    monkeypatch.setenv("HOST2_LAB_EVERY", "3")
    assert FP.active() == {"drive_sleep": "0", "idle_batch": "1", "idle_skip": "1", "lab_every": "3", "hand_read_near_m": "0.30", "reach_cache": "1", "rest_skip": "1", "where_cache": "1", "rest_watch": "1", "batch": "1", "rule_batch": "1", "cap_touch_once": "1", "cap_idle_one": "1", "snap_reuse": "1", "cap_turn_memo": "1", "where_filter": "1", "cap_defer": "1", "cap_write": "1", "act_fast": "1", "asset_sleep": "1", "snap_delta": "0", "room_keep": "0", "slot_batch": "0", "cap_far": "0", "step_light": "0", "step_light2": "0", "force_rest": "0", "marks_at_once": "0", "all_off": False}


def test_g1d_grip_questions_are_worked_out_once_per_contact_reading():
    """Session.holding / gripped (G1-D): one evaluation per contact reading and hand, the same answers as the direct evaluation, and
    a new reading (new arrays, as Session._step makes them) is worked out again."""
    np = pytest.importorskip("numpy")
    try:
        from rua.bodies.unitree_g1d_dex3 import session as GS
        from rua.bodies.unitree_g1d_dex3 import spec as S
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the body's session does not import here ({type(exc).__name__})")
    ses = object.__new__(GS.Session)
    links = ["thumb_l", "index_l", "middle_l"]
    ses.si = {l: i for i, l in enumerate(links)}
    ses.finger_links = {"right": {"thumb": ["thumb_l"], "index": ["index_l"], "middle": ["middle_l"]}}
    ses.obj_names = ["a", "b"]
    f = float(S.HOLD_FINGER_N) * 3.0
    ses.f_mat = np.zeros((3, 2, 3))
    ses.f_mat[0, 1] = [f, 0, 0]
    ses.f_mat[1, 1] = [-f, 0, 0]
    ses.f_obj = np.zeros((2, 3))
    calls = []
    for name in ("_holding_now", "_gripped_now"):
        orig = getattr(GS.Session, name)
        setattr(ses, name, lambda side, _o=orig, _n=name: (calls.append(_n), _o(ses, side))[1])
    assert [ses.gripped("right") for _ in range(5)] == ["b"] * 5
    assert [ses.holding("right") for _ in range(5)] == [GS.Session._holding_now(ses, "right")] * 5
    assert calls == ["_gripped_now", "_holding_now"]
    ses.f_mat = np.zeros((3, 2, 3))                      # the next reading: new arrays
    ses.f_obj = np.zeros((2, 3))
    assert ses.gripped("right") is None and ses.holding("right") is None
    assert calls == ["_gripped_now", "_holding_now"] * 2


def test_reach_memo_is_kept_between_hosts(monkeypatch, tmp_path):
    """The lab's own reach memo (scene_builder._STORAGE_TOP_LIFT_MEMO): what one host worked out is in the next host's memo before
    its first episode asks - same keys, same values; entries already there are not overwritten; another build's file is not read."""
    from rua.host2 import fastpaths as FP

    def host(memo, body=b"A"):
        d = tmp_path / ("build_" + body.decode())
        d.mkdir(exist_ok=True)
        (d / "scene_builder.py").write_bytes(body)
        m = types.ModuleType("pkg.chemlab_embodied.scene_builder")
        m.__file__ = str(d / "scene_builder.py")
        m._STORAGE_TOP_LIFT_MEMO = memo
        monkeypatch.setitem(sys.modules, "pkg.chemlab_embodied.scene_builder", m)
        FP._REACH.update(memo=None, path=None, saved=0, loaded=0, thread=object())      # (no saver thread in the test)
        return FP.install_reach_memo()["reach_memo"]

    monkeypatch.setenv("HOST2_CACHE_DIR", str(tmp_path / "cache"))
    k1, k2 = ("spot", "asset", 0.1, (("above", (0.1, 0.2, 0.30000000000000004), (0.0, 0.0, 0.0, 1.0)),)), ("spot2", "asset", ("float32", 0.5))
    first = {}
    assert host(first)["loaded"] == 0
    first[k1], first[k2] = 1.007, None                    # the first host's own searches
    assert FP._reach_save() == 2 and FP._reach_save() == 0
    second = {k2: 0.9}                                    # (an entry the host already has stays its own)
    assert host(second)["loaded"] == 1
    assert second == {k1: 1.007, k2: 0.9} and type([k for k in second if k[0] == "spot"][0][2]) is float
    other = {}
    assert host(other, body=b"B")["loaded"] == 0 and other == {}
    FP._REACH.update(memo=None, path=None, thread=None)


# ---- 12-19 (second part): the kept idle answer, the slot-scan memo, the step cadence, the settings, no robot names
def _state_of(lab_mod, env):
    from rua.host2 import fastpaths as FP

    wd = FP._find(env.scene.write_data_to_sim, "cap_hold.py")
    d0 = FP._cells(wd)["drive"].cell_contents
    d0 = getattr(d0, "__wrapped__", d0)
    for f in (d0, *(c.cell_contents for c in (d0.__closure__ or ()) if callable(getattr(c, "cell_contents", None)))):
        cells = FP._cells(f) if getattr(f, "__code__", None) is not None else {}
        if "st" in cells:
            return cells["st"].cell_contents
    raise AssertionError("no cap-hold state found")


def test_kept_idle_answer_leaves_what_the_labs_drive_leaves(lab, monkeypatch):
    """Two copies of one scene, the same events in both: the lab's drive alone (settings off) against the fast path with the kept
    answer; the lab's state of every cap is the same after every step - through a cap coming off, one written in place, a grip
    starting and ending."""
    from rua.host2 import fastpaths as FP

    def make(on):
        monkeypatch.setenv("HOST2_FAST_SHADOW", "0")
        monkeypatch.setenv("HOST2_FAST", "1" if on else "0")
        env, sems = _scene()
        lab.install(env)
        env.scene.write_data_to_sim()
        rep = FP.install(env)
        assert ("cap_hold" in rep) == on
        return env, sems, _state_of(lab, env)

    for k in ("calls", "fast", "full", "kept"):
        FP.STATE[k] = 0
    a, sa, sta = make(True)
    b, sb, stb = make(False)

    def same():
        for x, y in zip(sa, sb):
            p, q = sta[id(x)], stb[id(y)]
            assert set(p) == set(q)
            bad = [k for k in p if not FP._same(p[k], q[k])]
            assert not bad, (x.cfg.cap, bad)

    def both(f):
        f(sa)
        f(sb)

    def step(n=3):
        for _ in range(n):
            a.scene.write_data_to_sim()
            b.scene.write_data_to_sim()
            same()

    step()
    kept0 = FP.STATE["kept"]
    assert kept0 >= 3, FP.STATE                          # the answer was kept, not asked again
    both(lambda s: setattr(s[0], "on", torch.zeros((1,), dtype=torch.bool)))        # a cap comes off, no hand on it
    step()
    both(lambda s: s[2].on.__setitem__(0, False))                                   # one changed in place
    step()

    def grip(s):
        s[1].on = torch.zeros((1,), dtype=torch.bool)
        s[1]._cap.data.root_link_pos_w = torch.tensor([[0.1, 0.0, 1.2]])
        s[1]._grip = torch.ones((1,), dtype=torch.bool)

    full0 = FP.STATE["full"]
    both(grip)
    step()
    assert FP.STATE["full"] - full0 == 3                 # the gripped cap went to the lab's drive in the fast copy
    both(lambda s: s[1]._grip.__setitem__(0, False))     # let go (in place)
    step(4)
    both(lambda s: s[1].on.__setitem__(0, True))
    step(4)
    assert FP.STATE["kept"] > kept0


def _attachments():
    f = _cap_hold()
    if f is None:
        return None
    g = f.parents[3] / "matterix" / "matterix" / "managers" / "semantics" / "primitive_semantics" / "chemsim" / "attachments.py"
    return g if g.exists() else None


def _lab_scan():
    """The lab's SlotAttach._scan_slots / _all_slot_poses / _anchor_offset, cut out of the build's file (the module itself needs the
    simulator) and compiled with the file's own maths imports."""
    import ast

    f = _attachments()
    if f is None:
        pytest.skip("the lab build is not on this machine")
    M = pytest.importorskip("isaaclab.utils.math")
    tree = ast.parse(f.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and any(isinstance(x, ast.FunctionDef) and x.name == "_scan_slots" for x in n.body))
    keep = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in ("_scan_slots", "_all_slot_poses", "_anchor_offset")]
    consts = {}
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            t = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if isinstance(t, ast.Name) and t.id in ("SCAN_MARGIN_M", "TOP_OWN_AXIS"):
                consts[t.id] = eval(compile(ast.Expression(n.value), str(f), "eval"), {"_os_sc": os, "os": os})   # noqa: S307 - a literal of the lab's file
    assert set(consts) == {"SCAN_MARGIN_M", "TOP_OWN_AXIS"}, consts
    mod = ast.Module(body=[ast.ClassDef(name="SlotAttach", bases=[], keywords=[], body=keep, decorator_list=[], type_params=[])], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"torch": torch, "quat_apply": M.quat_apply, "quat_mul": M.quat_mul, "_t": lambda v: v, **consts}
    exec(compile(mod, str(f), "exec"), ns)   # noqa: S102
    return ns["SlotAttach"]


def _slot_rule(cls, K=4, n_items=6):
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    r = cls()
    r.slot_names = [f"s{k}" for k in range(K)]
    r.env = types.SimpleNamespace(device="cpu", num_envs=1)
    r.parent_asset = types.SimpleNamespace(data=_Data(root_link_pos_w=torch.tensor([[0.0, 0.0, 1.0]]), root_link_quat_w=q.clone()))
    r._body_idx = [-1] * K
    r._anchor = ["bottom", "top", "center", "bottom"][:K]
    r._slot_pos = torch.tensor([[0.1 * k, 0.0, 0.0] for k in range(K)])
    r._slot_quat = q.repeat(K, 1)
    r.slot_offset = torch.zeros((1, K, 3))
    r._capture = torch.full((K,), 0.02)
    r._blocked = torch.full((1, n_items), -1, dtype=torch.long)
    r._seat_refused = set()
    return r


def test_slot_scan_memo_gives_the_labs_answer(monkeypatch):
    from rua.host2 import fastpaths as FP

    cls = _lab_scan()
    f0 = cls._scan_slots
    monkeypatch.setenv("HOST2_FAST_SHADOW", "0")
    cls._scan_slots = FP._scan_memo(f0)
    FP.SCAN.update(calls=0, kept=0, compared=0, mismatches=0, on=True)
    a, b = _slot_rule(cls), _slot_rule(cls)             # a: with the memo; b: the lab's function alone
    g = torch.Generator().manual_seed(7)
    spec = {"base_offset_m": 0.01, "height_m": 0.06}
    pos = [torch.tensor([[0.1 * (i % 4) + 0.3 * (i // 4), 0.0, 1.01]]) for i in range(6)]
    quat = [torch.tensor([[0.0, 0.0, 0.0, 1.0]]) for _ in range(6)]
    loose = [torch.ones((1,), dtype=torch.bool) for _ in range(6)]
    seen = set()
    for step in range(60):
        for r in (a, b):
            r.__dict__.pop("_scan_pose", None)          # the lab's step does this
        if step in (10, 30):
            i = step // 10
            pos[i] = pos[i] + torch.rand((1, 3), generator=g) * 0.03          # an item moves
        if step == 15:
            pos[2][0, 0] += 1e-7                                              # ... by one bit, in place
        if step == 20:
            for r in (a, b):
                r.parent_asset.data.root_link_pos_w = torch.tensor([[0.0, 0.05, 1.0]])     # the instrument moves
        if step == 25:
            for r in (a, b):
                r._blocked[0, 5] = 2
        if step == 35:
            for r in (a, b):
                r._seat_refused.add((0, 4, 3, "stand"))
        if step == 40:
            loose[0] = torch.zeros((1,), dtype=torch.bool)
        if step == 45:
            for r in (a, b):
                r._capture[1] = 0.5
        if step == 50:
            for r in (a, b):
                r.slot_offset[0, 3, 0] = 0.3
        for i in range(6):
            x = a._scan_slots(i, spec, pos[i], quat[i], loose[i])
            y = f0(b, i, spec, pos[i], quat[i], loose[i])
            assert x == y, (step, i, x, y)
            seen.add(tuple(x))
    assert FP.SCAN["kept"] > 250 and len(seen) >= 4, (FP.SCAN, seen)
    monkeypatch.setenv("HOST2_FAST_SHADOW", "1")        # proof mode: every kept answer compared with the lab's
    cls._scan_slots = FP._scan_memo(f0)
    c = _slot_rule(cls)
    for step in range(5):
        c.__dict__.pop("_scan_pose", None)
        for i in range(6):
            c._scan_slots(i, spec, pos[i], quat[i], loose[i])
    assert FP.SCAN["compared"] == 24 and FP.SCAN["mismatches"] == 0, FP.SCAN


class _Art:
    def __init__(self, implicit=True):
        self.actuators = {"a": types.SimpleNamespace(is_implicit_model=implicit)}
        self._instantaneous_wrench_composer = types.SimpleNamespace(active=False)
        self._permanent_wrench_composer = types.SimpleNamespace(active=False)
        self.written = 0

    def write_data_to_sim(self):
        self.written += 1


class _Sensor:
    def __init__(self):
        self.t, self.calls = 0.0, 0

    def update(self, dt, force_recompute=False):
        self.t += dt
        self.calls += 1


def _cad_scene():
    arts = {"door": _Art(), "pump": _Art(implicit=False), "stirrer": _Art()}
    sc = types.SimpleNamespace(articulations=arts, _sensors={"s": _Sensor()}, cfg=types.SimpleNamespace(lazy_sensor_update=True), assets_updated=0)
    sc.write_data_to_sim = lambda: [a.write_data_to_sim() for a in arts.values()]

    def update(dt):
        sc.assets_updated += 1
        for x in sc._sensors.values():
            x.update(dt)

    sc.update = update
    return sc, arts


@pytest.mark.parametrize("dt,dec,want", [(1 / 120, 10, 2), (0.005, 17, 3), (1 / 60, 5, 1)])
def test_cadence_follows_the_labs_rate(monkeypatch, dt, dec, want):
    from rua.host2 import fastpaths as FP

    monkeypatch.delenv("HOST2_FAST", raising=False)
    monkeypatch.delenv("HOST2_LAB_EVERY", raising=False)
    sc, arts = _cad_scene()
    cad = FP.Cadence(types.SimpleNamespace(scene=sc, physics_dt=dt), dec)
    assert cad.every == want
    whole = [cad.whole(n) for n in range(2 * dec)]
    assert whole[0] and whole[dec - 1] and whole[dec] and whole[2 * dec - 1]         # the first and the last step of every env step
    for n in range(2 * dec):
        cad.write(whole[n])
        cad.update(dt, whole[n])
    n_whole = sum(whole)
    assert arts["pump"].written == 2 * dec                                           # a drive computed outside the simulator: every step
    assert arts["door"].written == n_whole and sc.assets_updated == 2 * dec
    s = sc._sensors["s"]
    assert abs(s.t - 2 * dec * dt) < 1e-9 and s.calls == n_whole                     # the sensors are told the whole time
    if want > 1:
        assert n_whole < 2 * dec
        arts["stirrer"]._instantaneous_wrench_composer.active = True                 # a force to apply: written at once
        w0 = arts["stirrer"].written
        light = next(n for n in range(dec) if not cad.whole(n))
        cad.write(cad.whole(light))
        assert arts["stirrer"].written == w0 + 1 and arts["door"].written == n_whole
    monkeypatch.setenv("HOST2_LAB_EVERY", "1")
    sc2, arts2 = _cad_scene()
    cad2 = FP.Cadence(types.SimpleNamespace(scene=sc2, physics_dt=dt), dec)
    assert cad2.every == 1 and all(cad2.whole(n) for n in range(dec)) and "write_data_to_sim" not in arts2["door"].__dict__


def test_speed_code_names_no_robot():
    """Same rule as the bridges: the speed-up is the scene's, a new body gets it without a change."""
    words = ("unitree", "g1d", "g1_d", "g1-d", "h2plus", "h2_plus", "h2 plus", "dex3", "franka", "panda")
    for f in ("rua/host2/fastpaths.py", "rua/host2/start_host2.py"):
        text = (ROOT / f).read_text().lower()
        assert not [w for w in words if w in text], (f, [w for w in words if w in text])


def _hand_run(near_m, monkeypatch):
    """One hand path past a cap - far, approach, grip, two turns about the container's axis with a wobble, let go, leave - read the
    way the lab reads the cap's stand-in: the rule at every env step, the hold at every physics step while the rule saw a grip,
    the idle read otherwise.  Returns what the rule sees at every env step: (closed, the frame's turn, the frame's place)."""
    import math

    import numpy as np

    from rua.host2 import bodies as HB
    from rua.host2 import session as SES

    monkeypatch.setattr(SES.CapHand, "NEAR_M", near_m)
    monkeypatch.setattr(SES.CapHand, "_HANDS", {})
    T = {"n": 0}
    cap = np.array([0.5, 0.0, 1.0])

    def Rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def pose(hand, n):
        if hand == "left":
            return np.array([0.0, 0.6, 1.0]), Rz(0.001 * n)
        t = n / 600.0                                      # the right hand: 0-0.3 far and coming, 0.3-0.8 at the cap, then leaving
        if t < 0.3:
            p = cap + np.array([0.9 * (0.3 - t) / 0.3, 0.0, 0.05])
        elif t < 0.8:
            p = cap + np.array([0.0, 0.0, 0.05])
        else:
            p = cap + np.array([0.0, 0.9 * (t - 0.8) / 0.2, 0.05])
        turn = 4.0 * math.pi * min(max((t - 0.4) / 0.3, 0.0), 1.0)
        return p, Rz(0.3 * math.sin(7.0 * t) + turn) @ Rx(0.2 * math.sin(11.0 * t))

    class Ad(HB.Adapter if hasattr(HB, "Adapter") else object):
        def __init__(self):
            pass

        def hands(self, bs):
            return ["left", "right"]

        def grasp_w(self, bs, h):
            return pose(h, T["n"])[0]

        def grasp_pose_w(self, bs, h):
            p, R = pose(h, T["n"])
            return p, R, R[:, 2]

        def turn_angle(self, bs, h, axis_w, R0):
            D = pose(h, T["n"])[1] @ np.asarray(R0, float).T
            return HB._twist(D, np.asarray(axis_w, float))

        def gripped(self, bs, h):
            return "cap_a" if (h == "right" and 0.35 * 600 <= T["n"] < 0.75 * 600) else None

    ch = SES.CapHand(Ad(), object(), "cap_a", 0.01, lambda: (cap, np.eye(3)), lambda: (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
                     lambda: T["n"], 1.0 / 120.0)
    grip, seen, reads = False, [], 0
    n0 = ch._n
    for n in range(600):
        T["n"] = n
        before = ch._n
        (ch.update if grip else ch.idle_update)()          # the hold's read before the physics step
        reads += ch._n != before
        if n % 10 == 9:                                    # the rule's read at the env step
            T["n"] = n + 0.5                               # (its own step count: after the physics step)
            ch.update()
            grip = ch.closed
            seen.append((ch.closed, ch.turn_rad, ch.p.copy()))
    return seen, reads


def test_idle_caps_read_the_hands_only_when_one_is_near(monkeypatch):
    import math

    every, reads_every = _hand_run(0.0, monkeypatch)       # every cap, every physics step (as before)
    near, reads_near = _hand_run(0.30, monkeypatch)
    assert reads_every == 600 and reads_near < 520, (reads_every, reads_near)
    assert [c for c, _t, _p in every] == [c for c, _t, _p in near]           # the rule sees the grip start and end at the same env steps
    held = [i for i in range(1, len(every)) if every[i][0] and every[i - 1][0]]
    assert len(held) > 15
    turn = 0.0
    for i in held:                                         # the rule's count: the turn between two env steps with the cap held
        d0 = every[i][1] - every[i - 1][1]
        d1 = near[i][1] - near[i - 1][1]
        assert abs(d0 - d1) < 1e-9, (i, d0, d1)
        turn += d1
        assert float(abs(every[i][2] - near[i][2]).max()) == 0.0
    assert abs(turn - 4.0 * math.pi) < 0.6, turn           # the two turns were counted (the wobble and the first held step aside)


def test_a_bodys_contact_memo_follows_the_setting(monkeypatch):
    from rua.host2 import fastpaths as FP

    class Body:
        CONTACT_MEMO = True

    class Plain:
        pass

    monkeypatch.setenv("HOST2_FAST", "0")
    FP.body_settings(Body())
    FP.body_settings(Plain())                            # a body without one: nothing to set
    assert Body.CONTACT_MEMO is False and not hasattr(Plain, "CONTACT_MEMO")
    monkeypatch.delenv("HOST2_FAST")
    FP.body_settings(Body())
    assert Body.CONTACT_MEMO is True


def _lab_wanted():
    """The lab's two spec questions (layout2_places.bench_rack_wanted / quant_wanted), cut out of the build's file."""
    import ast

    f = _cap_hold()
    if f is None:
        pytest.skip("the lab build is not on this machine")
    f = f.parent / "layout2_places.py"
    tree = ast.parse(f.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("bench_rack_wanted", "quant_wanted")]
    assert len(keep) == 2
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"BENCH_RACK_PLACE": "bench_tube_rack"}
    exec(compile(mod, str(f), "exec"), ns)   # noqa: S102
    return types.SimpleNamespace(bench_rack_wanted=ns["bench_rack_wanted"], quant_wanted=ns["quant_wanted"])


def test_where_memo_answers_as_the_labs_questions(monkeypatch):
    """the two questions the holder plan asks of the task's spec are kept per scene and answer as the lab's functions do -
    for specs that use / do not use the racks, per position set, for a new scene, and after a table is replaced."""
    from rua.host2 import fastpaths as FP

    lab = _lab_wanted()
    f_bench, f_quant = lab.bench_rack_wanted, lab.quant_wanted
    monkeypatch.setitem(sys.modules, "lab_w.chemlab_embodied.layout2_places", lab)
    for var in ("HOST2_FAST", "HOST2_WHERE_CACHE", "HOST2_FAST_SHADOW"):
        monkeypatch.delenv(var, raising=False)
    FP.WHERE.update(calls=0, kept=0, compared=0, mismatches=0)
    assert FP.install_where_memo() == {"where_memo": "kept per scene", "where_funcs": 2}
    assert FP.install_where_memo()["where_funcs"] == 0 and lab.quant_wanted._host2_orig is f_quant

    def spec(conts, locs, places):
        return types.SimpleNamespace(containers=conts, place_locs=locs, places=places)

    specs = [spec({"a": {"location": {"place": "quant_rack", "position": "Q13"}}, "b": {"location": {"instrument": "x", "slot": "s"}}, "c": None}, [], set()),
             spec({"a": {"location": {"place": "bench_pad", "position": "B1"}}}, [{"place": "quant_rack", "position": 5}, {"place": "bench_tube_rack", "position": "A1"}], set()),
             spec({"a": {"location": {"place": "bench_tube_rack", "position": "A1"}}}, None, None),
             spec({}, None, None), spec({}, [], {"bench_tube_rack"}), spec({"a": {"location": None}}, [], set())]
    seats = [{"Q13": "A1", "Q14": "A3"}, ["Q5", "Q6"], {"5": "x"}, {"Q1": 1}]
    seen = set()
    for sp in specs:
        sc = types.SimpleNamespace(spec=sp)
        for _ in range(3):
            assert lab.bench_rack_wanted(sc) is f_bench(sc)
            for p in seats:
                assert lab.quant_wanted(sc, p) is f_quant(sc, p), (sp, p)
                seen.add((f_bench(sc), f_quant(sc, p)))
    assert len(seen) == 4 and FP.WHERE["kept"] == 2 * len(specs) * (1 + len(seats)), FP.WHERE
    sc = types.SimpleNamespace(spec=specs[5])
    assert lab.quant_wanted(sc, ["Q5"]) is False and lab.bench_rack_wanted(sc) is False
    sc.spec.place_locs = [{"place": "quant_rack", "position": "Q5"}, {"place": "bench_tube_rack", "position": "C1"}]      # the list is replaced
    assert lab.quant_wanted(sc, ["Q5"]) is True and lab.bench_rack_wanted(sc) is True
    sc.spec.containers["z"] = {"location": {"place": "quant_rack", "position": "Q9"}}                                     # a container is added
    assert lab.quant_wanted(sc, ["Q9"]) is True
    assert lab.quant_wanted(types.SimpleNamespace(spec=None), ["Q5"]) is True and lab.quant_wanted(object(), ["Q5"]) is True
    monkeypatch.setenv("HOST2_FAST_SHADOW", "1")                     # proof mode: the lab's function every time, kept answers compared
    lab.bench_rack_wanted, lab.quant_wanted = FP._wanted_memo(f_bench), FP._wanted_memo(f_quant)
    FP.WHERE.update(calls=0, kept=0, compared=0, mismatches=0)
    sc = types.SimpleNamespace(spec=specs[1])
    for _ in range(4):
        assert lab.bench_rack_wanted(sc) is True and lab.quant_wanted(sc, {"5": "x"}) is True
    assert FP.WHERE["compared"] == 6 and FP.WHERE["mismatches"] == 0 and FP.WHERE["kept"] == 0, FP.WHERE
    FP.WHERE["on"] = False                                           # the setting off: the lab's function, nothing kept
    n = FP.WHERE["calls"]
    assert lab.quant_wanted(sc, ["Q5"]) is False and FP.WHERE["calls"] == n
