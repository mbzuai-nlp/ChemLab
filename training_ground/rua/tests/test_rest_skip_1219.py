"""the lab layer's rest skip (overlay part restskip, rua/isaac/overlay/pt1219_restskip) against the lab's own rule
code.  The same scripted scene - a hand that picks items up, carries them, sets them into slots, grips and turns caps; items that
get a push; an instrument that moves; requests through the rules' own API - is run through
  the slot rule / cap rule of the build without the part,
  the build with the part and the skip off, on, and in proof mode,
and every state the rules keep and every write to the scene's bodies has to be the same at every step, bit for bit."""
from rua import where as WH
import importlib
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
BUILDS = Path(WH.SNAPSHOT.parent)      # where the launcher keeps its builds
NEW, OLD = WH.SNAPSHOT.name, "of the version before this one"
SRC = "matterix_root/source"
CHEMSIM = SRC + "/matterix/matterix/managers/semantics/primitive_semantics/chemsim"
EMB = SRC + "/matterix_tasks/matterix_tasks/chemlab_embodied"


@pytest.fixture(autouse=True)
def _no_stand_ins_left():
    """The lab files are loaded under stand-in package names (lab_rs_*): none of them stays in sys.modules for other tests."""
    yield
    for k in [k for k in sys.modules if k.startswith("lab_rs_")]:
        del sys.modules[k]


def _lab(build: str, tag: str):
    """The build's own attachments.py / caps.py (and rest_skip.py), loaded from its files with a stand-in for the rule base class."""
    d = BUILDS / build / CHEMSIM
    if not (d / "attachments.py").exists():
        pytest.skip("an older build of the lab, not in the package")
    pytest.importorskip("isaaclab.utils.math")
    for k in [k for k in sys.modules if k == tag or k.startswith(tag + ".")]:
        del sys.modules[k]

    class SemanticPredicate:
        def __init__(self, env, cfg=None, parent_asset=None, name=None):
            self.env, self.cfg, self.parent_asset, self.name, self.said = env, cfg, parent_asset, name, []

        def print_status(self, msg):
            self.said.append(str(msg))

    mods = {tag: {"__path__": []}, tag + ".semantics": {"SemanticPredicate": SemanticPredicate},
            tag + ".semantics_cfg": {"SemanticPredicateCfg": type("SemanticPredicateCfg", (), {}), "semantic_info": type("semantic_info", (), {})},
            tag + ".ps": {"__path__": []}, tag + ".ps.chemsim": {"__path__": [str(d)]}}
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    import isaaclab.utils as IU

    cc = IU.__dict__.get("configclass")                   # (after 'import isaaclab.utils.configclass' elsewhere the name is the submodule)
    if isinstance(cc, types.ModuleType):
        IU.configclass = cc.configclass
    try:
        A = importlib.import_module(tag + ".ps.chemsim.attachments")
        C = importlib.import_module(tag + ".ps.chemsim.caps")
    finally:
        if isinstance(cc, types.ModuleType):
            IU.configclass = cc
    A._SG3960.FLAG = False                                # the stand test reads collision geometry from a USD stage: not in this scene
    return A, C, sys.modules.get(tag + ".ps.chemsim.rest_skip")


# ---- a small scene: bodies the rules read and write ---------------------------------------------------------------------------------
class _Data:
    def __init__(self, b):
        self._b = b

    root_link_pose_w = property(lambda s: s._b.pose)
    root_com_vel_w = property(lambda s: s._b.vel)
    root_link_pos_w = property(lambda s: s._b.pose[:, :3])
    root_link_quat_w = property(lambda s: s._b.pose[:, 3:7])
    root_lin_vel_w = property(lambda s: s._b.vel[:, :3])
    root_ang_vel_w = property(lambda s: s._b.vel[:, 3:])


class _Body:
    def __init__(self, pos, n):
        self.pose = torch.zeros((n, 7))
        self.pose[:, :3] = torch.tensor(pos)
        self.pose[:, 6] = 1.0
        self.vel = torch.zeros((n, 6))
        self.data = _Data(self)
        self.writes, self.semantic_list = [], []

    def write_root_link_pose_to_sim_index(self, root_pose, env_ids):
        self.pose[env_ids] = root_pose
        self.writes.append(("pose", root_pose.tolist(), env_ids.tolist()))

    def write_root_link_velocity_to_sim_index(self, root_velocity, env_ids):
        self.vel[env_ids] = root_velocity
        self.writes.append(("vel", root_velocity.tolist(), env_ids.tolist()))


class _Hand:
    """The arm the rules read: a hand frame and two finger joints."""

    def __init__(self, n):
        self.p = torch.zeros((n, 1, 3))
        self.q = torch.zeros((n, 1, 4))
        self.q[..., 3] = 1.0
        self.w = torch.full((n, 2), 0.04)
        self.data = types.SimpleNamespace(joint_pos=self.w, joint_pos_target=self.w, target_pos_w=self.p, target_quat_w=self.q)

    def find_joints(self, names):
        return [0, 1], list(names)


class _Scene(dict):
    stage = None


class _Hold:
    """An item's hand hold as the slot rule and the cap gate read it (type name GraspAttach, no arm of its own)."""

    def __init__(self, body, n):
        self.parent_asset, self.held, self._robot, self._grip_ids = body, torch.zeros((n,), dtype=torch.bool), None, None
        self.cfg = types.SimpleNamespace(teleport_hold=False)

    def current_held(self):
        return self.held


_Hold.__name__ = "GraspAttach"


def _env(n):
    hand = _Hand(n)
    sc = _Scene(robot=hand, ee_frame_robot=hand)
    return types.SimpleNamespace(num_envs=n, device="cpu", scene=sc, step_dt=1.0 / 60.0, cfg=types.SimpleNamespace(gripper_joint_names=["f1", "f2"]),
                                 semantic_manager=types.SimpleNamespace(full_semantic_predicates={}))


def _yaw_q(a):
    import math

    return [0.0, 0.0, math.sin(0.5 * a), math.cos(0.5 * a)]


def _bits(x):
    if isinstance(x, torch.Tensor):
        return (str(x.dtype), tuple(x.shape), x.contiguous().view(-1).to(torch.float64).tolist() if x.dtype != torch.float32
                else x.contiguous().view(torch.int32).view(-1).tolist())
    if isinstance(x, (set, frozenset)):
        return sorted(map(repr, x))
    return repr(x)


# ---- slot rule ----------------------------------------------------------------------------------------------------------------------
SLOT_KEYS = ("occupant", "attached", "held", "_rel_pos", "_rel_quat", "_rest_n", "_ever_held", "_blocked", "_snap_q", "is_in_slot",
             "slot_offset", "slot_locked", "_seat_refused", "_api_detach", "capture_log", "_step_no", "said")


def _slot_world(A, n, grasp_hold_only=False):
    env = _env(n)
    inst = [_Body([0.0, 0.0, 1.0], n), _Body([2.0, 0.0, 1.0], n)]
    items = [_Body([0.4 + 0.25 * i, 1.0, 1.02], n) for i in range(8)]
    items[6].pose[:, :3] = torch.tensor([0.1, 0.0, 1.02])          # starts on a surface slot of instrument 0
    items[7].pose[:, :3] = torch.tensor([2.0, 0.0, 1.02])          # starts in a hole of instrument 1
    for i, b in enumerate(items):
        env.scene[f"item{i}"] = b
    items[2].semantic_list.append(_Hold(items[2], n))
    items[7].semantic_list.append(_Hold(items[7], n))
    rules = []
    for r, par in enumerate(inst):
        slots = [{"name": "hole", "pos_link": [0.0, 0.0, 0.0], "capture_m": 0.02, "kind": "hole", "anchor": "base"},
                 {"name": "pad", "pos_link": [0.1, 0.0, 0.0], "capture_m": 0.03, "kind": "surface", "anchor": "base"},
                 {"name": "port", "pos_link": [0.2, 0.0, 0.1], "capture_m": 0.02, "kind": "port", "anchor": "top"},
                 {"name": "pad2", "pos_link": [0.3, 0.0, 0.0], "capture_m": 0.03, "kind": "surface", "anchor": "center"}]
        cfg = types.SimpleNamespace(slots=slots, objects={f"item{i}": {"base_offset_m": 0.02, "height_m": 0.06, **({"fits": ["hole", "pad"]} if i == 5 else {})}
                                                          for i in range(8) if not (r == 1 and i == 0)},
                                    agent="robot", ee_frame="ee_frame", grasp_radius_m=0.06, gripper_closed_m=0.075, settle_speed_m_s=0.4,
                                    grasp_hold_only=grasp_hold_only, snap=True, verbose=False)
        s = A.SlotAttach(env, cfg, par, f"inst{r}/SlotAttach")
        s.init()
        rules.append(s)
    return env, inst, items, rules


def _slot_script(env, inst, items, rules, t, A):
    """What 'physics' and the callers do before env step t (the same for every variant)."""
    hand = env.scene["robot"]
    n = env.num_envs

    def carry(i, pos, v=0.2):
        items[i].pose[:, :3] = torch.tensor(pos)
        items[i].vel[:, :3] = torch.tensor([v, 0.0, 0.0])
        hand.p[:, 0, :] = items[i].pose[:, :3] + torch.tensor([0.0, 0.0, 0.01])

    def rest(i):
        items[i].vel[:] = 0.0

    if t == 3:
        items[1].vel[:, 2] = 0.5                                    # a push: moving, then at rest again where it was
    if t == 4:
        rest(1)
    if 10 <= t < 20:                                                # item 3: picked up, carried, set into instrument 0's hole
        hand.w[:] = 0.0
        carry(3, [0.9 - 0.09 * (t - 10), 1.0 - 0.1 * (t - 10), 1.2])
    if t == 20:
        carry(3, [0.001, 0.0005, 1.021], v=0.0)
    if t == 21:
        hand.w[:] = 0.04
        hand.p[:, 0, :] = torch.tensor([1.5, 1.5, 1.5])
    if 30 <= t < 36:                                                # item 4: carried to instrument 0's second surface, let go, comes to rest
        hand.w[:] = 0.0
        carry(4, [0.3, 0.0, 1.06 - 0.005 * (t - 30)])
    if t == 36:
        hand.w[:] = 0.04
        items[4].vel[:, 3:] = 2.0                                   # still spinning for two steps
    if t == 38:
        items[4].pose[:, 2] = 0.992                                 # ... and has come down onto the surface
        rest(4)
    if t == 45:                                                     # the hand passes closed near item 0 without it moving (env 0 only)
        hand.w[0] = 0.0
        hand.p[0, 0, :] = items[0].pose[0, :3] + torch.tensor([0.0, 0.0, 0.03])
    if t == 47:
        hand.w[:] = 0.04
        hand.p[:, 0, :] = torch.tensor([1.5, 1.5, 1.5])
    if t == 50:                                                     # instrument 1 moves (its slots with it), 5 steps
        inst[1].pose[:, 0] += 0.01
    if t == 52:
        rules[1].slot_offset[:, 1, 2] = 0.004                       # another rule moves a slot
    if t == 55:
        items[2].semantic_list[0].held[:] = True                    # item 2's own hold says held (no closed hand near)
    if t == 57:
        items[2].semantic_list[0].held[:] = False
    if t == 60:                                                     # the API lets item 6 go from its surface; then it is taken away
        rules[0].set_value(types.SimpleNamespace(value={"action": "detach", "object": "item6"}, env_ids=None))
    if t == 62:
        rules[0].set_value(types.SimpleNamespace(value={"action": "detach", "object": "item1"}, env_ids=None))   # a loose item: nothing to let go
    if 64 <= t < 68:
        hand.w[:] = 0.0
        carry(6, [0.1 + 0.2 * (t - 63), 0.5, 1.1])
    if t == 68:
        hand.w[:] = 0.04
        rest(6)
    if t == 70:
        rules[0]._capture[1] = 0.5                                  # a capture radius changes: item 1 ... are near a pad now
    if t == 74:
        rules[0]._capture[1] = 0.03
    if t == 80 and n > 1:
        items[5].pose[1, :3] = torch.tensor([2.1, 0.0, 1.02])       # in env 1 only: item 5 stands on instrument 1's pad
    if t == 90:
        items[1].pose[:, 0] += 1e-7                                 # one bit of motion
    if t == 95:
        for r in rules:
            r.reset(torch.arange(n))
    if t == 100:
        items[7].pose[:, :3] = torch.tensor([2.0, 0.0, 1.5])        # a held-by-geometry item pulled out by hand
        hand.w[:] = 0.0
        hand.p[:, 0, :] = items[7].pose[:, :3]
    if t == 104:
        hand.w[:] = 0.04


def _slot_run(A, n, steps=120, grasp_hold_only=False, before=None):
    env, inst, items, rules = _slot_world(A, n, grasp_hold_only)
    out = []
    for t in range(steps):
        _slot_script(env, inst, items, rules, t, A)
        if before is not None:
            before(t, rules)
        for r in rules:
            r.step()
        out.append([{k: _bits(getattr(r, k)) for k in SLOT_KEYS} for r in rules]
                   + [(_bits(b.pose), _bits(b.vel), list(b.writes)) for b in items + inst])
    return out, rules


@pytest.mark.parametrize("n,hold_only", [(1, False), (2, False), (1, True)])
def test_slot_rule_skip_leaves_what_the_labs_rule_leaves(n, hold_only, capsys):
    A0, _C0, none = _lab(OLD, "lab_rs_old")
    A1, _C1, RS = _lab(NEW, "lab_rs_new")
    assert none is None and RS is not None and A1._RS is RS
    want, rules0 = _slot_run(A0, n, grasp_hold_only=hold_only)
    said0 = capsys.readouterr().out
    assert any((r.attached >= 0).any() for r in rules0) and any(r.capture_log for r in rules0), "the script seats nothing"
    assert "taken by surface" in said0 and "released from slot" in " ".join(sum((r.said for r in rules0), []))
    for mode in ("off", "on", "shadow"):
        for k, v in RS.STATS.items():
            RS.STATS[k] = [] if isinstance(v, list) else (None if k == "first_mismatch" else 0)
        RS.set_mode(mode)
        got, _rules = _slot_run(A1, n, grasp_hold_only=hold_only)
        said = capsys.readouterr().out
        for t, (a, b) in enumerate(zip(want, got)):
            assert a == b, (mode, t, [k for x, y in zip(a, b) if isinstance(x, dict) for k in x if x[k] != y[k]])
        assert said == said0, mode                                   # the rule's own lines ([SlotRest], [SeatCapture]) too
        st = RS.report()
        if mode == "off":
            assert st["slot_steps"] == 0 and st["skipped"] == 0
        if mode == "on":
            assert st["skipped"] > 0.6 * st["pairs"] and st["hand_tests_skipped"] > 0.8 * st["pairs"], st
        if mode == "shadow":
            assert st["skipped"] == 0 and st["compared"] > 1000 and st["mismatches"] == 0, st
    RS.set_mode("off")


def test_proof_mode_catches_a_wrong_skip():
    """The proof mode has teeth: a memo forged to say 'near no slot' for an item that stands over a pad is reported."""
    _A1, _C1, RS = _lab(NEW, "lab_rs_new")
    for k, v in RS.STATS.items():
        RS.STATS[k] = [] if isinstance(v, list) else (None if k == "first_mismatch" else 0)
    RS.set_mode("shadow")

    def forge(t, rules):
        if t == 71:
            rules[0]._objects[5].pose[:, :3] = torch.tensor([0.3, 0.0, 1.03])   # item 5 over a pad it does not fit: the scan names the pad
        if t == 73:
            rs = rules[0].__dict__["_rest_skip"]
            assert rs.same[5] and not rs.lf[5]
            rs.lf[5], rs.ep[5] = True, rs.epoch

    _slot_run(_A1, 1, steps=76, before=forge)
    st = RS.report()
    RS.set_mode("off")
    assert st["mismatches"] == 1 and st["first_mismatch"]["what"] == "scan" and st["first_mismatch"]["item"] == 5, st


# ---- cap rule -----------------------------------------------------------------------------------------------------------------------
CAP_KEYS = ("on", "twist", "held", "opened", "closed", "_blocked", "_last_yaw", "_last_held", "_grip", "_was_closed", "_torq_on",
            "reaction_nm", "said")


def _emb(tag="lab_rs_emb"):
    """The build's own grip_force.py and clamps.py (their cap wrappers), loaded from its files; clamps' scene imports are stand-ins."""
    d = BUILDS / NEW / EMB
    if not (d / "clamps.py").exists():
        pytest.skip(f"the lab build {NEW} is not on this machine")
    pk = f"{tag}.chemlab_embodied"
    if pk + ".clamps" in sys.modules:
        return sys.modules[pk + ".grip_force"], sys.modules[pk + ".clamps"]

    class _Any(types.ModuleType):
        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return type(k, (), {})

    for name, path in ((tag, []), (pk, [str(d)])):
        m = types.ModuleType(name)
        m.__path__ = path
        sys.modules[name] = m
    for stub in ("crosswalk", "stations", "scene_builder"):
        sys.modules[f"{pk}.{stub}"] = _Any(f"{pk}.{stub}")
    try:
        return importlib.import_module(pk + ".grip_force"), importlib.import_module(pk + ".clamps")
    finally:
        for stub in ("crosswalk", "stations", "scene_builder"):
            del sys.modules[f"{pk}.{stub}"]


class _Composer:
    def __init__(self):
        self.calls = []

    def reset(self, env_ids=None):
        self.calls.append(("reset", env_ids.tolist()))

    def add_forces_and_torques_index(self, torques=None, env_ids=None, is_global=True):
        self.calls.append(("torque", torques.tolist(), env_ids.tolist()))


def _cap_world(C, n, RS=None):
    GF, CL = _emb()
    env = _env(n)
    pins = set()
    caps, conts, sems = [], [], []
    for i in range(5):
        cont, cap = _Body([0.5 * i, 0.0, 1.0], n), _Body([0.5 * i, 0.0, 1.1], n)
        hold = _Hold(cont, n)
        cont.semantic_list.append(hold)
        cont.permanent_wrench_composer = _Composer()
        env.scene[f"c{i}"], env.scene[f"c{i}_cap"] = cont, cap
        env.semantic_manager.full_semantic_predicates[f"c{i}/GraspAttach"] = hold
        cfg = C.ScrewCapCfg()
        cfg.cap, cfg.seat_pos, cfg.verbose = f"c{i}_cap", (0.0, 0.0, 0.1), False
        cfg.thread_torque_nm = 0.2 if i in (0, 2) else None
        s = C.ScrewCap(env, cfg, cont, f"c{i}/ScrewCap")
        s.init()
        env.semantic_manager.full_semantic_predicates[f"c{i}/ScrewCap"] = s
        caps.append(cap), conts.append(cont), sems.append(s)
    pinned = lambda cont, e: (cont, int(e)) in pins                # noqa: E731 - the clamp's pure 'is this container pinned' question
    # the wrappers the lab puts on its caps (clamps.install_cap_substep_writes, grip_force.gate_caps), on different caps:
    CL._no_write_at_rest(sems[0], env, pinned)                      # 0: row 354 write wrapper + pinned reaction + the hold gate
    CL._no_reaction_when_pinned(sems[0], pinned)
    CL._no_write_while_jointed(sems[1])                             # 1: jointed write wrapper under row 354, the turn keeper
    CL._no_write_at_rest(sems[1], env, pinned)
    CL._keep_turn_while_jointed(sems[1])
    CL._no_write_at_rest(sems[2], env, None)                        # 2: row 354 without a clamp
    CL._no_write_while_jointed(sems[4])                             # 4: jointed only; 3: the rule's own write (written at every step)
    assert GF.gate_caps(env) == 5
    if RS is not None:
        assert RS.install_caps(env, sems) == {"caps": 5, "wrapped_now": 5}, RS.STATS["notes"]
        assert RS.install_caps(env, sems)["wrapped_now"] == 0
    return env, conts, caps, sems, pins


def _cap_script(env, conts, caps, sems, pins, t):
    import math

    hand = env.scene["robot"]
    at = lambda i: caps[i].pose[:, :3] + torch.tensor([0.0, 0.0, 0.01])      # noqa: E731 - cap i's grasp point
    if t < 5 or t in (60, 130):
        hand.w[:] = 0.04
        hand.p[:, 0, :] = torch.tensor([3.0, 3.0, 2.0])
    if 5 <= t < 10:                                                 # the open hand turns far from every cap (the frame's angle changes)
        hand.q[:, 0, :] = torch.tensor(_yaw_q(0.3 * (t - 4)))
    if t == 12:
        hand.p[:, 0, :] = at(0)
    if t == 13:
        hand.w[:] = 0.0                                             # closes on cap 0
    if 14 <= t < 40:
        hand.q[:, 0, :] = torch.tensor(_yaw_q(1.5 + 0.1 * (t - 13)))            # turns it off (90 deg)
    if t == 40:
        caps[0].pose[:, 2] += 0.2                                   # lifted away
        hand.p[:, 0, :] = at(0)
    if t == 44:
        caps[0].pose[:, 2] -= 0.19                                  # back over the mouth
        hand.p[:, 0, :] = at(0)
    if 46 <= t < 60:
        hand.q[:, 0, :] = torch.tensor(_yaw_q(4.1 - 0.15 * (t - 45)))           # screwed on again
    if t == 20:
        conts[2].semantic_list[0].held[:] = True                    # container 2 is held in a hand: its cap is written with it
        conts[2].pose[:, 0] += 0.01
    if t == 26:
        conts[2].semantic_list[0].held[:] = False
    if t == 30:
        pins.add(("c0", 0))
        pins.add(("c1", 0))                                         # a clamp pins containers 0 and 1 (env 0)
    if t == 36:
        pins.clear()
    if t == 70:
        sems[4].set_value(types.SimpleNamespace(value={"action": "open"}, env_ids=None))
    if t == 76:
        sems[4].set_value(types.SimpleNamespace(value={"action": "close"}, env_ids=None))
    if t == 80:
        conts[1].pose[:, 3:7] = torch.tensor(_yaw_q(0.4))           # container 1 turned where it stands
    if t == 90:
        hand.p[:, 0, :] = at(1)
        hand.w[:] = 0.0                                             # closes on cap 1, a short turn, lets go: twist stays
    if 91 <= t < 96:
        hand.q[:, 0, :] = torch.tensor(_yaw_q(0.2 * (t - 90)))
    if t == 96:
        hand.w[:] = 0.04
    if t == 110:
        hand.w[:] = 0.0                                             # closes far from every cap
    if t == 114:
        hand.w[:] = 0.04
    if t == 120:
        sems[2].reset(torch.arange(env.num_envs))
    _ = math


def _cap_run(C, n, RS=None, steps=140):
    env, conts, caps, sems, pins = _cap_world(C, n, RS)
    out = []
    for t in range(steps):
        _cap_script(env, conts, caps, sems, pins, t)
        for s in sems:
            s.step()
        out.append([{k: _bits(getattr(s, k)) for k in CAP_KEYS} | {"one": s._grip is s.held and s.held is s._last_held} for s in sems]
                   + [(_bits(b.pose), _bits(b.vel), list(b.writes)) for b in caps + conts]
                   + [list(c.permanent_wrench_composer.calls) for c in conts])
    return out, sems


@pytest.mark.parametrize("n", [1, 2])
def test_cap_rule_skip_leaves_what_the_labs_rule_leaves(n, capsys):
    _A1, C1, RS = _lab(NEW, "lab_rs_new")
    RS.set_mode("off")
    want, sems0 = _cap_run(C1, n)                                   # the lab's chain alone
    said0 = capsys.readouterr().out
    assert int(sems0[0].opened.sum()) == n and int(sems0[0].closed.sum()) == n, "the script does not unscrew and screw cap 0"
    assert bool((sems0[1].twist != 0).any()) and int(sems0[4].opened.sum()) == 0 and not bool(sems0[4].twist.any())
    for mode in ("off", "on", "shadow"):
        for k, v in RS.STATS.items():
            RS.STATS[k] = [] if isinstance(v, list) else (None if k == "first_mismatch" else 0)
        RS.STATS.pop("_writes", None)
        RS.set_mode(mode)
        got, sems = _cap_run(C1, n, RS)
        said = capsys.readouterr().out
        for t, (a, b) in enumerate(zip(want, got)):
            assert a == b, (mode, t, [(i, k) for i, (x, y) in enumerate(zip(a, b)) if isinstance(x, dict) for k in x if x[k] != y[k]])
        assert said.replace("\n", "") == said0.replace("\n", "") or said == said0, mode
        st = RS.report()
        assert not st["notes"], st["notes"]
        if mode == "off":
            assert st["cap_calls"] == 0
        if mode == "on":
            n_on = st["cap_skipped"]
            assert 200 <= n_on < st["cap_calls"], st                     # (the hand is closed for 55 of the 140 steps; cap 3 is never idle)
        if mode == "shadow":                                             # every step the skip took is compared with the lab's own
            assert st["cap_skipped"] == 0 and st["cap_compared"] == n_on and st["cap_mismatches"] == 0 and st["cap_writes_in_idle"] == 0, st
    RS.set_mode("off")


def test_a_cap_whose_wrappers_are_not_known_is_never_skipped():
    _A1, C1, RS = _lab(NEW, "lab_rs_new")
    for k, v in RS.STATS.items():
        RS.STATS[k] = [] if isinstance(v, list) else (None if k == "first_mismatch" else 0)
    RS.set_mode("on")
    env, conts, caps, sems, pins = _cap_world(C1, 1, None)
    inner = sems[2].step
    sems[2].step = lambda: inner()                                  # someone's wrapper this file has not read
    sems[0]._write_cap = lambda *a, **k: None                       # (and a write replacement it has not read)
    RS.install_caps(env, sems)
    w3 = len(caps[3].writes)
    for t in range(6):
        _cap_script(env, conts, caps, sems, pins, t)
        memo_skipped = RS.STATS["cap_skipped"]
        for i in (0, 2, 3):
            sems[i].step()
        assert RS.STATS["cap_skipped"] == memo_skipped, (t, RS.STATS)
    assert len(caps[3].writes) == w3 + 12                           # the rule's own write: pose + velocity at every step
    sems[1].step(), sems[4].step()
    assert RS.STATS["cap_skipped"] == 2
    RS.set_mode("off")


def test_cap_part_stays_off_on_other_lab_texts(monkeypatch):
    _A1, C1, RS = _lab(NEW, "lab_rs_new")
    env, _conts, _caps, sems, _pins = _cap_world(C1, 1, None)
    monkeypatch.setitem(RS.LAB_FILES, "clamps.py", "0" * 40)
    out = RS.install_caps(env, sems)
    assert out["caps"] == 0 and "clamps.py" in out["off"] and not any(getattr(s.step, "_rest_skip", False) for s in sems)
    RS.STATS["notes"].clear()


# ---- the host's setting -------------------------------------------------------------------------------------------------------------
def test_host_setting_sets_the_labs_mode(monkeypatch):
    from rua.host2 import fastpaths as FP
    from rua.host2 import scene as SC

    _A1, C1, RS = _lab(NEW, "lab_rs_new")
    assert FP.SETTINGS["rest_skip"][:3] == ("HOST2_REST_SKIP", "1", "0")
    env, _conts, _caps, sems, _pins = _cap_world(C1, 1, None)
    monkeypatch.setattr(FP, "_rest_mod", lambda: RS)
    monkeypatch.setattr(SC, "semantics_of", lambda e, name: list(sems) if name == "ScrewCap" else [])
    for var in ("HOST2_FAST", "HOST2_REST_SKIP", "HOST2_FAST_SHADOW"):
        monkeypatch.delenv(var, raising=False)
    out = FP.install_rest_skip(env)
    assert out["rest_skip"] == "on" and out["rest_skip_caps"]["wrapped_now"] == 5 and RS.MODE["m"] == "on" and FP.active()["rest_skip"] == "1"
    assert FP.report()["rest_skip"]["mode"] == "on"
    monkeypatch.setenv("HOST2_FAST_SHADOW", "1")
    assert FP.install_rest_skip(env)["rest_skip"] == "shadow" and RS.MODE["m"] == "shadow"
    monkeypatch.setenv("HOST2_REST_SKIP", "0")
    assert FP.install_rest_skip(env) == {"rest_skip": "off"} and RS.MODE["m"] == "off" and FP.active()["rest_skip"] == "0"
    monkeypatch.delenv("HOST2_REST_SKIP")
    monkeypatch.setenv("HOST2_FAST", "0")                            # the one switch for comparisons turns it off with the others
    assert FP.install_rest_skip(env) == {"rest_skip": "off"} and FP.active()["rest_skip"] == "0" and FP.active()["all_off"]
    monkeypatch.setattr(FP, "_rest_mod", lambda: None)               # a build without the part
    assert "no rest skip" in FP.install_rest_skip(env)["rest_skip"]
    RS.set_mode("off")




