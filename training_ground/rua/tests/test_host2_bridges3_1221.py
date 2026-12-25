"""bridges3 of host2, offline: the instruments' own virtual-key registration (Matterix chemsim/panel_ui.py PanelInput) heard
from a body through bodies.HandBody only.  The lab's OWN rule runs: PanelInput from the default build's source file (its imports of
isaaclab / the semantics base stubbed with torch equivalents; the rule's code itself is executed unchanged), on a made-up one-handed
third body and a made-up two-handed one."""
from __future__ import annotations

from rua import where as WH
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rua.host2 import panel_bridge as PB
from rua.tests.test_host2_bridges_1219 import ThirdBody, _robot_words

BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source")
PANEL_PY = BUILD / "matterix/matterix/managers/semantics/primitive_semantics/chemsim/panel_ui.py"
ZONE = {"link": "base_link", "link_pose": None, "box_min": [0.40, 0.08, 0.78], "box_max": [0.44, 0.10, 0.80]}   # made up
IN = np.array([0.42, 0.09, 0.79])
OUT = np.array([0.42, 0.30, 0.79])


# ------------------------------------------------------------------------------------------------ the lab's PanelInput, offline
def _qa(q, v):          # quat_apply, (x, y, z, w)
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(xyz.expand_as(v), v, dim=-1)
    return v + w * t + torch.cross(xyz.expand_as(v), t, dim=-1)


def _qai(q, v):         # quat_apply_inverse
    return _qa(torch.cat([-q[..., :3], q[..., 3:]], -1), v)


class _Pred:
    def __init__(self, env, cfg, parent_asset=None, name=None):
        self.env, self.cfg, self.parent_asset, self.name = env, cfg, parent_asset, name

    def print_status(self, *_a, **_k):
        pass


def panel_module(monkeypatch):
    if not PANEL_PY.exists():
        pytest.skip("default build not on disk")
    m = types.ModuleType("isaaclab.utils.math")
    m.quat_apply, m.quat_apply_inverse = _qa, _qai
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.utils", types.ModuleType("isaaclab.utils"))
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", m)
    src = PANEL_PY.read_text()
    src = "\n".join(ln for ln in src.splitlines() if not ln.startswith(("from isaaclab", "from ...", "from .")))
    g = {"__name__": "panel_ui_offline", "configclass": lambda c: c, "SemanticPredicate": _Pred, "SemanticPredicateCfg": object,
         "write_joint": None, "env_prim_path": None}
    exec(compile(src, str(PANEL_PY), "exec"), g)          # noqa: S102 - the build's own file, read-only
    return g


class _Art:
    def __init__(self):
        self.semantic_list = []
        z = torch.zeros((1, 3))
        q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        self.data = SimpleNamespace(root_pos_w=z, root_quat_w=q, body_link_pos_w=z.unsqueeze(1), body_link_quat_w=q.unsqueeze(1),
                                    joint_pos=torch.zeros((1, 0)), joint_pos_limits=torch.zeros((1, 0, 2)))

    def find_bodies(self, names):
        return ([0], ["base_link"]) if any("base_link" in n for n in names) else ([], [])

    def find_joints(self, names):
        return [], []


class _RB:
    def __init__(self):
        self.calls = []

    def invoke(self, e, cap, args, rid, evaluator=False):
        self.calls.append((cap, dict(args)))
        return {"status": "succeeded", "result": {"accepted": True}}


class _Sensor:
    def __init__(self, filtered=True):
        self.cfg = SimpleNamespace(prim_path="/World/envs/env_.*/bal/base_link", filter_prim_paths_expr=["/World/envs/env_.*/robot/x"] if filtered else [])
        self.data = SimpleNamespace(force_matrix_w=torch.zeros((1, 1, 1, 3)) if filtered else None, net_forces_w=torch.zeros((1, 1, 3)))


def make_panel(monkeypatch, sensor="filtered", tip_offset_m=0.0):
    g = panel_module(monkeypatch)
    cfg = g["PanelInputCfg"]()
    cfg.virtual_keys = [{"input": "key_door_left", "gesture": "press", "zone": dict(ZONE), "long_press_s": None, "fire": None}]
    cfg.keys, cfg.knobs, cfg.switches, cfg.axial_pushes = [], [], [], []
    cfg.tip_offset_m = tip_offset_m
    rb = _RB()
    franka_frame = SimpleNamespace(data=SimpleNamespace(target_pos_w=torch.tensor([[[0.0, 0.0, -5.0]]]),
                                                        target_quat_w=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])))
    scene = {"ee_frame_robot": franka_frame}
    if sensor:
        scene["panel_touch_base_link_bal"] = _Sensor(filtered=(sensor == "filtered"))
    env = SimpleNamespace(num_envs=1, device="cpu", step_dt=0.02, scene=scene,
                          semantic_manager=SimpleNamespace(full_semantic_state_transitions={"bal/ChemSimRuntimeBridge": rb}))
    sem = g["PanelInput"](env, cfg, parent_asset=_Art(), name="bal/PanelInput")
    sem.init()
    assert [k["input"] for k in sem._keys] == ["key_door_left"]
    return sem, rb, scene


def presses(rb):
    return [a["input_id"] for c, a in rb.calls if c == "panel.press"]


def run(sem, n):
    for _ in range(n):
        sem.step()


class _Tips:
    """A body whose tips move under test control (tips_fn) and whose finger contact is a flag (contact_fn)."""

    def __init__(self, tips, contact=True):
        self.tips, self.contact, self.paths = list(tips), contact, []

    def ph(self):
        def cfn(path, thr):
            self.paths.append((path, thr))
            return self.contact
        return PB.PanelHand(lambda: self.tips, cfn, 0)


# ------------------------------------------------------------------------------------------------ tests
def test_without_bridge_no_key_registers(monkeypatch):
    """The gap: the scene frame is the parked Franka's; a body at the key changes nothing."""
    sem, rb, _ = make_panel(monkeypatch)
    run(sem, 10)
    assert presses(rb) == []


def test_bridged_tip_in_zone_with_finger_contact_is_a_press(monkeypatch):
    sem, rb, _ = make_panel(monkeypatch)
    body = _Tips([OUT, IN], contact=True)
    saved = PB.install(sem, body.ph())
    run(sem, 5)
    assert presses(rb) == []                       # held: a key without long-press fires on release (the rule's own timing)
    body.tips = [OUT, OUT]
    run(sem, 1)
    assert presses(rb) == ["key_door_left"]
    d = [a["duration_s"] for c, a in rb.calls if c == "panel.press"][0]
    assert d == pytest.approx(5 * 0.02, abs=1e-6)
    assert body.paths and body.paths[0] == ("/World/envs/env_0/bal/base_link", float(sem.cfg.zone_contact_threshold_N))
    PB.uninstall(sem, saved)


def test_tip_in_zone_without_finger_contact_is_no_press(monkeypatch):
    sem, rb, _ = make_panel(monkeypatch)
    body = _Tips([IN], contact=False)
    PB.install(sem, body.ph())
    run(sem, 4)
    body.tips = [OUT]
    run(sem, 2)
    assert presses(rb) == []


def test_contact_without_tip_in_zone_is_no_press(monkeypatch):
    sem, rb, _ = make_panel(monkeypatch)
    body = _Tips([OUT], contact=True)
    PB.install(sem, body.ph())
    run(sem, 4)
    body.tips = []
    run(sem, 2)
    assert presses(rb) == []


def test_zone_margin_is_the_rules_own(monkeypatch):
    sem, rb, _ = make_panel(monkeypatch)
    m = float(sem.cfg.zone_margin_m)
    just_in = np.array([ZONE["box_max"][0] + 0.5 * m, 0.09, 0.79])
    just_out = np.array([ZONE["box_max"][0] + 2.0 * m, 0.09, 0.79])
    body = _Tips([just_out])
    PB.install(sem, body.ph())
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == []
    body.tips = [just_in]
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == ["key_door_left"]


def test_no_sensor_needs_no_contact_as_before(monkeypatch):
    sem, rb, _ = make_panel(monkeypatch, sensor=None)
    body = _Tips([IN], contact=False)
    PB.install(sem, body.ph())
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == ["key_door_left"]
    assert body.paths == []                        # the rule asked no contact


def test_unfiltered_sensor_uses_the_scenes_reading(monkeypatch):
    sem, rb, scene = make_panel(monkeypatch, sensor="net")
    body = _Tips([IN], contact=False)
    PB.install(sem, body.ph())
    scene["panel_touch_base_link_bal"].data.net_forces_w = torch.tensor([[[0.0, 0.0, 1.0]]])
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == ["key_door_left"]
    assert body.paths == []


def test_tip_offset_lands_on_the_bodys_tip(monkeypatch):
    """The rule's tip_offset_m (the Franka's fingertip end beyond its frame) is undone: the point tested is the body's tip itself."""
    sem, rb, _ = make_panel(monkeypatch, tip_offset_m=0.05)
    body = _Tips([IN])
    PB.install(sem, body.ph())
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == ["key_door_left"]


def test_uninstall_restores_the_scene_frame_and_rule(monkeypatch):
    sem, rb, scene = make_panel(monkeypatch)
    before = sem._ee
    saved = PB.install(sem, _Tips([IN]).ph())
    assert sem._ee is not before and "_zone_pressed" in sem.__dict__ and "_finger_contact" in sem.__dict__
    PB.uninstall(sem, saved)
    assert sem._ee is before and "_zone_pressed" not in sem.__dict__ and "_finger_contact" not in sem.__dict__


def test_body_tips_are_every_hand_and_fingertip_of_the_interface():
    """body_tips_fn reads only HandBody: fingertip_w of every hand x spec.fingertips (+ a held press tool's tip)."""
    calls = []

    class TwoHands(ThirdBody):
        HANDS = ("a", "b")
        spec = SimpleNamespace(fingertips=("f1", "f2"))

        def fingertip_w(self, ses, hand, finger):
            calls.append((hand, finger))
            return np.array([len(calls), 0.0, 0.0])

    ad = TwoHands()
    ses = SimpleNamespace(ad=ad, bs=None, spec=ad.spec, _held_press_tool=lambda: None, _o0=lambda: np.zeros(3))
    pts = PB.body_tips_fn(ses)()
    assert sorted(calls) == [("a", "f1"), ("a", "f2"), ("b", "f1"), ("b", "f2")] and len(pts) == 4


def test_held_press_tool_tip_is_a_tip():
    ad = ThirdBody(fingertip_w=lambda ses, h, f: np.array([0.0, 0.0, 0.0]))
    ses = SimpleNamespace(ad=ad, bs=None, spec=ad.spec, _held_press_tool=lambda: "press_tool_1", _o0=lambda: np.array([10.0, 0.0, 0.0]),
                          _tool_tip_w=lambda t: (np.array([1.0, 2.0, 3.0]),))
    pts = PB.body_tips_fn(ses)()
    assert len(pts) == 2 and np.allclose(pts[1], [11.0, 2.0, 3.0])          # env frame + the env origin


def test_tips_cached_per_physics_step():
    n = {"calls": 0, "step": 0}

    def tips():
        n["calls"] += 1
        return [IN]
    ph = PB.PanelHand(tips, lambda p, t: True, 0, step_key=lambda: n["step"])
    ph.tips(), ph.tips()
    assert n["calls"] == 1
    n["step"] = 1
    ph.tips()
    assert n["calls"] == 2


def test_panel_bridge_names_no_robot():
    root, words = _robot_words()
    txt = (root / "rua/host2/panel_bridge.py").read_text()
    bad = []
    for w in words:
        pat = re.escape(w) if w.startswith(('"', "'")) else r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])"
        bad += [w for _m in re.finditer(pat, txt)]
    assert bad == []


def test_scene_without_the_frame_gets_the_rules_own_zone_keys(monkeypatch):
    """A scene with no ee frame at init(): the rule left its virtual keys out ('virtual keys disabled'); the bridge runs the rule's own
    init() on a copy with the stand-in frame, takes only its zone records, and takes them away again at uninstall."""
    g = panel_module(monkeypatch)
    cfg = g["PanelInputCfg"]()
    cfg.virtual_keys = [{"input": "key_tare", "gesture": "press", "zone": dict(ZONE), "long_press_s": None, "fire": None}]
    cfg.keys, cfg.knobs, cfg.switches, cfg.axial_pushes = [], [], [], []
    rb = _RB()
    env = SimpleNamespace(num_envs=1, device="cpu", step_dt=0.02, scene={"panel_touch_base_link_bal": _Sensor()},
                          semantic_manager=SimpleNamespace(full_semantic_state_transitions={"bal/ChemSimRuntimeBridge": rb}))
    sem = g["PanelInput"](env, cfg, parent_asset=_Art(), name="bal/PanelInput")
    sem.init()
    assert sem._keys == [] and sem._ee is None
    frames0 = sem._frames
    body = _Tips([IN])
    saved = PB.install(sem, body.ph())
    assert [k["input"] for k in sem._keys] == ["key_tare"]
    run(sem, 3)
    body.tips = []
    run(sem, 1)
    assert presses(rb) == ["key_tare"]
    rec = PB.record([(sem, saved)])
    assert rec["panels"][0]["zone_keys_added_by_bridge"] == ["key_tare"] and rec["panels"][0]["sent"][0]["capability"] == "panel.press"
    PB.uninstall(sem, saved)
    assert sem._keys == [] and sem._ee is None and sem._frames is frames0
