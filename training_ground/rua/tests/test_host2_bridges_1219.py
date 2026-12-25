"""Offline tests of the host2 bridges of round bridges1 (rua/host2/checks/franka_reads_audit.json group 1): U5 (pour / swirl
watch without a panel runner), U1a (every GraspAttach off for the episode), U1b (hand-over of an item held at the start), U10 (clamp
waits hold the body), U4 (SlotAttach release when the body grips), U13 (truth container), U14 (clearance skips the body), U15 (base
read-out fields).  No simulator: fakes stand for the scene's objects; the bridges' own code runs."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rua.bodies._twohand import contract as TC
from rua.host2 import bodies as B
from rua.host2 import scene as SC
from rua.host2 import session as HS

NAMES = ("unitree_g1d_dex3", "unitree_h2plus")


# ------------------------------------------------------------------------------------------------ fakes
class FakeGA:
    """GraspAttach's fields the bridges touch."""

    def __init__(self, asset, held=False, riders=()):
        self.parent_asset = asset
        self._robot, self._grip_ids, self._ee = "franka", [7, 8], "ee"
        self.held = torch.tensor([held])
        self._was_closed = torch.tensor([held])
        self._hold_cache = ("cached",)
        self.cfg = SimpleNamespace(riders=list(riders))
        self._rider_on = torch.ones((1, max(1, len(riders))), dtype=torch.bool)


class FakeAsset:
    def __init__(self, p, q=(0.0, 0.0, 0.0, 1.0), sems=()):
        self.data = SimpleNamespace(root_link_pos_w=torch.tensor([list(p)], dtype=torch.float32),
                                    root_link_quat_w=torch.tensor([list(q)], dtype=torch.float32))
        self.semantic_list = list(sems)
        self.writes = []

    def write_root_link_pose_to_sim_index(self, root_pose, env_ids):
        self.writes.append(("pose", root_pose.tolist()))
        self.data.root_link_pos_w = root_pose[:, :3].clone()
        self.data.root_link_quat_w = root_pose[:, 3:].clone()

    def write_root_link_velocity_to_sim_index(self, root_velocity, env_ids):
        self.writes.append(("vel", root_velocity.tolist()))


class FakeScene(dict):
    def __init__(self, assets):
        super().__init__(assets)
        self.env_origins = torch.zeros((1, 3))

    def keys(self):
        return list(super().keys())


def tilt_deg(q):
    x, y, z, w = (float(c) for c in q)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


class FakeInner:
    def __init__(self, assets, handled=()):
        self.env = SimpleNamespace(scene=FakeScene(assets), device="cpu", num_envs=1, cfg=SimpleNamespace(decimation=10))
        self.env_index = 0
        self.handled = list(handled)
        self.scene = SimpleNamespace(cid_of={}, assets={})
        self.world = None
        self.dt = 1.0 / 12.0

    def held(self, obj):
        return False

    def pose(self, n):
        a = self.env.scene[n]
        return a.data.root_link_pos_w[0].clone(), a.data.root_link_quat_w[0].clone()

    @staticmethod
    def tilt_deg(q):
        return tilt_deg(q)


class ThirdBody(B.HandBody):
    """A made-up third body with ONE hand ('claw'), implementing only the hand interface (bodies.HandBody).  Every bridge test runs
    on it: a bridge that names or assumes a robot breaks here.  Keyword arguments replace interface methods / values."""

    name = "third_body"
    HANDS = ("claw",)
    HANDOVER_HAND = "claw"
    DEFAULT_HAND = "claw"
    physics_dt = 1 / 100
    v_default = 0.05
    spec = SimpleNamespace(fingertips=("pin",))

    def __init__(self, **over):
        self.namer = None
        self.state = {"holding": None, "gripped": None}
        self.calls = []
        for k, v in over.items():
            setattr(self, k, v)

    # the interface, body-specific half
    def grasp_w(self, ses, hand):
        return np.array([0.3, 0.0, 1.0])

    def grasp_pose_w(self, ses, hand):
        return self.grasp_w(ses, hand), np.eye(3), np.array([1.0, 0.0, 0.0])

    def holding(self, ses, hand):
        return self.state["holding"]

    def gripped(self, ses, hand):
        return self.state["gripped"]

    def opening(self, ses, hand):
        return 0.04

    def hand_command(self, ses, hand):
        return {"shape": "shut", "value": None}

    def hand_link_paths(self, ses, hand):
        return ["/World/third/claw"]

    def finger_link_paths(self, ses):
        return ["/World/third/claw"]

    def contact_n(self, ses, hand, obj):
        return 0.0

    def watched_objects(self, ses):
        return []

    def set_contact_namer(self, ses, fn):
        self.namer = fn

    def contact_namer(self, ses):
        return self.namer

    def hand_points_w(self, ses):
        return [self.grasp_w(ses, "claw")]

    def fingertip_w(self, ses, hand, finger):
        return self.grasp_w(ses, hand)

    def to_action(self, ses, p):
        return np.asarray(p, float)

    def from_action(self, ses, p):
        return np.asarray(p, float)

    def dir_to_action(self, ses, v):
        return np.asarray(v, float)

    def observe(self, ses):
        return {"base": {"u_m": 0.31, "v_m": 0.062}, "hands": {"claw": {"xyz": [0.3, 0.0, 1.0]}}}

    def act(self, ses, a):
        self.calls.append(a)
        return {"outcome": {"status": "reached", "control": a["control"], "message": ""}}

    def hold(self, ses, n):
        self.calls.append(("hold", n))

    def validate_action(self, a):          # the third body's own contract: it names its own hand
        if a.get("hand") not in (None, "claw"):
            raise ValueError(a)
        return dict(a)

    def close_action(self, hand):
        return {"control": "hand", "hand": hand, "shape": "shut", "value": -1.0}


def bare_session(inner, ad=None, bs=None, proxy=None, step=None):
    ad = ThirdBody() if ad is None else ad
    s = HS.TwoHandSession.__new__(HS.TwoHandSession)
    s.inner, s.ad, s.bs = inner, ad, bs or SimpleNamespace()
    s.proxy = proxy or SimpleNamespace(n=0, dec=10)
    s.step = dict(step or {})
    s.bridges, s.ctx, s.watch, s.own = {}, {}, None, None
    s.ga_saved, s.handover, s.spec = None, None, getattr(ad, "spec", None)
    s.press_hand, s.shape_cmd = None, {h: None for h in ad.hands(None)}
    s._main = lambda fn, *a: fn(*a)
    return s


# ------------------------------------------------------------------------------------------------ U5
def test_u5_watch_without_runner_is_not_bridged_as_a_panel(monkeypatch):
    """pour / swirl: SK.begin sets a watch with no 'runner'; _start must not touch it as a PressWatch (was: AttributeError)."""
    from rua import skills as SK

    inner = FakeInner({})
    s = bare_session(inner, step={"verb_class": "pour"})
    monkeypatch.setattr(HS.CH, "snapshot", lambda *a, **k: {})
    monkeypatch.setattr(HS.CH, "scene_name", lambda inner, cid: None)
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])

    class PourLike:
        period = 2

    def begin(cls, sess, ctx, cid, own, plan, args):
        sess.watch = PourLike()
    monkeypatch.setattr(SK, "begin", begin)
    s._start()
    assert s.watch.period == HS.SAMPLE_EVERY_ENV_STEPS
    assert "panel_touch" not in s.bridges and "press_end" not in s.bridges
    assert not hasattr(s.watch, "end_fn")


def test_u5_press_watch_still_bridged(monkeypatch):
    from rua import skills as SK

    inner = FakeInner({})
    s = bare_session(inner, step={"verb_class": "press"})
    monkeypatch.setattr(HS.CH, "snapshot", lambda *a, **k: {})
    monkeypatch.setattr(HS.CH, "scene_name", lambda inner, cid: None)
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])
    seen = []
    monkeypatch.setattr(HS.TwoHandSession, "_bridge_panel_touch", lambda self, r: seen.append(r))

    class PressLike:
        runner, period = "the runner", 2

    monkeypatch.setattr(SK, "begin", lambda cls, sess, *a: setattr(sess, "watch", PressLike()))
    s._start()
    assert seen == ["the runner"] and s.watch.end_fn == s._press_end_env and s.bridges["press_end"]


# ------------------------------------------------------------------------------------------------ U1a
def test_u1a_ga_off_clears_holds_and_restore_gives_the_franka_back(monkeypatch):
    a, b = FakeAsset((0, 0, 1)), FakeAsset((1, 0, 1))
    g1, g2 = FakeGA(a, held=True), FakeGA(b)
    inner = FakeInner({"beaker": a, "flask": b})
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [g1, g2] if cls == "GraspAttach" else [])
    saved = SC.ga_off(inner)
    assert len(saved) == 2
    for g in (g1, g2):
        assert g._robot is None and g._grip_ids is None and not bool(g.held.any()) and not bool(g._was_closed.any())
        assert g._hold_cache is None
    assert SC.ga_restore(saved) == 2
    assert g1._robot == "franka" and g1._grip_ids == [7, 8]
    assert not bool(g1.held.any())                 # the hold stays cleared (the item was handed over)


def test_u1a_session_unbridge_restores_graspattach(monkeypatch):
    a = FakeAsset((0, 0, 1))
    g = FakeGA(a, held=True)
    inner = FakeInner({"beaker": a})
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [g] if cls == "GraspAttach" else [])
    s = bare_session(inner)
    s.ga_saved = SC.ga_off(inner)
    s._unbridge()
    assert g._robot == "franka" and s.ga_saved is None


# ------------------------------------------------------------------------------------------------ U4
class FakeSlot:
    def __init__(self, names):
        self.object_names = list(names)

    def _held(self):
        return torch.zeros((1, len(self.object_names)), dtype=torch.bool)


def test_u4_slot_release_when_the_body_grips(monkeypatch):
    sa = FakeSlot(["qtube50_1", "vial"])
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [sa] if cls == "SlotAttach" else [])
    ad = ThirdBody()
    proxy = SimpleNamespace(n=0, dec=10)
    s = bare_session(FakeInner({}), ad=ad, proxy=proxy)
    s._bridge_slots()
    assert s.bridges["slot_release"] == 1
    assert sa._held().tolist() == [[False, False]]
    ad.state["gripped"] = "qtube50_1"
    proxy.n = 1                                     # the next physics step: the cache is read again
    assert sa._held().tolist() == [[True, False]]
    s._unbridge()
    assert "_held" not in sa.__dict__ and sa._held().tolist() == [[False, False]]


# ------------------------------------------------------------------------------------------------ U10
def test_u10_clamp_wait_holds_the_body_for_the_same_env_steps():
    calls = []
    ad = ThirdBody(hold=lambda bs, n: calls.append(n), physics_dt=1 / 120)
    inner = FakeInner({})
    s = bare_session(inner, ad=ad, proxy=SimpleNamespace(n=0, dec=10))
    s._bridge_hold()
    inner.hold(0.1)                                 # executor._dclamp_wait: hold(0.1) = int(0.1 / (1/12)) = 1 env step
    inner.hold(0.5)                                 # 6 env steps
    assert calls == [10, 60]
    s._unbridge()
    assert "hold" not in inner.__dict__


# ------------------------------------------------------------------------------------------------ U13 / U14 / U15
def test_u13_truth_gets_the_verbs_container(monkeypatch):
    from rua.isaac import truth as TR

    got = {}

    class TS:
        def __init__(self, inner, oracle=False, container=None):
            got["container"] = container

        def scene_graph(self, q, _c, cameras=None):
            return {"ok": True}
    monkeypatch.setattr(TR, "TruthSource", TS)
    s = bare_session(FakeInner({}), step={"container": "beaker_100ml_1"})
    s._in_body_frame = lambda fn: fn()
    assert s.truth(["place:"]) == {"ok": True} and got["container"] == "beaker_100ml_1"
    s.ctx = {"container": "flask_1"}
    s.truth(["*"])
    assert got["container"] == "flask_1"


def test_u14_clearance_skip_adds_the_body_root(monkeypatch):
    from rua.isaac import clearance as CL

    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/World/envs/env_0/Robot"])
    monkeypatch.setitem(SC.STATE, "spawn", {"/World/envs/env_0/robot_twohand": {}})
    ad = ThirdBody()
    inner = FakeInner({})
    s = bare_session(inner, ad=ad)
    out = s._in_body_frame(lambda: CL._skip(inner, []))
    assert out == ["/World/envs/env_0/Robot", "/World/envs/env_0/robot_twohand"]
    assert CL._skip(inner, []) == ["/World/envs/env_0/Robot"]          # restored after the call
    assert s._in_body_frame(lambda: CL._skip(object(), [])) == ["/World/envs/env_0/Robot"]      # another executor: unchanged


def test_u15_base_fields_are_the_bodys():
    ad = ThirdBody()
    s = bare_session(FakeInner({}), ad=ad, step={"verb_class": "base"})
    r = {"success": True, "code": "OK", "spot": "S2", "u_m": 0.9, "z_m": 0.857, "v_m": 0.06}
    s._base_fields(r)
    assert r["success"] is True and r["code"] == "OK"
    assert r["spot"] is None and r["z_m"] is None and r["u_m"] == 0.31 and r["v_m"] == 0.062
    assert r["franka_fields_replaced"] == {"spot": "S2", "u_m": 0.9, "z_m": 0.857, "v_m": 0.06}


# ------------------------------------------------------------------------------------------------ project rule 12-19: no rule names a robot
BRIDGE_FILES = ("rua/host2/session.py", "rua/host2/scene.py", "rua/host2/host.py")
URDFS = ("rua/bodies/unitree_g1d_dex3/model/g1_d_with_dex3_1.urdf", "rua/bodies/_vendor/unitree_ros/robots/h2_plus/H2_Plus.urdf")


def _robot_words():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    words = set(B.NAMES) | {"unitree", "Unitree", "G1D", "H2Plus", "g1d", "h2plus", "dex3", "Dex3", "H2_Plus", "g1_d", "G1-D", "H2 Plus"}
    for u in URDFS:
        txt = (root / u).read_text()
        words |= set(re.findall(r'<(?:link|joint)\s+name="([^"]+)"', txt)) - {"world"}      # 'world': the URDFs' generic root
    for b in (B.G1D, B.H2Plus):                           # the bodies' hand names, as string literals
        words |= {f'"{h}"' for h in b.HANDS} | {f"'{h}'" for h in b.HANDS}
    return root, words


def test_no_bridge_names_a_robot():
    """a rule / bridge never names or special-cases a robot - no body name, no link or joint name of a robot's URDF, no
    hand name of a body.  Everything body-specific is in the body's adapter (rua/host2/bodies.py) behind bodies.HandBody."""
    import re

    root, words = _robot_words()
    assert len(words) > 50
    bad = []
    for f in BRIDGE_FILES:
        txt = (root / f).read_text()
        for w in words:
            pat = re.escape(w) if w.startswith(('"', "'")) else r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])"
            for m in re.finditer(pat, txt):
                bad.append((f, txt.count("\n", 0, m.start()) + 1, w))
    assert bad == []


def test_every_bridge_runs_on_a_third_body(monkeypatch):
    """One made-up body with one hand, implementing only bodies.HandBody: every bridge of the episode runs on it unchanged."""
    a, b = FakeAsset((0, 0, 1)), FakeAsset((1, 0, 1))
    ga = FakeGA(a, held=True)
    sa = FakeSlot(["vial"])
    inner = FakeInner({"beaker": a, "vial": b})
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: {"GraspAttach": [ga], "SlotAttach": [sa]}.get(cls, []))
    ad = ThirdBody()
    s = bare_session(inner, ad=ad, proxy=SimpleNamespace(n=0, dec=10))
    s.ga_saved = SC.ga_off(inner)                                       # U1a
    s._bridge_executor()                                                # held / finger width / U10 hold / U4 slots
    assert inner.held("beaker") is False
    ad.state["holding"] = "beaker"
    assert inner.held("beaker") is True and inner._finger_width() == 0.04
    inner.hold(0.25)
    assert ad.calls[-1] == ("hold", 3 * 10)
    ad.state["gripped"] = "vial"
    s.proxy.n = 1
    assert sa._held().tolist() == [[True]]
    assert s._hand_near(np.array([0.0, 0.0, 0.0])) == "claw" and s._hand_near() == "claw"
    assert np.allclose(s._press_end_env(), [0.3, 0.0, 1.0])
    s._unbridge()                                                       # everything back
    assert "held" not in inner.__dict__ and "_held" not in sa.__dict__ and ga._robot == "franka"
    # the interface's generic turn angle
    R0 = np.eye(3)
    c, s_ = math.cos(0.4), math.sin(0.4)
    tb = ThirdBody(grasp_pose_w=lambda ses, h: (np.zeros(3), np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]), np.array([1.0, 0, 0])))
    assert math.isclose(tb.turn_angle(None, "claw", [1, 0, 0], R0), 0.4, abs_tol=1e-9)
    assert math.isclose(tb.turn_angle(None, "claw", [0, 0, 1], R0), 0.0, abs_tol=1e-9)


INTERFACE = ("hands", "grasp_w", "grasp_pose_w", "turn_angle", "holding", "gripped", "opening", "hand_command", "hand_link_paths",
             "finger_link_paths", "contact_n", "watched_objects", "set_contact_namer", "contact_namer", "hand_points_w", "fingertip_w",
             "to_action", "from_action", "dir_to_action", "observe", "act", "hold", "validate_action", "close_action",
             "default_hand", "place", "frame_from_front", "make_session",
             "articulation_cfg", "after_spawn", "rewatch", "physics_dt", "v_default", "spec", "name")


@pytest.mark.parametrize("name", NAMES)
def test_each_body_implements_the_whole_hand_interface(name):
    a = B.get(name)
    assert isinstance(a, B.HandBody)
    missing = [m for m in INTERFACE if not hasattr(a, m)]
    assert missing == []
    assert a.default_hand in a.hands()
    assert a.validate_action(a.close_action(a.default_hand))["control"] == "hand"
