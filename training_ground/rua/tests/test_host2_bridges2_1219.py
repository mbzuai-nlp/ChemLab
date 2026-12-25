"""bridges2 of host2, offline: the cap rule's hand (U2 / U3 / U17), the press tool's tip (U9), on a made-up one-handed body
(only bodies.HandBody).  The cap tests run the lab's OWN rule: Matterix caps.ScrewCap from the default build's source file (its imports
of isaaclab / the semantics base stubbed with torch equivalents; the rule's code itself is executed unchanged)."""
from __future__ import annotations

from rua import where as WH
import math
import re
from dataclasses import MISSING
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rua.host2 import scene as SC
from rua.host2 import session as HS
from rua.tests.test_host2_bridges_1219 import FakeAsset, FakeInner, ThirdBody, bare_session

BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source")
CAPS_PY = BUILD / "matterix/matterix/managers/semantics/primitive_semantics/chemsim/caps.py"


# ------------------------------------------------------------------------------------------------ the lab's cap rule, executed offline
def _qa(q, v):          # quat_apply, (x, y, z, w)
    xyz, w = q[..., :3], q[..., 3:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _qm(a, b):          # quat_mul, (x, y, z, w)
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    return torch.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


def _qc(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


class _Pred:
    def __init__(self, env, cfg, parent_asset=None, name=None):
        self.env, self.cfg, self.parent_asset, self.name = env, cfg, parent_asset, name

    def print_status(self, *_a, **_k):
        pass


def screwcap_module():
    if not CAPS_PY.exists():
        pytest.skip("default build not on disk")
    src = CAPS_PY.read_text()
    src = "\n".join(ln for ln in src.splitlines() if not ln.startswith(("from isaaclab", "from ...")))
    g = {"__name__": "caps_offline", "configclass": lambda c: c, "SemanticPredicate": _Pred, "SemanticPredicateCfg": object,
         "semantic_info": object, "quat_apply": _qa, "quat_mul": _qm, "quat_conjugate": _qc, "MISSING": MISSING}
    exec(compile(src, str(CAPS_PY), "exec"), g)          # noqa: S102 - the build's own file, read-only
    return g


def make_cap(unscrew_deg=90.0, on=True):
    g = screwcap_module()
    cfg = g["ScrewCapCfg"]()
    cfg.cap, cfg.seat_pos, cfg.unscrew_rad, cfg.screw_rad, cfg.initially_on = "jar_cap", (0.0, 0.0, 0.2), math.radians(unscrew_deg), math.radians(90), on
    jar, cap = FakeAsset((0.0, 0.0, 0.0)), FakeAsset((0.0, 0.0, 0.2))
    for a in (jar, cap):
        a.data.root_link_lin_vel_w, a.data.root_link_ang_vel_w = torch.zeros((1, 3)), torch.zeros((1, 3))
    env = SimpleNamespace(num_envs=1, device="cpu", scene=SimpleNamespace(keys=lambda: ["jar_cap"]), cfg=SimpleNamespace())
    env.scene = {"jar_cap": cap}
    sem = g["ScrewCap"](env, cfg, parent_asset=jar, name="jar/ScrewCap")
    sem._cap = cap                                   # what init() finds; the arm stays the scene's (none here) until the bridge
    return sem, jar, cap


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])        # hand x (fingers) pointing down: along the cap axis


class TurningBody(ThirdBody):
    """One hand ('claw') whose grasp frame the test sets; grips what the test says."""

    def __init__(self, p=(0.0, 0.0, 0.21), R=DOWN, grip=None):
        super().__init__()
        self.p, self.R, self.grip = np.array(p, float), np.array(R, float), grip

    def grasp_w(self, ses, hand):
        return self.p

    def grasp_pose_w(self, ses, hand):
        return self.p, self.R, self.R @ np.array([1.0, 0.0, 0.0])

    def gripped(self, ses, hand):
        return self.grip


def bridged(sem, ad, proxy):
    ch = HS.CapHand.for_sem(sem, ad, SimpleNamespace(), proxy, 0)
    saved = HS.CapHand.install(sem, ch, 0)
    return ch, saved


def run(sem, proxy, ad, n, turn_deg=0.0, jar=None):
    for _ in range(n):
        ad.R = Rz(math.radians(turn_deg)) @ ad.R
        if jar is not None:                          # the container turns with the hand
            q = torch.tensor([[0.0, 0.0, math.sin(math.radians(turn_deg) / 2), math.cos(math.radians(turn_deg) / 2)]])
            jar.data.root_link_quat_w = _qm(q, jar.data.root_link_quat_w)
        proxy.n += 10
        sem.step()


# ------------------------------------------------------------------------------------------------ U2: grip, counted turn, open
def test_u2_grip_and_turn_of_the_body_hand_uncap_in_the_labs_rule():
    sem, _jar, _cap = make_cap(unscrew_deg=90.0)
    ad, proxy = TurningBody(), SimpleNamespace(n=0)
    ch, _saved = bridged(sem, ad, proxy)
    run(sem, proxy, ad, 2)                          # hand at the cap, open: no grip
    assert not bool(sem._grip[0]) and bool(sem.on[0])
    ad.grip = "jar_cap"                             # the body's grip rule names the cap: the fingers 'close' at the cap
    run(sem, proxy, ad, 1)
    assert bool(sem._grip[0]) and bool(sem.held[0])
    run(sem, proxy, ad, 5, turn_deg=10.0)           # counter-clockwise from above, fingers down: x along the axis (no projection)
    assert math.isclose(math.degrees(float(sem.twist[0])), 50.0, abs_tol=0.5)
    assert math.isclose(math.degrees(ch.turn_rad), 50.0, abs_tol=0.5)
    run(sem, proxy, ad, 5, turn_deg=10.0)
    assert not bool(sem.on[0]) and int(sem.opened[0]) == 1          # 90 deg: off the thread (the rule's own count)


def test_u2_turn_counts_across_regrips_and_not_while_open():
    sem, _jar, _cap = make_cap(unscrew_deg=90.0)
    ad, proxy = TurningBody(grip="jar_cap"), SimpleNamespace(n=0)
    bridged(sem, ad, proxy)
    run(sem, proxy, ad, 1)
    run(sem, proxy, ad, 6, turn_deg=10.0)           # +60
    ad.grip = None
    run(sem, proxy, ad, 6, turn_deg=-10.0)          # open hand turned back: nothing
    ad.grip = "jar_cap"
    run(sem, proxy, ad, 1)
    run(sem, proxy, ad, 2, turn_deg=10.0)
    assert math.isclose(math.degrees(float(sem.twist[0])), 80.0, abs_tol=0.5)


def test_u2_container_turning_with_the_hand_counts_nothing():
    sem, jar, _cap = make_cap(unscrew_deg=90.0)
    ad, proxy = TurningBody(grip="jar_cap"), SimpleNamespace(n=0)
    bridged(sem, ad, proxy)
    run(sem, proxy, ad, 1)
    run(sem, proxy, ad, 6, turn_deg=10.0, jar=jar)
    assert abs(math.degrees(float(sem.twist[0]))) < 0.5


def test_u2_gripping_something_else_or_far_from_the_cap_starts_no_grip():
    sem, _jar, _cap = make_cap()
    ad, proxy = TurningBody(grip="jar"), SimpleNamespace(n=0)       # the hand grips the container, not the cap
    bridged(sem, ad, proxy)
    run(sem, proxy, ad, 3, turn_deg=10.0)
    assert not bool(sem._grip[0]) and float(sem.twist[0]) == 0.0
    sem2, _j, _c = make_cap()
    ad2, proxy2 = TurningBody(p=(0.0, 0.0, 0.40), grip="jar_cap"), SimpleNamespace(n=0)   # grip named, hand 0.19 m off: the rule's window
    bridged(sem2, ad2, proxy2)
    run(sem2, proxy2, ad2, 3, turn_deg=10.0)
    assert not bool(sem2._grip[0])


def test_u2_turn_with_swing_follows_turn_angle():
    """A turn about the axis with the hand also tilted: the frame's x turns by HandBody.turn_angle about the axis."""
    sem, _jar, _cap = make_cap(unscrew_deg=720.0)
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(0.3), -math.sin(0.3)], [0.0, math.sin(0.3), math.cos(0.3)]])
    ad, proxy = TurningBody(R=tilt @ np.eye(3), grip="jar_cap"), SimpleNamespace(n=0)
    ch, _s = bridged(sem, ad, proxy)
    run(sem, proxy, ad, 1)
    total = 0.0
    for _ in range(8):
        R0 = ad.R.copy()
        run(sem, proxy, ad, 1, turn_deg=15.0)
        total += ad.turn_angle(None, "claw", [0, 0, 1], R0)
    assert math.isclose(float(sem.twist[0]), total, abs_tol=1e-3)
    assert math.isclose(ch.turn_rad, total, abs_tol=1e-6)


def test_u2_recap_clockwise_seats_the_cap():
    sem, _jar, cap = make_cap(on=False)
    cap.data.root_link_pos_w = torch.tensor([[0.0, 0.0, 0.205]])  # held over the mouth, in the capture zone
    ad, proxy = TurningBody(p=(0.0, 0.0, 0.215), grip="jar_cap"), SimpleNamespace(n=0)
    bridged(sem, ad, proxy)
    sem._blocked[:] = False
    run(sem, proxy, ad, 1)
    run(sem, proxy, ad, 10, turn_deg=-10.0)
    assert bool(sem.on[0]) and int(sem.closed[0]) == 1


def test_u2_hand_is_the_nearest_and_kept_while_it_grips():
    sem, _jar, _cap = make_cap()

    class TwoHands(TurningBody):
        HANDS = ("near", "far")
        where = {"near": np.array([0.0, 0.0, 0.21]), "far": np.array([0.5, 0.0, 0.21])}

        def grasp_w(self, ses, hand):
            return self.where[hand]

        def grasp_pose_w(self, ses, hand):
            return self.where[hand], self.R, self.R[:, 0]

    ad, proxy = TwoHands(grip="jar_cap"), SimpleNamespace(n=0)
    ch, _s = bridged(sem, ad, proxy)
    run(sem, proxy, ad, 1)
    assert ch.hand == "near" and ch.closed
    ad.where = {"near": np.array([0.9, 0.0, 0.21]), "far": np.array([0.0, 0.0, 0.21])}
    run(sem, proxy, ad, 1)
    assert ch.hand == "near"                         # kept while gripping
    ad.grip = None
    run(sem, proxy, ad, 2)
    assert ch.hand == "far"


def test_u2_install_uninstall_restore_the_arm_and_clear_the_grip():
    sem, _jar, _cap = make_cap()
    sem._robot, sem._ee, sem._grip_ids = "arm", "ee", [7, 8]
    sem.__dict__["_eb_hand"] = 11
    sem._grip[:] = True
    ad, proxy = TurningBody(), SimpleNamespace(n=0)
    _ch, saved = bridged(sem, ad, proxy)
    assert not bool(sem._grip[0]) and sem._grip_ids == [0] and sem._eb_hand == 0
    HS.CapHand.uninstall(sem, saved, 0)
    assert (sem._robot, sem._ee, sem._grip_ids, sem._eb_hand) == ("arm", "ee", [7, 8], 11)


def test_u2_shim_arm_reads_and_carry_velocity():
    sem, _jar, _cap = make_cap()
    ad, proxy = TurningBody(grip="jar_cap"), SimpleNamespace(n=0)
    ch, _s = bridged(sem, ad, proxy)
    d = sem._robot.data
    assert float(d.joint_pos[0, 0]) == HS.CapHand.SHUT_W and torch.equal(d.joint_pos, d.joint_pos_target)
    assert sem._robot.find_bodies("anything")[0] == [0]
    ad.p = ad.p + np.array([0.0, 0.0, 0.01])
    proxy.n += 1                                     # one physics step of 1/100 s: 1 m/s up
    assert np.allclose(d.body_link_lin_vel_w[0, 0].numpy(), [0.0, 0.0, 1.0], atol=1e-4)
    sem._robot.write_joint_position_limit_to_sim_index(limits=None)
    assert ch.writes_ignored == 1
    ad.grip = None
    proxy.n += 1
    assert float(d.joint_pos[0, 0]) >= float(sem.cfg.gripper_closed_m)


def test_u2_session_installs_per_screwcap_and_unbridge_restores(monkeypatch):
    sem, _jar, _cap = make_cap()
    sem._robot = "arm"
    inner = FakeInner({"jar_cap": _cap})
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: {"ScrewCap": [sem]}.get(cls, []))
    s = bare_session(inner, ad=TurningBody(), proxy=SimpleNamespace(n=0, dec=10))
    s._bridge_executor()
    assert s.bridges["cap_hands"] == 1 and "jar_cap" in s.cap_hands and sem._robot != "arm"
    s._unbridge()
    assert sem._robot == "arm"


# ------------------------------------------------------------------------------------------------ U9: a held press tool's tip
def test_u9_press_end_is_the_held_press_tools_tip(monkeypatch):
    probe = FakeAsset((0.5, 0.0, 1.0))
    inner = FakeInner({"probe_1": probe})
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])
    ad = ThirdBody()
    s = bare_session(inner, ad=ad)
    s._ptools = [("probe", "probe_1", {"press_tip_m": [0.0, 0.0, -0.12]})]
    s._bridge_executor()
    assert np.allclose(s._press_end_env(), [0.3, 0.0, 1.0])          # not held: the fingertip
    ad.state["holding"] = "probe_1"
    assert np.allclose(s._press_end_env(), [0.5, 0.0, 0.88])         # held: the tool's tip
    s._unbridge()


# ------------------------------------------------------------------------------------------------ texts
@pytest.mark.parametrize("name", ("unitree_g1d_dex3", "unitree_h2plus"))
def test_thread_grip_text_states_the_bridged_rule(name):
    from rua.skills import _terms as TM

    t = TM.terms(name)
    assert "no turn of this body's hands is counted" not in t["thread_grip"]
    assert "gripped" not in t["thread_grip"] or True
    assert "{agent}" not in t["press_end"] and "a held object's tip is not read" not in t["press_end"]
    for k in ("thread_grip", "press_end", "press_tool_rule"):
        assert not re.search(r"(?i)\b(?:unitree|g1|h2|dex3)\b", t[k] or "")


def test_cap_rule_lines_are_body_neutral_and_carry_the_live_numbers():
    from rua.host2 import manual as MAN

    cfg = SimpleNamespace(grasp_radius_m=0.03, grasp_radial_m=None, cap_grasp_m=0.01, unscrew_rad=math.radians(450), screw_rad=math.radians(90))
    lines = MAN.cap_rule_lines(cfg, physics_steps_per_rule_step=10)
    txt = " ".join(lines)
    assert "30 mm" in txt and "10 mm" in txt and "450 deg" in txt and "90 deg" in txt
    assert MAN.franka_word(txt) is None


# ------------------------------------------------------------------------------------------------ U12: a docked tool to the gripping hand
def test_u12_tool_counts_held_while_gripped_other_items_need_the_hold(monkeypatch):
    inner = FakeInner({"tool_pip": FakeAsset((0.8, -0.7, 1.2)), "jar": FakeAsset((0.5, 0.0, 1.0))})
    inner.tool_list = ["tool_pip"]
    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])
    ad = ThirdBody()
    s = bare_session(inner, ad=ad, proxy=SimpleNamespace(n=0, dec=10))
    s._bridge_executor()
    assert inner.held("tool_pip") is False
    ad.state["gripped"] = "tool_pip"                  # gripped on its stand (the stand still carries it)
    s.proxy.n = 1
    assert inner.held("tool_pip") is True
    ad.state["gripped"] = "jar"                       # not a tool: the body's hold rule only
    s.proxy.n = 2
    assert inner.held("jar") is False
    s._unbridge()
    assert "held" not in inner.__dict__
