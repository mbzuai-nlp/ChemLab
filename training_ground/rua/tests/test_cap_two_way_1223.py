"""HOST2_CAP_TWO_WAY: turned back in the grip, a cap that is being screwed on loses that turn; the right way, regrips and uncapping stay as they were."""
import math

import numpy as np

from rua.host2 import cap_two_way as TW
from rua.host2 import session as SES
from rua.tests.test_cap_net_turn_1222 import Lab, rz


class Sem(Lab):
    """the lab's rule with the names the wrapper reads"""
    _last_yaw = property(lambda self: [self.last_yaw])
    _last_held = property(lambda self: [self.last_held])


def run(strokes, two, monkeypatch, on=False):
    S = {"a": 0.0, "shut": False, "n": 0}

    class Ad:
        physics_dt = 1.0 / 120.0
        hands = lambda self, bs: ["right"]
        grasp_w = lambda self, bs, h: np.zeros(3)
        grasp_pose_w = lambda self, bs, h: (np.zeros(3), rz(S["a"]), None)
        gripped = lambda self, bs, h: "cap" if S["shut"] else None

        def turn_angle(self, bs, h, k, R_last):
            D = rz(S["a"]) @ R_last.T
            return math.atan2(D[1, 0], D[0, 0])

    monkeypatch.setattr(SES.CapHand, "HAND_MEMO", False)
    monkeypatch.setattr(SES.CapHand, "TWO_WAY", two)
    lab = Sem(on)
    ch = lab.ch = SES.CapHand(Ad(), object(), "cap", 0.0, lambda: (np.zeros(3), np.eye(3)), lambda: (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
                              lambda: S["n"], 1.0 / 120.0)
    ch._engaged = lambda: not lab.on[0] and lab.twist[0] < 0.0
    rows = TW.install([(lab, ch)], 0) if two else []
    for deg, shut in strokes:
        S["shut"] = shut
        for i in range(60):
            S["n"] += 1
            S["a"] += math.radians(deg) / 59 if i else 0.0
            ch.update()
            lab.step()
    TW.uninstall(rows)
    assert "step" not in lab.__dict__
    return math.degrees(lab.twist[0])


def test_the_wrong_way_earns_nothing(monkeypatch):
    wrong = [(-5, True), (30, True), (-25, False)] * 12                    # made up from what was traced: each grip a few deg clockwise (0 to 8), then the stroke the wrong way
    assert abs(run(wrong, False, monkeypatch) + 60) < 6                    # what is paid without the switch
    assert abs(run(wrong, True, monkeypatch)) < 1e-6


def test_the_right_way_with_regrips_counts_as_before(monkeypatch):
    right = [(-55, True), (55, False)] * 8
    assert abs(run(right, True, monkeypatch) - run(right, False, monkeypatch)) < 1e-6 and run(right, True, monkeypatch) < -420


def test_the_right_way_loses_only_what_is_turned_back_in_the_grip(monkeypatch):
    slack = [(-46, True), (10, True), (36, False)] * 6
    assert abs(run(slack, False, monkeypatch) + 276) < 14 and abs(run(slack, True, monkeypatch) + 216) < 14


def test_back_in_one_grip_is_taken_back_and_not_below_zero(monkeypatch):
    assert abs(run([(-60, True), (20, True)], True, monkeypatch) + 40) < 2.5
    assert abs(run([(-60, True), (90, True)], True, monkeypatch)) < 1e-6
    assert abs(run([(-60, True), (40, True), (-90, True)], True, monkeypatch) + 110) < 2.5


def test_uncapping_is_untouched(monkeypatch):
    s = [(80, True), (-30, True), (60, True)]
    assert run(s, True, monkeypatch, on=True) == run(s, False, monkeypatch, on=True)


def test_the_text_says_what_the_count_does(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2 import cell_lid, manual
    from rua.skills import _facts as F

    cfg = NS(cap_grasp_m=0.01, grasp_radius_m=0.019, grasp_radial_m=0.025, unscrew_rad=math.radians(450), screw_rad=math.radians(450), seat_pos=(0, 0, 0.1), capture_radial_m=0.004,
             capture_axial_m=0.02, capture_tilt_rad=0.1, thread_start_m=0.005, thread_torque_nm=None)
    up = np.array([0.0, 0.0, 1.0])
    d = {"n": "bottle", "p": np.zeros(3), "axis": up, "cap": {"on": False, "p": 0.1 * up, "axis": up, "lo": 0.1 * up}}
    sess = NS(inner=NS(pose=lambda n: (np.zeros(3), (0.0, 0.0, 0.0, 1.0)), env_index=0))
    monkeypatch.setattr(cell_lid, "of", lambda pr: None)
    monkeypatch.setattr(F, "at", lambda s, p, *a: "here")
    monkeypatch.setattr(F, "feels_parts", lambda s: True)
    for two in (False, True):
        monkeypatch.setattr(SES.CapHand, "TWO_WAY", two)
        monkeypatch.setenv("HOST2_CAP_TRUE_TURN", "0")
        monkeypatch.setenv("HOST2_CAP_TWO_WAY", str(int(two)))
        facts, rule = " ".join(F.thread_lines(sess, d, NS(twist=[0.0]), cfg, "recap")), " ".join(manual.cap_rule_lines(cfg))
        assert ("only the net turn in the closing direction" in facts) == two == ("net of what the hand turns back" in rule)
