"""HOST2_CAP_THREAD: a cap that is being screwed on is counted only from where it sits on the thread; the grip, the count so far and uncapping stay as they were."""
import math
import types

import pytest
import torch

from rua.host2 import cap_thread as CT


class Lab:
    """The lines of Matterix caps.ScrewCap.step the rule touches: the grip kept in one tensor for now and before, the count, the closing."""

    def __init__(self, on=False, up=0.030, side=0.0):
        self.on, self.twist, self._last_yaw = torch.tensor([on]), torch.zeros(1), torch.zeros(1)
        self._grip = self.held = self._last_held = torch.tensor([False])
        self.cfg = types.SimpleNamespace(cap="x_cap", thread_start_m=0.005, screw_rad=math.radians(450), unscrew_rad=math.radians(450))
        self.at, self.yaw, self.shut = [side, 0.0, up], 0.0, False
        self._cap = types.SimpleNamespace(data=types.SimpleNamespace(root_link_pos_w=torch.tensor([self.at]), root_link_quat_w=torch.tensor([[0.0, 0.0, 0.0, 1.0]])))
        self._blocked = torch.tensor([False])

    def seat_pose_w(self):
        return torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    def step(self):
        self._cap.data.root_link_pos_w = torch.tensor([self.at])
        self._grip = torch.tensor([self.shut])
        held = self._grip
        yaw = torch.tensor([self.yaw])
        d = torch.where(held & self._last_held, torch.remainder(yaw - self._last_yaw + math.pi, 2 * math.pi) - math.pi, torch.zeros(1))
        self._last_yaw, self._last_held = yaw, held
        self.held = held
        self.twist = torch.where(self.on, torch.clamp(self.twist + d, min=0.0), torch.clamp(self.twist + torch.clamp(d, max=0.0), max=0.0))
        if not bool(self.on) and float(-self.twist) >= self.cfg.screw_rad - 1e-4:
            self.on = torch.tensor([True])


def play(lab, strokes, rule=True):
    """strokes: (height mm, side mm, degrees, gripped)"""
    ch = types.SimpleNamespace(closed=False, turn_rad=0.0, dt=1.0 / 120.0)
    rows = CT.install(types.SimpleNamespace(), [(lab, ch)], 0) if rule else []
    for up, side, deg, shut in strokes:
        for i in range(12):
            lab.at, lab.shut, ch.closed = [1e-3 * side, 0.0, 1e-3 * up], shut, shut
            lab.yaw += math.radians(deg) / 11 if i else 0.0
            ch.turn_rad = lab.yaw
            # the cap the rule sees is where the lab reads it in this step
            lab._cap.data.root_link_pos_w = torch.tensor([lab.at])
            lab.step()
            assert bool(lab.held[0]) is shut                                # the grip is never touched
    CT.uninstall(rows)
    assert "step" not in lab.__dict__
    return round(math.degrees(float(lab.twist[0])))


@pytest.fixture(autouse=True)
def switched(monkeypatch):
    monkeypatch.setenv(CT.ENV, "1")
    monkeypatch.setenv("HOST2_CAP_TRUE_TURN", "0")      # with it at 1 this count is not in use (cap_true.py)


def test_a_turn_in_the_air_counts_nothing():
    for up, side in ((30, 0), (16, 0), (10, 0), (7.2, 0), (9, 5)):
        assert play(Lab(), [(up, side, -90, True)]) == 0
        assert play(Lab(), [(up, side, -90, True)], rule=False) == -90          # what is paid without the switch


def test_drawn_sideways_on_the_thread_it_counts_as_before():
    """measured on a 46 mm cap (waste_pdc_spent): 5.4 mm up, 5.0 beside in an honest grip"""
    assert play(Lab(), [(5.4, 5.0, -90, True)]) == -90


def test_on_the_thread_it_counts_as_before_and_closes():
    s = [(6, 1, -90, True), (6, 1, 90, False)] * 4
    assert play(Lab(), s) == play(Lab(), s, rule=False) == -360
    lab = Lab()
    play(lab, s + [(6, 1, -90, True)])
    assert bool(lab.on[0])


def test_the_first_stroke_counts_from_where_the_cap_is_lowered():
    assert play(Lab(), [(10, 0, -60, True), (6, 0, 0, True), (6, 0, -30, True)]) == -30      # one grip all along
    assert play(Lab(), [(6, 0, -60, True), (10, 0, -60, True)]) == -60                        # what was earned stays


def test_the_air_cannot_close_a_cap():
    lab = Lab()
    play(lab, [(12, 0, -90, True), (12, 0, 90, False)] * 8)
    assert not bool(lab.on[0])


def test_uncapping_is_untouched():
    assert play(Lab(on=True, up=0.0), [(0, 0, 90, True), (0, 0, -30, True)]) == 60


def test_the_height_comes_from_the_closure():
    cfg = types.SimpleNamespace(thread_start_m=0.005)
    sp = lambda lift, seat, mouth: {"closure": {"lift_at_detach_m": lift}, "cap_seat_m": [0, 0, seat], "mouth_height_m": mouth}
    assert CT.start_m(cfg, sp(0.00525, 0.106, 0.112)) == 0.00525             # a longer thread than the lab's own start
    assert CT.start_m(cfg, sp(0.0084, 0.114, 0.118)) == 0.005                 # no more than the neck inside the cap, no less than where the lab sets the cap down
    assert CT.start_m(cfg, sp(0.0015, 0.0255, 0.0305)) == 0.005
    assert CT.start_m(cfg, {"closure": {"thread": "Sfaer"}}) == CT.start_m(cfg) == 0.005


def test_reward_state_and_rule_have_one_limit(monkeypatch):
    cfg = types.SimpleNamespace(thread_start_m=0.005)
    assert abs(CT.limit_m(types.SimpleNamespace(), "x", cfg) - 0.007) < 1e-12
    monkeypatch.setenv(CT.ENV, "0")
    assert CT.limit_m(types.SimpleNamespace(), "x", cfg) == 1.2 * 0.005 + 1e-3    # as the reward had it


def test_the_outcome_says_why_nothing_was_counted(monkeypatch):
    from rua.skills.uncap.scene import outcome_count

    lab = Lab(up=0.016)
    lab.held = torch.tensor([True]); lab.opened = lab.closed = torch.zeros(1)
    inner = types.SimpleNamespace(P=lambda n: lab, env_index=0)
    r = outcome_count(inner, "x")
    assert (r["cap_above_mm"], r["cap_thread_mm"]) == (16.0, 7.0)
    from rua.host2.step_session import say
    line = say({"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": -60.0}, dict(r, control="turn", status="reached", turned_deg=-60.0))
    assert "the cap is 16 mm above its seat, not on the thread (it sits on the thread from 7 mm down), where no turn counts" in line
    lab._cap.data.root_link_pos_w = torch.tensor([[0.0, 0.0, 0.005]])
    assert "cap_above_mm" not in outcome_count(inner, "x")
    monkeypatch.setenv(CT.ENV, "0")
    lab._cap.data.root_link_pos_w = torch.tensor([[0.0, 0.0, 0.016]])
    assert "cap_above_mm" not in outcome_count(inner, "x")


def test_the_text_says_the_judges_words_and_without_the_switch_the_old_ones(monkeypatch):
    import numpy as np

    from rua.skills import _facts as F

    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(x), 3) for x in p])
    cfg = types.SimpleNamespace(unscrew_rad=math.radians(450), screw_rad=math.radians(450), cap_grasp_m=0.01, grasp_radius_m=0.012, grasp_radial_m=0.025, capture_radial_m=0.02, capture_axial_m=0.03,
                                capture_tilt_rad=math.radians(20), thread_start_m=0.005, seat_pos=(0.0, 0.0, 0.1), thread_torque_nm=None)
    z = np.array([0.0, 0.0, 1.0])
    d = {"n": "x", "p": np.zeros(3), "axis": z, "cap": {"p": 0.13 * z, "axis": z, "lo": 0.13 * z, "on": False}}
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(pose=lambda n: (np.zeros(3), [1.0, 0.0, 0.0, 0.0]), env_index=0))
    pr = types.SimpleNamespace(twist=[0.0], cfg=cfg)
    text = lambda: " ".join(F.thread_lines(sess, d, pr, cfg, "recap"))
    try:
        new = text()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"{type(e).__name__}: {e}")
    assert "The turn counts from where the cap sits on the thread, 7 mm or less above its seat; higher it touches no thread and no turn counts." in new
    assert "On the thread start the cap is" not in new
    monkeypatch.setenv(CT.ENV, "0")
    old = text()
    assert "On the thread start the cap is upright over the mouth: its lower rim within 20 mm of the axis through" in old and "The turn counts from" not in old


# ---------------------------------------------------------------- HOST2_CAP_HOLD: the thread holds what it has
class Clamps(types.ModuleType):
    """the lab's own: its joint has the cap only while no hand grips it"""

    def _thread_engaged(self, sem):
        return ~sem.held & (sem.twist < -0.05), torch.tensor([0.005 * (1.0 - min(1.0, -float(sem.twist[0]) / sem.cfg.screw_rad))])


@pytest.fixture
def lab_clamps(monkeypatch):
    m = Clamps(CT._CLAMPS)
    monkeypatch.setitem(__import__("sys").modules, CT._CLAMPS, m)
    monkeypatch.setenv(CT.HOLD, "1")
    return m


def grip(lab, ch, deg, n=12):
    for i in range(n):
        lab.shut = ch.closed = True
        lab.yaw += math.radians(deg) / (n - 1) if i else 0.0
        ch.turn_rad = lab.yaw
        lab.step()


def start(up=0.005, side=0.0):
    lab, ch = Lab(up=up, side=side), types.SimpleNamespace(closed=False, turn_rad=0.0, dt=1.0 / 120.0)
    return lab, ch, CT.install(types.SimpleNamespace(), [(lab, ch)], 0)


@pytest.mark.parametrize("deg, stays", [(0, False), (45, False), (91, False), (175, False), (181, True), (360, True)])
def test_a_caught_thread_keeps_the_cap_in_the_hand_too(lab_clamps, deg, stays):
    lab, ch, rows = start()
    grip(lab, ch, -deg)
    eng, _rest = lab_clamps._thread_engaged(lab)
    assert bool(eng[0]) is stays                                              # the joint the lab has for it, on or off while the hand grips
    CT.uninstall(rows)
    assert not bool(lab_clamps._thread_engaged(lab)[0][0])                    # after the verb: the lab's own again


def test_turned_back_it_is_free_and_the_count_is_not_touched(lab_clamps):
    lab, ch, rows = start()
    grip(lab, ch, -270)
    grip(lab, ch, 80)
    assert bool(lab_clamps._thread_engaged(lab)[0][0])
    grip(lab, ch, 20)
    assert not bool(lab_clamps._thread_engaged(lab)[0][0])
    assert round(math.degrees(float(lab.twist[0]))) == -270
    CT.uninstall(rows)


def test_it_takes_the_cap_where_it_is_and_leads_it_down(lab_clamps):
    lab, ch, rows = start(up=0.0062)
    grip(lab, ch, -225)
    z = [float(lab_clamps._thread_engaged(lab)[1][0]) for _ in range(120)]
    assert abs(z[0] - 0.0062) < 1e-6 and max(a - b for a, b in zip(z, z[1:])) < 1e-4 and abs(z[-1] - 0.0025) < 1e-6
    CT.uninstall(rows)


def test_beside_the_line_it_is_not_taken_in_the_hand(lab_clamps):
    lab, ch, rows = start(side=0.004)
    grip(lab, ch, -200)
    assert not bool(lab_clamps._thread_engaged(lab)[0][0])
    lab.at[0] = 0.001
    grip(lab, ch, 0)
    assert bool(lab_clamps._thread_engaged(lab)[0][0])
    lab.at[0] = 0.004                                                         # held once, it stays held
    grip(lab, ch, 0)
    assert bool(lab_clamps._thread_engaged(lab)[0][0])
    CT.uninstall(rows)


def test_the_hold_alone_leaves_the_count_as_it_was(lab_clamps, monkeypatch):
    monkeypatch.setenv(CT.ENV, "0")
    lab, ch, rows = start(up=0.015)
    grip(lab, ch, -60)
    assert round(math.degrees(float(lab.twist[0]))) == -60 and rows[0].skipped == 0
    CT.uninstall(rows)


def test_without_the_hold_the_labs_joint_is_left_alone(lab_clamps, monkeypatch):
    monkeypatch.setenv(CT.HOLD, "0")
    lab, ch, rows = start()
    grip(lab, ch, -180)
    assert "_thread_engaged" not in lab_clamps.__dict__ and not bool(lab_clamps._thread_engaged(lab)[0][0]) and CT.hold_words() == ""
    CT.uninstall(rows)
