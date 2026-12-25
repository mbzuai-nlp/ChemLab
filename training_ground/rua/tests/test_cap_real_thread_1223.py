"""HOST2_CAP_REAL_THREAD: the thread has a cap in the hand from the first engagement, if it is where a thread could have it; the height follows the pitch; friction; 0 as before."""
import math
import types

import pytest
import torch

from rua.host2 import cap_real_thread as RT
from rua.host2 import cap_thread as CT
from rua.tests.test_cap_thread_1223 import Clamps, Lab, grip

HS = {"closure": {"thread": "18 mm screw", "unscrew_rad": 6.283185, "pitch_m": 0.0021, "lift_at_detach_m": 0.0021}, "cap_seat_m": [0.0, 0.0, 0.067], "mouth_height_m": 0.075}
GL45 = {"closure": {"thread": "GL45", "unscrew_rad": 7.853982, "pitch_m": 0.004, "lift_at_detach_m": 0.005}, "cap_seat_m": [0.0, 0.0, 0.203], "mouth_height_m": 0.225}
NMR = {"closure": {"thread": "push-on PE cap", "unscrew_rad": 1.570796, "pitch_m": None, "lift_at_detach_m": 0.0}, "cap_seat_m": [0.0, 0.0, 0.1705], "mouth_height_m": 0.18}


class Drive:
    """the joint's friction drive as the stage keeps it"""

    def __init__(self):
        self.v = {"d": 0.0, "f": 1.16}

    def __bool__(self):
        return True

    def GetMaxForceAttr(self):
        return types.SimpleNamespace(Get=lambda: self.v["f"], Set=lambda x: self.v.__setitem__("f", float(x)))

    def GetDampingAttr(self):
        return types.SimpleNamespace(Get=lambda: self.v["d"], Set=lambda x: self.v.__setitem__("d", float(x)))


def world(monkeypatch, spec, value="1", up=None, side=0.0):
    m = Clamps(CT._CLAMPS)
    monkeypatch.setitem(__import__("sys").modules, CT._CLAMPS, m)
    monkeypatch.setitem(__import__("sys").modules, "matterix_tasks.chemlab_embodied.crosswalk", types.SimpleNamespace(labware_index=lambda: {"labware.k": spec}))
    monkeypatch.setenv(RT.ENV, value)
    monkeypatch.delenv(CT.HOLD, raising=False)
    monkeypatch.delenv(CT.STAYS, raising=False)
    monkeypatch.setenv(CT.ENV, "0")
    RT._ROWS.clear()
    m.drive = Drive()
    m._cap_joint_prim = lambda sem, e: object()
    monkeypatch.setitem(__import__("sys").modules, "pxr", types.SimpleNamespace(UsdPhysics=types.SimpleNamespace(DriveAPI=lambda prim, kind: m.drive)))
    th = RT.thread_of(spec)
    lab = Lab(up=(th.lift_m if th else 0.005) if up is None else up, side=side)
    m._thread_engaged = lambda sem: (~sem.held & (sem.twist < -0.05), torch.tensor([sem.cfg.thread_start_m * (1.0 - min(1.0, -float(sem.twist[0]) / sem.cfg.screw_rad))]))
    ch = types.SimpleNamespace(closed=False, turn_rad=0.0, dt=1.0 / 120.0)
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"x": "labware.k"}))
    rows = CT.install(inner, [(lab, ch)], 0) if (CT.counts() or CT.holds() or CT.stays() or RT.on()) else []
    return m, lab, ch, rows


def test_the_thread_comes_from_the_closures_own_data():
    th = RT.thread_of(HS, "labware.agilent_hs_vial_20ml")
    assert (th.lift_m, th.turns, th.pitch_m) == (0.0021, pytest.approx(1.0, abs=1e-6), 0.0021) and th.neck_m == pytest.approx(0.008) and th.room_m == 0.00030
    assert RT.thread_of(GL45).turns == pytest.approx(1.25, abs=1e-6) and RT.thread_of(GL45).lift_m == 0.005
    assert RT.thread_of(NMR) is None and RT.thread_of({}) is None and RT.thread_of(None) is None
    assert RT.thread_of(dict(HS, closure=dict(HS["closure"], type="snap_cap"))) is None
    assert RT.thread_of(HS, "labware.wheaton_scint_vial_20ml_986546").room_m == 0.00023


def test_the_lean_a_thread_allows_is_its_room_over_the_neck_inside_the_skirt():
    th = RT.thread_of(HS)
    assert RT.tilt_bound_deg(th, 1.0) == pytest.approx(math.degrees(math.atan2(0.00042, 0.0059)))          # at the thread start: 8.0 - 2.1 mm of neck inside
    assert RT.tilt_bound_deg(th, 0.0) == pytest.approx(math.degrees(math.atan2(0.00042, 0.008)))
    assert RT.tilt_bound_deg(th, 0.0) < RT.tilt_bound_deg(th, 1.0) < 5.0
    free = RT.Thread(0.002, 1, 0.002, None, 0.0002)                           # no neck in the lab's numbers: the lean at which the hold takes a cap today
    assert RT.tilt_bound_deg(free, 1.0) == RT.tilt_bound_deg(free, 0.0) == RT.LEAN_MOST_DEG == CT.LINE_DEG
    assert RT.tilt_bound_deg(RT.Thread(0.004, 1, 0.004, 0.006, 0.0002), 1.0) == RT.LEAN_MOST_DEG      # a short neck: never more than that
    falcon = RT.thread_of({"closure": {"unscrew_rad": 9.424778, "pitch_m": 0.003, "lift_at_detach_m": 0.0045}, "cap_seat_m": [0, 0, 0.1075], "mouth_height_m": 0.1105})
    assert falcon is not None and falcon.neck_m is None and falcon.turns == pytest.approx(1.5, abs=1e-6)      # a seat 3 mm under the mouth and 4.5 mm of thread: still a thread


@pytest.mark.parametrize("turn_deg, up, side, tilt, want", [(2, 0.002, 0.0, 0.0, False), (5, 0.002, 0.0, 0.0, True), (90, 0.002, 0.001, 3.0, True), (90, 0.002, 0.0012, 0.0, False),
                                                           (90, 0.002, 0.0, 6.0, False), (90, 0.0034, 0.0, 0.0, True), (90, 0.0037, 0.0, 0.0, False), (300, 0.0005, 0.0005, 3.0, True)])
def test_a_thread_takes_only_a_cap_that_is_where_a_thread_could_have_it(turn_deg, up, side, tilt, want):
    th = RT.thread_of(HS)
    assert RT.takes(th, math.radians(turn_deg), 2 * math.pi, up, side, tilt, th.lift_m * (1.0 - turn_deg / 360.0)) is want


@pytest.mark.parametrize("deg, has", [(0, False), (2, False), (10, True), (45, True), (175, True), (300, True)])
def test_from_the_first_engagement_the_thread_has_the_cap_in_the_hand(monkeypatch, deg, has):
    m, lab, ch, rows = world(monkeypatch, HS)
    assert lab.cfg.thread_start_m == 0.0021                                   # the height follows this closure's pitch while the verb runs
    grip(lab, ch, -deg)
    assert bool(m._thread_engaged(lab)[0][0]) is has
    CT.uninstall(rows)
    assert lab.cfg.thread_start_m == 0.005 and not bool(m._thread_engaged(lab)[0][0])          # after the episode: the lab's own again
    assert "_real_thread_was" not in lab.__dict__ and not RT._ROWS


def test_an_episode_that_ended_without_its_restore_does_not_lose_the_labs_number(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS)
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"x": "labware.k"}))
    RT._ROWS.clear()                                                          # as if the restore had not run
    rows2 = CT.install(inner, [(lab, ch)], 0)
    assert lab.cfg.thread_start_m == 0.0021
    CT.uninstall(rows2)
    assert lab.cfg.thread_start_m == 0.005


def test_a_play_without_the_rule_after_one_that_ended_without_its_restore_has_the_labs_number(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS)                                 # the switch goes 1, then 0, from play to play in one simulator
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"x": "labware.k"}))
    assert lab.cfg.thread_start_m == 0.0021
    RT._ROWS.clear(); RT._CFGS.clear()                                        # the episode ended, its restore did not run
    monkeypatch.setenv(RT.ENV, "0"); monkeypatch.setenv(CT.HOLD, "1")
    rows2 = CT.install(inner, [(lab, ch)], 0)
    assert lab.cfg.thread_start_m == 0.005 and "_real_thread_was" not in lab.__dict__ and not RT._ROWS
    CT.uninstall(rows2)
    assert lab.cfg.thread_start_m == 0.005


def test_a_cap_set_on_askew_or_beside_the_axis_is_not_taken(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS, side=0.002)
    grip(lab, ch, -90)
    assert not bool(m._thread_engaged(lab)[0][0])                             # 2 mm beside the axis: no thread under one side
    lab.at[0] = 0.0005
    grip(lab, ch, 0)
    assert bool(m._thread_engaged(lab)[0][0])
    CT.uninstall(rows)
    m, lab, ch, rows = world(monkeypatch, HS)
    lab._cap.data.root_link_quat_w = torch.tensor([[math.sin(math.radians(4)), 0.0, 0.0, math.cos(math.radians(4))]])      # leaning 8 deg
    grip(lab, ch, -90)
    assert not bool(m._thread_engaged(lab)[0][0])
    CT.uninstall(rows)


def test_turned_back_under_the_first_engagement_it_is_free(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS)
    monkeypatch.setenv("HOST2_CAP_TRUE_TURN", "0")
    grip(lab, ch, -60)
    assert bool(m._thread_engaged(lab)[0][0])
    grip(lab, ch, 50)                                                         # the hand's own turn back (the count does not go back here)
    assert bool(m._thread_engaged(lab)[0][0])
    grip(lab, ch, 9)
    assert not bool(m._thread_engaged(lab)[0][0])
    CT.uninstall(rows)


def test_it_takes_the_cap_at_its_height_and_leads_it_down_by_the_pitch(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS, up=0.0030)
    grip(lab, ch, -180)
    z = [float(m._thread_engaged(lab)[1][0]) for _ in range(120)]
    assert abs(z[0] - 0.0030) < 1e-6 and max(a - b for a, b in zip(z, z[1:])) < 1e-4 and abs(z[-1] - 0.00126) < 1e-6      # 180 of the fake closure's 450 deg done: 0.6 of 2.1 mm left
    CT.uninstall(rows)


def test_friction_keeps_the_cap_between_two_grips_and_the_grip_turns_it_freely(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS)                                 # HOST2_CAP_STAYS itself is not set
    d = m.drive
    grip(lab, ch, -90)
    assert bool(m._thread_engaged(lab)[0][0]) and d.v == {"d": 0.0, "f": 1.16}      # in the grip: the thread has it, the turn is the hand's
    lab.shut = ch.closed = False
    lab.step()
    m._thread_engaged(lab)                                                    # hand open: it stays where it was turned to
    t = CT.rub_nm(rows[0].r)
    assert d.v["f"] == pytest.approx(t) and d.v["d"] == pytest.approx(t / CT.SLIP_RAD_S * math.pi / 180.0)
    grip(lab, ch, -10)
    m._thread_engaged(lab)
    assert d.v == {"d": 0.0, "f": 1.16}
    lab.shut = ch.closed = False
    lab.step()
    m._thread_engaged(lab)
    CT.uninstall(rows)
    assert d.v == {"d": 0.0, "f": 1.16}


@pytest.mark.parametrize("value", ["0", "3"])
def test_without_the_switch_nothing_of_it_runs(monkeypatch, value):
    m, lab, ch, rows = world(monkeypatch, HS, value=value, up=0.005)
    assert lab.cfg.thread_start_m == 0.005 and not RT._ROWS
    grip(lab, ch, -90)
    assert not bool(m._thread_engaged(lab)[0][0])
    CT.uninstall(rows)


def test_a_closure_without_thread_data_is_left_to_the_lab(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, NMR, up=0.005)
    assert lab.cfg.thread_start_m == 0.005 and not RT._ROWS
    grip(lab, ch, -60)
    assert not bool(m._thread_engaged(lab)[0][0])
    CT.uninstall(rows)


def test_the_switch_has_a_name_of_its_own_and_is_off_by_default(monkeypatch):
    assert RT.ENV == "HOST2_CAP_REAL_THREAD" != CT.ENV
    monkeypatch.delenv(RT.ENV, raising=False)
    assert not RT.on()
    monkeypatch.setenv(CT.ENV, "1")                                           # an earlier check's count zone is another thing
    assert not RT.on()
    line = [x for x in open(__file__.rsplit("/rua/", 1)[0] + "/rua/rl_lab/host_up.sh") if "HOST2_CAP_REAL_THREAD=${HOST2_CAP_REAL_THREAD:-" in x]          # (12-25: 0 in the live repo, the kinds it was proven for in a version that goes out)
    assert len(line) == 1


def test_the_model_is_told_the_rule_of_the_cap_it_has(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS)
    monkeypatch.setenv(CT.HOLD, "1")
    t = CT.hold_words(360.0, lab.cfg)
    assert t.startswith("From its first engagement (3 deg screwed on) the thread holds the cap, in the hand or not, if the cap is then on the thread within 1 mm of the mouth's axis and leans less than ")
    th = RT._CFGS[id(lab.cfg)].th; lo, hi = RT.tilt_bound_deg(th, 0.1), RT.tilt_bound_deg(th, 1.0)
    assert lo < hi and f"leans less than {hi:.0f} deg ({lo:.0f} near its seat): it cannot" in t       # the lean the rule asks at the thread's start and near the seat
    assert "180 deg" not in t and t.endswith("A cap set on askew is not held. ")
    assert CT.hold_words(360.0).startswith("From 180 deg")                    # asked without the cap: the hold's own sentence, as before
    other = types.SimpleNamespace(thread_start_m=0.005)                       # a cap the rule does not have (no thread, no numbers)
    assert CT.hold_words(360.0, other).startswith("From 180 deg")
    CT.uninstall(rows)
    assert CT.hold_words(360.0, lab.cfg).startswith("From 180 deg") and not RT._CFGS      # after the episode
    monkeypatch.setenv(RT.ENV, "0")
    assert RT.words(lab.cfg) == ""


def test_with_the_value_2_a_cap_that_is_askew_counts_nothing_until_the_thread_has_it(monkeypatch):
    m, lab, ch, rows = world(monkeypatch, HS, value="2")
    assert RT.on() and RT.counts_too()
    lab.shut = ch.closed = True
    lab.step()
    assert not RT.crossed(lab, 0)                                             # upright over the middle of the mouth
    lab._cap.data.root_link_quat_w = torch.tensor([[math.sin(math.radians(4)), 0.0, 0.0, math.cos(math.radians(4))]])      # leaning 8 deg
    assert RT.crossed(lab, 0)
    lab._cap.data.root_link_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    lab.at[0] = 0.002                                                         # 2 mm beside the axis
    lab.step()
    assert RT.crossed(lab, 0)
    lab.at[0] = 0.0
    grip(lab, ch, -90)
    assert bool(m._thread_engaged(lab)[0][0])                                 # the thread has it
    lab._cap.data.root_link_quat_w = torch.tensor([[math.sin(math.radians(4)), 0.0, 0.0, math.cos(math.radians(4))]])
    assert not RT.crossed(lab, 0)                                             # what the joint holds is not judged again
    CT.uninstall(rows)
    assert not RT.crossed(lab, 0)
    m, lab, ch, rows = world(monkeypatch, HS, value="1")
    lab._cap.data.root_link_quat_w = torch.tensor([[math.sin(math.radians(4)), 0.0, 0.0, math.cos(math.radians(4))]])
    assert not RT.counts_too() and not RT.crossed(lab, 0)                     # with 1 the count is not touched
    CT.uninstall(rows)
    m, lab, ch, rows = world(monkeypatch, NMR, value="2")
    lab._cap.data.root_link_quat_w = torch.tensor([[math.sin(math.radians(4)), 0.0, 0.0, math.cos(math.radians(4))]])
    assert not RT.crossed(lab, 0)                                             # a cap without a thread: the lab as before
    CT.uninstall(rows)


@pytest.mark.parametrize("value, kind, want", [("agilent_vial_2ml_screw", "labware.agilent_vial_2ml_screw", True), ("labware.agilent_vial_2ml_screw", "labware.agilent_vial_2ml_screw", True),
                                               ("a,agilent_vial_2ml_screw", "labware.agilent_vial_2ml_screw", True), ("agilent_vial_2ml_screw", "labware.agilent_hs_vial_20ml", False),
                                               ("agilent_vial_2ml_screw", None, False), ("1", "labware.agilent_hs_vial_20ml", True), ("0", "labware.agilent_vial_2ml_screw", False)])
def test_named_kinds_are_found_as_the_room_writes_them(monkeypatch, value, kind, want):
    """12-25: the room's list has the kind with "labware." before it; the name alone matched nothing and the thread was off without a word"""
    monkeypatch.setenv(RT.ENV, value)
    assert RT.meant(kind) is want
