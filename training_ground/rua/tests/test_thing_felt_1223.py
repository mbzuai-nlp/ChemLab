"""HOST2_THING_FELT (rua/bodies/unitree_g1d_dex3/thing_felt.py): an arm that moves or a hand that opens feels the step's own thing before it goes over."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import thing_felt as TF
from rua.host2 import step_session as SS


REST = "(the arm or the fingers then go back to where they met it, 0.2 s of their way at most); fingers that open or change their shape within 15 cm of it go at a third of their speed"


class Ses:
    """made-up readings: one thing, its cap, two arms of two links"""
    felt = "vial"

    def __init__(self, held=None, digits=None, lean=0.0):
        self.obj_names, self.sense_links, self.si = ["rack", "vial", "vial_cap"], {"left": ["left_hand_index_1_link"], "right": ["right_hand_thumb_2_link", "right_hand_index_1_link"]}, {}
        for n, l in enumerate(x for v in self.sense_links.values() for x in v):
            self.si[l] = n
        self.q, self.tgt, self.steps, self.hand = np.zeros(4), np.zeros(4), 0, [0.0, 0.0, 0.92]
        self.f, self.x, self.lean, self.held, self.digits = np.zeros((3, 3, 3)), 0.0, lean, held or {}, digits or {}

    f_raw = property(lambda s: (None, s.f, None))
    gripped = holding = lambda s, side: s.held.get(side)
    _digits_on = lambda s, side: s.digits.get(side, {})
    touching = lambda s, side: []

    to_action = lambda s, p: p
    grip_centre = lambda s, side: s.hand

    def _step(self, n):
        self.steps += n

    def felt_pose(self, k):
        a = math.radians(self.lean)
        return np.array([self.x, 0.0, 0.9]), np.array([math.sin(a), 0.0, math.cos(a)])

    def push(self, link="right_hand_index_1_link", n=0.3, on="vial", mm=0.0, deg=0.0):
        self.f[self.si[link], self.obj_names.index(on)] = [n, 0.0, 0.0]
        self.x += 1e-3 * mm
        self.lean += deg


@pytest.fixture(params=["1", "2"])
def value(request, monkeypatch):
    monkeypatch.setenv(TF.ENV, request.param)
    return request.param


def test_off(monkeypatch):
    monkeypatch.delenv(TF.ENV, raising=False)
    assert TF.start(Ses()) is None and TF.look(Ses(), None) is None


def test_the_lean_stops_it(value):
    s = Ses()
    m = TF.start(s)
    assert TF.look(s, m) is None
    s.push(deg=4.0)
    assert TF.look(s, m) is None
    s.push(deg=1.5)
    msg, f = TF.look(s, m)
    assert f["contact_with"] == "vial" and f["contact_by"] == "right" and f["contact_on"] == "hand_index_1" and f["felt"] == {"mm": 0.0, "deg": 5.5}
    line = SS._felt(dict(f, control="hand", measured_opening_m=0.023))
    assert "which no hand holds: it has moved 0 mm and leaned 6 deg in this motion" in line or "leaned 5 deg" in line
    assert line.endswith("; opening 23 mm") and SS._felt({}) == ""


def test_a_shove_alone_only_at_2(value):
    s = Ses()
    m = TF.start(s)
    s.push(mm=4.0)
    assert (TF.look(s, m) is not None) == (value == "2")


def test_its_cap_counts_and_a_fall_without_a_touch_does_not(value):
    s = Ses()
    m = TF.start(s)
    s.lean = 30.0                                                           # it goes over by itself
    assert TF.look(s, m) is None
    s.push(on="vial_cap", link="left_hand_index_1_link")
    assert TF.look(s, m)[1]["contact_by"] == "left"


@pytest.mark.parametrize("held, digits", [({"right": "vial"}, {}), ({"left": "vial_cap"}, {}), ({}, {"right": {"thumb": "vial", "index": "vial_cap"}})])
def test_not_what_a_hand_has(value, held, digits):
    assert TF.start(Ses(held, digits)) is None


def test_not_a_lying_one_nor_an_unknown_one_nor_an_arm_that_pushes(value):
    assert TF.start(Ses(lean=80.0)) is None
    s = Ses()
    s.felt = "beaker"
    assert TF.start(s) is None
    s = Ses()
    m = TF.start(s)
    m["skip"] = ("right",)
    s.push(deg=20.0)
    assert TF.look(s, m) is None


def test_one_that_got_between_the_fingers_goes_along(value):
    s = Ses()
    m = TF.start(s)
    s.digits = {"right": {"thumb": "vial", "index": "vial"}}
    s.push(deg=9.0)
    assert TF.look(s, m) is None


def test_the_rule_is_told_where_it_acts(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as MA

    monkeypatch.delenv(TF.ENV, raising=False)
    was = str(MA.short("pick"))
    monkeypatch.setenv(TF.ENV, "1")
    now = str(MA.short("pick"))
    told = ", or when an arm that moves, or a hand that opens or closes only part way, has tilted the thing this step works on by 5 deg while no hand holds it and nothing stands round it " + REST
    assert told not in was and now.replace(told, "") == was and "{felt}" not in was


def test_the_second_body_reads_the_same_way(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.bodies.unitree_h2plus import manual as MB
    from rua.bodies.unitree_h2plus import session as SB

    groups = [(s, g) for s in ("left", "right") for g in ("palm", "forearm") + SB.S.FINGERS]
    a = [0.0]

    def pose():
        r = math.radians(a[0])
        return [[0.3, 0.0, 0.9, 0.0, math.sin(r / 2), 0.0, math.cos(r / 2)]]

    ses = NS(felt="vial", q=np.zeros(3), q_cmd=np.zeros(3), onames=["rack", "vial"], cl={g: [i] for i, g in enumerate(groups)}, mat=np.zeros((len(groups), 2, 3)), gripped={"left": None, "right": None}, holding={"left": None, "right": None},
             objects={n: (NS(data=NS(root_link_pose_w=pose_())), "/" + n) for n, pose_ in (("rack", pose), ("vial", pose))}, push_level={})
    monkeypatch.setattr(SB, "_np", np.asarray)
    monkeypatch.setenv(TF.ENV, "1")
    feel = lambda: SB.Session._feel(ses)
    m = feel()
    assert TF.look(m["eyes"], m) is None
    a[0] = 8.0
    ses.objects["vial"][0].data.root_link_pose_w = pose()
    assert TF.look(m["eyes"], m) is None                                    # nothing of the robot touched it
    ses.mat[ses.cl[("right", "index")][0], 1] = [0.2, 0.0, 0.0]
    msg, f = TF.look(m["eyes"], m)
    assert f["contact_on"] == "index" and f["felt"]["deg"] == 8.0 and SB.Session._contact_msg(dict(f, felt_words=msg)) == "stopped: " + msg
    ses.gripped["right"] = "vial"
    assert feel() is None
    ses.gripped["right"], ses.felt = None, None
    assert feel() is None
    now = str(MB.short("pick"))
    monkeypatch.setenv(TF.ENV, "0")
    ses.felt = "vial"
    assert feel() is None and now.replace(TF.manual() or ", or when an arm that moves, or a hand that opens or closes only part way, has tilted the thing this step works on by 5 deg while no hand holds it and nothing stands round it " + REST, "") == str(MB.short("pick")) != now


def test_what_stands_in_a_rack_is_not_felt(monkeypatch):
    from rua.host2 import free_thing as FT
    from rua.skills import _facts as F

    d = dict(n="s_vial", r=0.006, base=[0, 0, 0.9], top=[0, 0, 0.93], cap=None)
    monkeypatch.setattr(F, "item", lambda sess, cid: d)
    monkeypatch.setattr(F, "holder_top", lambda *a: rim)
    was, rim = dict(name="vial", held=False, tilt=0.0), None
    monkeypatch.delenv(FT.ENV, raising=False)
    assert FT.name(None, was) is None
    monkeypatch.setenv(FT.ENV, "1")
    assert FT.name(None, was) == "s_vial" and FT.name(None, None) is None and FT.name(None, dict(was, held=True)) is None and FT.name(None, dict(was, tilt=89.0)) is None
    rim = {"name": "rack", "z": 0.92}
    assert FT.name(None, was) is None
    d["r"] = 0.04                                                            # a bottle stands in no rack
    assert FT.name(None, was) == "s_vial"
    d.pop("base"), d.update(r=0.006)
    assert FT.name(None, was) is None                                        # not to be read: off, no error


def test_the_joints_go_back_the_way_they_came(value):
    s = Ses()
    m, went = TF.start(s), []
    s._step = lambda n: went.append((n, float(s.tgt[1])))
    s.push(deg=1.0, n=0.001)                                                 # a few mN tip a 2 mL vial
    for a in (0.1, 0.2, 0.3):
        s.q[:] = a
        assert TF.look(s, m) is None
    s.q[:] = 0.4
    s.push(deg=5.0)
    assert TF.look(s, m) is not None
    s.tgt[:] = 0.5
    assert TF.back(s, m, [1, 2]) is True
    assert [round(x, 3) for _n, x in went] == [0.4, 0.3, 0.2, 0.1, 0.1] and sum(n for n, _x in went) == TF.BACK_STEPS and list(s.tgt) == [0.5, 0.1, 0.1, 0.5]
    assert TF.back(s, TF.start(s), [0]) is False                                             # never touched: nothing to go back to
    assert s.tgt[0] == 0.5


def test_a_touch_long_past_is_forgotten_and_the_way_back_is_short(value):
    """a finger brushes it, the arm goes on 1.2 rad, then the thing leans with nothing on it"""
    s = Ses()
    m = TF.start(s)
    s.push(n=0.001)
    assert TF.look(s, m) is None
    s.f[:] = 0.0
    for a in range(1, 241):
        s.q[:] = a * 0.005
        assert TF.look(s, m) is None
    s.lean = 6.0
    assert TF.look(s, m) is None and m["touch"] is None
    s = Ses()                                                                # a hand that goes along it all the way and leans it at the end
    m = TF.start(s)
    s.push(n=0.001)
    for a in range(1, 241):
        s.q[:] = a * 0.005
        TF.look(s, m)
    s.push(deg=6.0)
    assert TF.look(s, m) is not None
    s.tgt[:] = s.q
    jumps, at, step = [], [1.2], s._step
    s._step = lambda n: (jumps.append(abs(float(s.tgt[0]) - at[0])), at.__setitem__(0, float(s.tgt[0])))
    TF.back(s, m, [0, 1, 2, 3])
    assert max(jumps) <= 0.0051 and 0.1 < 1.2 - s.tgt[0] < 0.13


def test_fingers_are_slow_only_near_it(value):
    s = Ses()
    m = TF.start(s)
    assert TF.finger_pace(s, m, "right") == TF.FINGER_SLOW and TF.finger_pace(s, None, "right") == 1.0
    s.hand = [0.0, 0.0, 1.2]                                                 # 50 mm over the 250 mm that count: near; 0.2 m beside it: not
    assert TF.finger_pace(s, m, "right") == TF.FINGER_SLOW
    s.hand = [0.2, 0.0, 0.95]
    assert TF.finger_pace(s, m, "right") == 1.0


def test_a_stop_by_force_at_the_thing_goes_back_too(value):
    s = Ses()
    m = TF.start(s)
    assert TF.on_it(m, dict(contact_with="vial_cap", contact_by="right")) and TF.on_it(m, dict(contact_with="vial", contact_by="right"))
    assert not TF.on_it(m, dict(contact_with="rack", contact_by="right")) and not TF.on_it(m, {}) and not TF.on_it(None, dict(contact_with="vial"))
    m["skip"] = ("right",)
    assert not TF.on_it(m, dict(contact_with="vial", contact_by="right"))


def test_a_stop_by_the_14_n_says_that_the_arm_went_back():
    out = dict(control="move", status="stopped", reason="contact", message="m", contact_by="right", contact_on="hand_index_1", contact_with="vial_2ml_4", contact_force_n=15.0)
    a = dict(control="move", hand="right", xyz=[0.5, -0.2, 1.0])
    assert "went back" not in SS.say(a, out) and "with 15 N" in SS.say(a, dict(out, went_back=True)) and "; the arm went back to where it met it" in SS.say(a, dict(out, went_back=True))
