"""HOST2_CAP_STAYS=2: a cap let go keeps its angle, also in the physics step in which the lab writes it (phys1214_caprest.sync takes the drive off there)"""
import math
import sys
import types

import pytest
import torch

from rua.host2 import cap_thread as CT
from rua.tests.test_cap_stays_1223 import Attr, Drive
from rua.tests.test_cap_thread_1223 import Clamps, grip, start


class Spring(Drive):
    def __init__(self):
        super().__init__()
        self.stiff, self.target, self.rot = Attr(0.0), Attr(5.0), Attr(None)

    def GetStiffnessAttr(self):
        return self.stiff

    def GetTargetPositionAttr(self):
        return self.target

    def GetLocalRot0Attr(self):
        return self.rot


class Rest:
    """the lab's caprest: it sets the joint of a written cap to what it holds for it, no drive"""

    def __init__(self, d):
        self.d, self.n = d, 0

    def sync(self):
        self.n += 1
        self.d.stiff.v = self.d.damp.v = 0.0
        return "lab"


@pytest.fixture
def lab(monkeypatch):
    m, d = Clamps(CT._CLAMPS), Spring()
    m._cap_joint_prim, m.deg, m._CAPREST = (lambda sem, e: d), 40.0, Rest(d)
    m._cap_joint_angle_deg = lambda sem, e: m.deg
    monkeypatch.setitem(sys.modules, CT._CLAMPS, m)
    monkeypatch.setitem(sys.modules, "pxr", types.SimpleNamespace(UsdPhysics=types.SimpleNamespace(DriveAPI=lambda prim, what: prim, Joint=lambda prim: prim),
                                                                 Gf=types.SimpleNamespace(Quatf=lambda *q: q)))
    monkeypatch.setenv(CT.HOLD, "0")
    monkeypatch.setenv(CT.STAYS, "3")
    monkeypatch.setenv("HOST2_CAP_TRUE_TURN", "2")
    s, ch, rows = start()

    def off(sem=s):
        sem.held, ch.closed = torch.tensor([False]), False
        return m._thread_engaged(sem)
    yield types.SimpleNamespace(s=s, ch=ch, rows=rows, d=d, m=m, off=off, eng=lambda: m._thread_engaged(s))
    CT.uninstall(rows)


def deg_of(q):
    return math.degrees(2.0 * math.atan2(q[3], q[0]))


def test_a_spring_to_the_angle_it_was_let_go_at(lab):
    grip(lab.s, lab.ch, -100)
    lab.eng()
    assert lab.d.stiff.v == 0.0 and lab.d.rot.v is None                                   # in the grip the turn is the hand's
    lab.off()
    t = CT.rub_nm(CT.R_M)
    assert lab.d.most.v == pytest.approx(t) and lab.d.stiff.v == pytest.approx(t / CT.WIND_DEG) and lab.d.damp.v == 0.0
    assert lab.d.target.v == 0.0 and deg_of(lab.d.rot.v) == pytest.approx(40.0)


def test_it_is_on_in_the_step_in_which_the_lab_wrote_the_cap(lab):
    grip(lab.s, lab.ch, -100)
    lab.off()
    k = lab.d.stiff.v
    assert lab.m._CAPREST.sync() == "lab" and lab.m._CAPREST.n == 1
    assert lab.d.stiff.v == k > 0
    lab.ch.closed = True
    lab.eng()
    lab.m._CAPREST.sync()
    assert (lab.d.most.v, lab.d.stiff.v, lab.d.damp.v) == (1.16, 0.0, 0.0)                # gripped: nothing of it is left


def test_pushed_further_it_stays_where_it_stops(lab):
    grip(lab.s, lab.ch, -100)
    lab.off()
    lab.m.deg = 41.5
    lab.off()
    assert deg_of(lab.d.rot.v) == pytest.approx(40.0)                                     # the thread's give
    for at in (43.0, 170.0, -170.0):
        lab.m.deg = at
        lab.off()
        assert abs((deg_of(lab.d.rot.v) - at + 180) % 360 - 180) == pytest.approx(CT.WIND_DEG)


def test_the_labs_own_again_afterwards(lab):
    grip(lab.s, lab.ch, -100)
    lab.off()
    CT.uninstall(lab.rows)
    lab.m._CAPREST.sync()
    assert (lab.d.most.v, lab.d.stiff.v) == (1.16, 0.0) and "sync" not in lab.m._CAPREST.__dict__


def test_1_is_as_before(lab, monkeypatch):
    CT.uninstall(lab.rows)
    monkeypatch.setenv(CT.STAYS, "1")
    s, ch, rows = start()
    grip(s, ch, -100)
    s.held, ch.closed = torch.tensor([False]), False
    lab.m._thread_engaged(s)
    assert lab.d.stiff.v == 0.0 and lab.d.rot.v is None and lab.d.damp.v > 0 and "sync" not in lab.m._CAPREST.__dict__
    CT.uninstall(rows)


def test_2_is_for_the_vials_it_was_shown_with(lab, monkeypatch):
    CT.uninstall(lab.rows)
    monkeypatch.setenv(CT.STAYS, "2")
    for r, spring in ((0.0090, True), (0.0047, True), (0.0060, False), (0.0083, False), (0.0148, False), (0.0225, False)):
        assert CT.stays() and CT.by_angle(r) is spring
        s, ch, rows = start()
        rows[0].r = r
        grip(s, ch, -100)
        s.held, ch.closed = torch.tensor([False]), False
        lab.m._thread_engaged(s)
        assert (lab.d.stiff.v > 0) is spring and (lab.d.damp.v > 0) is not spring
        CT.uninstall(rows)
        assert (lab.d.most.v, lab.d.stiff.v, lab.d.damp.v) == (1.16, 0.0, 0.0)
