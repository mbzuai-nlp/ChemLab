"""HOST2_CAP_STAYS=1: the thread's joint rubs while it has a cap no hand grips: a cap let go does not turn on by itself"""
import math
import sys
import types

import pytest
import torch

from rua.host2 import cap_thread as CT
from rua.tests.test_cap_thread_1223 import Clamps, grip, start


class Attr:
    def __init__(self, v):
        self.v = v

    def Get(self):
        return self.v

    def Set(self, v):
        self.v = v
        SETS.append(v)


SETS: list = []


class Drive:
    def __init__(self):
        self.most, self.damp = Attr(1.16), Attr(0.0)

    def GetMaxForceAttr(self):
        return self.most

    def GetDampingAttr(self):
        return self.damp


@pytest.fixture
def lab(monkeypatch):
    m, d = Clamps(CT._CLAMPS), Drive()
    m._cap_joint_prim = lambda sem, e: d
    monkeypatch.setitem(sys.modules, CT._CLAMPS, m)
    monkeypatch.setitem(sys.modules, "pxr", types.SimpleNamespace(UsdPhysics=types.SimpleNamespace(DriveAPI=lambda prim, what: prim)))
    monkeypatch.setenv(CT.HOLD, "0")
    monkeypatch.setenv(CT.STAYS, "1")
    monkeypatch.setenv("HOST2_CAP_TRUE_TURN", "2")
    s, ch, rows = start()
    SETS.clear()

    def off(sem=s):
        sem.held, ch.closed = torch.tensor([False]), False
        return m._thread_engaged(sem)
    yield types.SimpleNamespace(s=s, ch=ch, rows=rows, d=d, off=off, eng=lambda: m._thread_engaged(s))
    CT.uninstall(rows)


def test_it_rubs_only_while_no_hand_has_it(lab):
    grip(lab.s, lab.ch, -100)
    lab.eng()
    assert SETS == []                                                                     # in the grip: the hand's
    lab.off()
    t = CT.rub_nm(CT.R_M)
    assert lab.d.most.v == pytest.approx(t) and lab.d.damp.v == pytest.approx(t / CT.SLIP_RAD_S * math.pi / 180) and len(SETS) == 2
    lab.off()
    assert len(SETS) == 2                                                                 # written on a change only
    lab.d.damp.v = 0.0                                                                    # the lab sets its joint anew after a written pose
    lab.off()
    assert lab.d.damp.v == pytest.approx(t / CT.SLIP_RAD_S * math.pi / 180) and len(SETS) == 3
    lab.ch.closed = True
    lab.eng()
    assert (lab.d.most.v, lab.d.damp.v) == (1.16, 0.0)                                    # as the lab had it


def test_no_thread_no_rubbing(lab):
    lab.off()                                                                             # nothing counted yet: the joint has no cap
    assert SETS == []
    grip(lab.s, lab.ch, -100)
    lab.s.on = torch.tensor([True])
    lab.off()
    assert SETS == []                                                                     # screwed home: the lab's own hold


def test_after_the_verb_it_is_the_labs_again(lab):
    grip(lab.s, lab.ch, -100)
    lab.off()
    CT.uninstall(lab.rows)
    assert (lab.d.most.v, lab.d.damp.v) == (1.16, 0.0) and not lab.rows[0].rub


def test_0_is_as_before(lab, monkeypatch):
    monkeypatch.setenv(CT.STAYS, "0")
    grip(lab.s, lab.ch, -100)
    lab.off()
    assert SETS == [] and not CT.stays()


def test_with_the_hold(lab, monkeypatch):
    """HOST2_CAP_HOLD keeps the joint on in the grip from half a turn on: there it does not rub"""
    monkeypatch.setenv(CT.HOLD, "1")
    grip(lab.s, lab.ch, -300)
    assert bool(lab.eng()[0][0]) and SETS == []
    assert bool(lab.off()[0][0]) and lab.rows[0].rub


def test_the_number():
    """every kind with the friction it was shown with"""
    assert CT.rub_nm(0.0083) == pytest.approx(0.3 * 0.0083) and CT.rub_nm(0.0225) == pytest.approx(2.0 * 0.0225)                          # a 15 mL tube, a GL 45 bottle
    assert CT.rub_nm(0.0148) == pytest.approx(0.3 * 0.0148) and CT.rub_nm(CT.R_M) == pytest.approx(0.3 * CT.R_M) and CT.rub_nm(0.047) == pytest.approx(0.094)      # a 50 mL tube; no table; a wide jar
