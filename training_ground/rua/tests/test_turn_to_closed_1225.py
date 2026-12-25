"""HOST2_TURN_TO_CLOSED (host2/turn_to_closed.py): a turn that closes a cap on the vessel in the other hand ends where its thread is closed (lab 1, ester 117: 19 deg were missing, 128 were turned)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import cap_other_hand as O, turn_to_closed as TC, turn_to_free as TF
from rua.tests.test_last_degrees_1223 import _ses, _turn


class Thread:
    def __init__(self, count, need=360.0):
        self.count, self.need = count, need

    def left(self, cap):
        return max(0.0, math.radians(self.need - self.count)) if cap == "jar_cap" else None


def _rig(monkeypatch, on, th, other=True):
    monkeypatch.setenv(TC.ENV, on)
    monkeypatch.setenv(TF.ENV, "1")
    ses, did = _ses(monkeypatch, -200.0, 200.0)
    monkeypatch.setattr(ses, "thread_open", th.left, raising=False)
    arc = RG._Arc
    monkeypatch.setattr(RG, "_Arc", lambda *a: types.SimpleNamespace(joints=[], best=arc(*a).best, p0=np.zeros(3), c=np.zeros(3), axis=np.array([0.0, 0.0, 1.0])))
    monkeypatch.setattr(ses, "grip_centre", lambda s: np.zeros(3), raising=False)
    monkeypatch.setattr(ses, "opening", lambda s: 0.01, raising=False)
    monkeypatch.setattr(O, "has_it", lambda s, side, held, n: other and held == "jar_cap")
    monkeypatch.setattr(O, "across", lambda s, side, arc, lo, hi: (lo, hi))           # (the hand over the cap as it stands: test_cap_follows_1225.py)
    monkeypatch.setattr(O, "over", lambda *a: None)

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, free=None, **k):
        d, was = math.degrees(b - a), th.count
        if watch_turn is not None and d < 0:
            if free is not None and was < th.need <= was - d:
                d = was - th.need
            th.count = min(th.need, was - d)
        did.append(round(d, 1))
        gone = watch_turn is not None and free is not None and free.gone()
        return {"status": "stopped" if gone else "reached", "reason": "thread_closed" if gone else None, "steps": 1}, a + math.radians(d), math.radians(d) if watch_turn else 0.0

    monkeypatch.setattr(RG, "_stretch", stretch)
    return ses, did


def test_more_than_is_missing_ends_at_the_stop(monkeypatch):
    r = _turn(_rig(monkeypatch, "0", Thread(341.0))[0], -128)
    assert r["status"] == "reached" and abs(r["turned_deg"] + 128.0) < 0.1 and "thread_closed" not in r           # as in the record
    ses, did = _rig(monkeypatch, "1", Thread(341.0))
    r = _turn(ses, -128)
    assert r["status"] == "reached" and abs(r["turned_deg"] + 19.0) < 0.1 and r["thread_closed"] and r["grips"] == 1 and did == [-19.0], (r, did)


@pytest.mark.parametrize("count,deg,other", [(100.0, -60, True), (341.0, -128, False), (341.0, 60, True)])
def test_as_before(monkeypatch, count, deg, other):
    """less than is missing; the vessel stands on something; the way that opens"""
    r = _turn(_rig(monkeypatch, "1", Thread(count), other)[0], deg)
    assert r["status"] == "reached" and abs(r["turned_deg"] - deg) < 0.1 and "thread_closed" not in r


def test_the_count_is_read_not_written(monkeypatch):
    s = types.SimpleNamespace(cfg=types.SimpleNamespace(cap="jar_cap", screw_rad=math.radians(360.0)), twist=[-math.radians(341.0)], on=[False])
    bs = types.SimpleNamespace()
    TC.install(bs, [s], 0)
    assert math.degrees(bs.thread_open("jar_cap")) == pytest.approx(19.0) and bs.thread_open("other_cap") is None
    s.twist[0] = -math.radians(361.0)
    assert bs.thread_open("jar_cap") == 0.0
    s.on[0], s.twist[0] = True, 0.0
    assert bs.thread_open("jar_cap") == 0.0
    TC.uninstall(bs)
    assert not hasattr(bs, "thread_open")


def test_words_only_with_the_switch(monkeypatch):
    monkeypatch.setattr(TC.LB, "known", lambda v: v == "vial_2ml_1")
    monkeypatch.setenv(O.ENV, "1")
    monkeypatch.delenv(TC.ENV, raising=False)
    assert TC.words("vial_2ml_1") == ""
    monkeypatch.setenv(TC.ENV, "1")
    assert "ends where the thread is closed" in TC.words("vial_2ml_1") and TC.words("bottle_100ml_1") == ""
