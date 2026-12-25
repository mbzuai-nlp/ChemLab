"""HOST2_OWN_BOTTLE=1: a hand that carries a loose cap stops at its own open bottle when the bottle begins to go (exam 12-23: five recaps pushed it over and were told "reached")."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import session as B
from rua.host2 import cap_thread as CT, own_bottle as OB

N, C = "methanol_500ml", "methanol_500ml_cap"
LINKS = {"right": ["right_hand_palm_link", "right_hand_middle_0_link"], "left": ["left_hand_palm_link", "left_hand_middle_0_link"]}


class Rig:
    """The body session's own rule on made-up readings: one bottle, its cap in the right hand."""

    def __init__(self, on_thread=None):
        s = self.s = B.Session.__new__(B.Session)
        s.sense_links, s.si = LINKS, {l: i for i, l in enumerate(LINKS["right"] + LINKS["left"])}
        s.obj_names, s._rperm, s.objects = [N, C], [0, 1], {N: "/W/bottle", C: "/W/cap"}
        s.hold, self.in_left = {"right": C, "left": None}, None
        s.gripped = lambda side: C if side == "right" else self.in_left
        s.touching, s.wc, s.to_action = (lambda side: [N]), types.SimpleNamespace(pairs=lambda: []), (lambda p: p)
        if on_thread is not None:
            s.cap_on_thread = on_thread
        self.x, self.tilt, self.n, self.n_cap = 0.0, 0.0, 0.0, 0.0
        s.rv_obj = types.SimpleNamespace(get_transforms=self.poses)
        self.c0 = {}

    def poses(self):
        a = math.radians(self.tilt) / 2
        return np.array([[self.x, 0, 0, math.sin(a), 0, 0, math.cos(a)], [0, 0, 1, 0, 0, 0, 1]], float)

    def step(self, x=0.0, tilt=0.0, n=0.0, n_cap=0.0):
        self.x, self.tilt = x, tilt
        f_mat = np.zeros((4, 2, 3))
        f_mat[1, 0] = [n, 0, 0]
        f_obj = np.zeros((2, 3))
        f_obj[1] = [n_cap, 0, 0]
        self.s.f_raw = (np.zeros((4, 3)), f_mat, f_obj)
        return self.s._own_bottle(self.c0, {"right": C, "left": None})


def test_it_stops_when_the_bottle_begins_to_go():
    r = Rig(lambda cap: False)
    assert r.step() is None and r.step(n=4.5) is None                       # touched, and it stands: a touch alone does not end a move
    msg, i = r.step(x=0.004, n=4.5)
    assert i["contact_with"] == N and i["contact_by"] == "right" and i["contact_on"] == "hand_middle_0" and i["contact_force_n"] == 4.5 and N in msg
    r = Rig(lambda cap: False)
    assert r.step() is None and r.step(tilt=2.0, n_cap=1.0) is None
    assert r.step(tilt=3.5, n_cap=1.0)[1]["contact_on"] == f"held {C}"       # met with the cap itself


def test_what_does_not_stop_it():
    r = Rig(lambda cap: False)
    assert r.step() is None and r.step(x=0.050) is None                      # it goes, but nothing of this hand touches it
    r = Rig(lambda cap: True)
    assert all(r.step(x=x, n=9.0) is None for x in (0.0, 0.01, 0.05))        # on its thread the bottle goes where the hand goes
    r = Rig(lambda cap: False)
    r.in_left = N
    assert r.step() is None and r.step(x=0.05, n=9.0) is None                # the other hand holds the bottle
    r = Rig(lambda cap: False)
    assert r.step(tilt=90.0) is None and r.step(x=0.05, tilt=90.0, n=9.0) is None      # it lies already


def test_the_way_counts_from_where_the_cap_left_the_thread():
    st = {"on": True}
    r = Rig(lambda cap: st["on"])
    assert r.step(x=0.0) is None and r.step(x=0.02, n=5.0) is None           # lifted a little by its cap
    st["on"] = False
    assert r.step(x=0.021, n=5.0) is None and r.step(x=0.024, n=5.0) is not None


def test_off_is_as_before():
    r = Rig()                                                                # nothing installed: the class's own None
    assert r.s.cap_on_thread is None and r.step(x=0.05, tilt=20.0, n=9.0) is None


@pytest.mark.parametrize("on_thread,left_out", [(None, True), (lambda c: True, True), (lambda c: False, False)])
def test_the_arm_s_outside_force(on_thread, left_out):
    r = Rig(on_thread)
    r.s._parts, r.s._outside, r.s.RA = (lambda h: [1]), (lambda h, a, b: np.zeros(3)), np.eye(3)
    f_mat = np.zeros((4, 2, 3))
    f_mat[1, 0] = [20.0, 0, 0]
    f_net = np.zeros((4, 3))
    f_net[1] = [20.0, 0, 0]
    r.s.f_raw = (f_net, f_mat, np.zeros((2, 3)))
    assert abs(np.linalg.norm(r.s.ext_force("right", C, raw=True)) - (0.0 if left_out else 20.0)) < 1e-9


def test_on_its_thread(monkeypatch):
    sem = types.SimpleNamespace(cfg=types.SimpleNamespace(cap=C, capture_radial_m=0.006), on=[False])
    at = {"up": 0.0, "beside": 0.0}
    monkeypatch.setattr(CT, "line", lambda s, e: (at["up"], at["beside"], 0.0))
    monkeypatch.setattr(CT, "limit_m", lambda inner, n, cfg: 0.007)
    bs = types.SimpleNamespace()
    OB.install(bs, None, [sem], 0)
    for up, beside, want in ((0.003, 0.001, True), (0.012, 0.001, False), (0.003, 0.020, False), (-0.03, 0.0, False)):
        at.update(up=up, beside=beside)
        assert bs.cap_on_thread(C) is want, (up, beside)
    sem.on[0] = True
    assert bs.cap_on_thread(C) and bs.cap_on_thread("other_cap")
    OB.uninstall(bs)
    assert "cap_on_thread" not in bs.__dict__
    monkeypatch.setenv(OB.ENV, "0")
    assert not OB.on()
