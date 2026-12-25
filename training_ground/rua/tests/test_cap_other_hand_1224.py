"""HOST2_CAP_OTHER_HAND (host2/cap_other_hand.py) and HOST2_LIGHT_BODY, HOST2_TIP_PATCH_MM (host2/light_bodies.py): the parts that need no simulator."""
import math
import types

import numpy as np
import pytest

from rua.host2 import cap_other_hand as O, light_bodies as LB

V, C = "vial_2ml_3", "vial_2ml_3_cap"


def ses(left=3.0, on_thread=True):
    ff = {("left", V): {"thumb": left, "index": left, "middle": 0.0}}
    s = types.SimpleNamespace(obj_names=[V, C], dt=1 / 120, _finger_on=lambda side, o: ff.get((side, o), {"thumb": 0.0, "index": 0.0, "middle": 0.0}))
    s.cap_on_thread = lambda c: on_thread
    s.obj_mass = {V: 0.00196, C: 0.00024}
    return s


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(O.ENV, raising=False)
    assert O.cap_of(ses(), "right", {V: 0.0, C: 2.0}, 0.3) is None and not O.has_it(ses(), "right", C, 0.3)


@pytest.mark.parametrize("glass,cap,is_cap", [(2.0, 0.16, False), (2.0, 0.4, False), (0.0, 0.4, True), (0.0, 0.2, False), (0.5, 0.6, True)])
def test_the_harder_grip_names_it(monkeypatch, glass, cap, is_cap):
    """a hand that grips the glass and brushes the cap does not grip the cap: it cannot open it by sliding round the glass"""
    monkeypatch.setenv(O.ENV, "1")
    assert (O.cap_of(ses(), "right", {V: glass, C: cap}, 0.3) == C) is is_cap


def test_only_with_the_vessel_in_the_other_hand_and_the_cap_at_its_mouth(monkeypatch):
    monkeypatch.setenv(O.ENV, "1")
    on = {V: 0.0, C: 2.0}
    assert O.cap_of(ses(left=0.0), "right", on, 0.3) is None
    assert O.cap_of(ses(on_thread=False), "right", on, 0.3) is None


def test_light_is_vessel_and_cap_together():
    assert LB.light(0.00196, 0.00024, 0.003) and not LB.light(0.0024, 0.0008, 0.003) and not LB.light(0.0, 0.00024, 0.003)


def test_numbers_are_bounded(monkeypatch):
    for v, n in (("", 0), ("255", 255), ("9999", 255), ("-3", 0), ("x", 0)):
        monkeypatch.setenv("HOST2_LIGHT_BODY", v)
        assert LB.passes() == n
    monkeypatch.setenv("HOST2_TIP_PATCH_MM", "3")
    assert LB.patch_m() == pytest.approx(0.003) and LB.on()


def test_only_at_the_very_light_vessel(monkeypatch):
    s = ses()
    s.obj_mass = {V: 0.012, C: 0.003}                    # a 20 ml vial
    for v in ("0", "1"):
        monkeypatch.setenv(O.ENV, v)
        assert not O.has_it(s, "right", C, 0.3)
