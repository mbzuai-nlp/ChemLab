"""HOST2_CAP_SHOULDER (default 0): on which part of a capped bottle the digits close, with the bottle's real outline (rua/skills/_shoulder.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C, parts_met as PM
from rua.skills import _facts as F, _near_ways as NW, _shoulder as SH, _widths as WD

FOOT = 0.945
LITRE = [(0.002 + 0.002 * i, 0.092 if i < 83 else max(0.037, 0.092 - 0.055 * (2 * i + 2 - 168) / 25.0)) for i in range(102)]      # nalgene_nm_hdpe_1000ml: 92 mm wide up to 168 mm over its foot, 37 from 193 mm on; cap 42 mm wide from 198 to 217


def bottle(n="waste_aq_recryst", r=0.046, h=0.205):
    at = lambda z: np.array([0.6, 0.312, FOOT + z])      # noqa: E731
    return {"n": n, "base": at(0.0), "top": at(h), "axis": np.array([0.0, 0.0, 1.0]), "r": r, "h": h, "tilt": 0.0, "held": None, "cap": {"on": True, "r": 0.021, "lo": at(0.198), "hi": at(0.217)}}


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(WD, "measure", lambda s, d: LITRE)
    monkeypatch.setenv("HOST2_WAYS_UP", "1")
    monkeypatch.setenv("HOST2_CAP_SHOULDER", "1")
    return NS(step={"verb_class": "pick"}, inner=None)


def test_the_outline_is_the_bottle_as_wide_as_it_is_at_each_height():
    s = SH.steps(LITRE, 198.0, 2.0)
    assert s[0][0] == 46.0 and s[0][1] == 0.0 and 166 <= s[0][2] <= 171 and s[-1][0] < 21.0 and s[-1][2] == 198.0
    assert all(a[2] == b[1] and a[0] > b[0] for a, b in zip(s, s[1:]))
    assert SH.steps([(0.001, 0.05), (0.003, 0.05)], 100.0, 2.0) == ((25.0, 0.0, 4.0),)


def test_the_litre_bottle_the_hand_closed_on_by_its_cap(lab, monkeypatch):
    """acetanilide k 307, 208: pinch, level, palm down, 204 and 205 mm over the foot: thumb on the bottle, both fingers on its cap, 4 of 4."""
    f = NW.on_thing(lab, bottle(), C, "left")
    assert f("pinch", (0.0, 0.0, 0.0), FOOT + 0.205) is False and f("pinch", (0.0, 0.0, 0.0), FOOT + 0.204) is False
    assert f("pinch", (0.0, 0.0, -90.0), FOOT + 0.100) is True                                             # the palm to the side, on the wide part
    monkeypatch.setenv("HOST2_CAP_SHOULDER", "0")
    assert NW.on_thing(NS(step={"verb_class": "pick"}, inner=None), bottle(), C, "left")("pinch", (0.0, 0.0, 0.0), FOOT + 0.205) is True      # as it was: one cylinder up to the cap


def test_not_measured_it_is_one_cylinder_as_before(lab, monkeypatch):
    monkeypatch.setattr(WD, "measure", lambda s, d: None)
    assert SH.outline(lab, bottle(), 198) is None
    monkeypatch.setattr(WD, "measure", lambda s, d: [(0.002, 0.03)])                                        # not this bottle's width: something else was met
    assert SH.outline(NS(), bottle(), 198) is None


def test_measured_once_a_step(lab, monkeypatch):
    n = []
    monkeypatch.setattr(WD, "measure", lambda s, d: n.append(1) or LITRE)
    assert SH.outline(lab, bottle(), 198) == SH.outline(lab, bottle(), 198) and len(n) == 1


def test_the_holds_that_end_on_the_cap_are_said(lab, monkeypatch):
    w, v = "pinch at yaw_deg 0, pitch_deg 0, roll_deg 0", "pinch at yaw_deg 0, pitch_deg 0, roll_deg -90"
    assert SH.on_cap("b", {"left": [(w, False)], "right": [(w, False)]}) == " There one side of the closing hand ends on the cap of b, not on b."
    assert SH.on_cap("b", {"left": [(w, False), (v, True)]}) == f" With {w} one side of the closing hand ends on the cap of b, not on b."
    assert SH.on_cap("b", {"left": [(v, True)], "right": [(w, None)]}) == ""
    monkeypatch.setenv("HOST2_CAP_SHOULDER", "0")
    assert SH.on_cap("b", {"left": [(w, False)]}) == ""


def test_the_records_of_the_other_bottles_hold():
    up = tuple(round(float(x), 3) for x in C.up_in_hand(0.0, 0.0))
    assert PM.both_on_glass("pinch", up, 28.0, 29.0, 78, 105, 60, 60)[0][0] is False                                # 100 mL, cap wider than the glass: the cap, as before
    one = PM.both_on_glass("pinch", up, 46.0, 21.0, 198, 217, 205, 205, ((46.0, 0.0, 198.0),))
    assert one == PM.both_on_glass("pinch", up, 46.0, 21.0, 198, 217, 205, 205)                             # an outline of one step is the cylinder


def test_a_height_the_rays_miss_takes_the_width_below_it():
    assert SH.steps([(0.01, 0.09), (0.02, 0.0), (0.03, 0.09), (0.04, 0.04)], 60.0, 10.0) == SH.steps([(0.01, 0.09), (0.02, 0.09), (0.03, 0.09), (0.04, 0.04)], 60.0, 10.0)
