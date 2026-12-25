"""12-22: what lies under the hood's sash is taken off the plates (rua/host2/sash_line.py)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import sash_line as SL


def cfg(x, y, z, yaw=0.0):
    return NS(init_state=NS(pos=(x, y, z), rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))))


def world(hood, yaw, p):
    c, s = math.cos(yaw), math.sin(yaw)
    return hood[0] + c * p[0] - s * p[1], hood[1] + s * p[0] + c * p[1], hood[2] + p[2]


@pytest.mark.parametrize("yaw", [0.0, -math.pi / 2, math.pi / 2, math.pi])
@pytest.mark.parametrize("pad_yaw", [0.0, math.pi / 2, math.pi])
def test_lab_4s_two_front_plates_lose_what_is_under_the_rail(yaw, pad_yaw):
    hood = (16.03, 2.0, 0.90)
    pads = {"P1": (0.4435, -0.333), "P2": (0.4035, -0.183), "P3": (0.5135, -0.183), "P4": (0.5335, -0.333), "P6": (-0.266, -0.306)}      # their middles in the hood's frame, as measured
    built = NS(articulated_assets={"esco_efa5uduvw": cfg(*hood, yaw)}, objects={f"pad_hood_pad_{k}": cfg(*world(hood, yaw, (x, y, 0.04)), pad_yaw) for k, (x, y) in pads.items()})
    plan = SL.plan(built)
    assert set(plan) == {"pad_hood_pad_P1", "pad_hood_pad_P4"}                                 # P6, 27 mm behind the front ones, is clear of it
    for lo, hi in plan.values():
        got = [max(0.0, min(hi[i], SL.PLATE) - max(lo[i], -SL.PLATE)) for i in (0, 1)]
        assert sorted(round(g, 3) for g in got) == [0.014, 0.150]                              # a strip of 14 mm over the plate's whole width: one box stays
        assert lo[2] < 0.0 and hi[2] > 0.005


def test_no_hood_or_a_pad_askew_nothing_is_cut():
    assert SL.plan(NS(articulated_assets={}, objects={"pad_hood_pad_P1": cfg(0, 0, 0)})) == {}
    built = NS(articulated_assets={"esco_efa5uduvw": cfg(0.0, 0.0, 0.0)}, objects={"pad_hood_pad_P1": cfg(0.44, -0.333, 0.04, 0.3), "bench_pad_P1": cfg(0.44, -0.333, 0.04)})
    assert SL.plan(built) == {}


def test_off_unless_it_is_asked_for(monkeypatch):
    monkeypatch.delenv(SL.ENV, raising=False)
    assert not SL.on()
    monkeypatch.setenv(SL.ENV, "0")
    assert not SL.on() and not SL.on("lab4")
    monkeypatch.setenv(SL.ENV, "lab4")
    assert SL.on() and SL.on("lab4") and not SL.on("lab1")
    monkeypatch.setenv(SL.ENV, "1")
    assert SL.on("lab1") and SL.on("lab4")


def test_what_stays_of_the_plate_is_one_box():
    from rua.host2.door_repairs import left_over

    left = left_over((-0.075, -0.075, 0.0), (0.075, 0.075, 0.005), (-1.0, -0.2, -0.01), (1.0, -0.061, 0.05))
    assert len(left) == 1 and np.allclose(left[0][0], (-0.075, -0.061, 0.0)) and np.allclose(left[0][1], (0.075, 0.075, 0.005))
