"""HOST2_CAP_SIT_NEAR: "let go here it sits on it" was false in 10 of 21 recaps, in 2 of 7 less than 3 mm beside the axis: with the switch the line does not say it."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F
from rua.skills import _levels as LV

CFG = NS(capture_radial_m=0.02, capture_axial_m=0.03, capture_tilt_rad=0.35, thread_start_m=0.005)
SEAT = [0.57, 0.255, 1.016]


@pytest.mark.parametrize("dx,dz,old", [(0.001, 0.009, True), (0.001, 0.0215, True), (0.0146, 0.0290, True), (0.001, 0.035, False), (0.021, 0.001, False)])
def test_the_promise_is_gone_with_the_switch(monkeypatch, dx, dz, old):
    monkeypatch.setattr(F, "at", lambda s, p: [float(x) for x in p])
    d = {"axis": [0.0, 0.0, 1.0], "cap": {"p": [0.57 + dx, 0.255, 1.016 + dz], "c": [0.57 + dx, 0.255, 1.0295 + dz], "axis": [0.0, 0.0, 1.0]}}
    monkeypatch.delenv("HOST2_CAP_SIT_NEAR", raising=False)
    assert (LV.start_z(None, d, SEAT, CFG) is not None) == old
    monkeypatch.setenv("HOST2_CAP_SIT_NEAR", "1")
    assert LV.start_z(None, d, SEAT, CFG) is None


def test_the_place_of_the_hand_takes_its_place():
    """_now.py asks for the hand's place only where start_z is None."""
    src = open(LV.__file__.replace("_levels", "_now")).read()
    assert 'd.get("start_z") is None and not (d.get("uncounted")' in src and 'if d.get("start_z") is not None:' in src


@pytest.mark.parametrize("counted_from_the_thread", ["0", "1"])
def test_the_start_text_says_where_a_cap_stands_and_not_that_one_let_go_gets_there(monkeypatch, counted_from_the_thread):
    import math

    import numpy as np

    from rua.host2 import cap_thread as CT

    monkeypatch.setattr(F, "at", lambda s, p: [round(float(x), 3) for x in p])
    monkeypatch.setenv(CT.ENV, counted_from_the_thread)
    cfg = NS(unscrew_rad=math.radians(450), screw_rad=math.radians(450), cap_grasp_m=0.01, grasp_radius_m=0.012, grasp_radial_m=0.025, capture_radial_m=0.02, capture_axial_m=0.03,
             capture_tilt_rad=math.radians(20), thread_start_m=0.005, seat_pos=(0.0, 0.0, 0.1), thread_torque_nm=None)
    z = np.array([0.0, 0.0, 1.0])
    d = {"n": "x", "p": np.zeros(3), "axis": z, "cap": {"p": 0.13 * z, "axis": z, "lo": 0.13 * z, "on": False}}
    s = NS(inner=NS(pose=lambda n: (np.zeros(3), [0.0, 0.0, 0.0, 1.0]), env_index=0))
    text = lambda: " ".join(F.thread_lines(s, d, NS(twist=[0.0], cfg=cfg), cfg, "recap"))  # noqa: E731
    monkeypatch.delenv("HOST2_CAP_SIT_NEAR", raising=False)
    old = text()
    assert "sinks onto the thread start" in old
    monkeypatch.setenv("HOST2_CAP_SIT_NEAR", "1")
    new = text()
    assert "sinks onto" not in new and "wherever in this zone" not in new and "keeps its count" not in new
    assert "On the thread start the cap stands upright on the mouth, its lower rim about 5 mm above [0.0, 0.0, 0.1]" in new and "tilts 20 deg or more, starts again at 0." in new and "  " not in new
    assert ("The turn counts from where the cap sits on the thread" in new) == (counted_from_the_thread == "1")
