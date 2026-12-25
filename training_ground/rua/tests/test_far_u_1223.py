"""HOST2_FAR_U (rua/skills/_far_u.py): what stands at another station is told with its place along that station's line, in base()'s own number."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills import _far_u as FU, _now as NW, _tool_words as TW
from rua.tests.test_tool_words_1223 import _two_places


def test_the_place_along_the_line_is_told(monkeypatch):
    s, tu = _two_places(monkeypatch)
    old = TW.far_line(s, tu, (-12.1, -12.0, 1.275))
    monkeypatch.setenv("HOST2_FAR_U", "1")
    w = TW.far_line(s, tu, (-12.1, -12.0, 1.275))
    assert "at the station pads_fume_hood (straight ahead of the robot there at u_m 0); vial_1 is 17.4 m from the robot, at the station pads_fume_hood (straight ahead of the robot there at u_m -0.2): a move" in w
    assert w.replace(" (straight ahead of the robot there at u_m 0)", "").replace(" (straight ahead of the robot there at u_m -0.2)", "") == old


def test_the_robot_standing_there_has_it_straight_ahead(monkeypatch):
    """The station's line and the robot's own frame as base() sets them: facing yaw, x forward, y left; u_m larger = further to the robot's right (manual: every y grows by d)."""
    monkeypatch.setenv("HOST2_FAR_U", "1")
    for yaw in (0.0, 0.7, math.pi, -2.1):
        fwd, right = (math.cos(yaw), math.sin(yaw)), (math.sin(yaw), -math.cos(yaw))
        for y in (-0.28, 0.0, 0.31):
            o = (8.0, 3.0)
            p = (o[0] + 0.54 * fwd[0] - y * right[0], o[1] + 0.54 * fwd[1] - y * right[1], 0.9)          # y to the LEFT of the robot at u 0
            f = FU.add(NS(bs=NS(stations={"b": {"origin_xy": o, "direction_xy": right, "u_range": (-0.6, 0.6)}})), {"m": 3.6, "at": "b"}, p)
            u = f["u"]
            q = (p[0] - o[0] - u * right[0], p[1] - o[1] - u * right[1])
            assert abs(-(q[0] * right[0] + q[1] * right[1])) < 0.006 and u == pytest.approx(-y, abs=0.006)


def test_nothing_is_added_where_it_cannot_be_said(monkeypatch):
    s = NS(bs=NS(stations={"b": {"origin_xy": (0.0, 0.0), "direction_xy": (0.0, -1.0), "u_range": (-0.5, 0.5)}}))
    f = {"m": 3.6, "at": "b"}
    assert FU.add(s, f, (0.5, 0.2, 1.0)) is f                       # off
    monkeypatch.setenv("HOST2_FAR_U", "1")
    assert FU.add(s, f, (0.5, 0.9, 1.0)) == f                       # beyond the line's end: no such place of the wheels
    assert FU.add(s, {"m": 3.6, "at": None}, (0.5, 0.2, 1.0)) == {"m": 3.6, "at": None} and FU.add(s, None, (0, 0, 0)) is None
    assert FU.add(s, {"m": 3.6, "at": "c"}, (0.5, 0.2, 1.0)) == {"m": 3.6, "at": "c"}
    assert FU.words(f) == "" and FU.words({**f, "u": -0.0}) == " (straight ahead of the robot there at u_m 0)"


def test_the_target_line(monkeypatch):
    n = {"far": {"m": 3.6, "at": "pads_analysis", "u": 0.28}}
    assert NW._t_far(n, "vial_2ml_2") == ("; vial_2ml_2 is 3.6 m from the robot, at the station pads_analysis (straight ahead of the robot there at u_m 0.28): a move goes no farther than 1.5 m "
                                          "from where the robot stands")
    n["far"].pop("u")
    assert NW._t_far(n, "vial_2ml_2") == "; vial_2ml_2 is 3.6 m from the robot, at the station pads_analysis: a move goes no farther than 1.5 m from where the robot stands"
