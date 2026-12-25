"""what u_m is, in the base control's text, and where on the line the robot stands, in its reply (HOST2_LINE_WORDS)."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import manual as MA
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S


def ses(u):
    s = object.__new__(SM.Session)
    s.stations = {"bench": {"origin_xy": (2.0, 3.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0}, "_aisle_1": {"origin_xy": (0.0, 0.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0}}
    s.root_p, s.yaw = np.array([2.0 - 0.06 - S.CHASSIS_FRONT_X_M, 3.0 - u, 0.8]), 0.0
    return s


@pytest.mark.parametrize("u, says", [(0.0, "at the middle of"), (0.002, "at the middle of"), (0.05, "0.05 m to the right of the middle of"), (-12.4, "12.40 m to the left of the middle of")])
def test_the_reply_says_where_it_stands(u, says):
    out = {"message": "the base stands 2.0 mm from the goal"}
    ses(u)._say_where("bench", out)
    assert out["message"] == f"the base stands 2.0 mm from the goal; the robot stands {says} bench's line"


@pytest.mark.parametrize("name", ["_aisle_1", "nowhere"])
def test_points_on_the_way_and_unknown_names_say_nothing(name):
    out = {"message": "x"}
    ses(1.0)._say_where(name, out)
    assert out == {"message": "x"}


def test_right_is_the_robots_right():
    s = ses(1.0)                                            # facing +x: its right is -y
    assert s.root_p[1] < 3.0 and s._station_coords("bench")[0] == pytest.approx(1.0) and math.isclose(s._station_coords("bench")[1], 0.06, abs_tol=1e-9)


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_text_only_with_the_switch(monkeypatch, on):
    monkeypatch.setenv("HOST2_LINE_WORDS", on)
    n = MA.numbers_short("base")
    assert n["line"] == (MA.LINE_WORDS if on == "1" else "")
    texts = [t.format(**n) for d in vars(MA).values() if isinstance(d, dict) for k, t in d.items() if k == "base" and isinstance(t, str) and "{line}" in t]
    assert len(texts) == 1 and ("0 is its middle; not a place in the room" in texts[0]) == (on == "1") and "  " not in texts[0]
