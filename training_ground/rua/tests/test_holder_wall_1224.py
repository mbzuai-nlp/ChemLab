"""HOST2_HOLDER_WALL: a rack on the way is told by its top, not by the bottom of its bores."""
import inspect
import math

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _holder_wall as HW

WALLS = [(0.455, 0.460), (0.482, 0.486), (0.508, 0.513)]                         # a rack from x 0.455 to 0.513, two bores between its walls


def look(x):
    """(height, body) at x: the floor, the bench from 0.35 on, the rack: its walls 0.983, its bores 0.903"""
    if x < 0.35:
        return 0.0, "floor"
    if 0.455 <= x <= 0.513:
        return (0.983 if any(a <= x <= b for a, b in WALLS) else 0.903), "holder_quant_r15/Colliders/c0"
    return 0.900, "bench"


def rows(x0=0.281, x1=0.60, seen=look, on=True):
    out, x = [], x0
    while x <= x1 + 1e-6:
        h, who = seen(x)
        if not out or not (h == out[-1][1] or abs(h - out[-1][1]) <= 0.012) or (on and HW.other(out[-1][2], who)):
            out.append([x, h, who, 1])
        else:
            out[-1][3] += 1
        x += 0.01
    return out


def test_the_rack_is_told_by_its_top_and_the_rest_stays():
    before = [r for r in rows(on=False) if r[3] >= 2]
    assert max(h for _x, h, _w, _n in before) < 0.91                             # what a reader was told
    R = HW.tops(rows(), look, 0.60)
    assert [round(r[1], 3) for r in R] == [0.0, 0.900, 0.983, 0.900] and 0.45 <= R[2][0] <= 0.465
    no = lambda x: (0.0, "floor") if x < 0.35 else (0.9, "bench")  # noqa: E731
    assert HW.tops(rows(seen=no), no, 0.6) == rows(seen=no)


def test_a_line_that_ends_in_the_bore_of_its_own_place():
    R = HW.tops(rows(x1=0.495), look, 0.495)
    assert R[-1][1] == pytest.approx(0.983) and R[-1][2].startswith("holder_quant_r15")


def test_a_tube_between_two_pieces_stays_its_own():
    seen = lambda x: (1.013, "qtube15_2") if 0.462 <= x <= 0.480 else look(x)  # noqa: E731
    R = HW.tops(rows(x1=0.498, seen=seen), seen, 0.498)
    assert [w.split("/")[0] for _x, _h, w, _n in R][-2:] == ["qtube15_2", "holder_quant_r15"] and R[-1][1] == pytest.approx(0.983)


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_line_asks_it(monkeypatch, on):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setenv(HW.ENV, on)
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(OB, "env_origin", lambda inner: [0.0, 0.0, 0.0])
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(CL, "_skip", lambda inner, skip: [])
    monkeypatch.setattr(CL, "_rays", lambda w, d, far: (float(w[2]) - look(float(w[0]))[0], look(float(w[0]))[1]))
    monkeypatch.setattr(CL, "first_other", lambda h, sk: h)
    R = F.front_profile(type("S", (), {"inner": None})(), [0.60, 0.0, 0.95], 1.0, x0=0.281)
    top = max(h for _x, h, _w, _n in R)
    assert top == pytest.approx(0.983 if on == "1" else 0.900, abs=0.004) and not math.isinf(top)
    assert ("holder_quant_r15" in {str(w).split("/")[0] for _x, _h, w, _n in R}) == (on == "1")
