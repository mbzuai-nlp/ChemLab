"""HOST2_TUBE_BORE (room/tube_bore.py), without a simulator: the numbers of the NMR tube's collision model as they are in the build."""
import math

import pytest

from rua.host2.room import tube_bore as TB

TOP = 0.178


def strip(deg, lo, hi, half, z0, z1):
    a = math.radians(deg); n, t = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    return [(d * n[0] + s * half * t[0], d * n[1] + s * half * t[1], z) for z in (z0, z1) for d in (lo, hi) for s in (-1, 1)]


def tube():
    return [(f"top{i}", strip(45 * i, 0.00116, 0.00221, 0.00106, 0.170, TOP)) for i in range(8)] + [(f"side{i}", strip(45 * i, 0.00100, 0.00226, 0.00106, 0.0021, 0.170)) for i in range(8)]


def ends(g):
    """(inner face, outer face, half width, z lowest, z highest) of a part()."""
    r = math.hypot(*g["centre"][:2]); a, w, h = g["size"]; assert math.degrees(math.atan2(g["centre"][1], g["centre"][0])) == pytest.approx(g["yaw"], abs=1e-6)
    return r - a / 2, r + a / 2, w / 2, g["centre"][2] - h / 2, g["centre"][2] + h / 2


def room_at(sets, z):
    """How far a point can go from the axis at height z before a wall (the least inner face there)."""
    return min(b[0] for b in sets if b[3] - 1e-9 <= z <= b[4] + 1e-9)


def test_a_tip_gets_in_as_far_as_the_lab_reads_a_release():
    new = [ends(s) for _k, sets in TB.pieces([(k, TB.box(p)) for k, p in tube()], TOP, 0.0004) for s in sets]
    old = [TB.box(p)[2:] for _k, p in tube()]
    assert room_at(old, 0.176) < 0.00117 and room_at(old, 0.165) < 0.00117        # the tip's second piece (1.17 mm) does not go in
    for down, tip in ((0.001, 0.00088), (0.009, 0.00117), (0.020, 0.00173)):      # and with it on: down to the lowest place the lab takes (the tip's own radii there)
        assert room_at(new, TOP - down) > tip


def test_outside_and_everything_deeper_stay_as_they_were():
    boxes = dict((k, TB.box(p)) for k, p in tube())
    for k, sets in TB.pieces(list(boxes.items()), TOP, 0.0004):
        b, new = boxes[k][2:], [ends(s) for s in sets]
        assert all(n[1] == pytest.approx(b[1], abs=1e-9) and n[2] == pytest.approx(b[2], abs=1e-9) for n in new)                      # outer face, width
        assert min(n[3] for n in new) == pytest.approx(b[3]) and max(n[4] for n in new) == pytest.approx(b[4])                         # no gap, no longer
        low = [n for n in new if n[3] < TOP - TB.OPEN_M - 1e-6]
        assert all(n[0] == pytest.approx(b[0], abs=1e-9) and n[4] == pytest.approx(TOP - TB.OPEN_M) for n in low) and bool(low) == k.startswith("side")


def test_a_wall_as_thin_as_drawn_is_left_alone_and_odd_shapes_too():
    thin = [("a", TB.box(strip(0, 0.0021, 0.0025, 0.001, 0.1, TOP)))]
    assert TB.pieces(thin, TOP, 0.0004) == []
    assert TB.box([(0, 0, 0)] * 8) is None and TB.box([(1e-3, 0, 0)] * 5) is None
    assert TB.pieces([("disc", None)], TOP, 0.0004) == []


def test_off_and_beside_round_side_nothing_is_done(monkeypatch):
    inv = {"round_ends": ["nmr_tube_*"], "items": {"nmr_tube_1": {}}}
    monkeypatch.delenv(TB.ENV, raising=False)
    assert TB.install(None, inv) == {}
    monkeypatch.setenv(TB.ENV, "1"); monkeypatch.setenv("HOST2_ROUND_SIDE", "1")
    assert TB.install(None, inv) == {}
    monkeypatch.setenv("HOST2_ROUND_SIDE", "0")
    assert TB.install(None, {}) == {}
