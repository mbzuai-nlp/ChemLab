"""12-23/24 an earlier check: the real 50-place rack round a 2 mL vial's place (rua/host2/room/vial_rack50.py, HOST2_VIAL_RACK50).  New equipment: in no room."""
import math
from pathlib import Path

import pytest

from rua.host2.room import vial_rack50 as VR

K = "wheaton_985800"


def _solid(P, x, y, z):
    for _n, c, s, a in P:
        dx, dy = x - c[0], y - c[1]
        u, v = math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy
        if abs(u) <= s[0] / 2 + 1e-9 and abs(v) <= s[1] / 2 + 1e-9 and abs(z - c[2]) <= s[2] / 2 + 1e-9:
            return True
    return False


def test_off_unless_the_setting_is_1(monkeypatch):
    monkeypatch.delenv(VR.ENV, raising=False)
    assert not VR.on() and VR.install(None, {"task": "l6_lab1_gc_monitored_ester"}, None) == {}
    monkeypatch.setenv(VR.ENV, "1")
    assert VR.on() and VR.install(None, {"task": "some_other_task"}, None) == {} and VR.STATE["racks"] == {}
    monkeypatch.setenv(VR.ENV, "2")
    assert not VR.on()


def test_it_is_new_equipment_in_no_room_and_no_start():
    """the project's yes is not given: nothing of the lab loads it (the room's builder, the simulator's start, the step's facts)."""
    root = Path(VR.__file__).parents[2]
    for f in ("host2/room/port.py", "rl_lab/host_up.sh", "skills/_facts.py"):
        assert "vial_rack50" not in (root / f).read_text() and VR.ENV not in (root / f).read_text(), f


def test_the_published_numbers_and_the_marked_estimates():
    k = VR.KINDS[K]
    assert k["size"] == (0.100, 0.190, 0.022) and k["hole"] == 0.0125 and k["n"][0] * k["n"][1] == VR.PUBLISHED["wells"] == 50
    assert "analytics-shop.com/us/wn985800" in VR.PUBLISHED["source"] and VR.PUBLISHED["article"] == "985800"
    assert set(VR.ESTIMATED) == {"pitch_mm", "well_depth_mm", "floor_mm", "friction", "mass_kg"} and VR.SEARCH_EXTRACT == {"layout": (5, 10)}
    assert VR.ESTIMATED["well_depth_mm"] + VR.ESTIMATED["floor_mm"] == VR.PUBLISHED["size_mm"][2]
    for axis in (0, 1):                                                       # the estimated pitch leaves the same rim on both sides: 14 mm from the outer wells' middles
        assert k["size"][axis] - (k["n"][axis] - 1) * k["pitch"][axis] == pytest.approx(0.028)


def test_fifty_wells_of_the_well_s_width_and_solid_between_them():
    P = VR.boxes(K, (0.0, 0.0, 0.0), 0.0, (3, 5))
    k = VR.KINDS[K]
    assert len(VR.parts(K)) == 1 + (k["n"][0] + 1) + (k["n"][1] + 1) == 18
    hx0, hy0 = VR.hole_xy(K, (3, 5))
    z, fl, w = 0.012, k["floor"], k["hole"]
    for i in range(1, k["n"][0] + 1):
        for j in range(1, k["n"][1] + 1):
            hx, hy = VR.hole_xy(K, (i, j))
            x, y = (hy - hy0), -(hx - hx0)                                    # yaw 0: the rack's long side along the room's x
            assert not _solid(P, x, y, z) and _solid(P, x, y, fl / 2)         # free over the floor in the well's middle
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                assert not _solid(P, x + dx * (w / 2 - 1e-4), y + dy * (w / 2 - 1e-4), z)
                assert _solid(P, x + dx * (w / 2 + 1e-4), y + dy * (w / 2 + 1e-4), z)
    assert not _solid(P, 0.0, 0.0, k["size"][2] + 1e-4)                       # nothing over the rack's top


@pytest.mark.parametrize("yaw_deg", [0.0, -90.0, 37.0, 180.0])
def test_the_named_well_stands_over_the_place_s_point_at_any_heading(yaw_deg):
    pt, hole = (13.2115, 1.015, 0.945), VR.PLACES["l6_lab1_gc_monitored_ester"]["hood_pad:P2"]["hole"]
    P = VR.boxes(K, pt, math.radians(yaw_deg), hole)
    assert not _solid(P, pt[0], pt[1], pt[2] + 0.012) and _solid(P, pt[0], pt[1], pt[2] + 0.001)
    C = VR.footprint(K, pt, math.radians(yaw_deg), hole)
    d = sorted(math.dist(C[i], C[(i + 1) % 4]) for i in range(4))
    assert d == pytest.approx([0.100, 0.100, 0.190, 0.190])
    assert min(math.dist(c, pt[:2]) for c in C) == pytest.approx(math.hypot(0.014, 0.014))    # the corner well: 14 mm of rack on two sides
    for x, y in C:                                                           # the corners are the solid's corners
        cx, cy = sum(c[0] for c in C) / 4, sum(c[1] for c in C) / 4
        assert _solid(P, x + (cx - x) * 1e-3, y + (cy - y) * 1e-3, pt[2] + 0.012) and not _solid(P, x - (cx - x) * 1e-3, y - (cy - y) * 1e-3, pt[2] + 0.012)


def test_what_of_the_vial_stands_out_and_how_loose_it_is():
    assert VR.top_over_foot(K) == pytest.approx(0.020)
    f = VR.free_glass(K)
    assert f["straight_glass"] == pytest.approx(0.00445) and f["glass"] == pytest.approx(0.0105) and f["under_the_cap"] == pytest.approx(0.006)
    p = VR.play(K)
    assert p["side_m"] == pytest.approx(0.00045) and p["lean_deg"] == pytest.approx(2.58, abs=0.01)


def test_the_fact_line_names_the_rack_and_says_that_it_does_not_hold_against_turning(monkeypatch):
    monkeypatch.setitem(VR.STATE, "racks", {"hood_pad:P2": {"kind": K, "base": (13.2115, 1.015, 0.945), "yaw": -math.pi / 2, "hole": (5, 1), "floor_z": 0.947, "top_z": 0.967}})
    s = VR.facts("hood_pad:P2")
    assert "DWK 985800" in s and "12.5 mm wide" in s and "top at z 0.967" in s and "does not keep it from turning" in s and VR.facts("hood_pad:P9") is None
