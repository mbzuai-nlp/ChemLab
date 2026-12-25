"""the syringe holder at the 2 mL syringe's place (rua/host2/room/syringe_stand.py, HOST2_SYRINGE_STAND)."""
import math
import re
from pathlib import Path

import pytest

from rua.host2.room import syringe_stand as SS

BODY = Path(__file__).resolve().parents[1] / "isaac/overlay/pt1214phys/parts/cavities/item_racks_1122/stage/mcmaster_5823n1_syringe_holder/body.usda"


def solid(P, x, y, z):
    """is the holder-frame point inside one of the boxes?"""
    for _n, c, s, a in P:
        dx, dy = x - c[0], y - c[1]
        u, v = math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy
        if abs(u) <= s[0] / 2 + 1e-9 and abs(v) <= s[1] / 2 + 1e-9 and abs(z - c[2]) <= s[2] / 2 + 1e-9:
            return True
    return False


def test_off_unless_the_setting_is_1(monkeypatch):
    monkeypatch.delenv(SS.ENV, raising=False)
    assert not SS.on() and SS.install(None, {"task": "l6_lab2_water_panel"}, None) == {} and SS.facts("analysis_drawer:D1") is None
    monkeypatch.setenv(SS.ENV, "1")
    assert SS.on() and SS.install(None, {"task": "some_other_task"}, None) == {}


def test_the_published_numbers_and_the_library_rows_assumptions():
    assert SS.SIZE == pytest.approx((0.0762, 0.1016, 0.14605)) and SS.HOLES == pytest.approx((0.015494, 0.020066, 0.027432))
    assert SS.SHEET == 0.002 and SS.WEB == pytest.approx(0.003302) and SS.HOLE_X[0] == pytest.approx(-0.027051)
    assert SS.SEAT == pytest.approx(0.07405)                                   # item_racks.py SYRINGES['ap2']: seat z = STAND_H - flange_z


def test_every_named_place_is_a_2ml_syringes_start_in_every_room_of_the_task():
    import json

    inv = Path(SS.__file__).resolve().parent / "inventories"
    for task, keys in SS.PLACES.items():
        files = sorted(inv.glob(f"{task}*.json"))
        assert files
        for f in files:
            items = json.loads(f.read_text())["items"]
            at = {f"{v['location'].get('place')}:{v['location'].get('position')}" for v in items.values() if v.get("type") == SS.SYRINGE["type"]}
            assert at == set(keys), f.name


def test_the_plate_has_three_eight_sided_holes_about_the_published_circles_and_nothing_stands_out():
    P, z = SS.parts(), SS.SIZE[2] - SS.SHEET / 2
    assert len(P) == 2 + 4 + 3 * 6
    for i in range(3):
        r, cx = SS.HOLES[i] / 2, SS.HOLE_X[i]
        for k in range(64):                                                    # the circle is free, 0.2 mm outside its flats and cut corners is solid
            a = 2 * math.pi * k / 64
            assert not solid(P, cx + (r - 1e-5) * math.cos(a), (r - 1e-5) * math.sin(a), z)
        for k in range(8):
            a = k * math.pi / 4
            assert solid(P, cx + (r + 2e-4) * math.cos(a), (r + 2e-4) * math.sin(a), z)
        assert not solid(P, cx, 0.0, z)
    for _n, c, s, a in P:                                                      # no box stands out of 76.2 x 101.6 x 146.05
        for u, v in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            x = c[0] + math.cos(a) * u * s[0] / 2 - math.sin(a) * v * s[1] / 2
            y = c[1] + math.sin(a) * u * s[0] / 2 + math.cos(a) * v * s[1] / 2
            assert abs(x) <= SS.SIZE[0] / 2 + 1e-9 and abs(y) <= SS.SIZE[1] / 2 + 1e-9
        assert c[2] - s[2] / 2 >= -1e-12 and c[2] + s[2] / 2 <= SS.SIZE[2] + 1e-9
    assert solid(P, 0.0, 0.0, 0.001) and solid(P, 0.0, 0.0498, 0.07) and not solid(P, 0.0, 0.0, 0.07) and not solid(P, 0.0, -0.0498, 0.07)


def test_the_flange_cannot_pass_the_small_hole_in_any_turn_and_the_barrel_can():
    P, z = SS.parts(), SS.SIZE[2] - SS.SHEET / 2
    fl, fw = SS.SYRINGE["flange"]
    for off in (0.0, 0.0025):                                                  # in the middle and as far aside as the barrel lets it
        for k in range(36):
            a = k * math.pi / 36
            ends = [(SS.HOLE_X[0] + off + sg * (fl / 2 - 2e-4) * math.cos(a), sg * (fl / 2 - 2e-4) * math.sin(a)) for sg in (-1, 1)]
            assert any(solid(P, x, y, z) for x, y in ends), (off, k)
    assert SS.HOLES[0] - SS.SYRINGE["od"] == pytest.approx(0.004994)
    assert SS.HOLES[1] < fl < SS.HOLES[1] + 0.002                              # why one holder a syringe: the next hole would hold it by under 1 mm a side


def test_the_small_hole_stands_over_the_places_point_at_any_heading():
    for yaw in (0.0, math.pi / 2, -2.1):
        pt = (3.0, 4.0, 0.9)
        B = SS.boxes(pt, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        P = [(n, (c * (b[0] - pt[0]) + s * (b[1] - pt[1]) + SS.HOLE_X[0], -s * (b[0] - pt[0]) + c * (b[1] - pt[1]), b[2] - pt[2]), sz, a - yaw) for n, b, sz, a in B]
        Q = SS.parts()
        assert all(p[1] == pytest.approx(q[1]) and p[2] == pytest.approx(q[2]) and p[3] == pytest.approx(q[3]) for p, q in zip(P, Q))
        assert SS.inside(pt, yaw, pt[:2]) and not SS.inside(pt, yaw, (pt[0] - c * 0.012, pt[1] - s * 0.012))
        up = next(b for b in B if b[0] == "upright")                           # the upright is toward yaw + 90 deg, 49.8 mm from the hole
        assert (up[1][0] - pt[0]) * -s + (up[1][1] - pt[1]) * c == pytest.approx(0.0498)


def test_four_holders_80_mm_apart_along_their_width_do_not_meet():
    yaw = 0.3
    pts = [(1.0 + 0.080 * i * math.cos(yaw), 2.0 + 0.080 * i * math.sin(yaw), 0.9) for i in range(4)]
    for i in range(4):
        for j in range(4):
            if i != j:
                assert not any(SS.inside(pts[i], yaw, c) for c in SS.foot(pts[j], yaw))


def test_the_boxes_against_the_librarys_own_body():
    """The library's body (48 convex pieces) and these boxes: the same base, upright, plate and hole middles; they differ only between the 16-sided and
    the eight-sided hole (under 0.5 mm) and at the largest hole's four notches."""
    if not BODY.exists():
        pytest.skip("the library body is not in this tree")
    s = BODY.read_text()
    c = s[s.index('def Scope "collisions"'):]
    pieces = [[[float(x) for x in t.split(",")] for t in re.findall(r"\(([^)]*)\)", p)] for p in re.findall(r"point3f\[\] points = \[([^\]]*)\]", c)]
    assert len(pieces) == 48

    def lib(x, y, z):                                                          # inside a piece: every piece is a prism over a convex polygon
        for q in pieces:
            zs = [v[2] for v in q]
            if not (min(zs) - 1e-9 <= z <= max(zs) + 1e-9):
                continue
            pts = sorted({(round(v[0], 7), round(v[1], 7)) for v in q})
            cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
            if all((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -1e-9 for a, b in zip(pts, pts[1:] + pts[:1])):
                return True
        return False

    P, z, n, differ = SS.parts(), SS.SIZE[2] - SS.SHEET / 2, 0, 0
    for i in range(-190, 191, 2):
        for j in range(-254, 255, 2):
            x, y = i * 2e-4, j * 2e-4
            a, b = lib(x, y, z), solid(P, x, y, z)
            n += 1
            if a != b:
                differ += 1
                k = min(range(3), key=lambda h: math.hypot(x - SS.HOLE_X[h], y))
                rr = math.hypot(x - SS.HOLE_X[k], y) / (SS.HOLES[k] / 2)
                assert 1.0 - 1e-6 <= rr <= (1.0825 if k < 2 else 1.42), (x, y, k, rr)   # only in the ring between the circle and the eight corners (the big hole: its notches)
    assert n > 40000 and differ < 0.008 * n          # by area: (8 tan 22.5 - 16 tan 11.25) r^2 a hole = 46 mm2, the four notches 10 mm2, of 7742 mm2: 0.72 %
    for x, y, zz in ((0.0, 0.0, 0.001), (0.03, -0.05, 0.001), (0.0, 0.0498, 0.07), (-0.037, 0.0498, 0.143)):
        assert lib(x, y, zz) and solid(P, x, y, zz)
    for x, y, zz in ((0.0, 0.0, 0.07), (0.0, -0.05, 0.07), (0.0, 0.0, 0.1435), (SS.HOLE_X[0], 0.0, 0.145)):
        assert not lib(x, y, zz) and not solid(P, x, y, zz)


def test_facts_name_the_hole_the_plate_and_the_free_barrel():
    SS.STATE["stands"] = {"analysis_drawer:D1": {"item": "syringe_2ml_1", "base": (16.05, 9.895, 0.904), "yaw": 0.0, "by": "test", "seat_z": 0.904 + SS.SEAT,
                                                 "top_z": 0.904 + SS.SIZE[2], "boxes": []}}
    try:
        f = SS.facts("analysis_drawer:D1")
        assert "15.5 mm wide" in f and "[16.050, 9.895]" in f and "z 1.050" in f and "60 mm of barrel are free under the plate (z 0.988 to 1.048)" in f and "toward [-0.00, 1.00]" in f
        assert SS.facts("analysis_drawer:D9") is None
    finally:
        SS.STATE["stands"] = {}


def test_the_open_makes_the_holder_raises_the_place_and_hangs_the_syringe(monkeypatch):
    """install() on a stage of pxr's with a stand-in scene: 24 solid boxes a place, the place's point of rest 76.05 mm up (standing: tip end on the surface, origin 2 mm under it;
    hanging: origin 74.05 mm over it), the syringe written to the seat as it is turned and named to room/standing.py; a thing inside a foot is said aloud; a second open is refused."""
    pytest.importorskip("pxr")
    import sys
    import types

    from pxr import Usd, UsdGeom, UsdPhysics

    from rua.host2.room import standing as STD

    wrote = []
    ga = types.ModuleType("matterix_tasks.chemlab_embodied.god_assist")
    ga._write_pose = lambda inner, obj, p, q: (wrote.append((obj, tuple(p), tuple(q))), inner.poses.__setitem__(obj, (tuple(p), tuple(q))))
    pk = types.ModuleType("matterix_tasks.chemlab_embodied")
    pk.god_assist = ga
    for n, m in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", pk), ("matterix_tasks.chemlab_embodied.god_assist", ga)):
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setenv(SS.ENV, "1")
    monkeypatch.setattr(STD, "STATE", {"want": []})
    monkeypatch.setattr(SS, "heading", lambda inner, t: (math.pi / 2, "test"))            # the robot's line along +y, the upright toward -x

    class T:
        def __init__(self, key, xyz):
            self.key, self.rest_w, self.yaw_w, self.station = key, tuple(xyz), 0.0, "pads_analysis"

    class Scene:
        containers = {f"syringe_2ml_{i}": f"syringe_2ml_{i}" for i in (1, 2, 3, 4)} | {"qtube15_9": "qtube15_9"}
        start_targets, _target_cache = {}, {}

        def __init__(self):
            self.t = {f"D{i}": T(f"analysis_drawer:D{i}", (16.0, 9.9 + 0.08 * (i - 1), 0.902)) for i in (1, 2, 3, 4)}

        def target(self, loc, cid):
            return self.t.get(loc.get("position"))

    class Inner:
        def __init__(self):
            self.scene = Scene()
            self.poses = {f"syringe_2ml_{i}": ((16.0, 9.9 + 0.08 * (i - 1), 0.902), (0.0, 0.0, 0.3, 0.954)) for i in (1, 2, 3, 4)}
            self.poses["qtube15_9"] = ((16.02, 9.9 + 0.24 + 0.05, 0.95), (0.0, 0.0, 0.0, 1.0))        # 50 mm along the row from D4: inside D4's holder's foot
            self._where_places_cache = {"x": 1}

        def pose(self, obj):
            return self.poses[obj]

    inv = {"task": "l6_lab2_water_panel", "items": {f"syringe_2ml_{i}": {"type": SS.SYRINGE["type"], "location": {"place": "analysis_drawer", "position": f"D{i}"}} for i in (1, 2, 3, 4)}}
    inner, stage = Inner(), Usd.Stage.CreateInMemory()
    out = SS.install(inner, inv, lambda inner_, key: {"place": key.split(":")[0], "position": key.split(":")[1]}, stage=stage)
    assert set(out) == set(SS.PLACES["l6_lab2_water_panel"])
    d1 = out["analysis_drawer:D1"]
    assert d1["item"] == "syringe_2ml_1" and d1["boxes"] == 24 and d1["raised_mm"] == pytest.approx(76.05) and d1["hole_at"] == pytest.approx([16.0, 9.9, 0.904])
    assert d1["seat_z"] == pytest.approx(0.904 + 0.07405, abs=6e-5) and d1["top_z"] == pytest.approx(0.904 + 0.14605, abs=6e-5) and d1["start"]["lifted_mm"] == pytest.approx(76.05)   # the report is rounded to 0.1 mm
    assert SS.STATE["stands"]["analysis_drawer:D1"]["seat_z"] == pytest.approx(0.904 + 0.07405)
    assert inner.scene.t["D1"].rest_w == pytest.approx((16.0, 9.9, 0.902 + 0.07605)) and inner._where_places_cache == {}
    assert wrote[0][0] == "syringe_2ml_1" and wrote[0][1] == pytest.approx((16.0, 9.9, 0.904 + 0.07405)) and wrote[0][2] == (0.0, 0.0, 0.3, 0.954) and len(wrote) == 4
    assert [w["item"] for w in STD.STATE["want"]] == [f"syringe_2ml_{i}" for i in (1, 2, 3, 4)] and len(STD.STATE["want"][0]["on"]) == 4
    boxes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Cube)]
    assert len(boxes) == 96 and all(p.HasAPI(UsdPhysics.CollisionAPI) for p in boxes)
    up = UsdGeom.Xformable(stage.GetPrimAtPath(f"{SS.ROOT}/analysis_drawer_D1/upright")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    assert (up[0], up[1]) == pytest.approx((16.0 - 0.0498, 9.9 + 0.027051))                # width along +y (the small hole at its -y end), upright toward -x
    assert "IN_THE_WAY" not in d1 and out["analysis_drawer:D4"]["IN_THE_WAY"] == ["qtube15_9"]
    assert "analysis_drawer:D1" in (SS.facts("analysis_drawer:D1") or "")
    again = SS.install(inner, inv, lambda inner_, key: {"place": key.split(":")[0], "position": key.split(":")[1]}, stage=stage)
    assert again["analysis_drawer:D1"] == "already raised" and inner.scene.t["D1"].rest_w == pytest.approx((16.0, 9.9, 0.902 + 0.07605))
    SS.STATE["stands"] = {}
