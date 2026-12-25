"""12-22 gc_sampler: the 7693A sampler on the GC 8890 (rua/host2/gc_sampler.py, HOST2_GC_SAMPLER).  Geometry, the tables, the verb list; no simulator."""
import math
import types

import pytest

from rua.host2 import gc_sampler as GS


def inside(p, box):
    _g, c, q, s = box
    co, si = math.cos(-q), math.sin(-q)
    x, y, z = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    return abs(co * x - si * y) <= 0.5 * s[0] and abs(si * x + co * y) <= 0.5 * s[1] and abs(z) <= 0.5 * s[2]


def hits(centre, r, z0, z1, boxes, n=72):
    """The boxes a standing cylinder touches (its wall, sampled)."""
    out = set()
    for k in range(n):
        a = 2 * math.pi * k / n
        for z in (z0, 0.5 * (z0 + z1), z1):
            p = (centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), z)
            out |= {i for i, b in enumerate(boxes) if inside(p, b)}
    return out


def test_the_switch(monkeypatch):
    monkeypatch.delenv(GS.ENV, raising=False)
    assert not GS.on() and not GS.text_only(GS.GC, GS.LID_CAP)
    assert GS.on("1") and not GS.on("0") and GS.text_only(GS.GC, GS.LID_CAP, "1")
    monkeypatch.setenv(GS.ENV, "1")
    assert GS.on() and GS.text_only(GS.GC, GS.LID_CAP) and not GS.text_only(GS.GC, "sample.load") and not GS.text_only("agilent_7890b_ssl_fid", GS.LID_CAP)
    assert not GS.on("0")                                    # what the simulator says wins over this process's own setting


def test_nineteen_positions_round_the_turret_as_agilent_numbers_them():
    pos = GS.positions()
    assert [n for n, _a, _w in pos] == [str(k) for k in range(9, 0, -1)] + [str(k) for k in range(10, 17)] + ["W", "B", "A"]
    order = [n for n, a, _w in sorted(pos, key=lambda p: -p[1])]
    assert order == [str(k) for k in range(1, 17)] + ["W", "B", "A"]   # Agilent's Figure 53: clockwise from the injector opening
    assert sum(w for _n, _a, w in pos) == pytest.approx(305.0)           # + the 55 deg open sector at the rear
    assert max(a + 0.5 * w for _n, a, w in pos) == pytest.approx(139.5) and min(a - 0.5 * w for _n, a, w in pos) == pytest.approx(-165.5)
    x, y = GS._at(180.0, GS.R_C)                                         # the needle axis: on the pocket circle, over the inlet, in the open sector
    assert (x, y) == pytest.approx(GS.INLET)


def test_a_vial_fits_its_pocket_with_the_real_clearance_and_a_wider_one_does_not():
    boxes = GS.boxes()
    seat = GS.seat()
    assert seat[2] == GS.Z_FLOOR and math.hypot(seat[0] - GS.AXIS[0], seat[1] - GS.AXIS[1]) == pytest.approx(GS.R_C, abs=1e-6)
    z0, z1 = GS.Z_FLOOR + 0.0005, GS.Z_FLOOR + 0.0305                    # the lab's 2 mL vial: 11.6 x 30.5 mm
    assert hits(seat, 0.0058, z0, z1, boxes) == set()                    # free all round
    assert hits(seat, 0.0061, z0, z1, boxes) == set()                    # 0.3 mm more: still free
    assert len(hits(seat, 0.0066, z0, z1, boxes)) >= 3                   # 0.8 mm more: the two spokes and the outer wall
    for dx, dy in ((0.0007, 0), (-0.0007, 0), (0, 0.0007), (0, -0.0007)):                  # 0.4 mm of play each way, not 0.7
        assert hits((seat[0] + dx, seat[1] + dy), 0.0058, z0, GS.Z_TOP - 0.0005, boxes)
    assert any(inside((seat[0], seat[1], GS.Z_FLOOR - 0.001), b) for b in boxes)             # it stands on the floor
    assert GS.Z_TOP - GS.Z_FLOOR == pytest.approx(0.013) and z1 - GS.Z_TOP > 0.017           # 13 mm deep (the bare 13.4 mm foot of Agilent's label drawing), 17.5 mm stand out to hold


def test_every_sample_pocket_is_alike_and_nothing_stands_over_the_seat():
    boxes = GS.boxes()
    for name, a, _w in GS.positions():
        c = GS._at(a, GS.R_C)
        got = hits(c, 0.0058, GS.Z_FLOOR + 0.0005, GS.Z_TOP, boxes)
        assert (got == set()) == name.isdigit(), name                    # a sample pocket is empty, a bottle stands in W, B, A
    seat = GS.seat()
    assert hits(seat, 0.030, GS.Z_TOP + 0.016, 0.60, boxes) == set()     # 30 mm round the vial's top and all the way up: room for a hand from above
    lo, hi = GS.TOWER
    assert seat[1] < lo[1] - 0.05 and lo[2] > GS.Z_FLOOR + GS.BOTTLE_H   # the tower begins 56 mm behind the seat, over the bottles


def test_it_stands_clear_of_the_gc_and_ends_where_agilent_says():
    boxes = GS.boxes()
    assert min(c[2] - 0.5 * s[2] for g, c, _q, s in boxes if g != "post") >= 0.405 - 1e-9      # over the septum nut (0.387) and the shut detector cover (0.386)
    assert min(c[2] - 0.5 * s[2] for g, c, _q, s in boxes) == pytest.approx(GS.COVER_TOP)       # the post stands on the top cover
    assert max(c[2] + 0.5 * s[2] for _g, c, _q, s in boxes) == pytest.approx(GS.COVER_TOP + 0.4515, abs=1e-3)   # 0.95 m over the bench on a 0.50 m GC
    assert len(boxes) == 8 + 8 + 20 + 19 + 19 + 6 + 3
    assert all(q == 0.0 or g in ("turret", "bottles") for g, _c, q, _s in boxes)


def test_the_slot_row_and_the_description(monkeypatch):
    r = GS.slot_row()
    assert r["name"] == "vial" and r["kind"] == "hole" and r["link"] == "base_link" and r["pos"] == r["pos_link"] == list(GS.seat()) and r["insert_axis"][2] == -1.0
    rows = GS.rows()
    assert len(rows) == len(GS.boxes()) and all(len(x) == 3 and x[1][:2] == (0.0, 0.0) for x in rows)
    links, joints = {"chassis": []}, {}
    G = types.SimpleNamespace(_urdf=lambda iid: (joints, links))
    import sys
    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    ce = types.ModuleType("matterix_tasks.chemlab_embodied")
    ce.gestures = G
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", ce)
    assert GS.describe() and links[GS.LINK] == rows and joints[GS.LINK]["type"] == "fixed" and joints[GS.LINK]["parent"] == "base_link"
    G._urdf = lambda iid: (None, None)
    assert not GS.describe()


def test_the_lid_row_leaves_the_joint_mirror():
    keep = {"joint": "power_switch_joint", "state": "power.enabled"}
    sem = types.SimpleNamespace(type="BridgedJointSync", mappings=[{"joint": "oven_door_joint", "state": "lid.angle_rad"}, dict(keep)])
    other = types.SimpleNamespace(type="SlotAttach", slots=[])
    cfg = types.SimpleNamespace(semantics=[other, sem])
    assert GS.mirror_cfg(cfg) == 1 and sem.mappings == [keep]
    assert GS.mirror_cfg(cfg) == 0


def test_corners_and_faces_of_a_drawn_box():
    cs = GS.corners((1.0, 2.0, 3.0), 0.5 * math.pi, (0.2, 0.4, 0.6))
    xs, ys, zs = zip(*cs)
    assert (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) == pytest.approx((0.4, 0.2, 0.6))
    c = (1.0, 2.0, 3.0)
    for f in GS._FACES:                                                  # every face looks outward
        p = [cs[k] for k in f]
        u, v = [p[1][i] - p[0][i] for i in range(3)], [p[2][i] - p[1][i] for i in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        m = [sum(q[i] for q in p) / 4 - c[i] for i in range(3)]
        assert sum(n[i] * m[i] for i in range(3)) > 0


def test_expand_asks_no_door_of_the_hand_for_the_gc_lid_when_the_sampler_is_on(monkeypatch):
    from rua.host2.labtask import expand as E

    monkeypatch.delenv(GS.ENV, raising=False)
    made = []

    class Planner:
        def gestures_for(self, world, iid, calls):
            return [], ["lid.set_angle: class M, no gesture model yet"]

    def expander(value):
        ex = E.Expander.__new__(E.Expander)
        ex.world, ex.gc_sampler, ex.hand_parts, ex.hand_moves, ex.collar, ex.symbolic, ex.unexpanded, ex.station = None, value, False, False, False, [], [], "s"
        ex.planner = lambda: Planner()
        ex.asset_gestures = lambda iid, call: made.append((iid, call["capability"])) or []
        return ex

    req = {"capability": "lid.set_angle", "arguments": {"angle_rad": 1.92}, "verb": "open"}
    fn = next(getattr(E.Expander, n) for n in ("instrument_op", "instrument", "instrument_verbs", "instrument_call") if hasattr(E.Expander, n))
    off = expander(None)
    assert fn(off, "agilent_gc8890b", req) == [] and made == [("agilent_gc8890b", "lid.set_angle")] and off.symbolic == []
    on = expander("1")
    assert fn(on, "agilent_gc8890b", req) == [] and len(made) == 1                           # the build's door gesture is not asked for
    assert len(on.symbolic) == 1 and "7693A" in on.symbolic[0]["notes"][-1]


def test_the_fleet_takes_the_sampler_verb_list_when_there_is_one(tmp_path, monkeypatch):
    from rua.rl_lab import fleet as F

    base = tmp_path / "lab9_x_verbs.json"
    base.write_text("{}")
    monkeypatch.setitem(F.VERBS, "t9", base)
    monkeypatch.delenv("HOST2_GC_SAMPLER", raising=False)
    monkeypatch.delenv("HOST2_HAND_PARTS", raising=False)
    assert F.verbs_file("t9", {"HOST2_GC_SAMPLER": "1", "HOST2_HAND_PARTS": "0"}) == base                 # no such list: the task has no GC
    (tmp_path / "lab9_x_sampler_verbs.json").write_text("{}")
    assert F.verbs_file("t9", {"HOST2_GC_SAMPLER": "1", "HOST2_HAND_PARTS": "0"}).name == "lab9_x_sampler_verbs.json"
    assert F.verbs_file("t9", {"HOST2_GC_SAMPLER": "0", "HOST2_HAND_PARTS": "0"}) == base
    (tmp_path / "lab9_x_parts_verbs.json").write_text("{}")
    assert F.verbs_file("t9", {"HOST2_GC_SAMPLER": "1", "HOST2_HAND_PARTS": "1"}).name == "lab9_x_parts_verbs.json"   # parts on: its own sampler list, when written
    (tmp_path / "lab9_x_parts_sampler_verbs.json").write_text("{}")
    assert F.verbs_file("t9", {"HOST2_GC_SAMPLER": "1", "HOST2_HAND_PARTS": "1"}).name == "lab9_x_parts_sampler_verbs.json"
    assert F.setting("HOST2_GC_SAMPLER") is False                                                           # host_up.sh starts a simulator with 0 tonight


def test_the_bench_pad_goes_with_the_sampler():
    class T:
        STANDS = {"agilent_gc8890b": ("vial",), "agilent_hplc1260": ("vial",)}
    assert GS.no_pad(T) == "taken out of the build's stand table" and T.STANDS == {"agilent_hplc1260": ("vial",)}
    assert GS.no_pad(T) == "not in the build's stand table"
    T.STANDS["agilent_gc8890b"] = ("vial", "other")                     # another build's table: left alone
    assert GS.no_pad(T) == "not in the build's stand table" and "agilent_gc8890b" in T.STANDS
