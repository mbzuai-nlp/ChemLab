"""the Parr's gas release valve and the hood's exhaust fitting, the parts that need no simulator (the geometry that is written, the
switches' defaults, the description's repair on a stand-in)."""
import math
import sys
import types

import numpy as np

from rua.host2 import parr_vent as PV
from rua.host2.room import hood_fitting as HF


def test_both_are_off_unless_asked(monkeypatch):
    monkeypatch.delenv(PV.ENV, raising=False)
    monkeypatch.delenv(HF.ENV, raising=False)
    assert not PV.on() and not HF.on()
    assert HF.build(None, "/nowhere") == {} and HF.frame() is None
    monkeypatch.setenv(PV.ENV, "1")
    monkeypatch.setenv(HF.ENV, "1")
    assert PV.on() and HF.on()


def test_the_handle_stands_free_of_the_gauge_and_of_the_head():
    """Numbers of the asset (model.urdf of parr_4591, the lid's frame): the gauge's dial, radius 44.45 mm, 21 mm thick, about y at (-0.043, -0.018, 0.147);
    the magnetic drive, radius 30 mm about z; the lid's top at 17 mm."""
    hx, hy, hz = PV.HANDLE
    sweep = math.hypot(0.5 * PV.BAR[0], 0.5 * PV.BAR[2])
    assert hz + sweep < 0.147 - 0.04445 - 0.010                       # the bar's sweep at least 10 mm under the dial's lowest point
    assert (-0.018 - 0.0105) - (hy + 0.5 * PV.BAR[1]) > 0.035         # and the bar at least 35 mm in front of the dial's face: a finger goes behind a wing
    assert math.hypot(hx, hy) - 0.030 > 0.050 and hz - sweep > 0.017 + 0.025     # 50 mm from the drive, 25 mm over the lid
    c, ln = PV.bonnet()
    assert abs((c[1] - 0.5 * ln) - (hy + 0.5 * PV.BAR[1] + PV.GAP)) < 1e-9          # the stem ends a gap before the bar
    assert c[1] + 0.5 * ln > PV.BODY[1] - PV.BODY_R                                 # and begins inside the valve body the asset has
    assert c[0] == PV.BODY[0] == hx and c[2] == PV.BODY[2] == hz


def test_prisms_are_closed_and_face_outward():
    for pts, cnt, idx in (PV.prism_y(0.005, -0.02, 0.03), PV.prism_x(0.005, -0.02, 0.02)):
        P = np.array(pts)
        assert len(idx) == sum(cnt) and len(cnt) == 2 + 16 and len(P) == 32
        c, vol, k = P.mean(axis=0), 0.0, 0
        for n in cnt:
            f = P[idx[k:k + n]]
            k += n
            for i in range(1, n - 1):
                vol += np.dot(f[0] - c, np.cross(f[i] - c, f[i + 1] - c)) / 6.0
        assert vol > 0.9 * math.pi * 0.005 ** 2 * (0.05 if abs(P[:, 1].max() - 0.03) < 1e-9 else 0.04) * 0.97      # every face wound outward: the volume is the prism's
    assert abs(np.array(PV.prism_x(0.005, -0.02, 0.02)[0])[:, 0].min() + 0.02) < 1e-12


def test_the_description_gets_the_same_valve(monkeypatch):
    joints = {"vent_handle": {"name": "vent_handle_joint", "type": "revolute", "parent": "vent_valve", "origin": ((-0.044, -0.012, 0.047), (0.0, 0.0, 0.0)),
                              "axis": (0.0, 0.0, 1.0), "lower": 0.0, "upper": math.pi / 2}}
    links = {"vent_handle": [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.029, 0.006, 0.005))], "vent_valve": [((-0.044, -0.012, 0.032), (0.0, 0.0, 0.0), (0.012, 0.012, 0.022))]}
    G = types.ModuleType("gestures")
    G._urdf = lambda iid: (joints, links)
    pkg = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.gestures = G
    for name, mod in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", pkg), ("matterix_tasks.chemlab_embodied.gestures", G)):
        monkeypatch.setitem(sys.modules, name, mod)
    got = PV.describe()
    j = joints["vent_handle"]
    at = tuple(j["origin"][0][i] + PV.VALVE_AT[i] for i in range(3))
    assert np.allclose(at, PV.HANDLE) and j["axis"] == (0.0, -1.0, 0.0) and (j["lower"], j["upper"]) == (0.0, math.pi / 2)      # the range is the asset's
    assert links["vent_handle"] == [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), PV.BAR)] and len(links["vent_valve"]) == 2 and got["bar"] == PV.BAR
    assert PV.describe() == {"description": "already"} and len(links["vent_valve"]) == 2


def test_the_fitting_is_the_labs_ring_on_the_posts_face():
    rows = HF.ring()
    assert len(rows) == 24
    P, n = HF.face()
    assert n == HF.OUT and np.allclose(np.array(P) - np.array(HF.AT), np.array(HF.OUT) * HF.LEN)
    for c, (a, u, t), size in rows:
        d = np.array(c) - np.array(HF.AT)
        assert abs(np.dot(d, a) - 0.5 * HF.LEN) < 1e-12 and abs(np.linalg.norm(d - np.dot(d, a) * np.array(a)) - HF.RING["r"]) < 1e-12
        assert abs(np.dot(a, u)) < 1e-12 and abs(np.dot(a, t)) < 1e-12 and abs(np.dot(u, t)) < 1e-12 and np.allclose(np.cross(a, u), t)
        assert size == (HF.LEN, HF.RING["radial"], HF.RING["tangential"])
    assert HF.RING["r"] - 0.5 * HF.RING["radial"] >= 0.003 - 1e-9          # the bore takes the 3.175 mm tube
    # on the post's face (asset model.urdf of esco_efa5uduvw: body box 0.112 x 0.2 x 1.406 at (-0.706, -0.35, 0.703)), clear of the water valve below it
    assert abs(HF.AT[1] - (-0.35 - 0.1)) < 1e-9 and -0.762 < HF.AT[0] < -0.650 and HF.AT[2] - (0.401 + 0.03) > 0.05


def test_tube_ends_are_named_to_the_start_check_only_when_asked(monkeypatch):
    from rua.host2.room import plug2 as P2
    from rua.host2.room import standing as STD

    monkeypatch.setattr(STD, "STATE", {"want": []})
    monkeypatch.delenv("HOST2_TUBE_ENDS_KEEP", raising=False)
    P2._keep("stub_fume_hood_0", (1.04, 7.2636, 0.905), (0.0, 0.0, 0.0, 1.0))
    assert STD.STATE["want"] == []                                          # default: the open as it was
    monkeypatch.setenv("HOST2_TUBE_ENDS_KEEP", "1")
    P2._keep("stub_fume_hood_0", (1.04, 7.2636, 0.905), (0.0, 0.0, 0.0, 1.0))
    (w,) = STD.STATE["want"]
    assert w["item"] == "stub_fume_hood_0" and w["on"] == [] and w["at"] == ([1.04, 7.2636, 0.905], [0.0, 0.0, 0.0, 1.0])
    # the check writes it again before each of the first steps and after them: a body thrown back at the second step is home at the measurement
    at, log = {"stub_fume_hood_0": ((1.04, 7.2636, 0.905), (0.0, 0.0, 0.0, 1.0))}, []

    def step(n):
        log.append(n)
        if sum(log) == 2:
            at["stub_fume_hood_0"] = ((-17.7, 74.07, 0.857), (0.0, 0.0, 0.0, 1.0))

    out = STD.settle(None, step, pose=lambda n: at[n], write=lambda n, p, q: at.__setitem__(n, (tuple(p), tuple(q))))
    assert out["ok"] and out["stood"] == 1 and out["held_ticks"] == 2 and log == [1, 1, STD.CHECK_TICKS]


# ---- the spray dryer's collection vessel (rua/host2/spray_vessel.py) -----------------------------------------------------------------------
def test_spray_vessel_is_off_unless_asked(monkeypatch):
    from rua.host2 import spray_vessel as SV

    monkeypatch.delenv(SV.ENV, raising=False)
    assert not SV.on() and not SV.hangs(SV.IID, SV.SLOT)
    monkeypatch.setenv(SV.ENV, "1")
    assert SV.on() and SV.hangs(SV.IID, SV.SLOT) and not SV.hangs(SV.IID, "feed") and not SV.hangs("parr_4591", SV.SLOT)


def test_spray_vessel_body_is_the_assets_glass():
    from rua.host2 import spray_vessel as SV

    assert open(SV.BODY).read() == SV.body_text()                           # the file in the repo is what the module writes
    # the dryer asset's link collection_vessel (model.urdf): wall boxes 3 mm thick centred at r 48.5 mm, 90 mm high over a 4 mm floor, z 0.088 .. 0.186
    assert abs(SV.R_OUT - (0.0485 + 0.0015)) < 1e-9 and abs(SV.R_IN - (0.0485 - 0.0015)) < 1e-9 and abs(SV.H - (0.186 - 0.088)) < 1e-9 and SV.FLOOR == 0.004
    S = SV.staves()
    assert len(S) == SV.SEG
    for s in S:
        r = [math.hypot(p[0], p[1]) for p in s]
        assert min(r) > SV.R_IN - 1e-9 and max(r) < SV.R_OUT + 1e-9 and {p[2] for p in s} == {SV.FLOOR, SV.H}
        a, b, c, d = (np.array(p) for p in s[:4])                           # a closed, flat, convex quadrilateral section
        turns = [np.cross(q - p, r_ - q)[2] for p, q, r_ in ((a, b, c), (b, c, d), (c, d, a), (d, a, b))]
        assert all(t < 0 for t in turns)                                    # (one sense all round: convex; the collider is the points' hull)
    # the mass is the glass at 2230 kg/m3, the volume table ends at the brim
    glass = math.pi * ((0.05 ** 2 - 0.047 ** 2) * 0.094 + 0.05 ** 2 * 0.004)
    assert abs(SV.MASS_KG - 2230.0 * glass) < 5e-4 and abs(SV.BRIM_ML - math.pi * 0.047 ** 2 * 0.094 * 1e6) < 0.01
    vt = SV.volume_table()
    assert vt[0] == [SV.FLOOR, 0.0] and vt[-1][0] == SV.H and all(b[1] > a[1] for a, b in zip(vt, vt[1:]))


def test_spray_vessel_rows():
    from rua.host2 import spray_vessel as SV

    row = {"name": "collection_vessel", "link": "collection_vessel", "pos": [0.11, -0.06, 0.186], "rot": [1.0, 0.0, 0.0, 0.0], "pos_link": [0.0, 0.0, 0.047],
           "rot_link": [1.0, 0.0, 0.0, 0.0], "radius_m": 0.052, "kind": "hole", "fits": ["any"], "anchor": "base", "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.01}
    r = SV.slot_row(row)
    assert r["kind"] == "joint" and r["anchor"] == "top" and r["insert_axis"] == [0.0, 0.0, 1.0] and r["pos"] == list(SV.RIM) and r["link"] == "collection_vessel"
    assert r["pos_link"] == [0.0, 0.0, 0.047] and row["kind"] == "hole"     # the point and the link it rides on are the asset's; the given row is not written
    table = {SV.ASSET: {"slots": [dict(row), {"name": "feed_port", "kind": "hole"}], "hidden_parts": []}}
    assert SV._slots(table) and not SV._slots(table)                        # once
    assert [s["kind"] for s in table[SV.ASSET]["slots"]] == ["joint", "hole"] and "collection_vessel" in table[SV.ASSET]["hidden_parts"]
    lab = {}
    assert SV._labware(lab) and not SV._labware(lab)
    e = lab[SV.TID]
    assert e["usd"] == SV.BODY and e["height_m"] == SV.H and e["radius_m"] == SV.R_OUT and e["mouth_height_m"] == SV.H and e["mass_kg"] == SV.MASS_KG
    assert e["grip_width_m"] == 0.1 and 0.0 < e["grasp_height_m"] < SV.H
    parts = {"_note": "", "parts": {SV.TID: {}, "instrument_part.other": {}}}
    assert SV._parts(parts) and not SV._parts(parts) and list(parts["parts"]) == ["instrument_part.other"]
    c = SV.catalog_row()
    assert c["interior"]["volume_table_m_ml"][-1][1] == SV.BRIM_ML and c["closure"] is None and c["empty_mass_kg"] == SV.MASS_KG
    j = SV.joint_data()
    assert j["slots"] == (SV.SLOT,) and j["travel_m"] == SV.TRAVEL_M and "tip_first" not in j


def test_spray_vessel_modelled_glass_makes_way():
    from pxr import Usd, UsdGeom

    from rua.host2 import spray_vessel as SV

    st = Usd.Stage.CreateInMemory()
    link = "/World/buchi_minispray_01/Geometry/base_link/collection_vessel"
    for v in SV.OFF_VISUAL + ("buchi_minispray__vessel_cap",):
        UsdGeom.Mesh.Define(st, f"{link}/{v}/{v}")
    for c in SV.OFF_COLLIDERS + tuple(f"vessel_cap__collision_{i:04d}" for i in range(12)):
        UsdGeom.Cube.Define(st, f"{link}/urdf_collision_proxies/{c}")
    assert SV.hide(st, "/World/buchi_minispray_01") == {"off": 16}
    on = [p.GetName() for p in Usd.PrimRange(st.GetPrimAtPath(link))]
    assert "buchi_minispray__vessel_cap" in on and sum(n.startswith("vessel_cap__collision_") for n in on) == 12      # the cover stays
    assert not any(n in on for n in SV.OFF_VISUAL + SV.OFF_COLLIDERS)
    st.GetPrimAtPath(f"{link}/urdf_collision_proxies").SetActive(False)
    st2 = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st2, "/World/buchi_minispray_01")
    try:
        SV.hide(st2, "/World/buchi_minispray_01")
        raise AssertionError("an asset without the glass must be named")
    except RuntimeError as e:
        assert "no prim" in str(e)


def test_spray_vessel_nut_takes_only_with_the_rim_up_at_the_seal():
    from rua.host2 import spray_vessel as SV

    assert SV.nut_takes({"seated": True, "across_mm": 0.3, "along_mm": -1.3})                 # the place done by hand on 12-23
    assert not SV.nut_takes({"seated": True, "across_mm": 5.1, "along_mm": -6.0})             # seen 12-23 with the build's wider test: hung 6 mm under the seal
    assert not SV.nut_takes({"seated": True, "across_mm": 0.0, "along_mm": -2.5})
    assert not SV.nut_takes({"seated": True, "across_mm": 3.5, "along_mm": 0.0})
    assert not SV.nut_takes({"seated": False, "across_mm": 0.0, "along_mm": 0.0})


def test_spray_vessel_hang_is_only_the_dryers_place_and_only_when_asked(monkeypatch):
    from rua.host2 import spray_vessel as SV

    monkeypatch.delenv(SV.ENV, raising=False)
    assert not SV.hangs("buchi_minispray", "collection_vessel")
    monkeypatch.setenv(SV.ENV, "1")
    assert SV.hangs("buchi_minispray", "collection_vessel")
    assert not SV.hangs("buchi_minispray", "feed_inlet") and not SV.hangs("parr_4591", "collection_vessel")


def test_spray_vessel_row_gives_the_pour_model_a_straight_glass():
    from rua.host2 import spray_vessel as SV

    r = SV.labware_row()
    assert r.get("neck_radius_m") is None                                                     # the build's pour model: no neck = a cylinder to the rim
    assert r["inner_radius_m"] == SV.R_IN and r["height_m"] == SV.H and r["floor_m"] == SV.FLOOR and r["mouth_height_m"] == SV.H
    assert abs(math.pi * SV.R_IN ** 2 * (SV.H - SV.FLOOR) * 1e6 - r["brim_ml"]) < 0.5


def test_spray_vessel_grip_counts_only_with_the_setting(monkeypatch):
    from rua.host2 import spray_vessel as SV
    from rua.host2.labtask import assist as AS

    monkeypatch.delenv(SV.ENV, raising=False)
    assert AS.grips_for("unitree_g1d_dex3", SV.TID, False) == []
    monkeypatch.setenv(SV.ENV, "1")
    g = AS.grips_for("unitree_g1d_dex3", SV.TID, False)
    assert [x["id"] for x in g] == ["sprayvessel_side_right"] and g[0]["hand"] == "right" and g[0]["env"] == SV.ENV
    assert abs(g[0]["opening_mm"] - 2e3 * SV.R_OUT) < 5.0                                   # the hand is open to the glass's width


# ---- the Mya 4's insert for vials (HOST2_MYA_INSERT) ----
from rua.host2 import mya_insert as MI

_MYA_ROWS = [{"name": "zone_01", "part": "zone_1_block", "pos_link": [-0.213, -0.047, 0.221], "kind": "hole", "max_diameter_m": 0.024, "insert_depth_m": 0.032},
             {"name": "zone_03", "part": "zone_3_block", "pos_link": [0.071, -0.047, 0.221], "kind": "hole", "radius_m": 0.025}]


def test_mya_insert_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv(MI.ENV, raising=False)
    assert not MI.on()
    monkeypatch.setenv(MI.ENV, "1")
    assert MI.on()


def test_mya_insert_only_for_the_rows_that_name_a_hole_and_its_depth():
    assert [r["name"] for r in MI.rows(_MYA_ROWS)] == ["zone_01"]            # the flask zone has no insert for vials


def test_mya_insert_wall_stands_on_the_wells_floor_and_is_as_deep_as_the_maker_says():
    sh = MI.shape(_MYA_ROWS[0], -0.025)
    assert sh["r_in"] == 0.012 and abs(sh["z1"] - sh["z_floor"] - 0.032) < 1e-12 and sh["z_floor"] == -0.025
    assert sh["r_out"] < MI.BORE_R                                            # it goes into the asset's bore
    bx = MI.boxes(sh)
    assert len(bx) == MI.N_BOX
    for (x, y, z), (hr, ht, hz), a in bx:
        rc = math.hypot(x, y)
        assert abs(rc - hr - sh["r_in"]) < 1e-9                               # the inner face touches the hole's circle, nothing reaches into the hole
        assert abs(math.hypot(rc + hr, ht) - sh["r_out"]) < 1e-9              # the outer corners lie on the insert's outside: nothing outside the bore
        assert abs(z - hz - sh["z_floor"]) < 1e-12 and abs(z + hz - sh["z1"]) < 1e-12
        assert abs(math.atan2(y, x) - (a if a <= math.pi else a - 2 * math.pi)) < 1e-9


def test_mya_insert_refuses_a_hole_that_does_not_fit_or_a_floor_that_is_not_there():
    import pytest

    with pytest.raises(ValueError):
        MI.shape({"name": "z", "max_diameter_m": 0.050, "insert_depth_m": 0.032}, -0.025)
    with pytest.raises(ValueError):
        MI.shape(_MYA_ROWS[0], 0.010)
    with pytest.raises(ValueError):
        MI.shape(_MYA_ROWS[0], -0.200)


def test_mya_insert_box_matrix_puts_the_cube_where_the_box_is():
    (c, h, a) = MI.boxes(MI.shape(_MYA_ROWS[0], -0.025))[3]
    m = np.array(MI.box_matrix(c, h, a, (1.0, 2.0, 3.0)))
    corner = np.array([0.5, 0.5, 0.5, 1.0]) @ m                               # USD: row vectors
    want = np.array([1.0 + c[0] + h[0] * math.cos(a) - h[1] * math.sin(a), 2.0 + c[1] + h[0] * math.sin(a) + h[1] * math.cos(a), 3.0 + c[2] + h[2]])
    assert np.allclose(corner[:3], want)


def test_mya_insert_drawn_ring_is_closed_and_inside_its_own_sizes():
    sh = MI.shape(_MYA_ROWS[0], -0.025)
    pts, cnt, idx = MI.lathe(sh)
    assert sum(cnt) == len(idx) and max(idx) < len(pts)
    edges = {}
    k = 0
    for n in cnt:
        f = idx[k:k + n]; k += n
        for i in range(n):
            e = tuple(sorted((f[i], f[(i + 1) % n])))
            edges[e] = edges.get(e, 0) + 1
    assert set(edges.values()) == {2}                                         # every edge has two faces: no open rim
    assert all(sh["r_in"] - 1e-9 <= math.hypot(x, y) <= sh["r_out"] + 1e-9 and sh["z_floor"] - 1e-9 <= z <= sh["z1"] + 1e-9 for x, y, z in pts)
