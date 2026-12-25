"""the rack round a 20 mL vial's place (rua/host2/room/vial_rack20.py, HOST2_VIAL_RACK20)."""
from rua import where as WH
import json
import math
import os
from pathlib import Path

import pytest

from rua.host2.room import vial_rack20 as VR

A, M = "fisher_acrylic_25", "mn_rack_36"
HOOD = {"hood_pad:P1": {"item": "hs_vial_20ml_1", "kind": A, "hole": VR.MID}}          # a place with too little room for the square rack, named by the room itself (till 12-25 the ester's own in PLACES)
LIB = Path(f"{WH.TEXTWORLD}/Chemistry-Sim/assets/labware/racks/mn_702503_vial_rack_23mm/collision_proxies.json")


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
    assert VR.on() and VR.install(None, {"task": "some_other_task"}, None) == {}
    assert VR.loose()                                                         # 1 = the loose body (the product as it is)
    monkeypatch.setenv(VR.ENV, "2")
    assert VR.on() and not VR.loose()                                         # 2 = fixed on the surface (the form of the first hand tries)
    monkeypatch.setenv(VR.ENV, "3")
    assert not VR.on() and not VR.loose()


def test_host_up_starts_a_simulator_with_it_off():
    s = (Path(VR.__file__).parents[2] / "rl_lab" / "host_up.sh").read_text()
    assert "HOST2_VIAL_RACK20=${HOST2_VIAL_RACK20:-0}" in s or "HOST2_VIAL_RACK20=${HOST2_VIAL_RACK20:-2@l6_lab3_calcination}" in s          # (12-25: 0 in the live repo; in a version that goes out the calcination has it)


def test_the_acrylic_rack_has_the_published_size_and_25_wells_of_the_published_width():
    k = VR.KINDS[A]
    assert k["size"] == (0.160, 0.160, 0.030) and k["hole"] == 0.024 and k["n"] == (5, 5)
    P = VR.parts(A)
    assert len(P) == 1 + 6 + 6 and P[0][:3] == ("floor", (0.0, 0.0, 0.0025), (0.160, 0.160, 0.005))
    w, z = k["hole"], 0.02
    for i in range(1, 6):
        for j in range(1, 6):
            x, y = VR.hole_xy(A, (i, j))
            assert not _solid(P, x, y, z) and not _solid(P, x + w / 2 - 1e-4, y + w / 2 - 1e-4, z) and _solid(P, x + w / 2 + 1e-4, y, z) and _solid(P, x, y - w / 2 - 1e-4, z)
            assert _solid(P, x, y, 0.004) and not _solid(P, x, y, 0.006)                          # the hole's floor is 5 mm up
    assert max(c[2] + s[2] / 2 for _n, c, s, _a in P) == pytest.approx(0.030)
    assert max(abs(c[0]) + s[0] / 2 for _n, c, s, _a in P) == pytest.approx(0.080) and max(abs(c[1]) + s[1] / 2 for _n, c, s, _a in P) == pytest.approx(0.080)
    assert VR.hole_xy(A, VR.MID) == (0.0, 0.0)                                                   # the middle hole: the rack stands on its own pad's middle
    assert (k["size"][0] - 0.150) / 2 == pytest.approx(0.005)                                    # 5 mm wider than a 0.15 m pad on every side


def test_the_used_hole_of_the_acrylic_rack_is_eight_sided_about_the_published_circle():
    P = VR.parts(A, (2, 4))
    assert len(P) == 13 + 4
    hx, hy = VR.hole_xy(A, (2, 4))
    r = VR.KINDS[A]["hole"] / 2
    for deg in range(0, 360, 5):
        a = math.radians(deg)
        assert not _solid(P, hx + (r - 2e-4) * math.cos(a), hy + (r - 2e-4) * math.sin(a), 0.02), deg           # the whole circle is free
    for deg in (45, 135, 225, 315):
        a = math.radians(deg)
        assert _solid(P, hx + (r + 2e-4) * math.cos(a), hy + (r + 2e-4) * math.sin(a), 0.02), deg               # the square's corners are not
    assert (VR.KINDS[A]["hole"] - VR.VIAL_D) / 2 == pytest.approx(0.000625)                                     # the vial's air a side
    assert VR.KINDS[A]["top"] - VR.KINDS[A]["floor"] <= 0.044                                                    # a limit over the vial's foot


def test_the_library_rack_is_made_of_the_library_assets_own_boxes():
    if not LIB.is_file():
        pytest.skip("the source library is not on this machine")
    lib = [p for p in json.loads(LIB.read_text())["components"]["body"]["primitives"]]
    bx = [(tuple(p["origin_m"]), tuple(p["size_m"])) for p in lib if p["shape"] == "box"]
    pins = [p for p in lib if p["shape"] != "box"]
    P = VR.parts(M)
    assert len(bx) == 22 == len(P) and len(pins) == 6                                            # all but its six stacking pins
    left = list(bx)
    for _n, c, s, a in P:                                                                        # the library's x is the rack's long side: ours (across, along) = its (y, x)
        hit = [b for b in left if max(abs(b[0][0] - c[1]), abs(b[0][1] - c[0]), abs(b[0][2] - c[2])) < 2e-5 and max(abs(b[1][0] - s[1]), abs(b[1][1] - s[0]), abs(b[1][2] - s[2])) < 2e-5]
        assert a == 0.0 and len(hit) >= 1, (_n, c, s)
        left.remove(hit[0])
    assert not left
    con = json.loads((LIB.parent / "asset.contract.json").read_text())
    g = json.dumps(con)
    assert '"pitch_x_m": 0.02642' in g and '"pitch_y_m": 0.02833' in g and '"hole_diameter_m": 0.0231' in g
    assert VR.KINDS[M]["pitch"] == (pytest.approx(0.02833, abs=1e-5), pytest.approx(0.02642, abs=1e-5)) and VR.KINDS[M]["hole"] == 0.0231


def test_the_named_hole_stands_over_the_places_point_at_any_heading():
    for kind, hole in ((A, (3, 3)), (A, (1, 5)), (M, (3, 1))):
        for yaw in (0.0, math.pi / 2, -2.1):
            B = VR.boxes(kind, (3.0, 4.0, 0.9), yaw, hole)
            c, s = math.cos(yaw), math.sin(yaw)

            def inside(b, x, y, z):
                u, v = math.cos(b[3]) * (x - b[1][0]) + math.sin(b[3]) * (y - b[1][1]), -math.sin(b[3]) * (x - b[1][0]) + math.cos(b[3]) * (y - b[1][1])
                return abs(u) <= b[2][0] / 2 and abs(v) <= b[2][1] / 2 and abs(z - b[1][2]) <= b[2][2] / 2

            fl = VR.KINDS[kind]["floor"]
            assert inside(B[0], 3.0, 4.0, 0.9 + fl / 2) and not any(inside(b, 3.0, 4.0, 0.9 + fl + 0.012) for b in B)
            r = VR.KINDS[kind]["hole"] / 2 - 2e-4
            assert not any(inside(b, 3.0 + r * math.cos(t), 4.0 + r * math.sin(t), 0.9 + fl + 0.016) for b in B for t in (0.0, math.pi / 2, math.pi, -math.pi / 2))
            assert VR.inside(kind, (3.0, 4.0, 0.9), yaw, hole, (3.0, 4.0)) and not VR.inside(kind, (3.0, 4.0, 0.9), yaw, hole, (3.6, 4.0))
            F = VR.foot(kind, (3.0, 4.0, 0.9), yaw, hole)
            assert all(VR.inside(kind, (3.0, 4.0, 0.9), yaw, hole, f, 1e-6) for f in F) and not any(VR.inside(kind, (3.0, 4.0, 0.9), yaw, hole, (f[0] + 0.01 * (f[0] - 3.0), f[1] + 0.01 * (f[1] - 4.0)), -1e-4) for f in F)
            sx, sy = VR.KINDS[kind]["size"][:2]
            assert math.dist(F[0], F[1]) == pytest.approx(sy) and math.dist(F[0], F[2]) == pytest.approx(sx)


def test_the_library_rack_at_world_heading_90_lies_behind_and_beside_the_point():
    w = {"kind": "mn_rack_36", "hole": (3, 1), "yaw_world_deg": 90.0}                    # the place an earlier check found for it on 12-23 (12-25: the acrylic rack stands there now)
    k = VR.KINDS[w["kind"]]
    f = VR.boxes(w["kind"], (5.85, 6.275, 0.9), math.radians(w["yaw_world_deg"]), w["hole"])[0]
    assert f[1][0] == pytest.approx(5.85 - k["pitch"][0]) and f[1][1] == pytest.approx(6.275 + 5.5 * k["pitch"][1])
    assert f[1][1] - 0.317 / 2 - 0.003 == pytest.approx(6.275 - (0.323 - 11 * k["pitch"][1]) / 2)        # the rack's near end is 16 mm in front of the vial's middle


def test_only_places_where_the_tasks_list_puts_nothing_but_this_vial():
    """Against the verb lists in the repo (the lists a default start uses): every named place gets only its named item, and its cap is turned there."""
    from rua.rl_lab import fleet

    seen = 0
    for task, want in VR.PLACES.items():
        f = fleet.VERBS.get(task)
        if f is None or not Path(f).is_file():
            continue
        put, at, caps = {}, {}, {}
        for c in json.loads(Path(f).read_text())["commands"]:
            for v in c["verbs"]:
                it = v.get("item") or ""
                if v["verb_class"] == "place":
                    at[it] = v["target"]
                    put.setdefault(v["target"], set()).add(it)
                elif v["verb_class"] == "pick":
                    at[it] = "hand"
                elif v["verb_class"] in ("uncap", "recap"):
                    caps.setdefault(at.get(it), set()).add(it)
        for key, w in want.items():
            assert put.get(key) == {w["item"]}, (task, key, put.get(key))
            assert caps.get(key) == {w["item"]}, (task, key, caps.get(key))
            seen += 1
    assert seen == sum(len(w) for w in VR.PLACES.values()) == 8                    # 9 till 12-25: the ester's hood pad left the list


class _T:
    def __init__(self, key, rest):
        self.key, self.rest_w, self.yaw_w, self.station = key, rest, 0.0, None


class _Scene:
    def __init__(self):
        self.t = {}
        self.containers, self.start_targets, self._target_cache = {"hs_vial_20ml_1": "vial_a", "bottle_1": "bottle_a"}, {}, {}

    def target(self, loc, cid):
        return self.t.setdefault((loc["key"], cid), _T(loc["key"], (1.0 if loc["key"].endswith("P2") else 2.0, 5.0, 0.90)))


class _Inner:
    def __init__(self, poses):
        self.scene, self.poses = _Scene(), poses

    def pose(self, obj):
        return self.poses[obj]


def test_install_raises_the_point_of_rest_by_the_floor_and_names_what_stands_in_the_foot(monkeypatch):
    monkeypatch.setenv(VR.ENV, "2")
    made = []
    monkeypatch.setattr(VR, "author", lambda stage, path, bx, kind: made.append((path, kind, len(bx))) or len(bx))
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "bottle_a": ((1.06, 5.05, 0.9), (0, 0, 0, 1))})
    inv = {"task": "l6_lab4_plga_np_size", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}, "bottle_1": {"type": "labware.other"}}}
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())
    assert set(out) == {"bench_pad:P2", "prep_pad:P1"} and [m[1:] for m in made] == [(A, 17), (A, 17)]
    r = out["bench_pad:P2"]
    assert r["hole_at"] == [1.0, 5.0] and r["floor_z"] == pytest.approx(0.905) and r["top_z"] == pytest.approx(0.930) and r["IN_THE_WAY"] == ["bottle_1"]
    assert "IN_THE_WAY" not in out["prep_pad:P1"]
    assert inner.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w == (1.0, 5.0, pytest.approx(0.905))
    assert "can turn in the hole" in VR.facts("prep_pad:P1") and "z 0.905" in VR.facts("prep_pad:P1") and VR.facts("hood_pad:P9") is None
    again = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())["bench_pad:P2"]                              # the next open: the rack again, the raise never twice
    assert again["floor_z"] == pytest.approx(0.905) and inner.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w[2] == pytest.approx(0.905) and len(made) == 4
    other = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "bottle_a": ((8.0, 8.0, 0.9), (0, 0, 0, 1))})                 # a place another module has raised: its thing stands there
    for key in ("bench_pad:P2", "prep_pad:P1"):
        other.scene.target({"key": key}, "hs_vial_20ml_1")._rua_rest = True
    assert VR.install(other, inv, lambda _i, key: {"key": key}, stage=object())["bench_pad:P2"] == "already raised" and len(made) == 4
    inv2 = {"task": "l6_lab4_plga_np_size", "items": {"hs_vial_20ml_1": {"type": "labware.something_else"}}}
    assert "not a 20 mL headspace vial" in VR.install(_Inner({}), inv2, lambda _i, key: {"key": key}, stage=object())["prep_pad:P1"]


def test_two_racks_on_adjoining_pads_stand_apart(monkeypatch):
    """the mannitol's analysis pads P1 and P2 are 150 mm apart: with the middle holes the two 160 mm racks would stand 10 mm inside each other"""
    monkeypatch.setenv(VR.ENV, "1")
    made = {}
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: made.update({path: hole}) or 17)
    for yaw_w, d in ((0.0, (0.15, 0.0)), (1.2, (0.0, -0.15)), (-2.0, (-0.106, 0.106))):
        inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "ref_a": ((8.0, 9.0, 0.9), (0, 0, 0, 1))})
        inner.scene.containers = {"hs_vial_20ml_1": "vial_a", "mannitol_sd_ref": "ref_a"}
        pts = {"analysis_pad:P1": (3.9, 13.38, 0.9), "analysis_pad:P2": (3.9 + d[0], 13.38 + d[1], 0.9), "ws_spray:P5": (7.0, 7.0, 0.9)}

        def target(loc, cid, _s=inner.scene, _p=pts, _y=yaw_w):
            t = _s.t.setdefault((loc["key"], cid), _T(loc["key"], _p[loc["key"]]))
            t.yaw_w = _y
            return t

        inner.scene.target = target
        inv = {"task": "l6_lab5_spray_dried_mannitol", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}, "mannitol_sd_ref": {"type": VR.VIAL}}}
        out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())
        a, b = VR.STATE["racks"]["analysis_pad:P1"], VR.STATE["racks"]["analysis_pad:P2"]
        assert a["hole"] != VR.MID and b["hole"] != VR.MID and out["ws_spray:P5"]["hole"] == list(VR.MID)
        assert a["base"][:2] == pts["analysis_pad:P1"][:2] and b["base"][:2] == pts["analysis_pad:P2"][:2]          # each vial stays on its own place's point
        fa, fb = VR.foot(A, a["base"], a["yaw"], a["hole"]), VR.foot(A, b["base"], b["yaw"], b["hole"])
        assert not any(VR.inside(A, a["base"], a["yaw"], a["hole"], q, 0.02) for q in fb) and not any(VR.inside(A, b["base"], b["yaw"], b["hole"], q, 0.02) for q in fa)
        assert "IN_THE_WAY" not in out["analysis_pad:P1"] and "IN_THE_WAY" not in out["analysis_pad:P2"]
        ca, cb = [sum(q[i] for q in fa) / 4 for i in (0, 1)], [sum(q[i] for q in fb) / 4 for i in (0, 1)]
        if yaw_w == 0.0:
            assert math.dist(ca, cb) == pytest.approx(0.150 + 2 * 0.032)                                           # 54 mm between the two racks


STAGED = Path("not/in/a/release")


def test_the_acrylic_rack_staged_for_the_source_library_is_the_same_rack():
    """the new library asset (a record of the project builds it from this module's numbers) has this module's boxes, one by one"""
    if not STAGED.is_file():
        pytest.skip("the staged asset is not on this machine")
    prim = json.loads(STAGED.read_text())["components"]["body"]["primitives"]
    key = lambda c, s: tuple(round(float(v), 5) for v in (*c, *s))
    lib = sorted(key(q["origin_m"], q["size_m"]) for q in prim)
    assert all(q["shape"] == "box" for q in prim) and lib == sorted(key(c, s) for _n, c, s, _t in VR.parts(A))
    man = json.loads((STAGED.parent / "asset.contract.json").read_text())
    assert "24211002" in json.dumps(man) and "holds_against_turning" in json.dumps(man)


def test_the_loose_rack_is_one_body_with_the_products_mass_and_the_same_boxes(monkeypatch):
    """value 1: the rack is not fixed to the bench when the real one is not.  One rigid body with the kind's mass, its colliders
    where the fixed form's boxes are; a second open puts it back in its place and raises nothing twice."""
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    for kind, hole, yaw, point in ((A, (3, 3), -math.pi / 2.0, (13.2115, 1.17, 0.945)), (A, (2, 3), 0.7, (1.0, 5.0, 0.9)), ("mn_rack_36", (3, 1), math.pi / 2.0, (2.0, 3.0, 0.9))):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        path = f"{VR.ROOT}/p"
        n = VR.author_loose(stage, path, kind, point, yaw, hole)
        bx = VR.boxes(kind, point, yaw, hole)
        assert n == len(bx)
        root = stage.GetPrimAtPath(path)
        assert root.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(VR.KINDS[kind]["mass_kg"])
        bodies = [q for q in stage.Traverse() if q.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert [str(q.GetPath()) for q in bodies] == [path]                      # ONE body; nothing of it is static, nothing ties it to the bench
        assert not [q for q in stage.Traverse() if q.IsA(UsdPhysics.Joint)]
        for name, c, size, turn in bx:                                          # every collider where the fixed form has its box
            q = stage.GetPrimAtPath(f"{path}/{name}")
            assert q.HasAPI(UsdPhysics.CollisionAPI)
            m = UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            assert tuple(m.ExtractTranslation()) == pytest.approx(c, abs=1e-6)
            ax = m.TransformDir((1.0, 0.0, 0.0))                                # the box's own x axis (its length size[0]) in the room
            assert math.hypot(ax[0], ax[1]) == pytest.approx(size[0], abs=1e-6)
            assert abs(math.sin(math.atan2(ax[1], ax[0]) - turn)) < 1e-5 or size[0] == pytest.approx(size[1])
        assert VR.author_loose(stage, path, kind, point, yaw, hole) == n          # a second open: replaced, not doubled
        assert len([q for q in stage.Traverse() if q.HasAPI(UsdPhysics.CollisionAPI)]) == n
    monkeypatch.setenv(VR.ENV, "1")
    made = []
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: made.append((path, kind, tuple(point), tuple(hole))) or 17)
    monkeypatch.setattr(VR, "author", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the fixed form with value 1")))
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "bottle_a": ((8.0, 8.0, 0.9), (0, 0, 0, 1))})
    inv = {"task": "l6_lab4_plga_np_size", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}, "bottle_1": {"type": "labware.other"}}}
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())
    assert "loose body, 0.58 kg" in out["bench_pad:P2"]["form"] and VR.STATE["racks"]["bench_pad:P2"]["loose"]
    assert "stands loose on the surface" in VR.facts("bench_pad:P2") and "fixed" not in VR.facts("bench_pad:P2")
    assert inner.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w[2] == pytest.approx(0.905)
    out2 = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())    # the next open: the rack is made again on the SAME surface point
    assert out2["bench_pad:P2"]["floor_z"] == pytest.approx(0.905) and inner.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w[2] == pytest.approx(0.905)
    assert [m[2][2] for m in made if "bench_pad_P2" in m[0]] == [pytest.approx(0.90), pytest.approx(0.90)]
    assert VR.pose_now("hood_pad:P9") is None


def test_a_room_variant_names_its_own_rack_and_the_golds_line_for_it(monkeypatch):
    """PLGA, variant rack20 (12-23 20:58: a place of its own for a vial whose pad other vessels use): the vial's last set-down goes from the
    tubes' pad to its own, the rack stands there; the tubes' three set-downs in the loop above go to their own racks."""
    import json
    from pathlib import Path

    from rua.host2.room import gold as G

    inv = json.loads((Path(VR.__file__).parent / "inventories" / "l6_lab4_plga_np_size.rack20.json").read_text())
    base = json.loads((Path(VR.__file__).parent / "inventories" / "l6_lab4_plga_np_size.json").read_text())
    assert inv["vial_racks20"] == {"storage_pad:P5": {"item": "hs_vial_20ml_1", "kind": A, "hole": [3, 3]}} and inv["items"]["hs_vial_20ml_1"]["type"] == VR.VIAL
    assert [u[0] for u in inv["uses"] if u[1] == "storage_pad:P5"] == ["hs_vial_20ml_1"]                           # nothing else ever stands there
    assert ["hs_vial_20ml_1", "storage_pad:P6", "pads_storage"] not in inv["uses"] and len(inv["uses"]) == len(base["uses"]) - 1
    for k in base:                                                                                                    # the room itself is the base room
        if k not in ("uses", "notes", "gold_changes"):
            assert inv[k] == base[k], k
    gold = ("for t in $T2 $T4 $T1; do\n  r robot uncap $t\n  r robot pick $t\n  r robot pour --to $WORG --all\n  r robot place storage_pad:P6\n  r robot recap $t\n"
            "  r robot pick $t\ndone\nr robot pick $OV\nr robot goto storage\nr robot pour --to $WORG --all\nr robot place storage_pad:P6\nr robot recap $OV\nr robot goto prep")
    new = G.changed(gold, inv["gold_changes"]).split("\n")
    assert [i for i, (a, b) in enumerate(zip(gold.split("\n"), new)) if a != b] == [4, 11] and new[11] == "r robot place storage_pad:P5"
    assert "tube_15ml_2) echo P2;; tube_15ml_4) echo P3;; tube_15ml_1) echo P4;;" in new[4]      # each tube in the rack it came from
    new = G.changed(gold, base["gold_changes"]).split("\n")                                        # the room itself: the tubes' line alone, the vial stays at P6
    assert [i for i, (a, b) in enumerate(zip(gold.split("\n"), new)) if a != b] == [4] and new[11] == "r robot place storage_pad:P6"
    monkeypatch.setenv(VR.ENV, "1")
    made = []
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: made.append(path) or 17)
    inner = _Inner({"vial_a": ((5.245, 0.365, 0.902), (0, 0, 0, 1)), "bottle_a": ((8.0, 8.0, 0.9), (0, 0, 0, 1))})
    monkeypatch.setattr(inner.scene, "target", lambda loc, cid, _s=inner.scene: _s.t.setdefault((loc["key"], cid), _T(loc["key"], (5.245, 0.365, 0.90) if loc["key"].endswith("P5") else (1.0, 5.0, 0.90))))
    out = VR.install(inner, {"task": inv["task"], "items": inv["items"], "vial_racks20": inv["vial_racks20"]}, lambda _i, key: {"key": key}, stage=object())
    assert set(out) == {"bench_pad:P2", "prep_pad:P1", "storage_pad:P5"} and len(made) == 3 and out["storage_pad:P5"]["floor_z"] == pytest.approx(0.905)
    out0 = VR.install(_Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1))}), {"task": inv["task"], "items": inv["items"]}, lambda _i, key: {"key": key}, stage=object())
    assert set(out0) == {"bench_pad:P2", "prep_pad:P1"}                                                              # the base room: no rack at the storage pad


def test_the_campaigns_variant_puts_the_product_vial_into_the_reference_vials_rack(monkeypatch):
    """campaign, variant hood_bench_rack20: the product vial (hs_vial_20ml_3) is filled at bench_pad:P3, which the reference vial has left; both vials'
    points of rest there are the hole's floor"""
    import json
    from pathlib import Path

    from rua.host2.room import gold as G

    inv = json.loads((Path(VR.__file__).parent / "inventories" / "l6_lab1_acetanilide_campaign.hood_bench_rack20.json").read_text())
    base = json.loads((Path(VR.__file__).parent / "inventories" / "l6_lab1_acetanilide_campaign.hood_bench.json").read_text())
    for k in base:
        if k not in ("uses", "notes", "gold_changes"):
            assert inv[k] == base[k], k
    assert inv["gold_changes"][:-1] == base["gold_changes"] and [u for u in inv["uses"] if u not in base["uses"]] == [["hs_vial_20ml_3", "bench_pad:P3", "pads_bench"]]
    gold = ("M3=$(wg)\nr run mt_xpr204e door open\nr robot pick $PV\nr robot place bench_pad:P1\nr robot uncap $PV\nr robot goto analysis\nr robot pick $WG\nr robot goto bench\n"
            "r robot place bench_pad:P5\nr robot scrape --from $WG --to $PV\nr robot recap $PV\nr robot pick $PV\nr robot pick beaker_100ml_1\nr robot place bench_pad:P1")
    new = G.changed(gold, inv["gold_changes"][-1:]).split("\n")
    assert [i for i, (a, b) in enumerate(zip(gold.split("\n"), new)) if a != b] == [3] and new[3] == "r robot place bench_pad:P3" and new[-1] == "r robot place bench_pad:P1"
    monkeypatch.setenv(VR.ENV, "1")
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: 17)
    inner = _Inner({"v2": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "v3": ((1.61, 14.63, 0.9), (0, 0, 0, 1))})
    inner.scene.containers = {"hs_vial_20ml_2": "v2", "hs_vial_20ml_3": "v3"}
    monkeypatch.setattr(inner.scene, "target", lambda loc, cid, _s=inner.scene: _s.t.setdefault((loc["key"], cid), _T(loc["key"], (1.605, 14.6323, 0.90))))
    out = VR.install(inner, {"task": inv["task"], "items": inv["items"], "vial_racks20": inv["vial_racks20"]}, lambda _i, key: {"key": key}, stage=object())
    assert out["bench_pad:P3"]["also"] == ["hs_vial_20ml_3"] and "IN_THE_WAY" not in out["bench_pad:P3"]               # the second vial is not "in the way" of its own rack
    assert inner.scene.t[("bench_pad:P3", "hs_vial_20ml_2")].rest_w[2] == pytest.approx(0.905) and inner.scene.t[("bench_pad:P3", "hs_vial_20ml_3")].rest_w[2] == pytest.approx(0.905)
    VR.install(inner, {"task": inv["task"], "items": inv["items"], "vial_racks20": inv["vial_racks20"]}, lambda _i, key: {"key": key}, stage=object())    # the next open: not twice
    assert inner.scene.t[("bench_pad:P3", "hs_vial_20ml_3")].rest_w[2] == pytest.approx(0.905)


def test_every_open_begins_without_the_racks_of_the_open_before(monkeypatch):
    """a lab's simulator opens its two tasks one after the other: the ester's rack must not stand in the campaign's hood, and a loose rack that a hand
    has pushed is made again in its place"""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    monkeypatch.setenv(VR.ENV, "1")
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "bottle_a": ((8.0, 8.0, 0.9), (0, 0, 0, 1))})
    inv = {"task": "l6_lab4_plga_np_size", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}}}
    racks = lambda: sorted(str(c.GetPath()) for c in stage.GetPrimAtPath(VR.ROOT).GetChildren() if not c.GetName().startswith("mat_"))
    VR.install(inner, inv, lambda _i, key: {"key": key}, stage=stage)
    g = VR.STATE["gen"]
    assert racks() == [f"{VR.ROOT}/bench_pad_P2_{g}", f"{VR.ROOT}/prep_pad_P1_{g}"]
    VR.install(inner, inv, lambda _i, key: {"key": key}, stage=stage)                                                 # the same task again: two racks, not four,
    assert racks() == [f"{VR.ROOT}/bench_pad_P2_{g + 1}", f"{VR.ROOT}/prep_pad_P1_{g + 1}"]                           # at paths of their own (never the same path again)
    assert len([q for q in stage.Traverse() if q.HasAPI(UsdPhysics.RigidBodyAPI)]) == 2
    assert VR.install(inner, {"task": "l6_lab4_sensitiser_qc_photoox", "items": {}}, lambda _i, key: {"key": key}, stage=stage) == {"removed": 2} and racks() == []
    monkeypatch.setenv(VR.ENV, "2")                                                                                   # the fixed form: the same
    VR.install(inner, inv, lambda _i, key: {"key": key}, stage=stage)
    assert len(racks()) == 2 and not [q for q in stage.Traverse() if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    monkeypatch.setenv(VR.ENV, "0")
    assert VR.install(inner, inv, lambda _i, key: {"key": key}, stage=stage) == {}                                    # off: nothing is touched


def test_the_hole_is_the_nearest_one_whose_foot_the_rooms_things_leave_free(monkeypatch):
    """second hold, 21:27: at the ester's hood pad the IKA hotplate's housing stands 17 mm inside the foot of a rack with the vial in its middle hole.
    The physics is asked (a box query); the vial stays on the place's point, the rack lies one hole further from the hotplate; no free hole: no rack,
    and the place stays as it is (not raised)."""
    monkeypatch.setenv(VR.ENV, "1")
    made, asked = [], []
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: made.append((path, tuple(hole))) or 17)
    wall_x = 1.0 + 0.080 - 0.017                                                                                    # a housing whose face is 17 mm inside the middle hole's foot

    def in_foot(kind, base, yaw, hole, skip=()):
        asked.append((tuple(hole), tuple(skip)))
        return ["ika_plate/housing"] if max(q[0] for q in VR.foot(kind, base, yaw, hole)) > wall_x else []

    monkeypatch.setattr(VR, "in_foot", in_foot)
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1)), "bottle_a": ((8.0, 8.0, 0.9), (0, 0, 0, 1))})
    inv = {"task": "l6_lab4_plga_np_size", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}}}
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())["bench_pad:P2"]                         # its point is (1.0, 5.0)
    assert out["hole_wanted"] == [3, 3] and out["hole"] != [3, 3] and out["in_the_foot_there"] == ["ika_plate/housing"] and asked[0] == ((3, 3), ("vial_a",))
    r = VR.STATE["racks"]["bench_pad:P2"]
    assert r["base"][:2] == (1.0, 5.0) and abs(r["hole"][0] - 3) + abs(r["hole"][1] - 3) == 1                       # the vial on its point, the rack one hole away
    assert max(q[0] for q in VR.foot(A, r["base"], r["yaw"], r["hole"])) == pytest.approx(1.0 + 0.080 - 0.032)        # 15 mm clear of the housing now
    assert inner.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w[2] == pytest.approx(0.905)
    monkeypatch.setattr(VR, "in_foot", lambda *a, **k: ["a wall"])                                                    # nowhere free: no rack, the place not raised
    inner2 = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1))})
    n = len(made)
    out2 = VR.install(inner2, inv, lambda _i, key: {"key": key}, stage=object())
    assert "no_rack" in out2["bench_pad:P2"] and len(made) == n and "bench_pad:P2" not in VR.STATE["racks"]
    assert inner2.scene.t[("bench_pad:P2", "hs_vial_20ml_1")].rest_w[2] == pytest.approx(0.90)
    monkeypatch.undo()
    assert VR.in_foot(A, (1.0, 5.0, 0.9), 0.0, (3, 3)) is None and VR.free_hole(A, (1.0, 5.0, 0.9), 0.0, (3, 3)) == ((3, 3), None)   # no simulator: the wanted hole, said as not asked


def test_where_the_square_rack_finds_no_room_the_librarys_narrow_one_is_tried(monkeypatch):
    """the ester's hood pad: 143 to 175 mm between the shut sash and the hotplate.  The acrylic rack (160 mm) has no free hole; the library's MN 702503
    (91 mm deep along the bench front) has some.  The place's point of rest follows the floor of the rack that is there at this open, and goes back
    to the room's own when none is."""
    monkeypatch.setenv(VR.ENV, "1")
    made = []
    monkeypatch.setattr(VR, "author_loose", lambda stage, path, kind, point, yaw, hole: made.append((kind, tuple(hole))) or 1)
    lo_x, hi_x = 1.0 - 0.070, 1.0 + 0.063                                                                           # the sash's plane and the hotplate's face round a point at x 1.0
    room = {"free": lambda kind, f: min(q[0] for q in f) > lo_x and max(q[0] for q in f) < hi_x}
    monkeypatch.setattr(VR, "in_foot", lambda kind, base, yaw, hole, skip=(): [] if room["free"](kind, VR.foot(kind, base, yaw, hole)) else ["sash or hotplate"])
    monkeypatch.setattr(VR, "heading", lambda inner, t: (-math.pi / 2.0, "station"))                                 # the rack's long side along the bench front (world y)
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1))})
    inv = {"task": "l6_lab1_gc_monitored_ester", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}}, "vial_racks20": HOOD}
    monkeypatch.setattr(inner.scene, "target", lambda loc, cid, _s=inner.scene: _s.t.setdefault((loc["key"], cid), _T(loc["key"], (1.0, 5.0, 0.90))))
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())["hood_pad:P1"]
    assert out["kind"] == "mn_rack_36" and out["kind_wanted"] == A and out["in_its_foot"] == ["sash or hotplate"] and made[-1][0] == "mn_rack_36"
    t = inner.scene.t[("hood_pad:P1", "hs_vial_20ml_1")]
    assert t.rest_w[2] == pytest.approx(0.902) and out["floor_z"] == pytest.approx(0.902)                             # the narrow rack's 2 mm floor
    f = VR.foot("mn_rack_36", VR.STATE["racks"]["hood_pad:P1"]["base"], -math.pi / 2.0, VR.STATE["racks"]["hood_pad:P1"]["hole"])
    assert lo_x < min(q[0] for q in f) and max(q[0] for q in f) < hi_x and max(q[0] for q in f) - min(q[0] for q in f) == pytest.approx(0.091)
    room["free"] = lambda kind, f: True                                                                               # the next open: the square rack has room (5 mm floor)
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())["hood_pad:P1"]
    assert out["kind"] == A and "kind_wanted" not in out and t.rest_w[2] == pytest.approx(0.905) and VR.STATE["racks"]["hood_pad:P1"]["base"][2] == pytest.approx(0.90)
    room["free"] = lambda kind, f: False                                                                              # the next: none: the place as the room made it
    out = VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())["hood_pad:P1"]
    assert [x["kind"] for x in out["tried"]] == [A, "mn_rack_36"] and t.rest_w[2] == pytest.approx(0.90) and not t._rua_rest
    room["free"] = lambda kind, f: kind == A                                                                          # and again one: raised once
    VR.install(inner, inv, lambda _i, key: {"key": key}, stage=object())
    assert t.rest_w[2] == pytest.approx(0.905)


def test_the_narrow_racks_hole_is_the_makers_largest_vial_and_says_so():
    """MN 702503: the maker publishes the largest vial (23.1 mm), not the hole.  The value is the library's; the label says what it is; our vial fits with 0.17 mm a side."""
    k = VR.KINDS["mn_rack_36"]
    assert k["hole"] == pytest.approx(0.0231) and k["hole_evidence"].startswith("lower bound") and "not published" in k["hole_evidence"]
    assert (k["hole"] - 2 * 0.01138) / 2.0 == pytest.approx(0.00017, abs=2e-5)
    assert "estimate" in VR.__doc__.lower() and tuple(VR.KINDS[A]["friction"]) == (0.40, 0.35)                                       # the acrylic rack's friction stays a marked estimate


def test_the_fixed_form_takes_the_narrow_rack_too_where_the_square_one_finds_no_room(monkeypatch):
    """value 2 (the form to train with, a loose rack is not among the bodies the lab saves and puts back): the same choice of rack and hole, the boxes fixed on the surface, no loose body"""
    monkeypatch.setenv(VR.ENV, "2")
    fixed, loose = [], []
    monkeypatch.setattr(VR, "author", lambda stage, path, bx, kind: fixed.append((kind, len(bx))) or 1)
    monkeypatch.setattr(VR, "author_loose", lambda *a, **k: loose.append(a) or 1)
    monkeypatch.setattr(VR, "in_foot", lambda kind, base, yaw, hole, skip=(): ["hotplate"] if kind == A else [])
    monkeypatch.setattr(VR, "heading", lambda inner, t: (-math.pi / 2.0, "station"))
    inner = _Inner({"vial_a": ((9.0, 9.0, 0.9), (0, 0, 0, 1))})
    out = VR.install(inner, {"task": "l6_lab1_gc_monitored_ester", "items": {"hs_vial_20ml_1": {"type": VR.VIAL}}, "vial_racks20": HOOD}, lambda _i, key: {"key": key}, stage=object())["hood_pad:P1"]
    assert VR.on() and not VR.loose() and fixed == [("mn_rack_36", 22)] and not loose
    assert out["kind"] == "mn_rack_36" and out["form"] == "fixed on the surface" and VR.STATE["racks"]["hood_pad:P1"]["loose"] is False


def test_the_esters_hood_pad_has_no_rack_any_more_and_calcination_takes_the_acrylic_one_only(monkeypatch):
    """12-25: the narrow rack round the ester's hood_pad:P1 walled in the 2 mL vials of hood_pad:P2; an earlier check: the alumina bottle leaned 18 deg in the narrow rack"""
    assert "l6_lab1_gc_monitored_ester" not in VR.PLACES
    w = VR.PLACES["l6_lab3_calcination"]["characterization_pad:P1"]
    assert w["kind"] == A and w["else"] == [] and w["item"] == "bet_ref_alumina"


def test_the_setting_reaches_only_the_tasks_named(monkeypatch):
    monkeypatch.setenv(VR.ENV, "2")
    assert VR.on() and not VR.loose()
    assert VR.places("l6_lab3_calcination") == VR.PLACES["l6_lab3_calcination"] and VR.places("l6_lab4_plga_np_size") == VR.PLACES["l6_lab4_plga_np_size"]
    monkeypatch.setenv(VR.ENV, "2@l6_lab3_calcination")
    assert VR.on() and not VR.loose()
    assert VR.places("l6_lab3_calcination") == VR.PLACES["l6_lab3_calcination"] and VR.places("l6_lab4_plga_np_size") == {} and VR.places("l6_lab1_acetanilide_campaign") == {}
    monkeypatch.setattr(VR, "clear", lambda stage: 0)
    assert VR.install(None, {"task": "l6_lab4_plga_np_size", "items": {}}, None, stage=object()) == {}          # a task not named: no rack, though PLACES has its places
    monkeypatch.setenv(VR.ENV, "1@l6_lab3_calcination, l6_lab4_plga_np_size")
    assert VR.on() and VR.loose() and VR.places("l6_lab4_plga_np_size") == VR.PLACES["l6_lab4_plga_np_size"]
    monkeypatch.setenv(VR.ENV, "0@l6_lab3_calcination")
    assert not VR.on()
