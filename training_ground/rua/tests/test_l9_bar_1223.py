"""the muffle furnace's flap with the maker's slim bar (rua/host2/l9_bar.py, HOST2_L9_BAR); numbers and a stage of pxr's, no simulator."""
from rua import where as WH
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rua.host2 import l9_bar as LB

DATA = f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_articulated/nabertherm_l9"
URDF = DATA + "/controls/model.urdf"
USD = DATA + "/model_6/model.usda"
pytestmark = pytest.mark.skipif(not os.path.exists(URDF), reason="asset library not on this machine")


def rows():
    """The door's rows as the build's parser makes them (st_geom._urdf): (xyz, rpy, size), a cylinder as (2r, 2r, length)."""
    out = []
    for c in next(l for l in ET.parse(URDF).getroot().findall("link") if l.get("name") == "door").findall("collision"):
        o, g = c.find("origin"), c.find("geometry")[0]
        xyz, rpy = (tuple(float(v) for v in (o.get(k) or "0 0 0").split()) for k in ("xyz", "rpy"))
        if g.tag == "box":
            out.append((xyz, rpy, tuple(float(v) for v in g.get("size").split())))
        else:
            r, ln = float(g.get("radius")), float(g.get("length"))
            out.append((xyz, rpy, (2 * r, 2 * r, ln)))
    return out


def test_default_off(monkeypatch):
    monkeypatch.delenv(LB.ENV, raising=False)
    assert not LB.on()
    monkeypatch.setenv(LB.ENV, "1")
    assert LB.on()
    monkeypatch.setenv(LB.ENV, "0")
    assert not LB.on()


def test_the_asset_as_shipped_has_the_32_mm_bar_11_mm_off_the_leaf():
    R = rows()
    assert abs(LB.room_behind(R) - LB.ROOM_WAS_M) < 5e-4
    for n, (was, _new) in LB.PARTS.items():
        hit = [r for r in R if LB.which(r[0]) == n]
        assert len(hit) == 1 and hit[0][2] == pytest.approx((2 * was[1], 2 * was[1], was[2])), n
    assert sum(LB.which(r[0]) is None for r in R) == len(R) - 3 == 6          # the leaf's four boxes and the two hinge pins


def test_here_the_bar_is_12_mm_thick_190_mm_long_and_22_mm_are_free_behind_it():
    r0 = rows()
    r1, n = LB.moved_rows(r0)
    assert n == 3 and abs(LB.room_behind(r1) - LB.ROOM_M) < 5e-4 and LB.ROOM_M == 0.022
    same = [a == b for a, b in zip(r0, r1)]
    assert same.count(False) == 3 and all(same[i] for i, r in enumerate(r0) if LB.which(r[0]) is None)      # the leaf, its flange and the hinge pins stay
    bar = next(r for r in r1 if LB.which(r[0], new=True) == "bar")
    assert bar[2] == pytest.approx((0.012, 0.012, 0.190)) and bar[0][0] == 0.0
    assert bar[0][2] == pytest.approx(0.26)                                    # 260 mm from the hinge line, as shipped
    assert LB.FACE_Y - (bar[0][1] - 0.006) == pytest.approx(0.034)             # its front 34 mm out of the leaf: less than the shipped bar's 43
    old = next(r for r in r0 if LB.which(r[0]) == "bar")
    assert bar[0][1] - 0.006 > old[0][1] - old[2][0] / 2 and bar[2][2] < old[2][2]      # nothing of it reaches further out or further along than before
    for side in ("post_l", "post_r"):
        (xyz, rpy, size), (xyz0, _r, size0) = next(r for r in r1 if LB.which(r[0], new=True) == side), next(r for r in r0 if LB.which(r[0]) == side)
        assert abs(abs(rpy[0]) - math.pi / 2) < 0.01 and rpy == _r
        assert xyz[1] + size[2] / 2 == pytest.approx(xyz0[1] + size0[2] / 2) == pytest.approx(0.004)      # a post still starts inside the leaf
        assert xyz[1] - size[2] / 2 == pytest.approx(bar[0][1])                                         # and ends on the tube's axis
        assert abs(xyz[0]) == pytest.approx(0.190 / 2 - 0.015) and xyz[2] == pytest.approx(0.26) and size[0] == pytest.approx(0.012)


def test_a_finger_of_this_body_goes_behind_it_and_did_not_before():
    import json
    from pathlib import Path
    T = json.load(open(Path(__file__).resolve().parents[1] / "bodies/unitree_g1d_dex3/finger_ends.json"))
    thick = max(float(np.ptp(np.array(v), axis=0).min()) for k, v in T.items() if not k.startswith("_")) / 1e3      # a last link through its pad: 17.7 mm
    assert thick == pytest.approx(0.0177, abs=2e-4) and LB.ROOM_WAS_M < thick < LB.ROOM_M


def test_twice_is_once():
    r1, _ = LB.moved_rows(rows())
    r2, n = LB.moved_rows(r1)
    assert n == 0 and r2 == r1


def test_the_drawn_points_go_with_the_cylinders():
    for n in LB.PARTS:
        a, b = LB.affine(n)
        (l0, h0), (l1, h1) = LB.box(n, False), LB.box(n, True)
        assert np.allclose(a * l0 + b, l1) and np.allclose(a * h0 + b, h1)
        ax = LB.PARTS[n][0][3]
        cross = [i for i in range(3) if i != ax]
        assert a[cross[0]] == pytest.approx(a[cross[1]])                        # round stays round


def test_the_joint_and_the_rest_of_the_furnace_are_not_in_it():
    j = next(j for j in ET.parse(URDF).getroot().findall("joint") if j.find("child").get("link") == "door")
    assert j.find("origin").get("xyz") == "0 -0.2075 0.235" and j.find("axis").get("xyz") == "1 0 0" and float(j.find("limit").get("upper")) == pytest.approx(math.pi / 2)
    src = open(LB.__file__).read()
    assert "door_joint" not in src and "hearth" not in src and "GetPhysics" not in src and "MassAPI" not in src


@pytest.mark.skipif(not os.path.exists(USD), reason="the furnace's stage is not on this machine")
def test_on_the_stage_picture_and_collision_are_the_same_shape():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    st = Usd.Stage.Open(USD)
    st.SetEditTarget(st.GetSessionLayer())                                      # nothing is written to the library's file
    root = str(st.GetDefaultPrim().GetPath())
    frame = st.GetPrimAtPath(root + "/Geometry/base_link/door")

    def shapes():
        xc = UsdGeom.XformCache()
        F = xc.GetLocalToWorldTransform(frame).GetInverse()
        cols, meshes = {}, {}
        for p in Usd.PrimRange(st.GetPrimAtPath(root)):
            M = (xc.GetLocalToWorldTransform(p) * F) if p.IsA(UsdGeom.Gprim) else None
            if p.IsA(UsdGeom.Cylinder) and p.GetName().startswith("door__collision_"):
                g = UsdGeom.Cylinder(p)
                r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())
                e = np.abs(np.array([list(M.TransformDir(Gf.Vec3d(*v))) for v in ((r, 0, 0), (0, r, 0), (0, 0, h / 2))])).max(0)
                c = np.array(M.ExtractTranslation())
                cols[p.GetName()] = (c - e, c + e)
            elif p.IsA(UsdGeom.Cube) and p.GetName().startswith("door__collision_"):
                cols[p.GetName()] = tuple(np.array(v) for v in zip(*[sorted((M.Transform(Gf.Vec3d(-0.5, -0.5, -0.5))[i], M.Transform(Gf.Vec3d(0.5, 0.5, 0.5))[i])) for i in range(3)]))
            elif p.IsA(UsdGeom.Mesh) and str(p.GetPath()).startswith(str(frame.GetPath())):
                P = np.array([list(M.Transform(Gf.Vec3d(*[float(c) for c in q]))) for q in UsdGeom.Mesh(p).GetPointsAttr().Get()])
                meshes[p.GetName()] = (P.min(0), P.max(0), len(P))
        return cols, meshes

    c0, m0 = shapes()
    out = LB.repair(st, root)
    assert out == {"shapes": 3, "meshes": 3, "points": 144}
    c1, m1 = shapes()
    assert set(c0) == set(c1) and set(m0) == set(m1) and len(c0) == 9
    changed = [n for n in c0 if not (np.allclose(c0[n][0], c1[n][0], atol=1e-6) and np.allclose(c0[n][1], c1[n][1], atol=1e-6))]
    assert len(changed) == 3
    for n in changed:                                                           # each new collision cylinder is one of the three, exactly
        w = LB.which((c1[n][0] + c1[n][1]) / 2, new=True)
        lo, hi = LB.box(w)
        assert np.allclose(c1[n][0], lo, atol=1e-6) and np.allclose(c1[n][1], hi, atol=1e-6), n
    drawn = [n for n in m0 if not (np.allclose(m0[n][0], m1[n][0], atol=1e-6) and np.allclose(m0[n][1], m1[n][1], atol=1e-6))]
    assert len(drawn) == 3 and all("door_handle" in n for n in drawn)
    for n in drawn:                                                             # and each drawn part fills the same box as its collision cylinder, point for point as many as before
        w = LB.which((m1[n][0] + m1[n][1]) / 2, new=True)
        lo, hi = LB.box(w)
        assert np.allclose(m1[n][0], lo, atol=2e-5) and np.allclose(m1[n][1], hi, atol=2e-5) and m1[n][2] == m0[n][2], n
    assert {LB.which((m1[n][0] + m1[n][1]) / 2, new=True) for n in drawn} == set(LB.PARTS)
    back = min(c1[n][1][1] for n in changed if LB.which((c1[n][0] + c1[n][1]) / 2, new=True) == "bar")
    assert LB.FACE_Y - back == pytest.approx(LB.ROOM_M, abs=1e-6)
    assert LB.repair(st, root) == {"shapes": 0, "meshes": 0, "points": 0, "already": True}
    c2, m2 = shapes()
    assert all(np.allclose(c1[n][0], c2[n][0]) and np.allclose(c1[n][1], c2[n][1]) for n in c1) and all(np.allclose(m1[n][0], m2[n][0]) for n in m1)
    assert not st.GetRootLayer().dirty


def test_the_start_script_carries_the_switch_with_0_and_the_scene_takes_the_part_only_when_on():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    up = (root / "rl_lab/host_up.sh").read_text()
    assert up.count(" HOST2_L9_BAR=${HOST2_L9_BAR:-0}") == 1 and "# HOST2_L9_BAR=1 (" in up
    sc = (root / "host2/scene.py").read_text()
    assert sc.count('[("host2_l9_bar", _LB9.BarPart)] if _LB9.on() else []') == 1 and "from rua.host2 import l9_bar as _LB9" in sc
