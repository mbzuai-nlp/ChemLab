"""HOST2_BALANCE_PAN (rua/host2/balance_pan.py): the XPR balance's pan laid on the chamber's floor, as the maker's lies low.  Prepared only, default 0."""
from rua import where as WH
import json
import os

import numpy as np
import pytest

from rua.host2 import balance_pan as BP

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_articulated")
USD, URDF, SLOTS = os.path.join(DATA, "mt_xpr204e/model/model.usda"), os.path.join(DATA, "mt_xpr204e/controls/model.urdf"), os.path.join(DATA, "slots_index.json")
gone = pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")


def description():
    """(joints, links) as the build parses its own description (st_geom._urdf)."""
    import xml.etree.ElementTree as ET

    f = lambda s: tuple(float(v) for v in (s or "0 0 0").split())  # noqa: E731
    r, joints, links = ET.parse(URDF).getroot(), {}, {}
    for j in r.findall("joint"):
        o = j.find("origin")
        joints[j.find("child").get("link")] = {"name": j.get("name"), "parent": j.find("parent").get("link"), "origin": (f(o.get("xyz")), f(o.get("rpy")))}
    for ln in r.findall("link"):
        rows = []
        for c in ln.findall("collision"):
            g = c.find("geometry")[0]
            size = f(g.get("size")) if g.tag == "box" else (2 * float(g.get("radius")), 2 * float(g.get("radius")), float(g.get("length")))
            rows.append((f(c.find("origin").get("xyz")), f(c.find("origin").get("rpy")), size))
        links[ln.get("name")] = rows
    return joints, links


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(BP.ENV, raising=False)
    assert not BP.on()
    monkeypatch.setenv(BP.ENV, "1")
    assert BP.on() and BP.OVER_FLOOR_M == 0.004


@gone
def test_the_description_lays_the_pan_on_the_floor_and_takes_the_post_out():
    joints, links = description()
    was = {k: (joints[k]["origin"], list(links[k])) for k in links if k in joints}
    assert BP._top(joints, links, "pan") == pytest.approx(0.112) and BP._top(joints, links, "chamber_floor") == pytest.approx(0.090)
    assert BP.lower_rows(joints, links) == pytest.approx(0.018) and BP.lower_rows(joints, links) == 0.0            # once
    assert BP._top(joints, links, "pan") == pytest.approx(0.094) and links["pan_support"] == []
    assert joints["pan"]["origin"][0][:2] == was["pan"][0][0][:2] and links["pan"] == was["pan"][1]               # the same disc at the same place, lower
    assert joints["pan"]["origin"][0][2] - 0.5 * links["pan"][0][2][2] == pytest.approx(0.090)                     # on the floor: no gap under its edge
    assert all((joints[k]["origin"], links[k]) == was[k] for k in was if k not in ("pan", "pan_support"))         # nothing else
    roof = joints["door_top"]["origin"][0][2] + min(x[2] - 0.5 * s[2] for x, _r, s in links["door_top"])
    assert roof - 0.094 == pytest.approx(0.231, abs=5e-4) and roof - 0.112 == pytest.approx(0.213, abs=5e-4)      # over the pan: 213 mm as shipped, 231 with it (the maker: 235)


def test_the_description_refuses_what_it_was_not_written_for():
    joints = {k: {"origin": ((0.0, 0.0, z), (0.0, 0.0, 0.0))} for k, z in (("pan", 0.080), ("chamber_floor", 0.088), ("pan_support", 0.099))}
    links = {"pan": [((0, 0, 0), (0, 0, 0), (0.09, 0.09, 0.004))], "chamber_floor": [((0, 0, 0), (0, 0, 0), (0.17, 0.204, 0.004))], "pan_support": []}
    with pytest.raises(RuntimeError, match="under where it belongs"):
        BP.lower_rows(joints, links)
    links["pan"] = links["pan"] * 2
    with pytest.raises(RuntimeError, match="2 rows"):
        BP.lower_rows(joints, links)


@gone
def test_the_seat_goes_down_with_the_pan_once_and_only_this_seat():
    d = json.load(open(SLOTS))
    was = json.dumps({k: v for k, v in d.items() if k != BP.KEY}, sort_keys=True)
    row = d[BP.KEY]["slots"][0]
    assert row["name"] == "pan" and row["pos"][2] == pytest.approx(0.112) and len(d[BP.KEY]["slots"]) == 1
    assert BP.lower_slots((d, d), 0.094) == [(0, 0.112, 0.094)] and BP.lower_slots((d,), 0.094) == []
    assert row["pos"] == [0.0, 0.0183, 0.094] and row["pos_link"] == [0.0, 0.0183, 0.094] and row["radius_m"] == 0.045
    assert json.dumps({k: v for k, v in d.items() if k != BP.KEY}, sort_keys=True) == was


@gone
def test_on_the_asset_itself():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_mt_xpr204e"
    r = UsdGeom.Xform.Define(st, root)
    r.GetPrim().GetReferences().AddReference(USD)
    r.AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(3.0, 2.0, 0.9)))
    base = st.GetPrimAtPath(root + "/Geometry/base_link")

    def colliders():
        xc, out = UsdGeom.XformCache(), {}
        w = xc.GetLocalToWorldTransform(base).GetInverse()
        for p in Usd.PrimRange(st.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                m = xc.GetLocalToWorldTransform(p) * w
                q = np.array([m.Transform(Gf.Vec3d(*[float(c) for c in v])) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
                out[str(p.GetPath())[len(root):]] = (q.min(0), q.max(0))
        return out
    was = colliders()
    got = BP.repair(st, root)
    assert got["pan_top_m"] == pytest.approx(0.094, abs=1e-5) and got["down_m"] == pytest.approx(0.018, abs=1e-5)
    assert BP.repair(st, root)["down_m"] == 0.0                                                         # twice: nothing more
    now = colliders()
    assert sorted(set(was) - set(now)) == ["/Geometry/base_link/pan_support/pan_support"] and set(now) <= set(was)
    pan = "/Geometry/base_link/pan/pan"
    assert now[pan][0] == pytest.approx(was[pan][0] - [0, 0, 0.018], abs=1e-5) and now[pan][1] == pytest.approx(was[pan][1] - [0, 0, 0.018], abs=1e-5)
    floor = now["/Geometry/base_link/chamber_floor/chamber_floor"]
    assert now[pan][0][2] == pytest.approx(floor[1][2], abs=1e-5) and now[pan][1][2] == pytest.approx(0.094, abs=1e-5)       # on the floor, its top 4 mm over it
    assert all(np.allclose(now[k][0], was[k][0]) and np.allclose(now[k][1], was[k][1]) for k in now if k != pan)              # nothing else moved
