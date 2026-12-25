"""HOST2_BALANCE_TOP_FRAME (rua/host2/balance_frame.py): the XPR balance's upper side rails ride with their side doors, as the maker's top frames do."""
from rua import where as WH
import os

import numpy as np
import pytest

from rua.host2 import balance_frame as BF

BUILD = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_articulated/mt_xpr204e")
USD, URDF = os.path.join(BUILD, "model/model.usda"), os.path.join(BUILD, "controls/model.urdf")
RAIL_L = ((-0.090, -0.06225, 0.319), (-0.078, 0.10325, 0.325))               # the left rail in the asset's frame, as shipped
gone = pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")


def description():
    """(joints, links) as the build parses its own description (st_geom._urdf), boxes only."""
    import xml.etree.ElementTree as ET

    f = lambda s: tuple(float(v) for v in (s or "0 0 0").split())  # noqa: E731
    r, joints, links = ET.parse(URDF).getroot(), {}, {}
    for j in r.findall("joint"):
        o = j.find("origin")
        joints[j.find("child").get("link")] = {"name": j.get("name"), "parent": j.find("parent").get("link"), "origin": (f(o.get("xyz")), f(o.get("rpy")))}
    for ln in r.findall("link"):
        links[ln.get("name")] = [(f(c.find("origin").get("xyz")), f(c.find("origin").get("rpy")), f(c.find("geometry")[0].get("size")))
                                 for c in ln.findall("collision") if c.find("geometry")[0].tag == "box"]
    return joints, links


def boxes(joints, links, link, slid=0.0):
    """A link's rows as (lo, hi) in the asset's frame, the link slid back by `slid` m."""
    o = np.array(joints[link]["origin"][0]) + np.array([0.0, slid, 0.0])
    return [(o + np.array(x) - 0.5 * np.array(s), o + np.array(x) + 0.5 * np.array(s)) for x, _r, s in links[link]]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(BF.ENV, raising=False)
    assert not BF.on()
    monkeypatch.setenv(BF.ENV, "1")
    assert BF.on() and BF.RAILS == {"rail_top_left": "door_left", "rail_top_right": "door_right"}


@gone
def test_the_description_moves_the_two_rails_and_nothing_else():
    joints, links = description()
    was = {k: list(v) for k, v in links.items()}
    all_was = sorted((tuple(np.round(a, 6)), tuple(np.round(b, 6))) for k in ("draftshield_frame", "door_left", "door_right") for a, b in boxes(joints, was, k))
    assert BF.move_rows(joints, links) == 2 and BF.move_rows(joints, links) == 0                      # once
    assert len(links["draftshield_frame"]) == 5 and len(links["door_left"]) == 3 and len(links["door_right"]) == 3
    assert {k: v for k, v in links.items() if k not in ("draftshield_frame", "door_left", "door_right")} == {k: v for k, v in was.items() if k not in ("draftshield_frame", "door_left", "door_right")}
    now = sorted((tuple(np.round(a, 6)), tuple(np.round(b, 6))) for k in ("draftshield_frame", "door_left", "door_right") for a, b in boxes(joints, links, k))
    assert now == all_was                                                                              # shut: every box where it was
    assert max(b[2] for _a, b in boxes(joints, links, "draftshield_frame")) == pytest.approx(max(b[2] for _a, b in boxes(joints, was, "draftshield_frame")))      # the frame's top (the build's shield_access, xpr_top and xpr_ergoclip read it) stays: the front and rear bars
    lo, hi = boxes(joints, links, "door_left")[-1]
    assert lo == pytest.approx(RAIL_L[0], abs=1e-6) and hi == pytest.approx(RAIL_L[1], abs=1e-6)
    # the door slid back by its 0.150 m: nothing of the frame is left over the open side between the front bar and the rear bar, up to the roof's glass at 0.325
    side_rail_over_the_opening = [1 for a, b in boxes(joints, links, "door_left", 0.150) if b[2] > 0.319 and a[1] < 0.0875]
    assert not side_rail_over_the_opening
    assert [1 for a, b in boxes(joints, was, "draftshield_frame") if a[0] < -0.07 and b[2] > 0.319 and b[1] - a[1] > 0.1] == [1]          # as shipped it is there, door open or shut


def test_the_description_refuses_what_it_was_not_written_for():
    joints = {"draftshield_frame": {"parent": "base_link", "origin": ((0, 0.0205, 0.086), (0, 0, 0))}, "door_left": {"parent": "base_link", "origin": ((-0.082, 0.0225, 0.2055), (0, 0, 0))},
              "door_right": {"parent": "base_link", "origin": ((0.082, 0.0225, 0.2055), (0, 0, 0))}}
    one = {"draftshield_frame": [((-0.084, 0, 0.236), (0, 0, 0), (0.012, 0.1655, 0.006))], "door_left": [], "door_right": []}
    with pytest.raises(RuntimeError, match="1 top rails"):
        BF.move_rows(joints, one)
    assert BF.move_rows(joints, {"draftshield_frame": [((0, -0.07875, 0.236), (0, 0, 0), (0.18, 0.008, 0.006))], "door_left": [], "door_right": []}) == 0


@gone
def test_on_the_asset_itself():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_mt_xpr204e"
    r = UsdGeom.Xform.Define(st, root)
    r.GetPrim().GetReferences().AddReference(USD)
    r.AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(3.0, 2.0, 0.9)))
    base = st.GetPrimAtPath(root + "/Geometry/base_link")

    def colliders():
        """{path: (lo, hi)} of every active collision mesh, in the asset's frame."""
        xc, out = UsdGeom.XformCache(), {}
        w = xc.GetLocalToWorldTransform(base).GetInverse()
        for p in Usd.PrimRange(st.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                m = xc.GetLocalToWorldTransform(p) * w
                q = np.array([m.Transform(Gf.Vec3d(*[float(c) for c in v])) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
                out[str(p.GetPath())[len(root):]] = (q.min(0), q.max(0))
        return out
    was = colliders()
    got = BF.repair(st, root)
    assert got == {"rail_top_left": root + "/Geometry/base_link/door_left/host2_top_frame", "rail_top_right": root + "/Geometry/base_link/door_right/host2_top_frame"}
    assert BF.repair(st, root) == got                                                                  # twice: nothing more
    now = colliders()
    lost, new = sorted(set(was) - set(now)), sorted(set(now) - set(was))
    assert [p.rsplit("__", 1)[-1] for p in lost] == ["rail_top_left", "rail_top_right"] and new == ["/Geometry/base_link/door_left/host2_top_frame", "/Geometry/base_link/door_right/host2_top_frame"]
    for a, b in zip(lost, new):
        assert now[b][0] == pytest.approx(was[a][0], abs=1e-6) and now[b][1] == pytest.approx(was[a][1], abs=1e-6)       # shut: the same box at the same place
    assert now[new[0]][0] == pytest.approx(RAIL_L[0], abs=1e-5) and now[new[0]][1] == pytest.approx(RAIL_L[1], abs=1e-5)
    assert all(np.allclose(now[k][0], was[k][0]) and np.allclose(now[k][1], was[k][1]) for k in now if k in was)        # nothing else moved
    rail = st.GetPrimAtPath(got["rail_top_left"])
    assert UsdShade.MaterialBindingAPI(rail).GetDirectBinding().GetMaterial().GetPath().name == "XPR_aluminium" and rail.GetAttribute("physics:approximation").Get() == "convexHull"
    door = st.GetPrimAtPath(root + "/Geometry/base_link/door_left")
    assert door.GetAttribute("physics:mass").Get() == pytest.approx(0.42)                                                  # the door's written mass stays
    t = door.GetAttribute("xformOp:translate")
    t.Set(type(t.Get())(t.Get()[0], t.Get()[1] + 0.150, t.Get()[2]))                                   # the door slid back as its joint does (y of the asset)
    slid = colliders()
    assert slid[new[0]][0] == pytest.approx(np.array(RAIL_L[0]) + [0, 0.150, 0], abs=1e-5)             # the rail went with it
    glass = next(k for k in slid if k.endswith("door_left__glass"))
    assert slid[glass][0][1] == pytest.approx(was[glass][0][1] + 0.150, abs=1e-5)
    over_side = [k for k, (a, b) in slid.items() if a[0] < -0.07 and b[2] > 0.3195 and a[1] < 0.087 and b[1] > -0.050 and b[1] - a[1] > 0.02 and "door_top" not in k]
    assert over_side == []                                                                              # nothing fixed crosses the open side any more


@gone
def test_a_doors_grip_stays_its_handle(monkeypatch):
    """12-24 (seen by hand in lab 3: "door_left ... its grip at [.., 1.222]"): with the frame on the door the text's grip rule named the frame; rua/skills/_facts.py NO_GRIP keeps the handle."""
    from rua.isaac import index as IX

    IX._ops()                                                                                          # the build's modules without a simulator (as test_lid_holds_1222's planner)
    from matterix_tasks.chemlab_embodied import gestures as G
    from rua.skills import _facts as F

    joints, links = G._urdf(BF.IID)
    keep = {k: list(links[k]) for k in ("draftshield_frame", "door_left", "door_right")}
    monkeypatch.setattr(F, "NO_GRIP", [])
    monkeypatch.setattr(BF, "NOT_GRIPS", [])
    cut = lambda g: (g["link"], tuple(g["xyz"]), tuple(g["size"]), g.get("proud"), g.get("gap"))      # noqa: E731
    try:
        was = {j: cut(F.grip_part(BF.IID, j)) for j in ("door_left_joint", "door_right_joint", "door_top_joint")}
        assert was["door_left_joint"][2] == (0.008, 0.012, 0.046)                                      # the handle
        assert BF.describe() == 2 and len(F.NO_GRIP) == 2 and BF.describe() == 0 and len(F.NO_GRIP) == 2
        assert {j: cut(F.grip_part(BF.IID, j)) for j in was} == was                                    # as shipped, proud and gap too
        F.NO_GRIP.clear()
        assert F.grip_part(BF.IID, "door_left_joint")["size"] == (0.012, 0.1655, 0.006)                # without the hook: the frame
    finally:
        links.update(keep)
