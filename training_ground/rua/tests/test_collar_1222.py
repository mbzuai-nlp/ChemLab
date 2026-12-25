"""the gas sorption analyser's threaded collars are bodies on joints and steps of the knob pack (rua/host2/collar.py)."""
from rua import where as WH
import math
import os

import pytest

from rua.host2 import collar as CL

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_articulated")
USD = f"{DATA}/{CL.IID}/model/model.usda"


class Ex:
    """The expander's part the collar uses: numbered specs."""

    def __init__(self):
        self.k = 0

    def _spec(self, cls, verb, args, **kw):
        self.k += 1
        return dict(kw, k=self.k, verb_class=cls, verb=verb, args=list(args))

    def verb(self, cls, **kw):
        return CL.with_collar(self, [self._spec("base", "base", ["x"]), self._spec(cls, cls, [], station="antonpaar_autosorb6100", **kw)])


def test_the_setting(monkeypatch):
    monkeypatch.delenv(CL.ENV, raising=False)
    assert not CL.on() and CL.on("1") and not CL.on("0")
    monkeypatch.setenv(CL.ENV, "1")
    assert CL.on() and not CL.on("0")


def test_ports_and_slots():
    assert CL.nut_of("antonpaar_autosorb6100:tube_1") == 0 and CL.nut_of("antonpaar_autosorb6100:tube_2") == 1
    assert CL.nut_of("characterization_pad:P2") is None and CL.nut_of(None) is None and CL.nut_of("antonpaar_autosorb6100:degas_1") is None
    assert all(abs(a[0] - b[0] - 0.024) < 1e-9 for a, b in zip(list(CL.NUTS.values())[1:], list(CL.NUTS.values())))     # the asset's port pitch


def test_the_description_gets_a_joint_per_collar():
    joints = {"analysis_nut_0": {"name": "analysis_nut_0_joint", "type": "fixed", "parent": "housing"}, "guard": {"name": "guard_joint"}}
    links = {f"analysis_nut_{n}": [((x, y, z), (0, 0, 0), (0.024, 0.024, 0.014))] for n, (x, y, z) in CL.NUTS.items()}
    assert CL.describe_into(joints, links) == 3
    j = joints["analysis_nut_1"]
    assert j["type"] == "revolute" and j["parent"] == "housing" and j["origin"][0] == CL.NUTS[1] and j["axis"] == (0.0, 0.0, -1.0)
    assert j["lower"] == 0.0 and abs(j["upper"] - 6 * math.pi) < 1e-4 and joints["guard"] == {"name": "guard_joint"}
    assert links["analysis_nut_2"] == [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.024, 0.024, 0.014))]
    assert CL.describe_into({}, {"housing": []}) == 0                                                                   # another asset: nothing


def test_unscrewed_before_a_pick_and_tight_after_a_place():
    ex = Ex()
    a = ex.verb("pick", item="autosorb_tube_1", from_place="antonpaar_autosorb6100:tube_1")
    assert [s["verb_class"] for s in a] == ["base", "knob", "pick"] and [s["k"] for s in a] == [1, 2, 3]
    g = a[1]["gesture"]
    assert g["kind"] == "knob" and g["joint"] == "analysis_nut_0_joint" and abs(g["target"] - 2 * math.pi) < 1e-3 and g["start"] == 0.0
    assert a[1]["instrument"] == CL.IID and a[1]["item"] == "analysis_nut_0" and a[1]["station"] == "antonpaar_autosorb6100"
    b = ex.verb("place", item="autosorb_tube_1", target="characterization_pad:P2")
    assert [s["verb_class"] for s in b] == ["base", "place"]                                                             # no port: as before
    c = ex.verb("pick", item="autosorb_tube_1", from_place="characterization_pad:P2")
    assert [s["verb_class"] for s in c] == ["base", "pick"]
    d = ex.verb("place", item="autosorb_tube_1", target="antonpaar_autosorb6100:tube_1")
    assert [s["verb_class"] for s in d] == ["base", "place", "knob"] and [s["k"] for s in d] == [8, 9, 10]
    assert d[2]["gesture"]["target"] == 0.0 and abs(d[2]["gesture"]["start"] - 2 * math.pi) < 1e-3
    e = ex.verb("place", item="autosorb_tube_2", target="antonpaar_autosorb6100:tube_2")                              # a collar that is tight already: no step
    assert [s["verb_class"] for s in e] == ["base", "place"]
    assert CL.with_collar(ex, []) == [] and ex.collars == {0: 0.0}


def test_the_step_is_one_of_the_knob_pack():
    from robot_harness.executors import rua as RX

    cls, g = RX.index_gesture(CL.gesture(1, CL.LOOSE_RAD))
    assert cls == "knob" and g["joint"] == "analysis_nut_1_joint" and g["part"] == "analysis_nut_1"
    assert RX.instruction_for({"verb_class": "knob", "verb": "instrument", "args": [CL.IID, "before"], "instrument": CL.IID, "gesture": g, "held": None, "plan": {}}) \
        == "Turn the analysis_nut_1 of antonpaar_autosorb6100 to 6.2832."


def test_the_expander_asks_only_with_the_setting(monkeypatch):
    from rua.host2.labtask import expand as EXP

    monkeypatch.delenv(CL.ENV, raising=False)
    assert EXP.Expander().collar is False and EXP.Expander(collar="1").collar is True and EXP.Expander(collar="0").collar is False
    monkeypatch.setenv(CL.ENV, "1")
    assert EXP.Expander().collar is True and EXP.Expander(collar="0").collar is False


@pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")
def test_on_the_instrument_itself():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + CL.IID
    UsdGeom.Xform.Define(st, root).GetPrim().GetReferences().AddReference(USD)
    before = len([p for p in st.Traverse() if p.IsA(UsdPhysics.Joint)])
    got = CL.repair(st, root)
    assert sorted(got) == ["analysis_nut_0", "analysis_nut_1", "analysis_nut_2"] and all(v["drawn_faces"] > 0 for v in got.values())
    assert len([p for p in st.Traverse() if p.IsA(UsdPhysics.Joint)]) == before + 3
    base = f"{root}/Geometry/base_link"
    for n, xyz in CL.NUTS.items():
        body = st.GetPrimAtPath(f"{base}/analysis_nut_{n}")
        assert body.HasAPI(UsdPhysics.RigidBodyAPI) and abs(UsdPhysics.MassAPI(body).GetMassAttr().Get() - CL.MASS_KG) < 1e-9
        t = UsdGeom.XformCache().GetLocalToWorldTransform(body) * UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(base)).GetInverse()
        assert all(abs(a - b) < 1e-9 for a, b in zip(t.ExtractTranslation(), xyz))
        col = st.GetPrimAtPath(f"{base}/analysis_nut_{n}/urdf_collision_proxies/analysis_nut_{n}__collision_0000")
        assert col.HasAPI(UsdPhysics.CollisionAPI) and abs(UsdGeom.Cylinder(col).GetRadiusAttr().Get() - CL.RADIUS_M) < 1e-9
        assert not st.GetPrimAtPath(f"{base}/urdf_collision_proxies/analysis_nut_{n}__collision_0000").IsActive()      # the welded ring is gone: one collider, one drawn ring
        assert not st.GetPrimAtPath(f"{base}/{CL.IID}__analysis_nut_{n}").IsActive()
        ext = UsdGeom.Mesh(st.GetPrimAtPath(f"{base}/analysis_nut_{n}/visual_0")).GetExtentAttr().Get()
        assert all(abs(abs(v) - h) < 1e-4 for e in ext for v, h in zip(e, (CL.RADIUS_M, CL.RADIUS_M, CL.HEIGHT_M / 2)))  # drawn about the body's middle, the asset's size
        j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"{root}/Physics/analysis_nut_{n}_joint"))
        assert j.GetBody0Rel().GetTargets()[0] == base and j.GetBody1Rel().GetTargets()[0] == body.GetPath()
        assert j.GetLowerLimitAttr().Get() == 0.0 and abs(j.GetUpperLimitAttr().Get() - 1080.0) < 1e-3
        d = UsdPhysics.DriveAPI(j.GetPrim(), "angular")
        assert d.GetStiffnessAttr().Get() == 0.0 and abs(d.GetMaxForceAttr().Get() - CL.FRICTION_NM) < 1e-9
    with pytest.raises(RuntimeError):                                                                                    # a second pass finds the welded rings gone and says so
        CL.repair(st, root)


def test_the_facts_say_what_the_part_is_and_nothing_for_other_knobs():
    f = CL.facts(CL.gesture(1, CL.LOOSE_RAD))
    assert len(f) == 1 and "analysis port 2" in f[0] and "24 mm across" in f[0] and "[0, 0, -1]" in f[0] and "6.2832 rad" in f[0] and "24 mm from one to the next" in f[0]
    assert CL.facts({"kind": "knob", "joint": "speed_knob_joint", "target": 1.0}) == [] and CL.facts(None) == []


# ---------------------------------------------------------------- value 2: the ports as a cluster
def test_value_2_is_the_collars_and_the_cluster(monkeypatch):
    monkeypatch.setenv(CL.ENV, "1")
    assert CL.on() and not CL.cluster() and CL.places() is CL.ROW and CL.nuts() == CL.NUTS
    monkeypatch.setenv(CL.ENV, "2")
    assert CL.on() and CL.cluster() and CL.on("2") and CL.cluster("2") and not CL.cluster("1")
    assert CL.nuts()[0] == (-0.228, -0.152, 0.781) and CL.places() is CL.CLUSTER


def test_the_cluster_fits_the_neck_and_leaves_each_front_collar_a_free_outer_side():
    P, (ax, ay) = CL.CLUSTER["port"], CL.DEWAR_AXIS
    assert all(math.hypot(x - ax, y - ay) + CL.BULB_R_M <= CL.NECK_R_M - 0.003 for x, y in P.values())             # a cell's bulb clears the neck by 3 mm
    assert math.hypot(CL.CLUSTER["p0"][0] - ax, CL.CLUSTER["p0"][1] - ay) + 0.006 <= CL.NECK_R_M - 0.003
    d = [math.dist(P[a], P[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    assert all(2 * CL.RADIUS_M + 0.0015 <= v <= 0.0265 for v in d)                                                  # collars almost touching, never in each other
    assert math.dist(P[2], CL.CLUSTER["p0"]) >= CL.RADIUS_M + 0.006 + 0.005                                        # the p0 tube 5 mm off the third collar
    assert P[0][1] == P[1][1] < P[2][1] and P[0][0] < P[2][0] < P[1][0]                                             # two in front (asset -y), the third behind their middle
    # a finger laid along the outer side of a front collar passes the third collar by more than its own half width
    assert (P[2][0] - CL.RADIUS_M) - (P[0][0] - CL.RADIUS_M) >= 0.012 and (P[1][0] + CL.RADIUS_M) - (P[2][0] + CL.RADIUS_M) >= 0.012


def test_the_cluster_in_the_tables(monkeypatch):
    monkeypatch.setenv(CL.ENV, "2")
    joints = {f"sample_{n}": {"name": f"sample_{n}_joint", "type": "prismatic", "parent": "housing", "origin": ((x, y, 0.78), (0.0, 0.0, 0.0))} for n, (x, y) in CL.ROW["port"].items()}
    joints.update({CL.part(n): {"parent": "housing"} for n in CL.NUTS})
    links = {f"analysis_port_{n}": [((x, y, 0.8), (0.0, 0.0, 0.0), (0.03, 0.03, 0.026))] for n, (x, y) in CL.ROW["port"].items()}
    links.update({CL.part(n): [(xyz, (0.0, 0.0, 0.0), (0.024, 0.024, 0.014))] for n, xyz in CL.NUTS.items()})
    links.update(p0_port=[((-0.215, -0.103, 0.8), (0.0, 0.0, 0.0), (0.026, 0.026, 0.026))], p0_tube=[((-0.215, -0.103, 0.628), (0.0, 0.0, 0.0), (0.012, 0.012, 0.31))])
    assert CL.describe_into(joints, links) == 3
    assert joints["sample_1"]["origin"][0] == (-0.202, -0.152, 0.78) and joints[CL.part(2)]["origin"][0] == (-0.215, -0.1295, 0.781)
    assert links["analysis_port_0"][0][0] == (-0.228, -0.152, 0.8) and links["analysis_port_0"][0][2] == (0.015, 0.015, 0.026)
    assert links["p0_tube"][0][0] == (-0.215, -0.1055, 0.628)
    assert CL.moved_into(joints, links) == 0                                                                        # a second time: nothing
    ent = {"slots": [{"name": f"analysis{n}", "link": f"sample_{n}", "pos": [x, y, 0.768], "pos_link": [0.0, 0.0, -0.012]} for n, (x, y) in CL.ROW["port"].items()]
           + [{"name": "p0", "pos": [-0.215, -0.103, 0.8], "pos_link": [-0.215, -0.103, 0.8]}, {"name": "degas0", "pos": [0.154, -0.045, 0.806], "pos_link": [0.154, -0.045, 0.806]}]}
    assert CL.slot_rows(ent) == 4 and CL.slot_rows(ent) == 0
    assert ent["slots"][2]["pos"] == [-0.215, -0.1295, 0.768] and ent["slots"][2]["pos_link"] == [0.0, 0.0, -0.012]
    assert ent["slots"][3]["pos_link"] == [-0.215, -0.1055, 0.8] and ent["slots"][4]["pos"] == [0.154, -0.045, 0.806]


@pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")
def test_the_cluster_on_the_instrument_itself(monkeypatch):
    from pxr import Usd, UsdGeom

    monkeypatch.setenv(CL.ENV, "2")
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + CL.IID
    UsdGeom.Xform.Define(st, root).GetPrim().GetReferences().AddReference(USD)
    got = CL.repair(st, root)
    assert got["cluster"]["port_1"] == [-0.202, -0.152] and got[CL.part(0)]["drawn_faces"] > 0
    xc, base = UsdGeom.XformCache(), st.GetPrimAtPath(f"{root}/Geometry/base_link")

    def at(path):
        t = (xc.GetLocalToWorldTransform(st.GetPrimAtPath(path)) * xc.GetLocalToWorldTransform(base).GetInverse()).ExtractTranslation()
        return tuple(round(float(v), 4) for v in t)

    assert at(f"{base.GetPath()}/{CL.part(0)}") == (-0.228, -0.152, 0.781) and at(f"{base.GetPath()}/sample_2") == (-0.215, -0.1295, 0.78)
    assert at(f"{base.GetPath()}/urdf_collision_proxies/analysis_port_1__collision_0000") == (-0.202, -0.152, 0.8)
    assert at(f"{base.GetPath()}/urdf_collision_proxies/p0_tube__collision_0000") == (-0.215, -0.1055, 0.628)
    assert abs(st.GetPrimAtPath(f"{base.GetPath()}/urdf_collision_proxies/analysis_port_1__collision_0000").GetAttribute("radius").Get() - CL.STEM_R_M) < 1e-9
    j = st.GetPrimAtPath(f"{root}/Physics/sample_0_joint").GetAttribute("physics:localPos0").Get()
    assert [round(float(v), 4) for v in j] == [-0.228, -0.152, 0.78]
    # what is drawn of a port: its mesh's middle (base frame) is over the new place, half as wide
    m = next(p for p in Usd.PrimRange(st.GetPrimAtPath(f"{base.GetPath()}/{CL.IID}__analysis_port_0")) if p.IsA(UsdGeom.Mesh))
    M = xc.GetLocalToWorldTransform(m) * xc.GetLocalToWorldTransform(base).GetInverse()
    pts = [M.Transform(type(M.ExtractTranslation())(*[float(v) for v in a])) for a in UsdGeom.Mesh(m).GetPointsAttr().Get()]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    assert abs(0.5 * (min(xs) + max(xs)) + 0.228) < 1e-4 and abs(0.5 * (min(ys) + max(ys)) + 0.152) < 1e-4 and abs((max(xs) - min(xs)) - 2 * CL.STEM_R_M) < 1e-4


# ---------------------------------------------------------------- value 3: the stations as a rhombus (12-23: one in front, two behind, the p0 cell at the back)
def test_value_3_is_the_collars_and_the_rhombus(monkeypatch):
    monkeypatch.setenv(CL.ENV, "3")
    assert CL.on() and CL.cluster() and CL.on("3") and CL.cluster("3") and CL.places() is CL.RHOMBUS and CL.places("2") is CL.CLUSTER and CL.places("1") is CL.ROW
    assert CL.nuts()[0] == (-0.215, -0.1551, 0.781) and CL.nuts()[1][:2] == (-0.2295, -0.13) and CL.nuts()[2][:2] == (-0.2005, -0.13)
    monkeypatch.setenv(CL.ENV, "0")
    assert not CL.on() and not CL.cluster() and CL.places() is CL.ROW


def test_the_rhombus_fits_the_neck_and_keeps_the_collars_apart():
    P, p0, (ax, ay) = CL.RHOMBUS["port"], CL.RHOMBUS["p0"], CL.DEWAR_AXIS
    assert all(math.hypot(x - ax, y - ay) + CL.BULB_R_M <= CL.NECK_R_M - 0.003 for x, y in P.values())             # a cell's bulb clears the neck by 3 mm
    assert math.hypot(p0[0] - ax, p0[1] - ay) + 0.006 <= CL.NECK_R_M - 0.003
    d = [math.dist(P[a], P[b]) for a, b in ((0, 1), (0, 2), (1, 2))] + [math.dist(P[1], p0), math.dist(P[2], p0)]
    assert all(abs(v - CL.PITCH3_M) < 2e-4 for v in d) and 1.12 <= CL.PITCH3_M / (2 * CL.RADIUS_M) <= 1.26        # the picture's range, in collar diameters
    assert P[0][1] < P[1][1] == P[2][1] < p0[1] and P[1][0] < P[0][0] < P[2][0] and P[0][0] == p0[0] == ax         # one in front (asset -y), two behind, p0 at the back


def test_the_rhombus_in_the_tables(monkeypatch):
    monkeypatch.setenv(CL.ENV, "3")
    joints = {f"sample_{n}": {"name": f"sample_{n}_joint", "type": "prismatic", "parent": "housing", "origin": ((x, y, 0.78), (0.0, 0.0, 0.0))} for n, (x, y) in CL.ROW["port"].items()}
    joints.update({CL.part(n): {"parent": "housing"} for n in CL.NUTS})
    links = {f"analysis_port_{n}": [((x, y, 0.8), (0.0, 0.0, 0.0), (0.03, 0.03, 0.026))] for n, (x, y) in CL.ROW["port"].items()}
    links.update({CL.part(n): [(xyz, (0.0, 0.0, 0.0), (0.024, 0.024, 0.014))] for n, xyz in CL.NUTS.items()})
    links.update(p0_port=[((-0.215, -0.103, 0.8), (0.0, 0.0, 0.0), (0.026, 0.026, 0.026))], p0_tube=[((-0.215, -0.103, 0.628), (0.0, 0.0, 0.0), (0.012, 0.012, 0.31))])
    assert CL.describe_into(joints, links) == 3
    assert joints["sample_0"]["origin"][0] == (-0.215, -0.1551, 0.78) and joints[CL.part(1)]["origin"][0] == (-0.2295, -0.13, 0.781)
    assert links["analysis_port_2"][0][0] == (-0.2005, -0.13, 0.8) and links["p0_tube"][0][0] == (-0.215, -0.1049, 0.628)
    ent = {"slots": [{"name": f"analysis{n}", "link": f"sample_{n}", "pos": [x, y, 0.768], "pos_link": [0.0, 0.0, -0.012]} for n, (x, y) in CL.ROW["port"].items()]
           + [{"name": "p0", "pos": [-0.215, -0.103, 0.8], "pos_link": [-0.215, -0.103, 0.8]}]}
    assert CL.slot_rows(ent) == 4 and CL.slot_rows(ent) == 0 and ent["slots"][0]["pos"] == [-0.215, -0.1551, 0.768] and ent["slots"][3]["pos"] == [-0.215, -0.1049, 0.8]
    g = CL.gesture(0, 6.2832)
    assert any("port 1 in front, ports 2 and 3 behind it side by side, 29 mm" in line for line in CL.facts(g))


@pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")
def test_the_rhombus_on_the_instrument_itself(monkeypatch):
    from pxr import Usd, UsdGeom

    monkeypatch.setenv(CL.ENV, "3")
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + CL.IID
    UsdGeom.Xform.Define(st, root).GetPrim().GetReferences().AddReference(USD)
    got = CL.repair(st, root)
    assert got["cluster"]["port_0"] == [-0.215, -0.1551] and got["cluster"]["p0"] == [-0.215, -0.1049] and got[CL.part(0)]["drawn_faces"] > 0
    xc, base = UsdGeom.XformCache(), st.GetPrimAtPath(f"{root}/Geometry/base_link")

    def at(path):
        t = (xc.GetLocalToWorldTransform(st.GetPrimAtPath(path)) * xc.GetLocalToWorldTransform(base).GetInverse()).ExtractTranslation()
        return tuple(round(float(v), 4) for v in t)

    assert at(f"{base.GetPath()}/{CL.part(0)}") == (-0.215, -0.1551, 0.781) and at(f"{base.GetPath()}/sample_1") == (-0.2295, -0.13, 0.78)
    assert at(f"{base.GetPath()}/urdf_collision_proxies/analysis_port_2__collision_0000") == (-0.2005, -0.13, 0.8)
    assert at(f"{base.GetPath()}/urdf_collision_proxies/p0_tube__collision_0000") == (-0.215, -0.1049, 0.628)
