"""a vial's outer face once more as whole shapes that only the finger ends meet (rua/host2/one_wall.py, HOST2_ONE_WALL)."""
from rua import where as WH
import os

import numpy as np
import pytest

from rua.host2 import one_wall as OW

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")
have = pytest.mark.skipif(not os.path.isfile(os.path.join(DATA, "agilent_vial_2ml_screw", "body.usda")), reason="the build's library is not here")
K2 = "agilent_vial_2ml_screw"


def room(part="body"):
    """a stage as the lab's: /World/envs/env_0/<vial> referencing the library file, Isaac Lab's group for env_0 and its global group"""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World/envs/env_0")
    p = UsdGeom.Xform.Define(st, f"/World/envs/env_0/v_{part}").GetPrim()
    p.GetReferences().AddReference(os.path.join(DATA, K2, part + ".usda"))
    for n, inc in (("group0", "/World/envs/env_0"), ("global_group", "/World/ground")):
        g = UsdPhysics.CollisionGroup.Define(st, "/World/collisions/" + n)
        g.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([Sdf.Path(inc)])
        g.CreateFilteredGroupsRel().SetTargets([Sdf.Path("/World/collisions/group0"), Sdf.Path("/World/collisions/global_group")])
    return st, p


@pytest.fixture(autouse=True)
def clean():
    OW.STATE.update(whole=[], pieces=[], fingers=[], done={}, groups=None, pad=None)
    yield
    OW.STATE.update(whole=[], pieces=[], fingers=[], done={}, groups=None, pad=None)


def test_the_setting(monkeypatch):
    monkeypatch.delenv(OW.ENV, raising=False)
    assert OW.chosen() == () and not OW.on()
    monkeypatch.setenv(OW.ENV, "0")
    assert not OW.on()
    monkeypatch.setenv(OW.ENV, "1")
    assert OW.chosen() == (K2,) and OW.on()                               # 1 = the kinds tried in the lab; the others only by name
    monkeypatch.setenv(OW.ENV, K2 + ",agilent_hs_vial_20ml")
    assert OW.chosen() == (K2, "agilent_hs_vial_20ml")
    monkeypatch.setenv(OW.ENV, K2 + ", no_such_kind")
    assert OW.chosen() == (K2,)
    monkeypatch.setenv(OW.ENV, "no_such_kind")
    assert not OW.on()


def test_which_file_is_which_part():
    assert OW.part_of(f"/a/chemsim_labware/{K2}/body.usda") == (K2, "body")
    assert OW.part_of(f"/a/chemsim_labware/{K2}/cap.usda") == (K2, "cap")
    assert OW.part_of(f"/a/chemsim_labware/{K2}/visual.usda") is None and OW.part_of(None) is None


def ring(n=12, r0=0.004, r1=0.005, z0=0.0, z1=0.02):
    out = []
    for i in range(n):
        a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        out.append(np.array([[r * np.cos(a), r * np.sin(a), z] for z in (z0, z1) for r in (r0, r1) for a in (a0, a1)]))
    return out


def test_the_hull_is_the_staves_own_outline_cut_where_asked():
    wide, narrow = ring(z0=0.0, z1=0.02), ring(r0=0.002, r1=0.003, z0=0.02, z1=0.03)
    one = OW.hulls(wide + narrow)
    two = OW.hulls(wide + narrow, (0.025,))
    assert len(one) == 1 and len(two) == 2
    Q, tri = two[0]
    assert np.isclose(np.hypot(Q[:, 0], Q[:, 1]).max(), 0.005) and np.isclose(Q[:, 2].max(), 0.02) and np.isclose(Q[:, 2].min(), 0.0)
    assert np.isclose(np.hypot(two[1][0][:, 0], two[1][0][:, 1]).max(), 0.003)
    cen = Q.mean(0)
    for u, v, w in tri:                                                 # every face looks outward
        assert np.dot(np.cross(Q[v] - Q[u], Q[w] - Q[u]), Q[u] - cen) > 0
    pts = {tuple(np.round(p, 9)) for P in wide for p in P}
    assert all(tuple(np.round(q, 9)) in pts for q in Q)                 # no point that the staves do not have


def test_one_density_over_a_ring():
    C, I = OW.massprops(ring(n=48), 0.002)
    assert np.allclose(C, [0, 0, 0.01], atol=1e-6)
    m, r0, r1, h = 0.002, 0.004 * np.cos(np.pi / 48), 0.005, 0.02       # a tube's own formulas, within the 48-gon's error
    assert abs(I[2] - 0.5 * m * (r0 ** 2 + r1 ** 2)) / I[2] < 0.02
    assert abs(I[0] - m * (3 * (r0 ** 2 + r1 ** 2) + h ** 2) / 12) / I[0] < 0.02 and np.isclose(I[0], I[1], rtol=1e-6)


@have
@pytest.mark.parametrize("part,n_whole,n_pieces", [("body", 2, 37), ("cap", 1, 13)])
def test_the_library_vial(part, n_whole, n_pieces):
    from pxr import UsdGeom, UsdPhysics

    st, p = room(part)
    before = {q: P.copy() for q, P in OW.pieces(p)}
    d = OW.build(st, p, OW.KINDS[K2][part])
    assert len(d["whole"]) == n_whole and len(d["pieces"]) == n_pieces == len(before)
    after = dict(OW.pieces(p))
    assert set(after) == set(before) and all(np.array_equal(after[q], before[q]) for q in before)        # the staves stay as they are, the new shapes are not counted among them
    ma = UsdPhysics.MassAPI(p)
    row = OW.KINDS[K2][part]
    assert np.isclose(ma.GetMassAttr().Get(), {"body": 0.00196, "cap": 0.00024}[part])
    assert np.allclose(ma.GetCenterOfMassAttr().Get(), row["com"]) and np.allclose(ma.GetDiagonalInertiaAttr().Get(), row["inertia"]) and d["from"] == "the simulator's reading"
    C, I = OW.massprops(list(before.values()), d["mass"])                                               # the reading is near the plain formula (the simulator rounds its hulls)
    assert abs(C[2] - row["com"][2]) < 0.0002 and np.allclose(I, row["inertia"], rtol=0.03)
    allp = np.concatenate(list(before.values()))
    for w in d["whole"]:
        q = st.GetPrimAtPath(w)
        import re

        from rua.host2 import manual as MA
        from rua.isaac import clearance as CL

        assert re.search(r"/collisions/w\d/mesh$", w) and q.GetAttribute(OW.MARK).Get() is True                 # beside the staves, as they lie
        lab = CL.body_label("/World/envs/env_0/RigidObjects_Labware_vial_2ml_4", w.replace("v_" + part, "RigidObjects_Labware_vial_2ml_4"))
        assert MA.agent_facts(f"+x 50 mm ({lab})") == "+x 50 mm (vial_2ml_4)"                                  # a ray that meets one is told as the vial itself
        Q = np.array(UsdGeom.Mesh(q).GetPointsAttr().Get(), float)
        assert q.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.MeshCollisionAPI(q).GetApproximationAttr().Get() == "convexHull"
        assert np.isclose(q.GetAttribute("physxCollision:contactOffset").Get(), 0.002) and q.GetAttribute("physxCollision:restOffset").Get() == 0.0
        assert UsdGeom.Imageable(q).GetPurposeAttr().Get() == "guide"
        assert Q[:, 2].min() >= allp[:, 2].min() - 1e-7 and Q[:, 2].max() <= allp[:, 2].max() + 1e-7
        assert np.hypot(Q[:, 0], Q[:, 1]).max() <= np.hypot(allp[:, 0], allp[:, 1]).max() + 1e-7        # nothing wider or higher than the vial is
    if part == "body":
        tops = sorted(np.array(UsdGeom.Mesh(st.GetPrimAtPath(w)).GetPointsAttr().Get(), float)[:, 2].max() for w in d["whole"])
        assert np.isclose(tops[0], 0.025, atol=1e-4) and np.isclose(tops[1], 0.0305, atol=1e-4)         # body | neck


@have
def test_a_kind_without_a_reading_takes_the_formula():
    from pxr import UsdPhysics

    st, p = room("body")
    d = OW.build(st, p, {"splits": (0.0251,)})
    assert d["from"].startswith("one density") and abs(UsdPhysics.MassAPI(p).GetCenterOfMassAttr().Get()[2] - 0.0147) < 0.0002


@have
def test_the_groups(capsys):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    st, p = room("body")
    f = UsdGeom.Sphere.Define(st, "/World/envs/env_0/Robot/left_hand_thumb_2_link/collisions/end").GetPrim()
    UsdPhysics.CollisionAPI.Apply(f)
    UsdPhysics.RigidBodyAPI.Apply(st.GetPrimAtPath("/World/envs/env_0/Robot/left_hand_thumb_2_link"))
    palm = UsdGeom.Sphere.Define(st, "/World/envs/env_0/Robot/left_hand_palm_link/collisions/c").GetPrim()
    UsdPhysics.CollisionAPI.Apply(palm)
    UsdPhysics.RigidBodyAPI.Apply(st.GetPrimAtPath("/World/envs/env_0/Robot/left_hand_palm_link"))
    OW.STATE["patched"] = True                                           # no Isaac Lab here: the wrap is not made
    try:
        assert OW.hands_spawned("/World/envs/env_0/Robot", st) == {"finger_end_shapes": 1} and OW.STATE["fingers"] == [str(f.GetPath())]
    finally:
        OW.STATE["patched"] = False
    d = OW.build(st, p, OW.KINDS[K2]["body"])
    OW.STATE.update(whole=d["whole"], pieces=d["pieces"])
    out = OW.groups(st)
    assert out == {"envs": 1, "fingers": 1, "whole": 2, "pieces": 37}
    C = "/World/collisions/"
    tg = lambda n, r: sorted(str(t) for t in st.GetPrimAtPath(C + n).GetRelationship(r).GetTargets())      # noqa: E731
    assert tg("one_wall_whole0", "physics:filteredGroups") == [C + "one_wall_fingers0"]                    # the whole shapes meet the finger ends and nothing else
    assert tg("one_wall_fingers0", "physics:filteredGroups") == sorted([C + "group0", C + "global_group", C + "one_wall_whole0", C + "one_wall_fingers0"])
    assert tg("one_wall_pieces0", "physics:filteredGroups") == sorted([C + "group0", C + "global_group", C + "one_wall_pieces0"])   # the staves never meet a finger end
    for g in ("group0", "global_group"):
        assert {C + "one_wall_fingers0", C + "one_wall_pieces0"} <= set(tg(g, "physics:filteredGroups")) and C + "one_wall_whole0" not in tg(g, "physics:filteredGroups")
    ex = set(tg("group0", "collection:colliders:excludes"))
    assert ex == set(d["whole"]) | set(d["pieces"]) | {str(f.GetPath())} and str(palm.GetPath()) not in ex   # each shape is in one group only; the palm stays with the room
    q = Usd.CollectionAPI(st.GetPrimAtPath(C + "group0"), "colliders").ComputeMembershipQuery()
    assert not q.IsPathIncluded(Sdf.Path(d["whole"][0])) and not q.IsPathIncluded(f.GetPath()) and q.IsPathIncluded(palm.GetPath())
    assert "one wall: groups" in capsys.readouterr().out


def test_no_groups_in_the_scene_is_said():
    from pxr import Usd

    out = OW.groups(Usd.Stage.CreateInMemory())
    assert out["envs"] == 0 and "why" in out


@have
def test_a_room_without_such_vials_keeps_its_groups():
    from pxr import Usd

    st, p = room("body")
    before = st.GetRootLayer().ExportToString()
    assert OW.groups(st)["envs"] == 0 and st.GetRootLayer().ExportToString() == before


def _lab_material(st, p, name="glass_borosilicate"):
    """the lab's own material on every collider of the vessel, as the build's part binds it"""
    from pxr import Sdf, Usd, UsdPhysics, UsdShade

    m = UsdShade.Material.Define(st, "/World/Phys1214Materials/" + name)
    a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    a.CreateStaticFrictionAttr(0.75), a.CreateDynamicFrictionAttr(0.4), a.CreateRestitutionAttr(0.0)
    m.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    m.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("min")
    for q in Usd.PrimRange(p):
        if q.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(m, UsdShade.Tokens.strongerThanDescendants, "physics")
    return m


def test_the_pad_number():
    k, c = OW.pad_numbers(10, 0.00196)
    assert k == pytest.approx(1.0e4) and c == pytest.approx(2.0 * (1.0e4 * 0.00196) ** 0.5)          # critical for the vessel's own mass


@have
def test_without_the_pad_value_the_whole_shapes_keep_the_labs_material(monkeypatch):
    from pxr import UsdShade

    monkeypatch.setenv(OW.ENV, "1")
    monkeypatch.delenv(OW.PAD_ENV, raising=False)
    st, p = room("body")
    d = OW.build(st, p, OW.KINDS[K2]["body"])
    _lab_material(st, p)
    OW.STATE.update(whole=d["whole"], pieces=d["pieces"])
    OW.groups(st)
    assert OW.pad_n_mm() == 0.0 and not st.GetPrimAtPath(OW.PAD_SCOPE).IsValid()
    assert all(str(UsdShade.MaterialBindingAPI(st.GetPrimAtPath(w)).ComputeBoundMaterial("physics")[0].GetPath()) == "/World/Phys1214Materials/glass_borosilicate" for w in d["whole"])
    monkeypatch.setenv(OW.PAD_ENV, "10")
    monkeypatch.setenv(OW.ENV, "0")
    assert OW.pad_n_mm() == 0.0                                                                       # no pad without the wall


@have
def test_the_pad_is_the_labs_material_with_a_spring_and_only_on_the_whole_shapes(monkeypatch, capsys):
    from pxr import UsdShade

    monkeypatch.setenv(OW.ENV, "1")
    monkeypatch.setenv(OW.PAD_ENV, "10")
    st, p = room("body")
    d = OW.build(st, p, OW.KINDS[K2]["body"])
    _lab_material(st, p)
    OW.STATE.update(whole=d["whole"], pieces=d["pieces"])
    OW.groups(st)
    bound = lambda w: UsdShade.MaterialBindingAPI(st.GetPrimAtPath(w)).ComputeBoundMaterial("physics")[0].GetPrim()      # noqa: E731
    m = float(p.GetAttribute("physics:mass").Get())
    for w in d["whole"]:
        b = bound(w)
        assert str(b.GetPath()) == f"{OW.PAD_SCOPE}/glass_borosilicate_{round(m * 1e6)}mg"
        assert b.GetAttribute("physics:staticFriction").Get() == pytest.approx(0.75) and b.GetAttribute("physics:dynamicFriction").Get() == pytest.approx(0.4)
        assert b.GetAttribute("physics:restitution").Get() == 0.0 and b.GetAttribute("physxMaterial:frictionCombineMode").Get() == "min"
        assert b.GetAttribute("physxMaterial:compliantContactStiffness").Get() == pytest.approx(1.0e4)
        assert b.GetAttribute("physxMaterial:compliantContactDamping").Get() == pytest.approx(2.0 * (1.0e4 * m) ** 0.5, rel=1e-5)
    assert all(str(bound(q).GetPath()) == "/World/Phys1214Materials/glass_borosilicate" for q in d["pieces"])           # the staves stay as hard as they were
    lab = st.GetPrimAtPath("/World/Phys1214Materials/glass_borosilicate")
    assert not lab.GetAttribute("physxMaterial:compliantContactStiffness").IsValid()                                      # the lab's own material is not touched
    assert OW.STATE["pad"]["n_mm"] == 10.0 and sum(v[2] for v in OW.STATE["pad"]["materials"].values()) == len(d["whole"])
    assert "one wall: pad 10 N/mm on 2 whole shapes" in capsys.readouterr().out
    assert OW.pad(st) == {}                                                                                               # a second call finds them padded


@have
@pytest.mark.parametrize("value, kind", [(None, "Mesh"), ("0", "Mesh"), ("1", "Capsule")])
def test_the_round_band(monkeypatch, value, kind):
    """the vial's body for the finger ends as a capsule (radius 5.8 mm, from the foot to the shoulder); the neck and everything else as before"""
    from pxr import UsdGeom, UsdPhysics

    monkeypatch.delenv(OW.ROUND_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(OW.ROUND_ENV, value)
    st, p = room("body")
    d = OW.build(st, p, OW.KINDS[K2]["body"])
    w0, w1 = [st.GetPrimAtPath(x) for x in d["whole"]]
    assert w0.GetTypeName() == kind and w1.GetTypeName() == "Mesh"
    for q in (w0, w1):
        assert q.HasAPI(UsdPhysics.CollisionAPI) and q.GetAttribute(OW.MARK).Get() is True
        assert np.isclose(q.GetAttribute("physxCollision:contactOffset").Get(), OW.CONTACT_M)
    if kind == "Capsule":
        c = UsdGeom.Capsule(w0)
        r, h, a = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get()
        z = UsdGeom.XformCache().GetLocalToWorldTransform(w0).ExtractTranslation()[2] - UsdGeom.XformCache().GetLocalToWorldTransform(p).ExtractTranslation()[2]
        assert a == "Z" and np.isclose(r, 0.0058) and np.isclose(z - h / 2, 0.0, atol=1e-6) and np.isclose(z + h / 2, 0.0245, atol=1e-6)
        assert not w0.HasAPI(UsdPhysics.MeshCollisionAPI)


class _Hit:
    def __init__(self, collision, distance):
        self.collision, self.rigid_body, self.distance, self.position, self.normal = collision, collision.rsplit("/", 3)[0], distance, (0.0, 0.0, 1.0 - distance), (0.0, 0.0, 1.0)


class _Scene:
    """a stand-in for the question interface: a ray down a vial meets the whole shape's lid at 0.02 m, then the floor stave at 0.049 m, then the pad"""
    HITS = [("/W/vial/collisions/w1/mesh", 0.020), ("/W/vial/collisions/c000/mesh", 0.049), ("/W/pad/geometry/mesh", 0.050)]

    def raycast_all(self, origin, direction, distance, report_fn):
        for c, d in self.HITS:
            if not report_fn(_Hit(c, d)):
                break
        return True

    def overlap_box(self, half, pos, rot, report_fn, any_hit=False):
        n = 0
        for c, d in self.HITS:
            n += 1
            if not report_fn(_Hit(c, d)):
                break
        return n

    def raycast_closest(self, origin, direction, distance):
        c, d = self.HITS[0]
        return {"hit": True, "collision": c, "rigidBody": "/W/vial", "distance": d, "position": (0.0, 0.0, 1.0 - d), "normal": (0.0, 0.0, 1.0), "faceIndex": 7}

    def raycast_any(self, origin, direction, distance):
        return True


def _phys():
    import types

    q = _Scene()
    return types.SimpleNamespace(get_physx_scene_query_interface=lambda: q), q


def test_questions_to_the_scene_do_not_meet_a_whole_shape(monkeypatch):
    monkeypatch.setenv(OW.ENV, "1")
    mod, q = _phys()
    assert OW.questions(mod) is True and OW.questions(mod) is False                                                # wrapped once
    OW.STATE["whole"] = ["/W/vial/collisions/w1/mesh"]
    sq = mod.get_physx_scene_query_interface()
    seen = []
    assert sq.raycast_all((0, 0, 1), (0, 0, -1), 0.3, lambda h: seen.append((h.collision, h.distance)) or True) is True
    assert seen == [("/W/vial/collisions/c000/mesh", 0.049), ("/W/pad/geometry/mesh", 0.050)]                      # the ray goes on to the vial's floor
    seen = []
    assert sq.overlap_box((1, 1, 1), (0, 0, 0), (0, 0, 0, 1), lambda h: seen.append(h.collision) or True, False) == 2 and len(seen) == 2
    h = sq.raycast_closest((0, 0, 1), (0, 0, -1), 0.3)
    assert h["hit"] and h["collision"] == "/W/vial/collisions/c000/mesh" and h["distance"] == pytest.approx(0.049) and h["rigidBody"] == "/W/vial"
    assert sq.raycast_any((0, 0, 1), (0, 0, -1), 0.3) is True                                                      # what is not wrapped is the simulator's own
    q.HITS = [("/W/vial/collisions/w1/mesh", 0.020)]
    assert sq.raycast_closest((0, 0, 1), (0, 0, -1), 0.3) == {"hit": False}                                        # nothing but a whole shape there: nothing
    q.HITS = [("/W/pad/geometry/mesh", 0.050), ("/W/vial/collisions/w1/mesh", 0.070)]
    assert sq.raycast_closest((0, 0, 1), (0, 0, -1), 0.3)["faceIndex"] == 7                                        # another thing first: the simulator's own answer, untouched


def test_questions_are_the_simulators_own_without_the_wall_or_without_whole_shapes(monkeypatch):
    mod, q = _phys()
    OW.questions(mod)
    monkeypatch.setenv(OW.ENV, "1")
    OW.STATE["whole"] = []
    assert mod.get_physx_scene_query_interface() is q                                                              # a room without such vials
    OW.STATE["whole"] = ["/W/vial/collisions/w1/mesh"]
    monkeypatch.setenv(OW.ENV, "0")
    assert mod.get_physx_scene_query_interface() is q                                                              # the wall off
