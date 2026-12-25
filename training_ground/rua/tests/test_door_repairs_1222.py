"""the ion chromatograph's door as the real one is (rua/host2/door_repairs.py): a finger recess behind its free edge, a corner cut out round the injection port."""
from rua import where as WH
import math
import os

import numpy as np
import pytest

from rua.host2 import door_repairs as DR
from rua.skills.door import swing as SW

IID = "thermo_dionexintegrion"
USD = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/"
                   "chemsim_articulated/thermo_dionexintegrion/model_4/model.usda")
LEAF = ((-0.286, -0.006, 0.0), (0.0, 0.006, 0.414))
SHELL = ((-0.15, -0.267, 0.039), (-0.138, 0.273, 0.609))
VOL = lambda B: sum(float(np.prod(np.subtract(b, a))) for a, b in B)  # noqa: E731


def inside(p, B, grow=0.0):
    return any(np.all(np.asarray(p) > np.asarray(a) - grow) and np.all(np.asarray(p) < np.asarray(b) + grow) for a, b in B)


@pytest.mark.parametrize("box, k, n", [(LEAF, 0, 2), (SHELL, 1, 3)])
def test_what_is_left_of_a_box(box, k, n):
    _l, _p, lo, hi = DR.REPAIRS[IID]["cuts"][k]
    B = DR.left_over(*box, lo, hi)
    out = VOL([(np.maximum(box[0], lo), np.minimum(box[1], hi))])
    assert len(B) == n and abs(VOL(B) - VOL([box]) + out) < 1e-9                    # nothing twice, nothing lost
    g = np.random.default_rng(1).uniform(np.array(box[0]), np.array(box[1]), (4000, 3))
    assert all(inside(p, B, 1e-9) != inside(p, [(lo, hi)], -1e-9) for p in g)
    assert VOL(B[:1]) == max(VOL([b]) for b in B)                                   # the largest first: it stays the leaf of the description
    again = [c for b in B for c in DR.left_over(*b, lo, hi)]
    assert len(again) == n                                                          # a second pass changes nothing


def test_rows_of_the_description():
    rows = [((-0.143, 0.0, 0.207), (0.0, 0.0, 0.0), (0.286, 0.012, 0.414))]
    _l, _p, lo, hi = DR.REPAIRS[IID]["cuts"][0]
    r = DR.cut_rows(rows, lo, hi)
    assert [tuple(round(v, 4) for v in x[2]) for x in r] == [(0.286, 0.012, 0.347), (0.2595, 0.012, 0.067)]
    assert DR.cut_rows([((0, 0, 0), (0.0, 0.0, 1.0), (1, 1, 1))], lo, hi) == [((0, 0, 0), (0.0, 0.0, 1.0), (1, 1, 1))]           # a turned box is left alone


def test_the_setting(monkeypatch):
    monkeypatch.delenv(DR.ENV, raising=False)
    assert not DR.on() and DR.pull(IID, "main_door_joint") is None
    monkeypatch.setenv(DR.ENV, "1")
    assert DR.pull(IID, "main_door_joint")[4] == 0.017 and DR.pull(IID, "display_door_joint") is None and DR.pull("binder_vd56", "door_joint") is None


def leaf(pulls=True):
    """The leaf in front of a robot at the origin: hinge at its right, the free edge to the left; the value grows as it comes toward the robot."""
    E = np.eye(3)
    s = [([0.584, 0.0915, 1.164], np.stack([E[0], E[1], E[2]], 1), [0.0, 0.0085, 0.046], 0.017)] if pulls else []
    return SW.Part("revolute", [0.578, -0.186, 0.943], [0, 0, 1.0], [([0.578, -0.043, 1.15], E, [0.006, 0.143, 0.207])], 0.0, 0.0, 0.01, 1.0, s)


def test_the_recess_is_a_face_to_pull_at():
    p = leaf()
    f = SW.faces(p, 0.0, 1.0)
    assert len(f) == 1 and f[0]["box"] == -1 and np.allclose(f[0]["n"], [1, 0, 0]) and not SW.faces(leaf(False), 0.0, 1.0)
    d_in, front = SW.nearest([[0.590, 0.092, 1.164]], f)                            # a fingertip in it
    assert front and d_in < 0.007
    d_out, front = SW.nearest([[0.55, 0.092, 1.164]], f)                            # before the leaf: round the free edge, not through it
    assert not front and d_out == pytest.approx(math.hypot(0.034, 0.008), abs=1e-3)
    assert all(q["box"] != -1 for q in SW.faces(p, 1.5, -1.0))                      # to shut it one pushes from outside
    assert not len(SW.push_points(p, 0.0, 1.0)[0])                                  # and no walk counts on a waiting hand in there
    c = p.pulls(math.pi / 2)[0]
    assert np.allclose(c[0], [0.578 - 0.2775, -0.186 + 0.006, 1.164], atol=1e-3) and np.allclose(c[1][:, 0], [0, 1, 0], atol=1e-9)          # it goes with the leaf


@pytest.mark.skipif(not os.path.exists(USD), reason="the lab build is not on this machine")
def test_on_the_asset_itself():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + IID
    r = UsdGeom.Xform.Define(st, root)
    r.GetPrim().GetReferences().AddReference(USD)
    r.ClearXformOpOrder()
    r.AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(3.0, 2.0, 0.9)))

    def world(want):
        """(kind, link) -> boxes in the asset's frame"""
        xc, out = UsdGeom.XformCache(), {}
        w = xc.GetLocalToWorldTransform(st.GetPrimAtPath(root + "/Geometry/base_link")).GetInverse()
        for p in Usd.PrimRange(st.GetPrimAtPath(root)):
            m = xc.GetLocalToWorldTransform(p) * w
            if p.IsA(UsdGeom.Cube) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
                q = [m.Transform(Gf.Vec3d(a, b, c)) for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]
                out.setdefault(("c", p.GetName().split("__collision_")[0]), []).append((np.min(q, 0), np.max(q, 0)))
            elif p.IsA(UsdGeom.Mesh) and p.GetName().startswith(IID + "__"):
                q = np.array([m.Transform(Gf.Vec3d(*[float(c) for c in v])) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
                n = len(q) // 24 if len(q) % 24 == 0 else 1
                out[("d", p.GetName().split("__")[1])] = [(b.min(0), b.max(0)) for b in np.split(q, n)]
        return {k: v for k, v in out.items() if k[1] in want}
    was = world(("main_door", "left_shell", "door_handle"))
    got = DR.repair(st, root, IID)
    assert got == {"main_door": (2, 2), "left_shell": (3, 3)}
    now = world(("main_door", "left_shell", "door_handle"))
    for link in ("main_door", "left_shell"):
        C, D = now[("c", link)], now[("d", link)]
        key = lambda B: sorted([tuple(np.round(np.concatenate(b), 4)) for b in B])  # noqa: E731
        assert key(C) == key(D) and VOL(C) < VOL(was[("c", link)])                   # drawn as it collides
    assert np.allclose(now[("c", "door_handle")], was[("c", "door_handle")])
    door, wall = now[("c", "main_door")], now[("c", "left_shell")]
    for y in np.linspace(-0.30, -0.25, 6):                                          # the 2 mL syringe in the port: barrel, its flange, plunger end (11 mm at most) pass the shut leaf
        for a in np.linspace(0, 2 * math.pi, 16):
            assert not inside([-0.128 + 0.011 * math.cos(a), y, 0.41 + 0.011 * math.sin(a)], door)
    for z in (0.225, 0.264, 0.303):                                                 # room for a 15 mm finger from the side, 15 mm in behind the leaf
        for y in (-0.2632, -0.2482):
            assert not any(inside([x, y, z], door + wall) for x in np.linspace(-0.16, -0.124, 10))
    assert inside([-0.13, -0.27, 0.264], door) and inside([-0.144, -0.24, 0.264], wall) and inside([-0.144, -0.255, 0.33], wall)
    q = [p for p in Usd.PrimRange(st.GetPrimAtPath(root)) if p.GetName().endswith("_cut1")]
    assert len(q) == 2 and all(p.HasAPI(UsdPhysics.CollisionAPI) and UsdGeom.Imageable(p).ComputeVisibility() == "invisible" for p in q)
    with pytest.raises(RuntimeError):
        DR.repair(st, root, IID)                                                    # nothing left to take out: said, not passed over
