"""the lead-in at a Luer port's mouth (rua/host2/luer_repairs.py) and the port's fit while a hand pushes the tip home (rua/host2/room/bores.py)."""
from rua import where as WH
import os
import re

import numpy as np
import pytest

from rua.host2 import luer_repairs as LR

URDF = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/"
                    "chemsim_articulated/thermo_dionexintegrion/controls/model.urdf")


def cone(n=12, r0=0.002145, length=0.008, t=0.002855, w=0.0027):
    """A 6 % female cone of n plates in a frame whose -y is the mouth's way (as the asset has it): rows (xyz, rpy, size)."""
    rows, half = [], np.arctan(0.03)
    for k in range(n):
        th = 2 * np.pi * k / n
        o = np.array([np.cos(th), 0.0, np.sin(th)])
        ux = np.cos(half) * np.array([0.0, -1.0, 0.0]) + np.sin(half) * o
        uz = np.cos(half) * o + np.sin(half) * np.array([0.0, 1.0, 0.0])
        uy = np.cross(uz, ux)
        mid = np.array([0.0, length / 2, 0.0]) + o * (r0 - 0.03 * length / 2)       # the inner face's middle
        rows.append((tuple(mid + uz * t / 2), LR.mat_rpy(np.stack([ux, uy, uz], 1)), (length / np.cos(half), w, t)))
    return rows + [((0.0, 0.0105, 0.0), (0.0, 0.0, 0.0), (0.004, 0.004, 0.001))]      # and something else of the link


def free_radius(rows, depth, n=48):
    """How far from the axis a point at this depth behind the mouth plane is free, the least over all directions."""
    B = [(np.array(c), LR.rpy_mat(*rpy), np.array(s) / 2) for c, rpy, s in rows]
    best = 1.0
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([np.cos(th), 0.0, np.sin(th)])
        for r in np.arange(0.0018, 0.0034, 0.00001):
            p = np.array([0.0, depth, 0.0]) + d * r
            if any(np.all(np.abs(R.T @ (p - c)) <= h) for c, R, h in B):
                best = min(best, r)
                break
    return best


def test_rpy_round_trip():
    for rpy in ((-1.5708, 0.0, -1.54081), (-1.04739, -0.0149938, -1.54482), (0.3, -0.7, 2.0)):
        assert np.allclose(LR.rpy_mat(*LR.mat_rpy(LR.rpy_mat(*rpy))), LR.rpy_mat(*rpy), atol=1e-12)


def test_the_mouth_opens_and_the_cone_stays():
    rows = cone()
    new = LR.lead_rows(rows, 12)
    assert len(new) == len(rows) + 12 and new[12] == rows[12]
    assert free_radius(rows, 0.00002) == pytest.approx(0.002145, abs=2e-5)                      # as shipped: a sharp rim at the cone's own radius
    assert free_radius(new, 0.00002) >= 0.002145 + LR.LEAD_M - 5e-5                              # now: 0.6 mm more at the mouth plane
    assert free_radius(new, 0.0003) == pytest.approx(0.002145 - 0.03 * 0.0006 + 0.0003, abs=4e-5)   # the facet: 45 deg
    for d in (0.0007, 0.002, 0.0048, 0.0075):                                                    # behind the lead-in the cone is the asset's own
        assert free_radius(new, d) == pytest.approx(free_radius(rows, d), abs=1.5e-5)
    assert LR.lead_rows(new, 12) == new                                                          # a second pass changes nothing (two sets of 12 now)
    assert LR.lead_rows(rows[:5], 12) == rows[:5]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(LR.ENV, raising=False)
    assert not LR.on()
    monkeypatch.setenv(LR.ENV, "1")
    assert LR.on()


@pytest.mark.skipif(not os.path.exists(URDF), reason="the lab build is not on this machine")
def test_on_the_assets_own_plates():
    txt = open(URDF).read()
    blk = txt[txt.index('<link name="sample_port">'):]
    blk = blk[:blk.index("</link>")]
    rows = [(tuple(map(float, a.split())), tuple(map(float, b.split())), tuple(map(float, c.split())))
            for a, b, c in re.findall(r'<collision name="sample_port_luer_\d+">\s*<origin xyz="([^"]+)" rpy="([^"]+)" />\s*<geometry>\s*<box size="([^"]+)" />', blk)]
    assert len(rows) == 12
    out, facets = LR.lead_in([(r[0], LR.rpy_mat(*r[1]), r[2]) for r in rows])
    c0 = np.mean([r[0] for r in rows], 0)
    a = np.array([0.0, -1.0, 0.0])                                                               # the mouth looks along -y of the link (toward the robot)
    for (c, R, s), (c2, _R2, s2), (cf, Rf, sf) in zip([(np.array(r[0]), LR.rpy_mat(*r[1]), np.array(r[2])) for r in rows], out, facets):
        assert s2[0] == pytest.approx(s[0] - 0.0006, abs=2e-6) and float((c2 - c) @ a) == pytest.approx(-0.0003, abs=2e-6)      # shortened at the mouth end only
        inner = cf - Rf[:, 2] * sf[2] / 2                                                        # the facet's face toward the axis: its middle
        rad = inner - c0
        assert float(np.linalg.norm(rad - (rad @ a) * a)) == pytest.approx(0.002145 - 0.03 * 0.0006 + 0.0003, abs=1.5e-5)
        assert abs(float(Rf[:, 0] @ a) - np.sqrt(0.5)) < 0.02 and np.allclose(Rf.T @ Rf, np.eye(3), atol=1e-9)


# ---------------------------------------------------------------- the port's fit (bores._hold_in_port) on stand-ins
class MJ:
    def __init__(self):
        self.on = {}

    def joint_on(self, iid, link, n, d, asset_slot=None):
        self.on[n] = d

    def joint_off(self, n):
        self.on.pop(n, None)


@pytest.mark.parametrize("flag, want", [("0", False), ("1", True)])
def test_the_cone_holds_a_tip_pushed_home_by_a_hand(monkeypatch, flag, want):
    import sys
    import types

    from rua.host2.room import bores as BO

    monkeypatch.setenv("HOST2_PORT_FIT", flag)
    st = {"held": True, "seated": True}
    mods = {n: types.ModuleType(n) for n in ("matterix_tasks", "matterix_tasks.chemlab_embodied", "matterix_tasks.chemlab_embodied.god_assist",
                                             "matterix_tasks.chemlab_embodied.hang_judge", "matterix_tasks.chemlab_embodied.skills_mount")}
    mods["matterix_tasks.chemlab_embodied.god_assist"]._write_pose = lambda ex, name, p, q: None
    mods["matterix_tasks.chemlab_embodied.hang_judge"]._mount_offsets = lambda inner, n, t: {"seated": st["seated"]}
    mj = MJ()
    mods["matterix_tasks.chemlab_embodied.skills_mount"].MountJoints = lambda inner: mj
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
        if n.count("."):
            monkeypatch.setattr(mods[n.rsplit(".", 1)[0]], n.rsplit(".", 1)[1], m, raising=False)
    inner = types.SimpleNamespace(step_hook=None, held=lambda n: st["held"], hand_grips=lambda: ({"syr"} if st["held"] else set()), pose=lambda n: ((0.0, 0.0, 0.0), (0, 0, 0, 1)))
    mi = {"iid": "ic", "link": "base_link", "slot": "injection_port", "data": {"joint": "Luer slip", "hold": "fit"}}
    state = {"ports": {"syr": [("syringe_2ml_1", {"instrument": "ic", "slot": "injection_port"}, [0.0, 0.0, 0.0])]}, "live": lambda cid, n, loc: (object(), mi)}
    BO._hold_in_port(inner, state)
    inner.step_hook(inner)                                   # the hand has pushed the tip home and still holds the barrel
    assert ("syr" in mj.on) is want
    inner.step_hook(inner)                                   # ... and the hand that pushed does not take it off again
    assert ("syr" in mj.on) is want
    st["held"] = False
    inner.step_hook(inner)                                   # the hand lets go: held by the cone either way (old rule: from this look on)
    assert "syr" in mj.on
    inner.step_hook(inner)
    st["held"] = True
    inner.step_hook(inner)                                   # a later grip takes it out, as before
    assert "syr" not in mj.on
    inner.step_hook(inner)                                   # ... and while that hand draws it out of the cone the fit does not come back
    assert "syr" not in mj.on
    st["seated"] = False
    inner.step_hook(inner)                                   # out of the seat
    st["seated"] = True
    inner.step_hook(inner)                                   # pushed home again by the hand: as the first time
    assert ("syr" in mj.on) is want


def test_on_a_stage():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.CreateInMemory()
    root = "/World/Articulations_Equipment_thermo_dionexintegrion"
    par = UsdGeom.Xform.Define(st, root + "/Geometry/base_link/urdf_collision_proxies").GetPrim()
    rows = cone()[:12]
    for i, (c, rpy, s) in enumerate(rows):
        p = UsdGeom.Cube.Define(st, par.GetPath().AppendChild(f"sample_port__collision_{i:04d}")).GetPrim()
        UsdGeom.Cube(p).GetSizeAttr().Set(1.0)
        UsdPhysics.CollisionAPI.Apply(p)
        p.CreateAttribute("physxCollision:contactOffset", __import__("pxr").Sdf.ValueTypeNames.Float).Set(0.0005)
        E = (LR.rpy_mat(*rpy) * np.array(s)).T
        UsdGeom.Xformable(p).AddTransformOp().Set(Gf.Matrix4d(*E[0], 0.0, *E[1], 0.0, *E[2], 0.0, *c, 1.0))
    UsdGeom.Cylinder.Define(st, par.GetPath().AppendChild("sample_port__collision_0012"))
    assert LR.repair(st, root, "thermo_dionexintegrion") == 12

    def boxes():
        out = []
        for p in Usd.PrimRange(st.GetPrimAtPath(root)):
            if p.IsA(UsdGeom.Cube):
                m = np.array(UsdGeom.Xformable(p).GetLocalTransformation())
                s = np.linalg.norm(m[:3, :3], axis=1)
                out.append((p, tuple(m[3, :3]), LR.mat_rpy((m[:3, :3] / s[:, None]).T), tuple(s)))
        return out

    B = boxes()
    assert len(B) == 24 and sum(p.GetName().endswith("_lead") for p, *_ in B) == 12
    assert all(p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.0005) for p, *_ in B)
    want = LR.lead_rows(cone(), 12)
    got = [b[1:] for b in B]
    for d in (0.00002, 0.0003, 0.002, 0.0075):                                                   # the stage's boxes = the description's rows
        assert free_radius(got, d) == pytest.approx(free_radius(want[:12] + want[13:], d), abs=1.5e-5)
