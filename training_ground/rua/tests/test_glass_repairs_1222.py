"""the NanoAssemblr Ignite's tube clips open to the front, the Mya 4's reflux insert set aside (rua/host2/glass_repairs.py)."""
from rua import where as WH
import math
import os

import numpy as np
import pytest

from rua.host2 import glass_repairs as GR

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_articulated")
USD = {GR.IGNITE: f"{DATA}/{GR.IGNITE}/model_1/model.usda", GR.MYA4: f"{DATA}/{GR.MYA4}/model_5/model.usda"}


def ring(cx):
    return [((cx + GR.CLIP["r_mid"] * math.cos(a), GR.CLIP["r_mid"] * math.sin(a), 0.0), (0.0, 0.0, a), GR.CLIP["plate"]) for a in np.radians(np.arange(0, 360, 45))]


def test_the_rings_open_to_the_front():
    other = ((0.0, 0.03, 0.0), (0.0, 0.0, 0.0), (0.08, 0.02, 0.01))
    rows = ring(-0.02) + ring(0.02) + [other]
    r = GR.clip_rows(rows)
    assert len(r) == 11 and r[-1] == other                                          # 3 of 8 plates gone per ring, nothing else touched
    assert all(x[0][1] - 0.5 * x[2][1] >= -1e-9 for x in r[:-1] if abs(x[1][2]) < 1e-6 or abs(abs(x[1][2]) - math.pi) < 1e-6)     # the side plates end at the ring's middle
    assert min(x[0][1] for x in r[:-1]) > 0.0                                       # nothing is left in front of the tubes' axes
    assert GR.clip_rows(r) == r                                                     # a second pass changes nothing


def test_the_setting(monkeypatch):
    monkeypatch.delenv(GR.ENV, raising=False)
    assert not GR.on() and GR.zones() == (3,)
    monkeypatch.setenv(GR.ENV, "1")
    monkeypatch.setenv("HOST2_GLASS_MYA4_ZONES", "1,3 9")
    assert GR.on() and GR.zones() == (1, 3)
    monkeypatch.delenv("HOST2_GLASS_CLIP_GIVES", raising=False)
    assert not GR.gives_on()                                                        # the hold rule has its own switch, off
    monkeypatch.setenv("HOST2_GLASS_MYA4_ZONES", "")
    assert GR.zones() == ()                                                         # the Mya 4 left as it is


def stage_of(iid):
    from pxr import Usd, UsdGeom

    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + iid
    UsdGeom.Xform.Define(st, root).GetPrim().GetReferences().AddReference(USD[iid])
    return st, root


@pytest.mark.skipif(not os.path.exists(USD[GR.IGNITE]), reason="the lab build is not on this machine")
def test_on_the_ignite_itself():
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    st, root = stage_of(GR.IGNITE)
    assert GR.repair_ignite(st, root) == {"plates_out": 6, "plates_cut": 4, "drawn_faces_out": 320}
    xc, fr = UsdGeom.XformCache(), st.GetPrimAtPath(root + "/" + GR.CLIP["at"])
    n = 0
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Cube) or "sample_arm__collision" not in p.GetName() or not p.IsActive():
            continue
        M = GR._rel(xc, p, fr)
        c = M[3, :3]
        if GR.ring_of(c) is None:
            continue
        n += 1
        half = 0.5 * float(UsdGeom.Cube(p).GetSizeAttr().Get()) * np.abs(M[:3, :3]).sum(0)
        assert c[1] - half[1] > -1e-4                                               # every ring plate left is behind the tubes' axes
    assert n == 10


@pytest.mark.skipif(not os.path.exists(USD[GR.MYA4]), reason="the lab build is not on this machine")
def test_on_the_mya4_itself(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import UsdGeom

    monkeypatch.delenv("HOST2_GLASS_MYA4_ZONES", raising=False)
    st, root = stage_of(GR.MYA4)
    assert GR.repair_mya4(st, root) == {"insert_3": 5}
    xc = UsdGeom.XformCache()
    at = lambda n: np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(root + "/Geometry/root/" + n)))[3, :3]  # noqa: E731
    assert np.allclose(at("reflux_insert_3"), GR.ASIDE[3], atol=1e-5) and np.allclose(at("reflux_insert_2"), GR.SEAT[2], atol=1e-5)


def test_a_mya4_without_the_insert_is_left_alone(monkeypatch):
    """lab 1 gc_monitored_ester: that lab's Mya 4 has no insert prim in zone 3; the repair raised.  Now: nothing found = nothing to do."""
    pytest.importorskip("pxr")
    from pxr import Usd

    monkeypatch.delenv("HOST2_GLASS_MYA4_ZONES", raising=False)
    st, root = stage_of(GR.MYA4)
    for path in [q.GetPath() for q in Usd.PrimRange(st.GetPrimAtPath(root)) if q.GetName().startswith("reflux_insert_3")]:
        q = st.GetPrimAtPath(path)                                # (a child of a part already switched off is gone)
        if q and q.IsValid() and q.IsActive():
            q.SetActive(False)
    assert GR.repair_mya4(st, root) == {"insert_3": 0}


class _Follow:
    def __init__(self, iid, link, on=True):
        self.slots = [{"iid": iid, "link": link}]
        self.joints = {"tube": {"slot": 0, "on": on}}


def test_the_clip_gives_a_tube_to_the_fingers_that_grip_it():
    f = _Follow(GR.IGNITE, GR.CLIP["link"])
    assert GR.gives(f, "tube", True, set())                                         # the build's own answer stands
    assert not GR.gives(f, "tube", False, set()) and not GR.gives(f, "tube", False, {"other"})
    assert GR.gives(f, "tube", False, {"tube"})                                     # gripped in the clip: let go
    f.joints["tube"]["on"] = False
    assert GR.gives(f, "tube", False, {"tube"})                                     # and it stays let go while the fingers grip
    assert not GR.gives(f, "tube", False, set()) and not GR.gives(f, "tube", False, {"tube"})       # let go of: the clip may catch it again
    assert not GR.gives(_Follow("thermo_dionexintegrion", "tray"), "tube", False, {"tube"})         # no other hold of the lab is touched
    assert not GR.gives(_Follow(GR.IGNITE, "lid"), "tube", False, {"tube"})
