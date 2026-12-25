"""rua/host2/stools.py: a stool in front of a work place stands aside, the stations it cut short have their whole width.  Offline."""
import copy

import pytest

from rua.host2 import bodies as B
from rua.host2 import stools as S
from rua.host2.room import LABS
from rua.host2.room import nav as N
from rua.host2.room.tables import Room
from rua.tests import needs

FREED = {"lab1": ("agilent_gc8890b", "ws_gc"), "lab2": ("mt_xpr204e", "pads_bench", "ws_weigh")}


def room(lab, monkeypatch, v):
    needs.lab()
    monkeypatch.setenv(S.ENV, v)
    return Room(LABS[lab])


def body():
    ad = B.get("unitree_g1d_dex3")
    fp = ad.footprint_m(None)
    return ad, fp, max(-fp[2], fp[3]) + 0.03


def width(r, name):
    """The free standing range (u, m) round the station's middle at the body's default distance, as far as a base verb may shift (0.8 m)."""
    ad, fp, rad = body()
    occ = N.Occupancy(r)
    ln = N.station_line(r, occ, name)
    (ox, oy), yaw = ln["origin_xy"], ln["facing_yaw"]
    out = []
    for i in range(-16, 17):
        p = ad.frame_from_front(ox, oy, 0.05 * i, ad.v_default, yaw, ln["direction_xy"])
        if occ.box_free(p, yaw, fp):
            out.append(round(0.05 * i, 2))
    return out


def test_off_changes_nothing(monkeypatch):
    for lab in ("lab1", "lab2"):
        r = room(lab, monkeypatch, "0")
        assert r.stools is None and not any("M_table" in i for i in r.items.values())
    assert room("lab3", monkeypatch, "1").stools is None


def test_value_names_labs(monkeypatch):
    assert room("lab1", monkeypatch, "lab2").stools is None and room("lab2", monkeypatch, "lab2").stools
    assert room("lab1", monkeypatch, "lab1,lab2").stools and room("lab1", monkeypatch, "1").stools


@pytest.mark.parametrize("lab", ["lab1", "lab2"])
def test_the_work_places_have_their_width(lab, monkeypatch):
    r0, r1 = room(lab, monkeypatch, "0"), room(lab, monkeypatch, "1")
    for s in FREED[lab]:
        a, b = width(r0, s), width(r1, s)
        assert min(a, default=9) > -0.8 and (min(b), max(b), len(b)) == (-0.8, 0.8, 33), (s, a, b)


@pytest.mark.parametrize("lab", ["lab1", "lab2"])
def test_only_the_stool_moves_and_it_stands_free(lab, monkeypatch):
    r0, r1 = room(lab, monkeypatch, "0"), room(lab, monkeypatch, "1")
    moved = [n for n in r1.items if r1.items[n]["M"] != r0.items[n]["M"]]
    assert moved == list(S.MOVED[lab]) and r0.colliders == r1.colliders
    it = r1.items[moved[0]]
    M = copy.deepcopy(r0.items[moved[0]]["M"])
    assert [r[:3] for r in it["M"]] == [[float(v) for v in r[:3]] for r in M] and it["M"][2][3] == M[2][3]
    x, y = it["M"][0][3], it["M"][1][3]
    for q in r1.colliders:                                             # nothing fixed inside the stool's outline (0.52 x 0.54 m, up to 0.56 m)
        if q["lo"][2] < 0.56 and q["hi"][2] > 0.03:
            assert q["hi"][0] < x - 0.27 or q["lo"][0] > x + 0.27 or q["hi"][1] < y - 0.27 or q["lo"][1] > y + 0.27, q["name"]


@pytest.mark.parametrize("lab", ["lab1", "lab2"])
def test_stage(lab, monkeypatch):
    needs.lab()
    from pxr import Usd, UsdGeom, UsdPhysics

    monkeypatch.setenv(S.ENV, "1")
    st = Usd.Stage.Open(LABS[lab]["stage"])
    (n, (prim, xy)), = S.MOVED[lab].items()
    p = st.GetPrimAtPath("/World" + prim)
    a = UsdGeom.XformCache().GetLocalToWorldTransform(p)
    out = S.build(st, "/World", LABS[lab])
    b = UsdGeom.XformCache().GetLocalToWorldTransform(p)
    assert out[n]["now"][:2] == [round(v, 4) for v in xy] and tuple(b.ExtractTranslation())[:2] == pytest.approx(xy)
    assert b.ExtractTranslation()[2] == a.ExtractTranslation()[2] and b.ExtractRotationMatrix() == a.ExtractRotationMatrix() and p.HasAPI(UsdPhysics.RigidBodyAPI)
    monkeypatch.setenv(S.ENV, "0")
    assert S.build(Usd.Stage.Open(LABS[lab]["stage"]), "/World", LABS[lab]) is None
