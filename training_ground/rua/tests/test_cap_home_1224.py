"""the necks of the short-built screw-cap vessels reach the lid of their closed cap (rua/host2/cap_home.py, HOST2_CAP_HOME)."""
from rua import where as WH
import copy
import json
import math
import os

import numpy as np
import pytest

from rua.host2 import cap_home as CH

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")
have = pytest.mark.skipif(not os.path.isfile(os.path.join(DATA, "labware_index.json")), reason="the build's library is not here")


def table():
    with open(os.path.join(DATA, "labware_index.json"), encoding="utf-8") as f:
        return json.load(f)


def pieces(stage, collision):
    """[points in the body's frame] of the stage's meshes."""
    from pxr import Usd, UsdGeom

    top = stage.GetDefaultPrim()
    inv = np.linalg.inv(np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    out = []
    for p in Usd.PrimRange(top):
        if p.IsA(UsdGeom.Mesh) and ("PhysicsCollisionAPI" in p.GetAppliedSchemas()) == collision:
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv
            P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
            out.append((np.c_[P, np.ones(len(P))] @ M)[:, :3])
    return out


def test_the_setting(monkeypatch):
    monkeypatch.delenv(CH.ENV, raising=False)
    assert not CH.on()
    for v, want in (("0", False), ("1", True), ("", False), ("yes", False)):
        monkeypatch.setenv(CH.ENV, v)
        assert CH.on() is want
    assert CH.kind_of("/x/chemsim_labware/falcon_tube_15ml/body.usda") == "falcon_tube_15ml"
    for other in ("/x/chemsim_labware/falcon_tube_15ml/cap.usda", "/x/chemsim_labware/duran_gl45_100ml_clear/body.usda", "", None, "body.usda"):
        assert CH.kind_of(other) is None


def test_the_mouth_ends_under_the_lid_and_the_total_stays():
    for k, r in CH.ROWS.items():
        up = CH.rise_m(r)
        lid = r["total"] - r["seat"] - r["depth"]
        assert 0.005 < up < 0.011 and 0.001 < lid <= 0.0031, k
        assert r["mouth"] + up == pytest.approx(r["total"] - lid - CH.LINER_M, abs=1e-6)
        assert r["mouth"] + up - r["seat"] >= 0.010                        # neck inside the closed cap
    r = CH.ROWS["falcon_tube_15ml"]
    assert r["mouth"] + CH.rise_m(r) == pytest.approx(0.118, abs=5e-4)     # the tube alone, cited, not used to make the row


@have
def test_the_rows_are_the_library_s():
    t = table()
    for k, r in CH.ROWS.items():
        e = t["labware." + k]
        cap = t[e["cap_asset"]]
        assert (e["mouth_height_m"], e["height_m"], e["cap_seat_m"][2]) == pytest.approx((r["mouth"], r["mouth"], r["seat"]), abs=1e-6)
        assert r["seat"] + cap["height_m"] == pytest.approx(r["total"], abs=1e-6)


@have
def test_the_table_once_and_nothing_else():
    t = table()
    was = copy.deepcopy(t)
    assert CH.rows_into(t) == len(CH.ROWS) and CH.rows_into(t) == 0
    for k, e in t.items():
        if k.split(".", 1)[-1] not in CH.ROWS:
            assert e == was[k]
            continue
        up, w = CH.rise_m(CH.ROWS[k.split(".", 1)[-1]]), was[k]
        assert {a for a in e if e[a] != w.get(a)} == {"mouth_height_m", "height_m", "interior", "frames", CH.MARK}
        assert e["height_m"] - w["height_m"] == pytest.approx(up, abs=2e-5) and e["interior"]["height_m"] - w["interior"]["height_m"] == pytest.approx(up, abs=2e-5)
        assert {f for f in e["frames"] if e["frames"][f] != w["frames"][f]} == {"place", "pre_place", "post_place"}       # grasp and recap frames stay
        assert e["cap_seat_m"] == w["cap_seat_m"] and e["closure"] == w["closure"] and e["grasp_height_m"] == w["grasp_height_m"]


@have
def test_another_correction_wins(capsys):
    t = table()
    t["labware.falcon_tube_15ml"]["cap_seat_m"] = [0.0, 0.0, 0.1]
    assert CH.rows_into(t) == len(CH.ROWS) - 1
    assert t["labware.falcon_tube_15ml"]["height_m"] == 0.1105 and "left as found" in capsys.readouterr().out
    assert CH.rows_into({}) == 0 and CH.rows_into(None) == 0


def test_lift_moves_the_ring_only():
    P, n = CH.lift([[0, 0, 0.0], [0.01, 0, 0.09], [0.01, 0, 0.1], [0, 0.01, 0.1]], 0.1, 0.01)
    assert n == 2 and P[:, 2].tolist() == pytest.approx([0.0, 0.09, 0.11, 0.11]) and P[2, 0] == 0.01


@have
@pytest.mark.parametrize("kind", list(CH.ROWS))
def test_the_body(kind):
    """The library's own files: the neck, drawn and solid, ends LINER_M under the closed cap's lid, inside its skirt, and nothing below the mouth moves."""
    Usd = pytest.importorskip("pxr.Usd")

    r = CH.ROWS[kind]
    body = Usd.Stage.Open(os.path.join(DATA, kind, "body.usda"))
    cap = Usd.Stage.Open(os.path.join(DATA, kind, "cap.usda"))
    old = {c: pieces(body, c) for c in (True, False)}
    got = CH.raise_mouth(body, str(body.GetDefaultPrim().GetPath()), kind)
    new = {c: pieces(body, c) for c in (True, False)}
    up = CH.rise_m(r)
    assert got["collision_pieces"] >= 12 and got["drawn_meshes"] >= 1 and got["up_mm"] == pytest.approx(1e3 * up, abs=0.06)
    lids = [P for P in pieces(cap, True) if np.hypot(*P.mean(0)[:2]) < 1e-4]
    wall = [P for P in pieces(cap, True) if np.hypot(*P.mean(0)[:2]) >= 1e-4]
    lid = r["seat"] + min(P[:, 2].min() for P in lids)
    face = min((P[:, :2] @ (P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2]))).min() for P in wall)
    for c in (True, False):
        for P, Q in zip(old[c], new[c]):
            ring = P[:, 2] >= r["mouth"] - CH.RING_M
            assert np.allclose(Q[~ring], P[~ring], atol=1e-6) and np.allclose(Q[ring] - P[ring], [0, 0, up], atol=1e-6)
        assert lid - max(Q[:, 2].max() for Q in new[c]) == pytest.approx(CH.LINER_M, abs=1.5e-4)
    neck = max(math.hypot(*q[:2]) for Q in new[True] for q in Q if q[2] > r["mouth"])
    assert neck < face, "the neck stands inside the cap's skirt"
    with pytest.raises(RuntimeError):
        CH.raise_mouth(body, str(body.GetDefaultPrim().GetPath()), kind)          # a body that is not the one of the row is left alone



def test_a_choice_of_kinds(monkeypatch, capsys):
    """the setting's value may name the kinds; 1 stays all eight, and a kind not named is as shipped (table and body)."""
    one = "nalgene_wm_hdpe_250ml"
    monkeypatch.setenv(CH.ENV, "1")
    assert CH.chosen() == tuple(CH.ROWS) and set(CH.rows()) == set(CH.ROWS)
    monkeypatch.setenv(CH.ENV, one)
    assert CH.on() and CH.chosen() == (one,) and list(CH.rows()) == [one]
    assert CH.kind_of(f"/x/chemsim_labware/{one}/body.usda") == one
    assert CH.kind_of("/x/chemsim_labware/falcon_tube_15ml/body.usda") is None and CH.kind_of("/x/chemsim_labware/nalgene_wm_hdpe_500ml/body.usda") is None
    idx = {"labware." + k: {"mouth_height_m": r["mouth"], "height_m": r["mouth"], "cap_seat_m": [0.0, 0.0, r["seat"]]} for k, r in CH.ROWS.items()}
    was = copy.deepcopy(idx)
    assert CH.rows_into(idx) == 1 and CH.rows_into(idx) == 0
    assert idx["labware." + one]["mouth_height_m"] == pytest.approx(0.128, abs=1e-6) and idx["labware." + one]["cap_seat_m"] == was["labware." + one]["cap_seat_m"]
    assert all(idx["labware." + k] == was["labware." + k] for k in CH.ROWS if k != one)
    monkeypatch.setenv(CH.ENV, f" {one} , falcon_tube_50ml,{one}")
    assert CH.chosen() == (one, "falcon_tube_50ml")
    for bad in ("nalgene_wm_hdpe_250", f"{one},no_such_kind", ","):
        monkeypatch.setenv(CH.ENV, bad)
        assert not CH.on() and CH.chosen() == ()
    assert "is no kind of the table" in capsys.readouterr().out
    monkeypatch.delenv(CH.ENV, raising=False)
    assert not CH.on() and set(CH.rows()) == set(CH.ROWS)          # off: the tools and tests see the whole table
