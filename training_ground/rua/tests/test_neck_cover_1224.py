"""what a closed cap covers of a neck does not meet the hands (rua/host2/neck_cover.py, HOST2_NECK_COVER)."""
from rua import where as WH
import os

import numpy as np
import pytest

from rua.host2 import cap_home as CH
from rua.host2 import neck_cover as NC

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")
have = pytest.mark.skipif(not os.path.isfile(os.path.join(DATA, "labware_index.json")), reason="the build's library is not here")


def stave(z0, z1, r0=0.017, r1=0.0204, a0=0.0, a1=0.4, lean=0.0):
    """A ring segment of 8 points: 4 at z0, 4 at z1 (the upper ones `lean` further out)."""
    c = lambda r, a, z: [r * np.cos(a), r * np.sin(a), z]       # noqa: E731
    return np.array([c(r0, a0, z0), c(r1, a0, z0), c(r1, a1, z0), c(r0, a1, z0), c(r0 + lean, a0, z1), c(r1 + lean, a0, z1), c(r1 + lean, a1, z1), c(r0 + lean, a1, z1)])


def pieces(stage):
    """{name: points in the body's frame} of the stage's collision meshes."""
    from pxr import Usd, UsdGeom

    top = stage.GetDefaultPrim()
    inv = np.linalg.inv(np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    out = {}
    for p in Usd.PrimRange(top):
        if p.IsA(UsdGeom.Mesh) and "PhysicsCollisionAPI" in p.GetAppliedSchemas():
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv
            P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
            out[str(p.GetPath())] = (np.c_[P, np.ones(len(P))] @ M)[:, :3]
    return out


def test_the_setting(monkeypatch, capsys):
    monkeypatch.delenv(NC.ENV, raising=False)
    assert NC.chosen() == () and not NC.on()
    monkeypatch.setenv(NC.ENV, "0")
    assert not NC.on()
    monkeypatch.setenv(NC.ENV, "1")
    assert NC.chosen() == tuple(CH.ROWS) and NC.on()
    monkeypatch.setenv(NC.ENV, "nalgene_wm_hdpe_250ml")
    assert NC.chosen() == ("nalgene_wm_hdpe_250ml",)
    monkeypatch.setenv(NC.ENV, "nalgene_wm_hdpe_250ml,no_such_kind")
    assert NC.chosen() == () and "no_such_kind" in capsys.readouterr().out


def test_cut_below_above_and_through():
    assert NC.cut(stave(0.100, 0.114), 0.114)[0] == "below"
    assert NC.cut(stave(0.114, 0.128), 0.114)[0] == "above"
    P = stave(0.106, 0.128, lean=0.002)
    how, lo, up = NC.cut(P, 0.114)
    assert how == "cut" and lo.shape == up.shape == P.shape
    assert np.allclose(lo[:4], P[:4]) and np.allclose(up[4:], P[4:]), "the far layers stay where they were"
    assert np.allclose(lo[4:, 2], 0.114) and np.allclose(up[:4, 2], 0.114) and np.allclose(lo[4:], up[:4]), "both parts end in the same cut"
    t = (0.114 - 0.106) / (0.128 - 0.106)
    assert np.allclose(lo[4:, :2], P[:4, :2] + t * (P[4:, :2] - P[:4, :2])), "the cut lies on the stave's own edges"


def test_a_piece_that_is_no_stave_is_left_whole():
    P = np.vstack([stave(0.106, 0.128), [[0.018, 0.001, 0.117]]])
    assert NC.cut(P, 0.114)[0] == "whole"


def test_room_of():
    assert NC.room_of("/World/envs/env_3/RigidObjects_Labware_std_cu_1000") == "/World/envs/env_3"
    assert NC.room_of("/World/Robot") == ""


@have
@pytest.mark.parametrize("kind", list(CH.ROWS))
@pytest.mark.parametrize("raised", [False, True])
def test_the_body(kind, raised, monkeypatch):
    """The library's own files, as shipped and with cap_home's longer neck: over the closed cap's rim only covered pieces, below it only the others; the solid body as a whole
    is the same; only the covered pieces are filtered, against the hands' links alone."""
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics

    z = CH.ROWS[kind]["seat"]
    body = Usd.Stage.Open(os.path.join(DATA, kind, "body.usda"))
    root = str(body.GetDefaultPrim().GetPath())
    if raised:
        CH.raise_mouth(body, root, kind)
    old = pieces(body)
    got = NC.cover(body, root, kind)
    new = pieces(body)
    assert got["cut"] + got["above"] >= 1 and len(got["covered"]) == got["cut"] + got["above"], got
    assert got["whole"] == [], f"pieces that cross the rim and could not be cut: {got['whole']}"
    assert len(new) == len(old) + got["cut"]
    for path, Q in new.items():
        if path in got["covered"]:
            assert Q[:, 2].min() >= z - 2e-4, path
        else:
            assert Q[:, 2].max() <= z + 2e-4, path
    top = lambda d: max(P[:, 2].max() for P in d.values())      # noqa: E731
    rad = lambda d, a, b: max((np.hypot(P[:, 0], P[:, 1])[(P[:, 2] >= a) & (P[:, 2] <= b)].max() if ((P[:, 2] >= a) & (P[:, 2] <= b)).any() else 0.0) for P in d.values())      # noqa: E731
    assert top(new) == pytest.approx(top(old), abs=1e-6), "the mouth stays where it was"
    assert rad(new, 0, 1) == pytest.approx(rad(old, 0, 1), abs=1e-6)
    for path, P in old.items():                                   # a cut piece: its two parts together span what it spanned
        if path + "_covered" in new:
            both = np.vstack([new[path], new[path + "_covered"]])
            assert both[:, 2].min() == pytest.approx(P[:, 2].min(), abs=1e-6) and both[:, 2].max() == pytest.approx(P[:, 2].max(), abs=1e-6)
            assert abs(np.hypot(both[:, 0], both[:, 1]).max() - np.hypot(P[:, 0], P[:, 1]).max()) < 1e-5
            a, b = body.GetPrimAtPath(path), body.GetPrimAtPath(path + "_covered")
            assert b.GetAttribute("physics:approximation").Get() == a.GetAttribute("physics:approximation").Get()
            assert list(UsdGeom.Mesh(b).GetFaceVertexIndicesAttr().Get()) == list(UsdGeom.Mesh(a).GetFaceVertexIndicesAttr().Get())
    # the hands: two links of a robot in the same room, one other body
    for n in ("left_hand_thumb_2_link", "right_hand_index_1_link", "left_elbow_link"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(body, f"/Robot/{n}").GetPrim())
    monkeypatch.setattr(NC, "COVERED", {"": list(got["covered"])})
    monkeypatch.setattr(NC, "HANDS", {})
    out = NC.hands_spawned("/Robot", body)
    assert out["hand_links"] == 2 and out["pairs"] == 2 * len(got["covered"])
    for path in new:
        rel = body.GetPrimAtPath(path).GetRelationship("physics:filteredPairs")
        t = sorted(str(x) for x in rel.GetTargets()) if rel else []
        assert t == (["/Robot/left_hand_thumb_2_link", "/Robot/right_hand_index_1_link"] if path in got["covered"] else []), path
    again = NC.cover(body, root, kind)
    assert again["cut"] == 0 and again["whole"] == [], "a second pass cuts nothing more"


class _Cfg:
    cap, capture_radial_m, capture_axial_m, thread_start_m = "std_cu_1000_cap", 0.012, 0.02, 0.005


class _T(list):
    def tolist(self):
        return list(self)


class _Sem:
    """What neck_cover reads of a cap's rule: on[e], seat_pose_w(), _cap.data.root_link_pos_w[e], cfg, step."""

    def __init__(self, on, cap_at):
        self.cfg, self.on, self.steps, self.q = _Cfg(), [on], 0, [0.0, 0.0, 0.0, 1.0]
        self._cap = type("C", (), {"data": type("D", (), {"root_link_pos_w": [_T(cap_at)]})()})()

    def seat_pose_w(self):
        return [_T([1.0, 2.0, 0.114])], [_T(self.q)]          # (x, y, z, w)

    def step(self):
        self.steps += 1


def test_covers_on_the_thread_and_not_beside_or_above():
    assert NC.covers(_Sem(True, [9.0, 9.0, 9.0]), 0), "screwed on: wherever the body is read"
    assert NC.covers(_Sem(False, [1.0, 2.0, 0.119]), 0), "off, on the thread's start"
    assert NC.covers(_Sem(False, [1.004, 2.0, 0.116]), 0)
    assert NC.covers(_Sem(False, [1.0, 2.0, 0.114 + 0.019]), 0), "held over the mouth, inside the rule's own zone"
    assert not NC.covers(_Sem(False, [1.0, 2.0, 0.114 + 0.021]), 0), "lifted out of the zone"
    assert not NC.covers(_Sem(False, [1.013, 2.0, 0.119]), 0), "beside the axis"
    assert not NC.covers(_Sem(False, [1.105, 2.0, 0.100]), 0), "laid down beside the bottle"
    s = _Sem(False, [1.0, 2.0, 0.119])
    s.q = [0.0, 0.0, 0.9238795, 0.3826834]              # the bottle turned 135 deg about its own axis: the axis is the same
    assert NC.covers(s, 0)
    s.q = [0.7071068, 0.0, 0.0, 0.7071068]              # the bottle lying on its side: a cap 5 mm "up" in the room is beside its axis, not on its thread
    s._cap.data.root_link_pos_w[0] = _T([1.0, 2.0, 0.114 + 0.020])
    assert not NC.covers(s, 0)
    s._cap.data.root_link_pos_w[0] = _T([1.0, 2.0 - 0.005, 0.114])          # 5 mm along the lying bottle's axis (its z points to -y)
    assert NC.covers(s, 0)
    s._cap = None
    assert not NC.covers(s, 0)


def test_the_setting_s_two_forms(monkeypatch):
    monkeypatch.setenv(NC.ENV, "nalgene_wm_hdpe_250ml")
    assert NC.by_state() and NC.chosen() == ("nalgene_wm_hdpe_250ml",)
    monkeypatch.setenv(NC.ENV, "always:nalgene_wm_hdpe_250ml")
    assert NC.on() and not NC.by_state() and NC.chosen() == ("nalgene_wm_hdpe_250ml",)
    monkeypatch.setenv(NC.ENV, "always")
    assert NC.on() and not NC.by_state() and NC.chosen() == tuple(CH.ROWS)
    monkeypatch.setenv(NC.ENV, "1")
    assert NC.by_state()
    monkeypatch.setenv(NC.ENV, "0")
    assert not NC.by_state() and not NC.on()


@have
def test_the_pieces_follow_the_cap(monkeypatch, capsys):
    """While the cap is on the covered pieces are no colliders, with the cap away they are; nothing else of the body is written; taken off, all are colliders."""
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdPhysics

    kind = "nalgene_wm_hdpe_250ml"
    body = Usd.Stage.Open(os.path.join(DATA, kind, "body.usda"))
    root = str(body.GetDefaultPrim().GetPath())
    CH.raise_mouth(body, root, kind)
    got = NC.cover(body, root, kind)
    en = lambda: {str(p.GetPath()): p.GetAttribute("physics:collisionEnabled").Get() for p in Usd.PrimRange(body.GetDefaultPrim()) if "PhysicsCollisionAPI" in p.GetAppliedSchemas()}      # noqa: E731
    before = en()
    sem = _Sem(True, [1.0, 2.0, 0.114])
    r = NC.Row(sem, 0, got["covered"], body, "std_cu_1000")
    sem.step = r.step
    sem.step()
    now = en()
    assert sem.steps == 1 and all(now[c] is False for c in got["covered"]) and {k: v for k, v in now.items() if k not in got["covered"]} == {k: v for k, v in before.items() if k not in got["covered"]}
    sem.on[0] = False                                   # unscrewed, still on the mouth
    sem.step()
    assert all(en()[c] is False for c in got["covered"])
    sem._cap.data.root_link_pos_w[0] = _T([1.105, 2.0, 0.100])          # laid down beside: seen at the next look
    for _ in range(NC.EVERY + 1):
        sem.step()
    assert all(en()[c] is True for c in got["covered"]) and r.changes == 2
    sem._cap.data.root_link_pos_w[0] = _T([1.0, 2.0, 0.119])            # back on the thread
    for _ in range(NC.EVERY + 1):
        sem.step()
    assert all(en()[c] is False for c in got["covered"]) and r.changes == 3
    NC.uninstall([r])
    assert all(en()[c] is True for c in got["covered"]) and "step" not in sem.__dict__
    assert "covers the neck" in capsys.readouterr().out
