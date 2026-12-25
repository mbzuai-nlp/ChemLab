"""the whole shapes of a vial that only the finger ends meet (rua/host2/one_wall.py, HOST2_ONE_WALL) are no part of the room the way finder looks at (rua/bodies/_twohand/roomshapes.py), nor of what a
held vial meets (rua/host2/held_met.py): they are solid from side to side, and with them the vial's mouth was shut: a tip was led round the vial it was to go into (12 of 12 moves, 6 vials knocked over)."""
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("pxr")
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.host2 import held_met as HM  # noqa: E402
from rua.host2 import one_wall as OW  # noqa: E402
from rua.tests.test_one_wall_1225 import K2, clean, have, room  # noqa: E402,F401


def inside(rs, p):
    """the names of the pieces in which the point p (the vial's own frame, which is the world here) lies"""
    out = []
    for k in range(len(rs.rows)):
        kind, planes, *_r = rs.shape(int(k))
        if kind == RS.HULL and (planes[:, :3] @ np.asarray(p, float) <= planes[:, 3]).all():
            out.append(rs.rows[k][0])
    return out


def test_one_mark_in_both_files():
    assert RS.FINGERS_ONLY == OW.MARK                                       # a body's file imports nothing of the host


@have
@pytest.mark.parametrize("round_", ["0", "1"])
def test_the_open_vial_is_open_for_the_way_finder(monkeypatch, round_):
    monkeypatch.setenv(OW.ROUND_ENV, round_)
    st, p = room("body")
    was = RS.RoomShapes(st)
    d = OW.build(st, p, OW.KINDS[K2]["body"])
    now = RS.RoomShapes(st)
    assert len(d["whole"]) == 2 and now.info["fingers_only"] == 2 and was.info["fingers_only"] == 0
    assert [r[0] for r in now.rows] == [r[0] for r in was.rows] and np.allclose(now.centre, was.centre) and np.allclose(now.half, was.half)       # the picture of before, wall and all
    for z in (0.008, 0.015, 0.024, 0.029):                                  # down the middle of the body and the neck: nothing
        assert inside(now, (0.0, 0.0, z)) == []
    st.GetPrimAtPath(d["whole"][0]).RemoveProperty(OW.MARK)                 # what it was: a full block of glass
    shut = RS.RoomShapes(st)
    assert shut.info["fingers_only"] == 1 and len(shut.rows) == len(was.rows) + 1
    if round_ == "0":
        assert inside(shut, (0.0, 0.0, 0.015)) == [d["whole"][0]]


@have
def test_a_held_vial_is_its_staves(monkeypatch):
    st, p = room("body")
    ctx = types.ModuleType("omni.usd")
    ctx.get_context = lambda: NS(get_stage=lambda: st)
    omni = sys.modules.get("omni") or types.ModuleType("omni")
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", ctx)
    monkeypatch.setattr(omni, "usd", ctx, raising=False)
    inner = lambda: NS(env=NS(scene={"v": NS(cfg=NS(prim_path="/World/envs/env_.*/v_body"))}))      # noqa: E731
    was = HM.boxes(inner(), "v")
    OW.build(st, p, OW.KINDS[K2]["body"])
    now = HM.boxes(inner(), "v")
    assert len(now) == len(was) == 37 and all(np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]) for a, b in zip(now, was))
