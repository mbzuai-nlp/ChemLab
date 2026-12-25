"""the diffractometer's door handle with room behind it (rua/host2/xrd_door.py), the parts that need no simulator."""
from rua import where as WH
import math
import xml.etree.ElementTree as ET

import numpy as np

from rua.host2 import xrd_door as XD
from rua.tests import needs

URDF = f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_articulated/rigaku_miniflex600/controls/model.urdf"


def rows():
    """The door's rows as the build's parser makes them (st_geom._urdf): (xyz, rpy, size), a cylinder as (2r, 2r, length)."""
    needs.lab()
    out = []
    for c in next(l for l in ET.parse(URDF).getroot().findall("link") if l.get("name") == "door").findall("collision"):
        o, g = c.find("origin"), c.find("geometry")[0]
        xyz, rpy = (tuple(float(v) for v in (o.get(k) or "0 0 0").split()) for k in ("xyz", "rpy"))
        if g.tag == "box":
            out.append((xyz, rpy, tuple(float(v) for v in g.get("size").split())))
        else:
            r, ln = float(g.get("radius")), float(g.get("length"))
            out.append((xyz, rpy, (2 * r, 2 * r, ln)))
    return out


def test_default_off(monkeypatch):
    monkeypatch.delenv(XD.ENV, raising=False)
    assert not XD.on()
    monkeypatch.setenv(XD.ENV, "1")
    assert XD.on()


def test_the_asset_as_shipped_leaves_19_mm():
    assert abs(XD.room_behind(rows()) - XD.ROOM_WAS_M) < 5e-4


def test_moved_rows_leave_32_mm_and_only_the_handle_changes():
    r0 = rows()
    r1, n = XD.moved_rows(r0)
    assert n == 3 and abs(XD.room_behind(r1) - XD.ROOM_M) < 5e-4
    same = [a == b for a, b in zip(r0, r1)]
    assert same.count(False) == 3 and same[0]                       # the leaf itself and the hinge pins stay
    for (xyz, rpy, size), (xyz0, _r, size0) in zip(r1, r0):
        if XD.which(xyz0) == "post":                                 # a post still starts on the leaf and now ends on the bar's axis
            assert abs(abs(rpy[0]) - math.pi / 2) < 0.01
            assert abs((xyz[1] + size[2] / 2) - (xyz0[1] + size0[2] / 2)) < 1e-9
            assert abs((xyz[1] - size[2] / 2) - (XD.BAR[0][1] - XD.SHIFT_M)) < 1e-3


def test_twice_is_once():
    r1, _ = XD.moved_rows(rows())
    r2, n = XD.moved_rows(r1)
    assert n == 0 and r2 == r1


def test_boxes_on_the_stage_move_the_same_way():
    lo, hi = XD.moved(np.array([-0.513, -0.051, -0.035]), np.array([-0.497, -0.035, 0.085]), "bar")
    assert np.allclose(hi - lo, [0.016, 0.016, 0.12]) and abs(lo[1] + 0.064) < 1e-9
    lo, hi = XD.moved(np.array([-0.511, -0.043, -0.041]), np.array([-0.499, -0.014, -0.029]), "post")
    assert abs(hi[1] + 0.014) < 1e-9 and abs(lo[1] + 0.056) < 1e-9


# ---- 12-23: value 2: the same handle, and the door is asked of the hand -------------------------------------------------------------
CALC, CUO = "l6_lab3_calcination", "l6_lab3_cuo_reduction"
CALL = ("rigaku_miniflex600_external_cooling", "access.set_door_angle")


def test_two_gives_the_door_to_the_hand(monkeypatch):
    from rua.host2.labtask import expand as EXP
    monkeypatch.delenv("HOST2_HAND_PARTS_ALL", raising=False)
    for v, on, hand in (("0", False, False), ("1", True, False), ("2", True, True)):
        monkeypatch.setenv(XD.ENV, v)
        assert (XD.on(), XD.hands()) == (on, hand) and (EXP.waiting(*CALL) == "") is hand
        assert EXP.waiting(*CALL, covers="parr_4591") and EXP.waiting(*CALL, covers="parr_4591," + XD.WORD) == ""      # the simulator's word goes before this process's own setting


def test_the_plan_takes_the_list_of_the_setting():
    from rua.rl_lab import fleet as F
    base = {f"HOST2_{k}": "0" for k in ("PARTS_TOLD", "PARR_VENT", "GC_SAMPLER", "RIGHT_LEAF")}
    n = lambda t, **k: F.verb_list(file=F.verbs_file(t, dict(base, HOST2_HAND_PARTS="1", HOST2_COVER_REPAIR="parr_4591,antonpaar_autosorb6100", **k)))      # noqa: E731
    for t in (CALC, CUO):
        a, b = n(t, HOST2_XRD_DOOR="1"), n(t, HOST2_XRD_DOOR="2")
        assert n(t, HOST2_XRD_DOOR="0") == a and [v for v in b if "miniflex" not in str(v).lower() or v["verb_class"] != "door"] and len(b) == len(a) + NEW[t]
        key = lambda v: (v["verb_class"], v["key"])      # noqa: E731
        rest = [key(v) for v in b if not (v["verb_class"] == "door" and "miniflex" in v["key"].lower())]
        assert [x.split("|", 1)[-1] for _c, x in rest] == [key(v)[1].split("|", 1)[-1] for v in a]                      # nothing else comes, goes or changes its place


NEW = {CALC: 4, CUO: 4}


def test_a_simulator_with_another_value_stops_the_driver():
    from rua.rl_lab import fleet as F
    plan = {"HOST2_HAND_PARTS": "1", "HOST2_COVER_REPAIR": "parr_4591", "HOST2_XRD_DOOR": "2", "HOST2_PARR_VENT": "0", "HOST2_PARTS_TOLD": "0", "HOST2_RIGHT_LEAF": "0", "HOST2_GC_SAMPLER": "0"}
    h = {"hand_parts": "1", "parts_told": "0", "right_leaf": "0", "gc_sampler": "0", "room_inventory": None, "covers": "parr_4591," + XD.WORD}
    assert F.other_lab(CUO, plan, h) == ""
    assert "verb list" in F.other_lab(CUO, plan, dict(h, covers="parr_4591")) and "verb list" in F.other_lab(CUO, dict(plan, HOST2_XRD_DOOR="1"), h)
