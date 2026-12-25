"""rua/host2/room/room_shift.py: a loose bottle of the room that is no task item stands aside for one task, behind a setting.  Offline."""
import json
from pathlib import Path

import pytest

from rua.host2.room import room_shift as RS

INV = Path(RS.__file__).parent / "inventories"
ENV = "HOST2_TUBE_PAN"


def inv(task):
    return json.loads((INV / f"{task}.json").read_text())


def test_off_is_the_room_as_shipped(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert RS.asked(inv("l6_lab2_icp_calibration")) == {}


def test_icp_moves_the_waste_bottle_only_with_the_setting(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    a = RS.asked(inv("l6_lab2_icp_calibration"))
    assert list(a) == ["waste_aq_weigh"]
    dx, dy = a["waste_aq_weigh"]
    assert 0.09 <= (dx * dx + dy * dy) ** 0.5 <= 0.45                       # a bottle slid aside on the same bench, not carried away
    assert "waste_aq_weigh" not in inv("l6_lab2_icp_calibration")["items"]   # no item of this task: no verb, amount or judge knows it


def test_the_water_panel_keeps_it(monkeypatch):
    """There the bottle is a task item (ws_weigh:P6, the tubes are poured into it): nothing asks for a move."""
    monkeypatch.setenv(ENV, "1")
    for t in ("l6_lab2_water_panel", "l6_lab2_water_panel.rack11", "l6_lab2_water_panel.pourfirst"):
        assert RS.asked(inv(t)) == {}


def test_plain_pair_and_zero(monkeypatch):
    monkeypatch.delenv("HOST2_NOT_SET_X", raising=False)
    q = {"room_shift": {"a": [0.1, -0.2], "b": {"by": [0.0, 0.0]}, "c": {"env": "HOST2_NOT_SET_X", "by": [1, 1]}, "d": {"by": [0, 0.3]}}}
    assert RS.asked(q) == {"a": (0.1, -0.2), "d": (0.0, 0.3)}


def test_build_moves_body_and_cap_and_leaves_task_items(monkeypatch):
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    st = Usd.Stage.CreateInMemory()
    for n, z in (("waste_aq_weigh", 0.9), ("waste_aq_weigh_cap", 1.098), ("other", 0.9), ("task_item", 0.9), ("task_item_cap", 1.0), ("gone", 0.9)):
        x = UsdGeom.Xform.Define(st, f"/env/Room/L6/Labware/{n}")
        x.AddTransformOp().Set(Gf.Matrix4d(0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 23.4812, 3.02, z, 1))
    st.GetPrimAtPath("/env/Room/L6/Labware/gone").SetActive(False)
    q = {"items": {"task_item": {}}, "room_shift": {"waste_aq_weigh": [0.1, 0.2], "task_item": [0.5, 0.5], "gone": [0.5, 0.5]}}
    done = RS.build(st, "/env/Room", q)
    assert set(done) == {"waste_aq_weigh", "waste_aq_weigh_cap"}
    assert done["waste_aq_weigh"] == {"was": [23.4812, 3.02, 0.9], "now": [23.5812, 3.22, 0.9]} and done["waste_aq_weigh_cap"]["now"] == [23.5812, 3.22, 1.098]

    def at(n):
        M = UsdGeom.Xformable(st.GetPrimAtPath(f"/env/Room/L6/Labware/{n}")).GetOrderedXformOps()[0].Get()
        return [round(M[3][i], 4) for i in range(3)], [round(M[0][1], 3), round(M[1][0], 3)]

    assert at("waste_aq_weigh") == ([23.5812, 3.22, 0.9], [-1.0, 1.0])          # the turn kept
    assert at("other")[0] == [23.4812, 3.02, 0.9] and at("task_item")[0] == [23.4812, 3.02, 0.9] and at("task_item_cap")[0] == [23.4812, 3.02, 1.0]
    assert RS.STATE["/env/Room"]["skipped"] == {"task_item": "an item of the task: record_shift moves it", "gone": "not an active body of the room"}
    assert RS.build(st, "/env/Room", {"items": {}}) is None and RS.build(st, "", q) is None


def test_lab3_tissue_box_stands_aside_only_with_its_setting(monkeypatch):
    """a thing of the room's dressing is named with its folder; 0.1 m along the bench, no item of the task."""
    monkeypatch.delenv("HOST2_TISSUE_ASIDE", raising=False)
    q = inv("l6_lab3_calcination")
    assert RS.asked(q) == {}
    monkeypatch.setenv("HOST2_TISSUE_ASIDE", "1")
    assert RS.asked(q) == {"Dressing/tissue_box_scan_03": (0.0, -0.1)}
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    st = Usd.Stage.CreateInMemory()
    for n in ("Dressing/tissue_box_scan_03", "Labware/tissue_box_scan_03"):
        UsdGeom.Xform.Define(st, f"/env/Room/L6/{n}").AddTransformOp().Set(Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(15.6, 2.35, 0.9)))
    assert RS.build(st, "/env/Room", q) == {"tissue_box_scan_03": {"was": [15.6, 2.35, 0.9], "now": [15.6, 2.25, 0.9]}}
    assert UsdGeom.Xformable(st.GetPrimAtPath("/env/Room/L6/Labware/tissue_box_scan_03")).GetOrderedXformOps()[0].Get()[3][1] == 2.35
