"""HOST2_ALICAT_FIX: the Alicat's keys with a membrane keypad's travel and force (rua/host2/key_repairs.py).  Offline: tables, a stage, a cfg."""
from rua import where as WH
import json
import os
import types

import pytest

from rua.host2 import key_repairs as KR
from rua.tests import needs

IID = "alicat_mc_1slpm_rev6"


DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_articulated")


def joints():
    needs.lab()
    return json.load(open(os.path.join(DATA, "articulation_index.json")))["instrument." + IID]["joints"]


def test_switch_default_off(monkeypatch):
    monkeypatch.delenv(KR.ENV, raising=False)
    assert not KR.on()
    monkeypatch.setenv(KR.ENV, "0")
    assert not KR.on()
    monkeypatch.setenv(KR.ENV, "1")
    assert KR.on()


def test_values_are_the_dome_switch():
    stem, travel, force = KR.KEYS[IID]
    assert travel == pytest.approx(0.0003) and force == pytest.approx(2.4) and KR.stiffness(IID) == pytest.approx(8000.0)
    assert 0.5 * travel < 0.0005                                 # half the travel (the panel's rule) is less than a round fingertip sinks into the opening (measured 0.51 mm at least)


def test_travel_in_the_joint_rows_and_back():
    js = joints()
    before = [dict(j) for j in js]
    assert len(js) == 7 and all(j["upper"] == pytest.approx(0.0015) and j["name"].startswith(KR.KEYS[IID][0]) for j in js)       # the build's table: 1.5 mm, all seven are keys
    js.append({"name": "door_joint", "type": "revolute", "lower": 0.0, "upper": 1.5})
    out = KR.travel_rows(IID, js)
    assert sorted(out) == sorted(j["name"] for j in before) and all(v == pytest.approx(0.0003) for v in out.values())
    assert all(j["upper"] == pytest.approx(0.0003) and j["upper_table"] == pytest.approx(0.0015) for j in js[:7]) and js[7] == {"name": "door_joint", "type": "revolute", "lower": 0.0, "upper": 1.5}
    assert KR.travel_rows(IID, js) == out and all(j["upper_table"] == pytest.approx(0.0015) for j in js[:7])                    # idempotent
    KR.table_rows(js)
    assert js[:7] == before


def test_limits_on_a_stage():
    from pxr import Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/W/alicat_mc_1slpm_rev6_Equipment")
    for n in ("btn_control_pad_key_0_0436_2", "btn_control_pad_backlight_key", "other_slide"):
        j = UsdPhysics.PrismaticJoint.Define(st, f"/W/alicat_mc_1slpm_rev6_Equipment/joints/{n}")
        j.CreateLowerLimitAttr(0.0)
        j.CreateUpperLimitAttr(0.0015)
    out = KR.limits(st, "/W/alicat_mc_1slpm_rev6_Equipment", IID)
    assert out == {"btn_control_pad_key_0_0436_2": (0.0015, 0.0003), "btn_control_pad_backlight_key": (0.0015, 0.0003)}
    g = lambda n: UsdPhysics.PrismaticJoint(st.GetPrimAtPath(f"/W/alicat_mc_1slpm_rev6_Equipment/joints/{n}")).GetUpperLimitAttr().Get()
    assert g("btn_control_pad_key_0_0436_2") == pytest.approx(0.0003) and g("other_slide") == pytest.approx(0.0015)


def test_springs_of_the_key_group_only():
    keys = types.SimpleNamespace(joint_names_expr=["btn_control_pad_key_0_0436_2", "btn_control_pad_backlight_key"], stiffness=400.0)
    mixed = types.SimpleNamespace(joint_names_expr=["btn_control_pad_key_0_0436_2", "door"], stiffness=400.0)
    free = types.SimpleNamespace(joint_names_expr=["btn_control_pad_key_0_0936_0"], stiffness=0.0)
    cfg = types.SimpleNamespace(actuators={"springs": keys, "mixed": mixed, "free": free}, spawn=None)
    built = types.SimpleNamespace(articulated_assets={IID: cfg, "mt_xpr204e": types.SimpleNamespace(actuators={"springs": types.SimpleNamespace(joint_names_expr=["btn_control_pad_x"], stiffness=400.0)}, spawn=None)})
    out = KR.RepairPart.apply(built)
    assert out == {IID: {"springs": (400.0, 8000.0)}}
    assert keys.stiffness == pytest.approx(8000.0) and mixed.stiffness == 400.0 and free.stiffness == 0.0
    assert built.articulated_assets["mt_xpr204e"].actuators["springs"].stiffness == 400.0
