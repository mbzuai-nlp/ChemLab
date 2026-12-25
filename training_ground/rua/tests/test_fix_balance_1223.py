"""the 50 mL tube into / out of the basket on the XPR's pan by a hand (lab 2, icp), behind HOST2_TUBE_PAN (default 0 = the tables as they were):
the acid bottle of the weighing bench stands deeper, a capped tube taken from the quant rack is handed over in a side hold of the left hand, the body starts left of the balance."""
from rua import where as WH
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import json
from pathlib import Path

import numpy as np
import pytest

from rua.host2.labtask import assist as A, stands as ST
from rua.host2.room import carrier as C, place as P
from rua.tests import needs

ENV, BODY, KIND = "HOST2_TUBE_PAN", "unitree_g1d_dex3", "labware.falcon_tube_50ml"
INV = Path(P.__file__).resolve().parent / "inventories" / "l6_lab2_icp_calibration.json"


@pytest.fixture(params=["unset", "0", ""])
def off(request, monkeypatch):
    monkeypatch.delenv(ENV, raising=False) if request.param == "unset" else monkeypatch.setenv(ENV, request.param)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(ENV, "1")


def _ids(**k):
    return [g["id"] for g in A.grips_for(BODY, KIND, **k)]


def test_off_the_tubes_grips_are_the_ones_of_before(off):
    for at in (None, "quant_rack:Q13", "mt_xpr204e:pan"):
        for cap in (True, False):
            assert "falcon50_side_on_left" not in _ids(cap_on=cap, item="qtube50_1", at=at)
    assert _ids(cap_on=True, item="qtube50_1", at="quant_rack:Q13")[0].startswith("falcon50_tip_on_")


def test_on_a_capped_tube_from_the_quant_rack_comes_in_the_side_hold_and_no_other_does(on):
    assert _ids(cap_on=True, item="qtube50_1", at="quant_rack:Q13")[0] == "falcon50_side_on_left"
    assert _ids(cap_on=True, item="qtube50_2", at="quant_rack:Q14")[0] == "falcon50_side_on_left"
    for k in (dict(cap_on=False, at="quant_rack:Q13"), dict(cap_on=True, at="mt_xpr204e:pan"), dict(cap_on=True, at=None), dict(cap_on=True, at="shimadzu_icpe9800:sample")):
        assert "falcon50_side_on_left" not in _ids(item="qtube50_1", **k), k            # open (to the ICP), taken off the pan (to the rack), a near start: as before


def test_the_side_hold_is_a_left_hand_with_the_tube_along_the_palms_height():
    g = next(g for g in A.grips(BODY)["grips"] if g["id"] == "falcon50_side_on_left")
    assert g["env"] == ENV and g["hand"] == "left" and g["cap"] == "on" and g["kinds"] == [KIND] and g["at"] == ["quant_rack:*"]
    assert -0.105 < g["item_in_palm"]["p"][2] < -0.09                                     # the palm 99 mm above the tube's base: over the 57 mm basket, the thumb on the cap
    assert set(g["joints"]) == set(g["targets"]) and all(n.startswith("left_hand_") for n in g["joints"])


def test_off_the_stand_at_the_pan_is_the_general_one(off):
    e = ST.find(BODY, "place", "qtube50_1", "mt_xpr204e:pan", "l6_lab2_icp_calibration")
    assert e is not None and not e.get("items") and e["right"] == [0.39, 0.02] and e["left"] == [-0.43, 0.02]


def test_on_the_tube_starts_left_of_the_balance_and_nothing_else_moves(on):
    for cls in ("pick", "place"):
        e = ST.find(BODY, cls, "qtube50_2", "mt_xpr204e:pan", "l6_lab2_icp_calibration")
        assert e["items"] == ["qtube50_*"] and e["first"] == "left" and e["left"] == [-0.4, 0.062] and "right" not in e
    e = ST.find(BODY, "place", "crucible_1", "mt_xpr204e:pan")
    assert not e.get("items") and e["right"] == [0.39, 0.02]


def test_the_acid_bottle_stands_deeper_only_with_the_setting(monkeypatch):
    inv = json.loads(INV.read_text())
    assert inv["record_shift"] == {"acid_2pct_bench": {"env": ENV, "by": [0.209, 0.053]}}
    monkeypatch.setitem(C.STATE, "inv", inv)
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert not P.record_shift("acid_2pct_bench").any()
    monkeypatch.setenv(ENV, "1")
    assert np.allclose(P.record_shift("acid_2pct_bench"), [0.209, 0.053, 0.0]) and not P.record_shift("std_cu_1000").any()


def test_a_shift_written_as_numbers_is_read_as_before(monkeypatch):
    monkeypatch.setitem(C.STATE, "inv", {"record_shift": {"a": [0.1, -0.2], "b": [0.1, 0.2, 0.3]}})
    assert np.allclose(P.record_shift("a"), [0.1, -0.2, 0.0]) and np.allclose(P.record_shift("b"), [0.1, 0.2, 0.3]) and not P.record_shift("c").any()


def test_the_start_script_has_the_setting_off():
    s = (Path(A.__file__).resolve().parents[2] / "rl_lab" / "host_up.sh").read_text()
    assert stands("HOST2_TUBE_PAN")


# ---- the Ohaus PX224E's door travel, a setting of its own (HOST2_PX224E_REPAIR, default 0) ----
import os
import xml.etree.ElementTree as ET

from rua.host2 import balance_repairs as BR

PX, PX_ENV = "ohaus_px224e", "HOST2_PX224E_REPAIR"
PX_URDF = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/"
                       "chemsim_articulated/PX224E/controls/model.urdf")


def test_the_shipped_px224e_is_what_the_repair_expects():
    needs.lab()
    J = {j.get("name"): j for j in ET.parse(PX_URDF).getroot().findall("joint")}
    for n, (was, _real) in BR.REPAIRS[PX].items():
        assert J[n].get("type") == "prismatic" and abs(float(J[n].find("limit").get("upper")) - was) < 1e-9


def test_each_balance_has_its_own_setting(monkeypatch):
    monkeypatch.delenv(BR.ENV, raising=False), monkeypatch.delenv(PX_ENV, raising=False)
    assert not BR.on() and not BR.on(PX) and BR.scale(PX, "door_left_joint") == 1.0 and BR.travel(PX, "door_top_joint") is None
    monkeypatch.setenv(PX_ENV, "1")
    assert BR.on() and BR.on(PX) and not BR.on("mt_xpr204e") and BR.scale("mt_xpr204e", "door_left_joint") == 1.0
    assert BR.travel(PX, "door_right_joint") == 0.138 and abs(BR.scale(PX, "door_top_joint") - 0.138 / 0.109) < 1e-12
    g = {"joint": "door_left_joint", "target": 0.109}
    assert BR.goal(PX, g) and g["target"] == 0.138 and not BR.goal(PX, g)
    monkeypatch.delenv(PX_ENV), monkeypatch.setenv(BR.ENV, "1")
    assert BR.on("mt_xpr204e") and not BR.on(PX) and BR.travel("mt_xpr204e", "door_top_joint") == 0.150 and BR.scale(PX, "door_left_joint") == 1.0


def test_the_px224e_is_found_by_its_id_or_its_asset_folder():
    assert BR.named(PX, "Articulations_Equipment_ohaus_px224e") and BR.named(PX, "/x/chemsim_articulated/PX224E/PX224E/PX224E.usda") and not BR.named(PX, "mt_xpr204e")
    assert BR.named("mt_xpr204e", "Articulations_Equipment_mt_xpr204e") and not BR.named("mt_xpr204e", "PX224E")


def test_the_start_script_has_the_px_setting_off():
    s = (Path(A.__file__).resolve().parents[2] / "rl_lab" / "host_up.sh").read_text()
    assert stands("HOST2_PX224E_REPAIR")
