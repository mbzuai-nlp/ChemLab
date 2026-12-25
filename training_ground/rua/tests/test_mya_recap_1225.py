"""HOST2_MYA_RECAP (the 20 mL vial in the reactor's block: where its loose cap lies, where the robot stands) and HOST2_SCREW_UPRIGHT=5 (only while the other hand holds the glass)."""
import json
from types import SimpleNamespace as NS

import pytest

from rua.host2 import screw_upright as SU
from rua.host2.labtask import cap_spot as CS, stands as SD

TASK, ITEM, AT = "l6_lab1_gc_monitored_ester", "hs_vial_20ml_1", "radleys_mya4:zone_2"


@pytest.fixture(autouse=True)
def fresh():
    SD.table.cache_clear()
    yield
    SD.table.cache_clear()


def test_rows_only_with_the_setting(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_PLACES", "1")
    monkeypatch.delenv("HOST2_MYA_RECAP", raising=False)
    assert CS.own_place(TASK, ITEM) is None
    assert (SD.find("unitree_g1d_dex3", "recap", ITEM, AT, TASK) or {}).get("env") != "HOST2_MYA_RECAP"
    monkeypatch.setenv("HOST2_MYA_RECAP", "1")
    assert CS.own_place(TASK, ITEM)["on_unit"] is True
    assert SD.find("unitree_g1d_dex3", "recap", ITEM, AT, TASK)["right"] == [-0.4, 0.02]


def test_nothing_else_named(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_PLACES", "1")
    monkeypatch.setenv("HOST2_MYA_RECAP", "1")
    assert CS.own_place(TASK, "bottle_100ml_1") is None
    assert (SD.find("unitree_g1d_dex3", "recap", ITEM, "hood_pad:P1", TASK) or {}).get("env") != "HOST2_MYA_RECAP"
    assert (SD.find("unitree_g1d_dex3", "uncap", ITEM, AT, TASK) or {}).get("env") != "HOST2_MYA_RECAP"


@pytest.mark.parametrize("value,free_one,held", [("0", True, True), ("1", True, True), ("4", True, True), ("5", False, True)])
def test_value_5_asks_for_the_other_hand(monkeypatch, value, free_one, held):
    monkeypatch.setenv("HOST2_SCREW_UPRIGHT", value)
    one = NS(felt="v", gripped=lambda h: "v_cap" if h == "right" else None)
    two = NS(felt=None, gripped=lambda h: "v_cap" if h == "right" else "v")
    assert SU.free(one, "v_cap") is free_one and SU.free(two, "v_cap") is held
    assert SU.mine(two, "v_cap", object()) is (value != "0") and SU.mine(one, "v_cap", object()) is (value in ("1", "4"))
    assert SU.part("askew") is (value in ("4", "5"))
