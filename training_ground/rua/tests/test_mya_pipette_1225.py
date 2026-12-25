"""HOST2_MYA_PIPETTE (the pipettings from the 20 mL vial in the reactor into the 2 mL vials on the hood's pad: where the robot stands at the start)."""
import pytest

from rua.host2.labtask import stands as SD

BODY, TASK, ITEM, AT = "unitree_g1d_dex3", "l6_lab1_gc_monitored_ester", "hs_vial_20ml_1", "radleys_mya4:zone_2"


@pytest.fixture(autouse=True)
def fresh():
    SD.table.cache_clear()
    yield
    SD.table.cache_clear()


def env_of(*a, **k):
    return (SD.find(*a, **k) or {}).get("env")


@pytest.mark.parametrize("to", ["vial_2ml_3", "vial_2ml_4", "vial_2ml_5", "vial_2ml_6"])
def test_row_only_with_the_setting(monkeypatch, to):
    monkeypatch.delenv("HOST2_MYA_PIPETTE", raising=False)
    assert env_of(BODY, "pipette", ITEM, AT, TASK, into=to) != "HOST2_MYA_PIPETTE"
    monkeypatch.setenv("HOST2_MYA_PIPETTE", "1")
    row = SD.find(BODY, "pipette", ITEM, AT, TASK, into=to)
    assert row["env"] == "HOST2_MYA_PIPETTE" and row["first"] == "right" and row["right"] == [-0.16, 0.02]


def test_nothing_else_named(monkeypatch):
    monkeypatch.setenv("HOST2_MYA_PIPETTE", "1")
    assert env_of(BODY, "pipette", "isoamyl_alcohol_250ml", "hood_pad:P1", TASK, into=ITEM) != "HOST2_MYA_PIPETTE"
    assert env_of(BODY, "pipette", ITEM, AT, TASK, into="vial_9ml_1") != "HOST2_MYA_PIPETTE"
    assert env_of(BODY, "pipette", ITEM, "hood_pad:P1", TASK, into="vial_2ml_3") != "HOST2_MYA_PIPETTE"
    assert env_of(BODY, "uncap", ITEM, AT, TASK) != "HOST2_MYA_PIPETTE"
