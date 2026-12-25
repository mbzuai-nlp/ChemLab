"""the standing place for setting the 20 mL headspace vial into the Mya 4's zone_2 in the ester task (HOST2_MYA_STAND, default 0 = the middle of the front line as before)."""
from rua.tests.start_default import stands

from rua.host2.labtask import stands as ST

BODY, ENV, TASK = "unitree_g1d_dex3", "HOST2_MYA_STAND", "l6_lab1_gc_monitored_ester"


def test_only_with_the_setting(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, "place", "hs_vial_20ml_1", "radleys_mya4:zone_2", TASK) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, "place", "hs_vial_20ml_1", "radleys_mya4:zone_2", TASK)
    assert e["first"] == "left" and e["left"] == [-0.30, 0.02] and "right" not in e


def test_other_verbs_zones_and_tasks_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "pick", "hs_vial_20ml_1", "radleys_mya4:zone_2", TASK) is None
    assert ST.find(BODY, "place", "hs_vial_20ml_1", "radleys_mya4:zone_1", TASK) is None
    assert ST.find(BODY, "place", "hs_vial_20ml_1", "radleys_mya4:zone_2", "l6_lab1_acetanilide_campaign") is None
    assert ST.find(BODY, "place", "vial_2ml_1", "radleys_mya4:zone_2", TASK) is None


def test_the_start_script_has_it_off():
    assert stands("HOST2_MYA_STAND")
