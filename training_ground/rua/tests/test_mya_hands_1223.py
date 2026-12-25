"""the standing place for the hand at the 20 mL vial IN the Mya 4's zone_2 (its cap off, the vial out) in the ester task (HOST2_MYA_HANDS, default 0 = the middle of the front line as before)."""
from rua.tests.start_default import stands

from rua.host2.labtask import stands as ST

BODY, ENV, TASK, AT = "unitree_g1d_dex3", "HOST2_MYA_HANDS", "l6_lab1_gc_monitored_ester", "radleys_mya4:zone_2"


def test_only_with_the_setting(monkeypatch):
    for cls in ("uncap", "pick"):
        monkeypatch.setenv(ENV, "0")
        assert ST.find(BODY, cls, "hs_vial_20ml_1", AT, TASK) is None
        monkeypatch.setenv(ENV, "1")
        e = ST.find(BODY, cls, "hs_vial_20ml_1", AT, TASK)
        assert e["first"] == "left" and e["left"] == [-0.30, 0.02] and "right" not in e


def test_other_verbs_zones_and_tasks_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.delenv("HOST2_MYA_STAND", raising=False)
    assert ST.find(BODY, "place", "hs_vial_20ml_1", AT, TASK) is None                           # that is HOST2_MYA_STAND's
    assert ST.find(BODY, "recap", "hs_vial_20ml_1", AT, TASK) is None                           # its cap lies before the Mya, not in it
    assert ST.find(BODY, "pipette", "hs_vial_20ml_1", AT, TASK) is None
    assert ST.find(BODY, "uncap", "hs_vial_20ml_1", "hood_pad:P1", TASK) is None
    assert ST.find(BODY, "uncap", "hs_vial_20ml_1", AT, "l6_lab1_acetanilide_campaign") is None
    assert ST.find(BODY, "uncap", "vial_2ml_1", AT, TASK) is None


def test_the_start_script_has_it_off():
    assert stands(ENV)
