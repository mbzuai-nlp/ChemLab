"""two places of the acetanilide campaign no hand gets to from the middle of the station's line begin beside it (HOST2_CAMPAIGN_STAND, default 0 = as before)."""
import pytest

from rua.host2.labtask import stands as ST
from rua.tests.start_default import stands

BODY, ENV, C = "unitree_g1d_dex3", "HOST2_CAMPAIGN_STAND", "l6_lab1_acetanilide_campaign"
ROWS = [("rbf_50ml_1", "radleys_mya4:zone_3", "left", [-0.15, 0.04]), ("buchner_1", "filter_flask_1:top", "right", [-0.3, 0.06]), ("buchner_2", "filter_flask_2:top", "right", [-0.3, 0.06])]


@pytest.mark.parametrize("item,place,hand,at", ROWS)
def test_only_with_the_setting(monkeypatch, item, place, hand, at):
    monkeypatch.delenv(ENV, raising=False)
    assert ST.find(BODY, "place", item, place, C) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, "place", item, place, C)
    assert e["first"] == hand and e[hand] == at and ("left" in e) != ("right" in e)         # only the hand it was shown with


def test_other_steps_and_tasks_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "pick", "rbf_50ml_1", "radleys_mya4:zone_3", C) is None
    assert ST.find(BODY, "place", "rbf_50ml_1", "radleys_mya4:zone_2", C) is None
    assert ST.find(BODY, "place", "buchner_1", "workup_pad:P1", C) is None
    assert ST.find(BODY, "place", "rbf_50ml_1", "radleys_mya4:zone_3", "l6_lab1_gc_monitored_ester") is None


def test_the_start_script_has_it_off():
    assert stands(ENV)
