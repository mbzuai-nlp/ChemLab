"""where the sensitiser's pours into the waste bottle begin (HOST2_WASTE_STAND, default 0 = the middle of the front line as before)."""
import pytest

from rua.host2.labtask import stands as ST
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there

BODY, ENV, TASK, PAD = "unitree_g1d_dex3", "HOST2_WASTE_STAND", "l6_lab4_sensitiser_qc_photoox", "analysis_pad:P6"


@pytest.mark.parametrize("item", ["cuvette_qs_1", "cuvette_qs_3", "tube_15ml_1", "tube_15ml_2"])
def test_only_with_the_setting(monkeypatch, item):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, "pour", item, PAD, TASK) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, "pour", item, PAD, TASK)
    assert e["first"] == "right" and e["right"] == [0.1, 0.06] and "left" not in e       # only the right hand was played from there


def test_other_tasks_places_and_steps_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "pour", "tube_15ml_1", PAD, "l6_lab4_plga_np_size") is None
    assert ST.find(BODY, "pour", "tube_15ml_1", "analysis_pad:P1", TASK) is None
    assert ST.find(BODY, "pick", "tube_15ml_1", PAD, TASK) is None
    for v in ("uncap", "recap"):                                                          # the cap of this bottle was not played from there
        assert ST.find(BODY, v, "waste_org_1", PAD, TASK) is None


def test_the_start_script_has_it_off():
    assert stands(ENV)
