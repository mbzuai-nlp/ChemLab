"""where PLGA's small pipettings before the Litesizer begin (HOST2_DLS_STAND, default 0 = the middle of the front line as before)."""
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there

import pytest

from rua.host2.labtask import stands as ST

BODY, ENV, TASK = "unitree_g1d_dex3", "HOST2_DLS_STAND", "l6_lab4_plga_np_size"


@pytest.mark.parametrize("item,slot", [("tube_15ml_1", "P3"), ("tube_15ml_3", "P3"), ("water_type1_1l_a", "P2")])
def test_only_with_the_setting(monkeypatch, item, slot):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, "pipette", item, f"characterization_pad:{slot}", TASK) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, "pipette", item, f"characterization_pad:{slot}", TASK)
    assert e["first"] == "left" and e["left"] == [0.19, 0.06] and "right" not in e       # only the left hand was tried from there


def test_other_tasks_places_and_verbs_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "pipette", "tube_15ml_1", "characterization_pad:P3", "l6_lab4_sensitiser_qc_photoox") is None
    assert ST.find(BODY, "pipette", "water_type1_1l_a", "prep_pad:P1", TASK) is None
    assert ST.find(BODY, "pipette", "tube_15ml_3", "characterization_pad:P3", TASK, into="cuvette_dls_2")
    assert ST.find(BODY, "pipette", "tube_15ml_3", "characterization_pad:P3", TASK, into="ts_vial_1") is None       # the 4 mL (k 302): the long pipette, not proven from there
    assert ST.find(BODY, "uncap", "tube_15ml_1", "characterization_pad:P3", TASK) is None


def test_the_start_script_has_it_off():
    assert stands("HOST2_DLS_STAND")
