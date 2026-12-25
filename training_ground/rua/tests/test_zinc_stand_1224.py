"""ICP's zinc bottle beside the balance is opened and closed from 0.30 m left of the middle of the bench's line (HOST2_ZINC_STAND, default 0 = as before)."""
import pytest

from rua.host2.labtask import stands as ST
from rua.tests.start_default import stands

BODY, ENV, T, AT = "unitree_g1d_dex3", "HOST2_ZINC_STAND", "l6_lab2_icp_calibration", "bench_pad:P4"


@pytest.mark.parametrize("cls", ["uncap", "recap"])
def test_only_with_the_setting(monkeypatch, cls):
    for v in (None, "0"):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, cls, "std_zn_1000", AT, T) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, cls, "std_zn_1000", AT, T)
    assert e["env"] == ENV and e["left"] == e["right"] == [-0.3, 0.06] and e["evidence"]


def test_other_steps_bottles_places_and_tasks_stay(monkeypatch):
    ask = [("pick", "std_zn_1000", AT, T), ("place", "std_zn_1000", AT, T), ("pipette", "std_zn_1000", AT, T), ("uncap", "std_cu_1000", "bench_pad:P3", T), ("uncap", "rinse_water_rx", "bench_pad:P3", T),
           ("uncap", "std_zn_1000", "standards_cabinet:S1-02", T), ("uncap", "std_zn_1000", AT, "l6_lab2_water_panel")]
    monkeypatch.setenv(ENV, "0")
    before = [ST.find(BODY, *a) for a in ask]
    monkeypatch.setenv(ENV, "1")
    assert [ST.find(BODY, *a) for a in ask] == before


def test_the_start_script_has_it_off():
    assert stands(ENV)
