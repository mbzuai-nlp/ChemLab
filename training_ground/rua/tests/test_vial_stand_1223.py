"""the standing place of the uncap at bench_pad:P3 in the acetanilide campaign (HOST2_VIAL_STAND, default 0 = the middle of the front line as before)."""
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
from pathlib import Path

from rua.host2.labtask import stands as ST

BODY, ENV, TASK = "unitree_g1d_dex3", "HOST2_VIAL_STAND", "l6_lab1_acetanilide_campaign"


def test_only_with_the_setting(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, "uncap", "hs_vial_20ml_2", "bench_pad:P3", TASK) is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, "uncap", "hs_vial_20ml_2", "bench_pad:P3", TASK)
    assert e["first"] == "left" and e["left"] == [-0.145, 0.02] and "right" not in e


def test_other_verbs_vials_and_tasks_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "pick", "hs_vial_20ml_2", "bench_pad:P3", TASK) is None
    assert ST.find(BODY, "uncap", "hs_vial_20ml_3", "bench_pad:P1", TASK) is None
    assert ST.find(BODY, "uncap", "hs_vial_20ml_2", "bench_pad:P3", "l6_lab1_gc_monitored_ester") is None


def test_the_start_script_has_it_off():
    assert stands("HOST2_VIAL_STAND")
