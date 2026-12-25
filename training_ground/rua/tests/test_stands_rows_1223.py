"""two standing places others measured (the vial at the GC of lab 1; pouring into the waste bottle at the rotavap), each behind its own setting (the GC row is an earlier check's, third/audit_env)."""
import pytest

from rua.host2.labtask import stands as SD

BODY = "unitree_g1d_dex3"
GC = (BODY, "place", "vial_2ml_4", "agilent_gc8890b:vial")


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    for k in ("HOST2_GC_STAND", "HOST2_STAND_ROTAVAP", "HOST2_GC_SAMPLER"):
        monkeypatch.delenv(k, raising=False)


def test_off_by_default():
    assert SD.find(*GC, task="l6_lab1_gc_monitored_ester") is None and SD.find(BODY, "pour", "vial_2ml_1", "ws_rotavap:P6") is None


def test_the_gc_row_holds_in_lab_1_only_and_not_with_the_sampler_turret(monkeypatch):
    monkeypatch.setenv("HOST2_GC_STAND", "1")
    e = SD.find(*GC, task="l6_lab1_gc_monitored_ester")
    assert e["left"] == [0.0, 0.12] and "right" not in e and SD.find(BODY, "pick", *GC[2:], task="l6_lab1_gc_monitored_ester") is e and SD.find(*GC, task="l6_lab1_acetanilide") is None
    assert SD.find(*GC, task="l6_lab5_parr_hydrogenation") is None
    monkeypatch.setenv("HOST2_GC_SAMPLER", "1")
    assert SD.find(*GC, task="l6_lab1_gc_monitored_ester") is None
    monkeypatch.setenv("HOST2_GC_SAMPLER", "0")
    assert SD.find(*GC, task="l6_lab1_gc_monitored_ester") is e


def test_the_rotavap_row_is_for_pouring_alone(monkeypatch):
    monkeypatch.setenv("HOST2_STAND_ROTAVAP", "1")
    assert SD.find(BODY, "pour", "bottle_100ml_1", "ws_rotavap:P6")["left"] == [-0.35, 0.05] and SD.find(BODY, "place", "bottle_100ml_1", "ws_rotavap:P6") is None
