"""HOST2_PLGA_SPOON_STAND: PLGA's scrape (k 26) begins 0.15 m to the right; off, or for any other scrape, as before"""
import pytest
from rua.host2.labtask import stands as ST

B = "unitree_g1d_dex3"


def f(cls="scrape", item="plga_75_25_5g", place="bench_pad:P1", task="l6_lab4_plga_np_size", station="pads_bench"):
    return ST.find(B, cls, item, place, task, station)


def test_on(monkeypatch):
    monkeypatch.setenv("HOST2_PLGA_SPOON_STAND", "1")
    assert f()["right"] == [0.15, 0.06] and "left" not in f()


@pytest.mark.parametrize("v", ["0", None])
def test_off(monkeypatch, v):
    monkeypatch.delenv("HOST2_PLGA_SPOON_STAND", raising=False)
    if v is not None:
        monkeypatch.setenv("HOST2_PLGA_SPOON_STAND", v)
    assert f() is None


@pytest.mark.parametrize("a", [dict(cls="pick"), dict(cls="uncap"), dict(item="caco3_1kg"), dict(place="bench_pad:P2"), dict(task="l6_lab3_calcination"), dict(station="mt_xpr204e")])
def test_others_untouched(monkeypatch, a):
    monkeypatch.setenv("HOST2_PLGA_SPOON_STAND", "1")
    e = f(**a)
    assert e is None or e.get("env") != "HOST2_PLGA_SPOON_STAND"
