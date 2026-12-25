"""HOST2_CAP_LEVEL: a hold whose finger ends far over the thumb is not named among the heights of a cap, and the line says why"""
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _levels as L


@pytest.fixture(autouse=True)
def _as_next_g(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_APART", "1")
    monkeypatch.setenv("HOST2_CAP_LOW_END", "1")


def _k(wide, tall):
    return dict(wide=wide, lo=1.0, hi=1.0 + tall, rim=None, on=True, level=lambda d: 0.94)


def _named(k):
    rows, none = L.ways(C, k)
    return {(w.replace("fingers forward, ", ""), s): (round(1e3 * (a - 1.0)), round(1e3 * (b - 1.0))) for w, g in rows for s, a, b in g}, none


@pytest.mark.parametrize("wide, tall", [(0.042, 0.022), (0.046, 0.017), (0.058, 0.027)])
def test_level_hand_is_not_named(monkeypatch, wide, tall):
    k = _k(wide, tall)
    monkeypatch.delenv("HOST2_CAP_LEVEL", raising=False)
    old, _ = _named(k)
    assert ("palm down", "pinch") in old and ("palm down", "power") in old
    before = L.line_text("the cap", k, *L.ways(C, k), C=C)
    assert "higher than the thumb's" not in before
    monkeypatch.setenv("HOST2_CAP_LEVEL", "1")
    new, none = _named(k)
    assert {q for q in old if q not in new and q[0] == "palm down"} == {("palm down", "pinch"), ("palm down", "power")}
    for q in new:                                                      # the others: at most their low end is higher (the cut at an end that is wide enough: EDGE_MM); a way nobody measured: as before
        assert new[q] == old[q] if "pitch_deg" not in q[0] else new[q][0] >= old[q][0] and abs(new[q][1] - old[q][1]) <= L.EDGE_MM, q
    s = L.line_text("the cap", k, *L.ways(C, k), C=C)
    assert "with fingers forward and palm down the finger's end at most 13 mm higher than the thumb's and neither more than 8 mm below the cap's foot" in s and "mm higher than the thumb's)" in s.split("At no height")[1]


@pytest.mark.parametrize("wide, tall, way, shape", [(0.068, 0.020, "palm down with pitch_deg 15", "power"), (0.020, 0.010, "palm down with pitch_deg 15", "tip"), (0.007, 0.013, "palm down", "tip"),
                                                    (0.058, 0.027, "palm left or right", "power")])
def test_holds_that_work_stay(monkeypatch, wide, tall, way, shape):
    monkeypatch.setenv("HOST2_CAP_LEVEL", "1")
    assert (way, shape) in _named(_k(wide, tall))[0]


def test_ends_far_under_the_foot(monkeypatch):
    """a 15 mL tube's cap: 11 mm under its middle the tips held cap and tube"""
    k = _k(0.020, 0.012)
    old, _ = _named(k)
    monkeypatch.setenv("HOST2_CAP_LEVEL", "1")
    new, _ = _named(k)
    q = ("palm down with pitch_deg 15", "tip")
    assert old[q][0] <= -4 and new[q][0] >= 2 and new[q][1] == old[q][1]                 # mm over the cap's foot
    assert new[("palm left or right", "tip")] == old[("palm left or right", "tip")]      # a hand on its side: not asked


def test_a_body_that_measured_nothing(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_LEVEL", "1")
    monkeypatch.delattr(C, "ENDS_MOST_MM")
    assert L.ends_most(C) is None and ("palm down", "pinch") in _named(_k(0.042, 0.022))[0]
