"""HOST2_CAP_APART=1: with the palm to the side no height is named at which thumb and finger push a cap apart from each other (one down, the other up): "pinch z 1.082" for the 46 x 17 mm
caps gripped 0 of 9 in the records, the other heights with the palm to the side 101 of 104."""
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
from rua.skills import _levels as LV
from rua.tests.test_talk_caps_1222 import scene

SIDE = "fingers forward, palm left or right"


def _named(k):
    return {w: {s: (round(1e3 * (a - k["lo"]), 1), round(1e3 * (b - k["lo"]), 1)) for s, a, b in g} for w, g in LV.ways(CL, k)[0]}, dict(LV.ways(CL, k)[1])


def _hdpe():
    """a cap of 46 x 17 mm on a 61 mm bottle: under the cap's middle the shoulder stands 23 mm lower beside it, 32 at 27 mm, then the bench"""
    return scene(0.046, 0.017, True, lambda d: 1.0085 - (0.0229 if d < 0.025 else 0.032 if d < 0.031 else 0.123))


def test_the_hdpe_bottle(monkeypatch):
    """waste_pdc_spent, std_cu_1000, std_zn_1000: the heights told in lab 5 come out again: pinch one, power 3 mm, tip 9 mm"""
    k = _hdpe()
    monkeypatch.setenv("HOST2_CAP_APART", "0")
    was = _named(k)[0]
    assert was[SIDE]["pinch"][1] - was[SIDE]["pinch"][0] < 1.5 and "power" in was[SIDE] and "tip" in was[SIDE]
    monkeypatch.setenv("HOST2_CAP_APART", "1")
    now = _named(k)[0]
    assert SIDE not in now and not any("tip" in g for g in now.values()) and any("tip" in g for w, g in was.items() if w != SIDE)      # tip opens 5 mm wider than this cap
    drop = lambda T: {w: {q: v for q, v in g.items() if q != "tip"} for w, g in T.items() if w != SIDE}                                 # noqa: E731
    assert drop(now) == drop(was) and "pinch" in now["fingers forward, palm down with pitch_deg 15"]                                       # the palm down: as before
    monkeypatch.setattr(LV, "ROOM_MM", 0.0)
    now = _named(k)[0]
    assert set(now[SIDE]) == {"tip"} and was[SIDE]["tip"][0] <= now[SIDE]["tip"][0] < now[SIDE]["tip"][1] <= was[SIDE]["tip"][1]


def test_the_58_mm_caps_keep_their_heights(monkeypatch):
    """0 of 73 closings lost where the two push straight against each other"""
    k = scene(0.058, 0.027, True, lambda d: 0.9835 if d < 0.031 else 0.965 if d < 0.036 else 0.884)
    out = []
    for v in "01":
        monkeypatch.setenv("HOST2_CAP_APART", v)
        out.append(_named(k)[0][SIDE])
    assert out[0]["pinch"] == out[1]["pinch"] and out[1]["pinch"][1] - out[1]["pinch"][0] >= 6


def test_said_why(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_APART", "1")
    k = _hdpe()
    monkeypatch.setattr(LV, "_shapes", lambda C, wide, stacked: ["pinch"])
    s = LV.line_text("the cap", k, *LV.ways(CL, k))
    assert SIDE + " (nearest to it: pinch, thumb and finger lean 2" in s and "deg apart, one pushes it down, the other up)" in s, s
    assert body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []


def test_what_is_asked_of_whom(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_APART", "1")
    assert LV.apart_most(CL, "pinch", True) == 20.0 and LV.apart_most(CL, "pinch", False) is None and LV.apart_most(object(), "pinch", True) is None
    monkeypatch.setenv("HOST2_CAP_APART", "0")
    assert LV.apart_most(CL, "pinch", True) is None
    assert LV.apart({"thumb": (0, 15.0, 0), "index": None, "middle": (0, -15.0, 0)}) == pytest.approx(30.0) and LV.apart({"thumb": None, "index": (0, 1.0, 0)}) is None


def test_live_clause():
    d = {"hand": "left", "shape": "pinch", "wide_mm": 46.0, "lo": 1.0, "hi": 1.017, "deep": False, "thumb": {"at": "on", "deg": 15.0}, "finger": {"at": "on", "deg": -15.0}}
    assert "the two lean 30 deg apart, one pushes it down, the other up" in LV.now_text(dict(d, apart=30.0)) and "apart" not in LV.now_text(d)
