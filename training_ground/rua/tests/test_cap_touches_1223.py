"""HOST2_CAP_TOUCHES, default 0: the line of the heights at which the digits meet a cap says how much higher the finger's end is than the thumb's."""
import re

from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.skills import _levels as LV
from rua.tests.test_talk_caps_1222 import scene


def said(monkeypatch, on, w=0.058, h=0.027):
    monkeypatch.setenv("HOST2_CAP_TOUCHES", on)
    k = dict(scene(w, h, True, lambda d: 0.0, z=1.0))
    rows, none = LV.ways(CL, k)
    return LV.line_text("the cap", k, rows, none, over=LV.higher(CL, k, rows))


def test_off_is_the_line_as_it_was(monkeypatch):
    k = dict(scene(0.058, 0.027, True, lambda d: 0.0, z=1.0))
    assert said(monkeypatch, "0") == LV.line_text("the cap", k, *LV.ways(CL, k)) and "mm)" not in said(monkeypatch, "0").split("when its grip point")[1]


def test_a_level_hand_presses_far_apart_a_tilted_one_does_not(monkeypatch):
    s = said(monkeypatch, "1")
    level = int(re.search(r"palm down: [^;]*?pinch z [^(;]*\(([+-]\d+) mm\)", s)[1])
    tilted = int(re.search(r"pitch_deg 25: [^;]*?pinch z [^(;]*\(([+-]\d+) mm\)", s)[1])
    at15 = int(re.search(r"pitch_deg 15: [^;]*?pinch z [^(;]*\(([+-]\d+) mm\)", s)[1])
    assert 14 <= level <= 23 and -8 <= tilted <= -4 and 0 <= at15 <= 6 and s.count("In brackets") == 1      # by hand 12-23: 14 to 23, -6, 1
    assert " mm)" not in s.split("palm left or right: ")[1].split(";")[0]
    assert re.sub(r" \([+-]\d+ mm\)| In brackets[^.]*\.", "", s) == said(monkeypatch, "0")


def test_over_mm():
    assert LV.over_mm({"thumb": (-22.0, 0, -12.0), "index": (5.0, 20, 3.0), "middle": (-1.0, 5, 9.0)}) == 21.0
    assert LV.over_mm({"thumb": None, "index": (0, 0, 1.0)}) is None and LV.over_mm({"thumb": (0, 0, 1.0), "index": None}) is None


def test_after_a_turn():
    d = {"wide_mm": 58, "shape": "pinch", "lo": 1.0, "hi": 1.027, "thumb": {"at": "on", "deg": 0}, "finger": {"at": "on", "deg": 0}}
    a = LV.now_text(d)
    assert ", its end 21 mm higher than the thumb's" in LV.now_text({**d, "over": 21.0}) and ", its end 7 mm lower than the thumb's" in LV.now_text({**d, "over": -7.0})
    assert LV.now_text({**d, "over": 1.0}) == a == LV.now_text({**d, "over": None}) and "than the thumb" not in LV.now_text({**d, "over": 21.0, "thumb": {"at": "edge", "deg": -30}})
