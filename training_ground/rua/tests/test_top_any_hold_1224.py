"""HOST2_TOP_ANY_HOLD (rua/skills/_top_ways.py): no hand asked is not no hand clear."""
import numpy as np
import pytest

from rua.skills import _cold as CR
from rua.skills import _top_ways as TW
from rua.tests.test_doors6_1223 import ses  # noqa: F401 - the robot's model without a simulator
from rua.tests.test_top_ways_1223 import closes, scene

ENV = "HOST2_TOP_ANY_HOLD"
OLD = " With its grip point 3 mm under that top no hand whose digits press on its side stands clear either, fingers forward or down, at none of the turns looked at."


def vial(monkeypatch, clear, top_of_band=0.985):
    """a vial 100 mm up, the digits both on its glass up to 15 mm under the top: at 0 to 10 mm under it nobody is asked"""
    s, d, asked = scene(monkeypatch, lambda h, k, w, p: k in ("nip", "tip"))
    closes(monkeypatch, s, clear)
    win = CR.Windows({(w, k): (-9.0, top_of_band) for w in ("palm down", "pitch 15", "palm sideways", "pitch 45", "pointing down") for k in ("nip", "tip", "pinch", "power")})
    win.what = "its"
    monkeypatch.setattr(CR, "windows", lambda *a: win)
    return s, d, asked


@pytest.mark.parametrize("v", [None, "0"])
def test_off_the_line_is_letter_for_letter_the_old_one(monkeypatch, v):
    s, d, asked = vial(monkeypatch, lambda h, k, z, o: True)
    monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
    assert TW.line(s, "v", d) == OLD and not asked


def test_on_the_same_look_is_asked_without_the_window_and_the_line_says_so(monkeypatch):
    s, d, asked = vial(monkeypatch, lambda h, k, z, o: h == "right" and k == "nip" and z >= 0.992)
    monkeypatch.setenv(ENV, "1")
    t = TW.line(s, "v", d)
    assert t.startswith(" With its grip point 7 mm under that top (z 0.993) a hand does stand clear from where the robot stands, open and while it closes on the 20 mm") and "Right hand: " in t and "Left" not in t and "tip" not in t
    assert t.endswith("Up there thumb and finger do not both press on its side: no hand whose digits press on its side stands clear near that top.") and asked
    d["cap"] = {"on": True, "r": 0.01, "hi": np.array([0.5, 0.2, 1.0]), "lo": np.array([0.5, 0.2, 0.99])}
    assert "do not both press on the side under its cap:" in TW.line(s, "v", d)


def test_on_a_hand_that_is_clear_nowhere_stays_no_hand(monkeypatch):
    s, d, _ = vial(monkeypatch, lambda h, k, z, o: False)
    monkeypatch.setenv(ENV, "1")
    assert TW.line(s, "v", d) == OLD


def test_on_where_the_window_reaches_up_there_nothing_changes(monkeypatch):
    got = []
    for v in ("0", "1"):
        s, d, _ = vial(monkeypatch, lambda h, k, z, o: k == "nip" and z >= 0.992, top_of_band=1.01)
        monkeypatch.setenv(ENV, v)
        got.append(TW.line(s, "v", d))
    monkeypatch.setattr(CR, "windows", lambda *a: None)
    s, d, _ = scene(monkeypatch, lambda *a: False)
    assert got[0] == got[1] and "7 mm under that top" in got[0] and "no hand stands clear either" in TW.line(s, "v", d)


def test_on_a_hold_that_does_press_lower_down_is_named_and_as_one_that_presses(monkeypatch):
    """9 mm under the top both digits of some shapes do press: then "up there they do not" would be untrue"""
    s, d, _ = vial(monkeypatch, lambda h, k, z, o: k == "nip", top_of_band=0.991)
    monkeypatch.setenv(ENV, "1")
    t = TW.line(s, "v", d)
    assert t.startswith(" With its grip point 10 mm under that top (z 0.990) a hand whose digits press on its side does stand clear") and "do not both press" not in t
    assert t.endswith("3 mm under that top none does.")


def test_on_a_hold_that_presses_lower_down_but_is_not_clear_leaves_the_other_sentence_true(monkeypatch):
    s, d, _ = vial(monkeypatch, lambda h, k, z, o: k == "nip" and z >= 0.992, top_of_band=0.991)
    monkeypatch.setenv(ENV, "1")
    t = TW.line(s, "v", d)
    assert " 7 mm under that top (z 0.993)" in t and t.endswith("no hand whose digits press on its side stands clear near that top.")
