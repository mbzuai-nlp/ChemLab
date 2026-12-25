"""HOST2_EARLY_TOUCH (rua/skills/_early_touch.py): a clear opening far over the thing's width is no closing on it."""
import inspect

from rua.host2 import session as SE
from rua.host2 import step_session as SS
from rua.skills import _early_touch as ET
from rua.skills import _near_ways as NW


def test_a_50_ml_tube_and_a_vial(monkeypatch):
    monkeypatch.setenv(ET.SWITCH, "1")
    s = ET.sentence(["pinch open 75 to 126 mm (value 0.19 to 1.00)", "tip open 40 to 51 mm"], 0.034, "qtube50_1")
    assert s.startswith("qtube50_1 is 34 mm wide: where a hand stands clear only from 75 mm on, other parts of it than the pads meet qtube50_1 or its cap first")
    assert "earlier" not in s and " of " not in s.replace("parts of it", "")          # the fact alone, no counts of older runs
    assert "from 75 mm on" in ET.sentence(["pinch open 75 mm"], 0.017, "a")


def test_nothing_from_60_mm_on(monkeypatch):
    """There the early touch tells good closings from bad ones no better than chance (3 of 16 against 3 of 15)."""
    monkeypatch.setenv(ET.SWITCH, "1")
    assert ET.sentence(["pinch open 100 to 126 mm (value 0.59 to 1.00) at z 0.439"], 0.060, "std_cu_1000") == ""


def test_silent_when_the_pads_get_there_first(monkeypatch):
    monkeypatch.setenv(ET.SWITCH, "1")
    assert ET.sentence(["pinch open 49 to 126 mm"], 0.034, "a") == ""                     # 15 mm over the width
    assert ET.sentence(["pinch open 100 to 126 mm"], 0.086, "a") == "" and ET.sentence([], 0.06, "a") == "" and ET.sentence(["pinch open 100 mm"], None, "a") == ""
    monkeypatch.setenv(ET.SWITCH, "0")
    assert ET.sentence(["pinch open 100 to 126 mm"], 0.034, "a") == ""


def test_every_kind_of_named_way_is_read():
    ways = [["yaw_deg 30, pitch_deg 0, roll_deg 0", ["pinch open 100 to 126 mm (value 0.59 to 1.00)"]], ["fingers down, palm back", ["power open 63 to 177 mm"]]]
    assert ET.flat(["tip open 40 to 51 mm"], ways) == ["tip open 40 to 51 mm", "pinch open 100 to 126 mm (value 0.59 to 1.00)", "power open 63 to 177 mm"]
    assert ET.early(ET.flat(None, ways), 0.060) == [100]


def test_it_is_asked_for_a_pick_and_told_behind_the_ways():
    s = inspect.getsource(SE)
    i = s.index("def _opens_here"); assert "_early_touch as ET" in s[i:s.index("def _same_turn")] and '"pick"' in s[i:s.index("def _same_turn")]
    w = inspect.getsource(SS._way); assert w.index("clear_ways") < w.index('out.get("clear_early")')
    assert "ET.sentence" in inspect.getsource(NW.line)
