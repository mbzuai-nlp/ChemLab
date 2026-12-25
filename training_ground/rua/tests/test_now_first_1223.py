"""HOST2_NOW_FIRST: the [target] line of a pipetting says how the tip stands now before it says where the hand goes."""
import copy
import re

from rua.skills import _now as NW

D = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "left", "held": True, "docked": False, "loaded": False, "from": "src", "to": "dst", "done": 0, "loads": 1, "ml": 10.0, "asked_ml": 10.0, "spilled": False,
     "off_mm": 300.0, "at": [0.561, -0.033, 1.212], "end": "the tip's end", "lean": {"deg": 0, "about": None},
     "next": {"what": "draw", "in": "src", "way": [0.0, 0.0, -0.104], "mouth": {"up_mm": 15.0, "off_mm": 0.0, "over": [0, 0, -0.005]}, "over": False, "hand_at": [0.563, -0.044, 1.434], "hand_ypr": None,
              "now": {"ok": False, "why": ["100 mm above the liquid's surface"], "fallen": None}}}


def case(**k):
    d = copy.deepcopy(D)
    d["next"].update(k, now_first=True)
    return d


def test_what_is_now_comes_before_the_place_and_nothing_of_it_after():
    t = NW._t_tool(case())
    a, b, c = t.index("now the tip's end is over the opening of src, 15 mm above its rim, not in the draw place: 100 mm above the liquid's surface"), t.index("the middle of the draw place in src is"), t.index("[0.563, -0.044, 1.434]")
    assert a < b < c and "above" not in t[c:] and "not in" not in t[c:] and t.count("above its rim") == 1


def test_switched_off_the_line_is_the_old_one():
    d = copy.deepcopy(D)
    t = NW._t_tool(d)
    assert re.search(r"\[0\.563, -0\.044, 1\.434\], turned as now; the tip's end is over its opening, 15 mm above its rim; not in the draw place: 100 mm above the liquid's surface", t) and "now the tip" not in t
    d["next"]["now_first"] = False
    assert NW._t_tool(d) == t


def test_in_its_place_beside_and_inside():
    t = NW._t_tool(case(way=[0.0, 0.0, 0.0], now={"ok": True, "why": []}, mouth={"up_mm": -90.0, "off_mm": 0.0}))
    assert "now the tip's end is inside src, 90 mm below its rim, in the draw place; the middle of the draw place in src is there" in t and t.count("below its rim") == 1
    t = NW._t_tool(case(mouth={"up_mm": 40.0, "off_mm": 120.0, "over": [0.1, 0.1, 0.0]}, over=True, hand_at=[0.7, 0.1, 1.5]))
    i, j = t.index("120 mm beside the opening of src, 40 mm above its rim"), t.index("it comes over the middle of the opening, 10 mm above the rim")
    assert i < t.index("the middle of the draw place") < j < t.index("[0.700, 0.100, 1.500]") and "not in the draw place" not in t


def test_a_vessel_on_its_side_and_the_way_home_are_as_before():
    d = case(now={"ok": False, "why": [], "fallen": "src lies on its side (88 deg from upright)"})
    assert "src lies on its side" in NW._t_tool(d) and "now the tip" not in NW._t_tool(d)
    d = case()
    d["next"] = {"what": "back", "way": [0.1, 0.2, 0.0], "hand_at": [0.7, 0.1, 1.2], "hand_ypr": None, "now_first": True}
    assert "now the tip" not in NW._t_tool(d) and "the tool is in its place" in NW._t_tool(d)
