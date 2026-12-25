"""HOST2_STAND_WAY: the openings named clear at a pipette's held place in its stand: 22 of 50 moves to it were stopped on the way."""
from types import SimpleNamespace as NS

from rua.skills import _facts as F, _stand_way as SW

ROWS = [("right", "palm left", "R1", {"pinch": (0.7, 0.0, 1.3), "power": (0.7, 0.0, 1.3)}, {"pinch": [0.04, 0.06, 0.08], "power": []}), ("left", "palm right", "R2", {"pinch": (0.7, 0.0, 1.3)}, {"pinch": [0.04]})]


def _sess(yes, log):
    def way_in(bs, h, p, R, s, v):
        log.append((h, s, v))
        y = yes(h, s, v)
        return y if isinstance(y, str) else None if y else "in_the_way"
    return NS(bs=None, ad=NS(way_why=way_in))


def test_each_named_opening_is_asked_and_none_only_after_two_looks():
    log = []
    t = SW.line(_sess(lambda h, s, v: h == "right" and v < 0.05, log), ROWS)
    assert t == " From where the hands are now, in one move, a way to it was found for: right hand, palm left, pinch open 40 mm; none for: right hand, palm left, pinch open 80 mm; left hand, palm right, pinch open 40 mm."
    assert log == [("right", "pinch", 0.04), ("right", "pinch", 0.08), ("right", "pinch", 0.08), ("left", "pinch", 0.04), ("left", "pinch", 0.04)]


def test_all_or_none_and_a_body_that_does_not_say():
    assert "found for each one asked (right hand, palm left, pinch open 40 or 80 mm; left hand" in SW.line(_sess(lambda *a: True, []), ROWS)
    assert SW.line(_sess(lambda *a: False, []), ROWS).startswith(" From where the hands are now, in one move, no way to it was found (")
    assert SW.line(NS(ad=NS(), bs=None), ROWS) == "" and SW.line(_sess(lambda *a: True, []), []) == ""


def test_off_nothing_is_asked_and_a_fault_never_loses_the_line(monkeypatch):
    log = []
    monkeypatch.setenv("HOST2_STAND_WAY", "0")
    assert F._stand_way(_sess(lambda *a: True, log), ROWS) == "" and not log
    monkeypatch.setenv("HOST2_STAND_WAY", "1")
    assert F._stand_way(NS(ad=NS(way_why=lambda *a: 1 / 0), bs=None), ROWS) == ""


def test_a_place_that_is_itself_inside_something_says_nothing_about_the_way():
    """12-24 19:05."""
    log = []
    t = SW.line(_sess(lambda h, s, v: "goal_inside" if h == "left" else v < 0.05, log), ROWS)
    assert "left hand" not in t and "found for: right hand, palm left, pinch open 40 mm; none for: right hand, palm left, pinch open 80 mm." in t
    assert SW.line(_sess(lambda *a: "unreachable", []), ROWS) == ""
