"""HOST2_ABOVE_NOT_PLACE (rua/skills/_above_not_place.py): the point over a place the hand does not get to is said as a point over the place, not in the words of the place itself."""
import importlib

from rua.skills import _above_not_place as AN

FT = importlib.import_module("rua.tests.test_first_text_1223")
OLD = "; it stands clear with the base centre 20 mm higher: once the left hand is at [0.69, 0.12, 0.677], "


def test_at_0_the_words_are_the_ones_before(monkeypatch):
    monkeypatch.delenv("HOST2_ABOVE_NOT_PLACE", raising=False)
    assert AN.words("20", "left", "[0.69, 0.12, 0.677]", "turned as now") == OLD + "turned as now"
    assert AN.words("20", "left", "[0.69, 0.12, 0.677]", "turned as now", " (no way)") == OLD + "turned as now (no way)"
    monkeypatch.setenv("HOST2_ABOVE_NOT_PLACE", "0")
    assert AN.words("20", "left", "[0.69, 0.12, 0.677]", "yaw_deg 1, pitch_deg 2, roll_deg 3") == OLD + "yaw_deg 1, pitch_deg 2, roll_deg 3"


def test_at_1_it_is_a_point_over_the_place_and_not_the_place(monkeypatch):
    monkeypatch.setenv("HOST2_ABOVE_NOT_PLACE", "1")
    w = AN.words("60", "right", "[0.5, 0.1, 1.2]", "turned as now", " (no way to it was found)")
    assert "once the" not in w and "it stands clear with" not in w                     # the words of a place where the thing stands ("it stands there once the hand is at")
    assert "still 60 mm above its place" in w and "the right hand at [0.5, 0.1, 1.2], turned as now (no way to it was found)" in w and w.endswith("it is not in its place there")


def _target(monkeypatch, way):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    up = FT.INSIDE + " With its base centre 20 mm above that point the hand stands clear {}: that hand's xyz is then [0.69, 0.12, 0.677]."
    return FT.FT.message([FT.HEAD[0], FT.PLACE.format(up.format(way)), FT.STATE], FT.MARK, FT.NOW)[2]


def test_the_drivers_own_line_at_0_and_at_1(monkeypatch):
    monkeypatch.delenv("HOST2_ABOVE_NOT_PLACE", raising=False)
    assert _target(monkeypatch, "as it is turned now").endswith("21 mm inside std_cu_1000" + OLD + "turned as now")
    monkeypatch.setenv("HOST2_ABOVE_NOT_PLACE", "1")
    for way, said in (("as it is turned now", "turned as now"), ("at yaw_deg -20, pitch_deg 13, roll_deg -1", "yaw_deg -20, pitch_deg 13, roll_deg -1")):
        t = _target(monkeypatch, way)
        assert t.count("does not get there") == 1 and "once the" not in t
        assert t.endswith("21 mm inside std_cu_1000; over its place that hand stands clear where its base centre is still 20 mm above its place: the left hand at [0.69, 0.12, 0.677], " + said
                          + "; it is not in its place there")


def test_at_2_the_hands_point_is_left_to_the_start_facts(monkeypatch):
    monkeypatch.setenv("HOST2_ABOVE_NOT_PLACE", "2")
    w = AN.words("60", "right", "[0.5, 0.1, 1.2]", "turned as now", " (no way to it was found)")
    assert w == "; over its place that hand stands clear only where its base centre is still 60 mm above its place (no way to it was found); it is not in its place there"
    t = _target(monkeypatch, "as it is turned now")
    assert "once the" not in t and "0.69, 0.12, 0.677" not in t and t.endswith("still 20 mm above its place; it is not in its place there")
