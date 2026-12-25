"""(HOST2_DOOR_END_ONCE, the driver): the reach at the asked opening is not told beside how far each hand goes round with the leaf.  Lines of run6, the FT-IR's lid (lab 1, k 383), and of a valve's lever without a hold."""
import pytest

from rua.host2 import first_text as FT

AT = "- At the asked opening the grip is at [0.661, -0.021, 1.539]; it stands 362 mm from the hinge line. On its way it runs on an arc about that line: at 23 deg it is at [0.357, -0.021, 1.277], at 45 deg it is at [0.42, -0.021, 1.403]."
NOW = "- From where the robot stands its grip is 0.07 m ahead of the chassis front, 0.02 m to the right: by the arm's joints alone, nothing in the way counted, within reach of both hands (a grip point gets to x 0.72 .. 0.93 there, by how the hand points)."
END = ("- From where the robot stands its grip at the asked opening is 0.39 m ahead of the chassis front, 0.02 m to the right: within reach of both hands with the fingers forward (palm down, or the left hand's to the right, the "
       "right hand's to the left), not with the fingers down (the arm's joints alone, nothing in the way counted: a grip point gets to x 0.78 .. 0.81 there, with the fingers down to 0.38 .. 0.39).")
HELD = "- The grip held so, the arm's joints with column and waist go round with the leaf from here (the room not counted; 90 deg asked): fingers forward, palm down: 74 deg in the left hand, 71 deg in the right hand."
FIRST = "- With the hand closed round the grip (value -1) in one of these ways, how far the arm's joints with column and waist go round with the leaf from here, of the 90 deg asked (the room not counted): left hand, fingers forward, palm down: 74 deg."
NONE = "- The grip held so, the arm's joints with column and waist go round with the leaf from here (the room not counted; 90 deg asked): fingers forward, palm down: none in the left hand (the robot's trunk has no room there)."


@pytest.mark.parametrize("held", [HELD, FIRST])
def test_the_reach_at_the_end_goes_where_a_hold_is_told_its_degrees(monkeypatch, held):
    monkeypatch.setenv("HOST2_DOOR_END_ONCE", "1")
    assert FT._end_once([AT, NOW, END, held]) == [AT, NOW, held]


def test_it_stays_without_a_hold_without_the_place_and_at_0(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_END_ONCE", "1")
    for L in ([AT, NOW, END], [AT, NOW, END, NONE], [NOW, END, HELD]):
        assert FT._end_once(L) == L
    monkeypatch.setenv("HOST2_DOOR_END_ONCE", "0")
    assert FT._end_once([AT, NOW, END, HELD]) == [AT, NOW, END, HELD]


def test_in_the_whole_first_text(monkeypatch):
    hands = {h: {"xyz": [0.3, 0.0, 1.2], "ypr": [0, 0, 0], "opening_mm": 177.0, "holding": None, "shape": "open"} for h in ("left", "right")}
    out = {}
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_DOOR_END_ONCE", v)
        out[v] = FT.arrange("\n".join([AT, NOW, END, HELD]), {"kind": "door"}, hands, "door", "door")
    assert "at the asked opening is 0.39 m ahead" in out["0"] and "at the asked opening is" not in out["1"] and "the grip is at [0.661, -0.021, 1.539]" in out["1"]
