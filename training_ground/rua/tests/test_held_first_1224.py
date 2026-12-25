"""HOST2_HELD_FIRST: in the driver's first text of a door the hold that goes round furthest stands first, right behind the ways a hand stands clear, also where the line says "the room not counted"."""
import pytest

from rua.host2 import first_text as FT

CLEAR = ("- With its grip point at the middle of its grip a hand touches nothing else there when it is turned so: fingers forward, palm right (left or right hand): power open 120 to 177 mm (value 0.36 to 1.00); "
         "fingers right, palm forward (left or right hand): pinch open 40 to 55 mm (value -0.37 to -0.13). Turned so it does touch something, however far open: fingers forward, palm left (tried: pinch open 40 to 126 mm).")
BETWEEN = "- The robot stands at u_m 0.00, v_m 0.39 of the station: its front 0.39 m from the station's front line."
ENDS = "- When the hand closes there: fingers forward, palm right (power): the thumb ends on the grip, the fingers on the leaf, not on the grip; in the other ways named a finger ends on the grip."
HELD = ("- The grip held so, the arm's joints with column and waist go round with the leaf from here ({}; 90 deg asked): fingers forward, palm right: 54 deg in the left hand, 52 deg in the right hand; "
        "fingers right, palm forward: 6 deg in the left hand (up to 68 with trunk and elbow placed otherwise), none in the right hand (the robot's trunk has no room there).")
LED, ASKED = "the room not counted", "as a move() straight from here leaves trunk and elbow; the room not counted"


def _text(how):
    hands = {h: {"xyz": [0.3, 0.0, 1.2], "ypr": [0, 0, 0], "opening_mm": 177.0, "holding": None, "shape": "open"} for h in ("left", "right")}
    return FT.arrange("\n".join([CLEAR, BETWEEN, ENDS, HELD.format(how)]), {"kind": "door"}, hands, "door", "door").split("\n")


@pytest.mark.parametrize("how", [LED, ASKED, "nothing in the way counted"])
def test_the_furthest_hold_first_right_behind_the_ways(monkeypatch, how):
    monkeypatch.setenv("HOST2_HELD_FIRST", "1")
    L = _text(how)
    i = next(i for i, l in enumerate(L) if "a hand stands clear so:" in l)
    assert L[i + 1] == ENDS and len(L) == 4
    assert L[i + 2].startswith(f"- With the hand closed round the grip (value -1) in one of these ways, how far the arm's joints with column and waist go round with the leaf from here, of the 90 deg asked ({how}): ")
    rows = L[i + 2].split("): ", 1)[1].rstrip(".").split("; ")
    assert [r.split(": ")[1] for r in rows] == ["54 deg (no finger on the grip in power)", "52 deg (no finger on the grip in power)", "6 deg (up to 68 with trunk and elbow placed otherwise)", "none (the robot's trunk has no room there)"]


def test_off_the_lines_stay_where_they_are(monkeypatch):
    monkeypatch.delenv("HOST2_HELD_FIRST", raising=False)
    L = _text(ASKED)
    assert L[-2:] == [ENDS, HELD.format(ASKED)]
