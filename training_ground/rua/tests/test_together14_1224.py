"""trial 14's new lines read together: a hold with no finger on the grip is not told as a hand "closed round the grip" without a word; the hand's xyz is not called the finger's point; the ring's own lean stands beside
the ring.  The door lines are the lab's own of 12-24 18:1x (X-ray instrument, k 354)."""
import pytest

from rua.host2 import first_text as FT
from rua.skills import _now as NW

CLEAR = ("- With its grip point at the middle of its grip a hand touches nothing else there when it is turned so: fingers forward, palm left (left or right hand): pinch open 40 mm (value -0.37); fingers forward, palm right "
         "(left or right hand): pinch open 40 mm (value -0.37); fingers left, palm forward (left or right hand): pinch open 40 to 126 mm (value -0.37 to 1.00); fingers right, palm forward (left hand): pinch open 40 to 126 mm "
         "(value -0.37 to 1.00) or power open 177 mm (value 1.00); fingers right, palm forward (right hand): pinch open 40 to 126 mm (value -0.37 to 1.00) or power open 150 to 177 mm (value 0.69 to 1.00). Turned so it does touch "
         "something, however far open: fingers forward, palm down; fingers up or down, palm forward (tried: pinch open 40 to 126 mm, power open 60 to 177 mm).")
ENDS = ("- When the hand closes there: fingers forward, palm left (pinch): the thumb ends on the grip, the fingers on the leaf, not on the grip; fingers forward, palm right (pinch){}: the thumb ends on the grip, the fingers on "
        "base_link, not on the grip; in the other ways named a finger ends on the grip.")
HELD = ("- The grip held so, the arm's joints with column and waist go round with the leaf from here (as a move() straight from here leaves trunk and elbow; the room not counted; 69 deg asked): fingers forward, palm left: 64 deg "
        "in the left hand, 64 deg in the right hand; fingers forward, palm right: 65 deg in the left hand, 61 deg in the right hand; fingers left, palm forward: 48 deg in the left hand, 6 deg in the right hand (up to 48 with trunk "
        "and elbow placed otherwise); fingers right, palm forward: 18 deg in the left hand, 69 deg in the right hand.")


def _held(monkeypatch, *lines):
    monkeypatch.setenv("HOST2_HELD_FIRST", "1")
    hands = {h: {"xyz": [0.3, 0.0, 1.2], "ypr": [0, 0, 0], "opening_mm": 177.0, "holding": None, "shape": "open"} for h in ("left", "right")}
    L = FT.arrange("\n".join(lines), {"kind": "door"}, hands, "door", "door").split("\n")
    l = next(l for l in L if l.startswith("- With the hand closed round the grip"))
    return dict(r.split(": ", 1) for r in l.split("): ", 1)[1].rstrip(".").split("; "))


def test_the_ways_on_which_no_finger_holds_are_marked_beside_their_degrees(monkeypatch):
    R = _held(monkeypatch, CLEAR, ENDS.format(""), HELD)
    no = " (no finger on the grip in pinch)"
    assert R["left hand, fingers forward, palm right"] == "65 deg" + no and R["right hand, fingers forward, palm left"] == "64 deg" + no
    assert R["right hand, fingers right, palm forward"] == "69 deg" and R["right hand, fingers left, palm forward"] == "6 deg (up to 48 with trunk and elbow placed otherwise)"
    assert len(R) == 8 and sum(no in v for v in R.values()) == 4


def test_one_hand_only_and_nothing_without_that_line(monkeypatch):
    R = _held(monkeypatch, CLEAR, ENDS.format(" of the right hand"), HELD)
    assert "no finger" in R["right hand, fingers forward, palm right"] and R["left hand, fingers forward, palm right"] == "65 deg"
    assert not any("no finger" in v for v in _held(monkeypatch, CLEAR, HELD).values())


@pytest.mark.parametrize("most, said", [(1.7, " 12 mm across, which the spoon passes freely up to a lean of 1.7 deg: its spoon is 10 mm over that ring, upright, "), (None, " 12 mm across: its spoon is 10 mm over that ring, upright, ")])
def test_the_ring_s_own_lean_beside_the_ring(most, said):
    """a k 411, a lean of 5 deg: "let go within 25 mm and 12 deg of its place the stand takes it" stood in that line as the only lean, and the ring took the spatula out of the hand"""
    n = {"what": "back", "hand_at": [0.579, -0.312, 0.922], "hand_ypr": [0, 5, 90], "ring": {"up_mm": 66.5, "across_mm": 12.4986, **({} if most is None else {"lean_most": most})}}
    s = NW._t_ring({"hand": "right", "end": "the spoon's centre"}, n)
    assert s.startswith("; its stand holds it in a ring" + said) and "12 deg" not in s


def test_the_hand_s_xyz_is_not_the_finger_s_point():
    import inspect

    from rua.skills.door import finger_at as FA, over_edge as OE
    for m in (FA, OE):
        s = inspect.getsource(m)
        assert ", its point at" not in s and ", that hand's xyz " in s


def test_no_name_of_the_simulator_where_a_digit_ends(monkeypatch):
    from rua.skills.door import hold_ends as HE
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    L = HE.told([("left", "forward", "right", "pinch", {"thumb": "it", "index": "base_link", "middle": "leaf"})])
    assert "base_link" not in L[0] and "the fingers on a fixed part of the room and the leaf, not on the grip" in L[0], L
