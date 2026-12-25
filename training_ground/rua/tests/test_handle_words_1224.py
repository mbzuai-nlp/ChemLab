"""HOST2_HANDLE_SIDES in the words of somebody who had never seen it: which turns press square, what another turn does and how far straight fingers are beside it; the later line says the same word."""
import pytest

from rua.skills import _handle_sides as HS

G1, BOX = "unitree_g1d_dex3", (30.0, 26.0)


def test_what_a_turn_beside_does_is_said():
    """The 10 mL pipette of ester's fume hood: straight fingers are 14 deg beside; at [76, 0, 90] the robot's head stood in the hood, the left hand did not get to [-49, 0, -90]."""
    t = HS.words(G1, BOX, 148.5, lambda h, y, r: (h, y) == ("right", -14))
    assert "its 30 mm run along [-0.85, 0.52], its 26 mm along [-0.52, -0.85] (x, y)" in t
    assert "these turns: ypr [-14, 0, 90] (right hand, palm left): there the hand gets to the held place from where the robot stands, and the robot stands clear; " in t
    assert "ypr [76, 0, 90] (right hand, palm left), ypr [-49, 0, -90] or ypr [41, 0, -90] (left hand, palm right): there it does not." in t
    assert "fingers straight ahead: right hand 14 deg, left hand 41 deg), and the box can turn between the fingers." in t
    assert "lies flat" not in t and "you should" not in t and "best" not in t


@pytest.mark.parametrize("gaps,free,says", [("1", [0.04, 0.055], "pinch open 40 to 55 mm"), ("1", [0.04, 0.126], "pinch open 40 mm (value -0.37) or 126 mm (value 1.00)"), ("0", [0.04, 0.055], "pinch open 40 to 55 mm")])
def test_the_opening_that_is_free_is_said(monkeypatch, gaps, free, says):
    """Beside other tools the hand is not free wide open (ICP's 1 mL pipette, straight fingers: 40 to 55 mm).  an earlier check: "40 to 126 mm" may not stand there when 55, 75 and 100 touch."""
    from rua.host2.bodies import G1D
    monkeypatch.setenv("HOST2_OPEN_GAPS", gaps)
    v = HS.said_open(G1D.__new__(G1D), free)
    assert v.startswith(says) and "(value " in v
    t = HS.words(G1, BOX, 90.0, lambda h, y, r: v if h == "right" and y == 18 else False)
    assert f"ypr [18, 0, 90], {v} (right hand, palm left): there the hand gets" in t


def test_none_free_none_known():
    t = HS.words(G1, BOX, 148.5, lambda h, y, r: False)
    assert "(left hand, palm right): at none of them does the hand get to the held place with the robot clear. At other yaws" in t and "there it does not" not in t
    t = HS.words(G1, BOX, 148.5)
    assert t.count("ypr [") == 4 and "held place" not in t and "At other yaws it presses aslant" in t
    assert "aslant" not in HS.words("no_such_body", BOX, 90.0)


@pytest.mark.parametrize("face", [0.0, 30.0, 90.0, 150.0])
def test_aslant_straight_ahead(face):
    ln = HS.press_line(G1, 28.0)
    t = HS.words(G1, BOX, face)
    for h, q in (("right", -ln), ("left", ln)):
        off = abs(((q - face + 45.0) % 90.0) - 45.0)                                          # the press line of straight fingers against the nearest side's normal
        said = int(t.split("fingers straight ahead: ")[1].split(f"{h} hand ")[1].split(" deg")[0])
        assert abs(said - off) <= 1.0


def test_the_later_line_uses_the_same_word():
    from rua.skills import _now as N
    d = {"loads": 1, "done": 0, "ml": 5.0, "from": "a", "to": "b", "spilled": False, "hand": "right", "off_mm": 3.0, "beside_flat": 12.3, "name": "tool_pipette10_x", "loaded": False, "docked": False,
         "held": True, "end": "the tip's end", "at": [0.7, 0.0, 1.0], "verb": "pipette"}
    t = N._t_tool(d)
    assert "its pinch 12 deg aslant on the handle's sides (0 = square)" in t and "beside flat" not in t
