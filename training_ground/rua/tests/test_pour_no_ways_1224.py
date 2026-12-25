"""HOST2_POUR_NO_WAYS (found by an earlier check): with the vessel in the hand a pour's first text names no turns of an empty hand."""
import pytest

LINE = ("- From where the robot stands the mouth of waste_org_1 is 0.16 m ahead of the chassis front, 0.45 m to the right. Farthest x of a hand's grip point at that height and side (joints alone, nothing in the way "
        "counted, best yaw): left hand 0.80 palm right, 0.72 palm down, 0.45 fingers down; right hand 0.70 palm left, 0.79 palm down, 0.53 fingers down: within reach of the left hand (fingers forward with palm right; "
        "fingers down, palm back-right) and of the right hand (fingers forward with palm down; fingers forward-right, palm left-forward; fingers down).")
HANDS = {"left": {"xyz": [0.27, 0.2, 1.15], "ypr": [0, 0, -90], "opening_mm": 177, "holding": None}, "right": {"xyz": [0.27, -0.2, 1.15], "ypr": [0, 0, 90], "opening_mm": 20, "holding": "cuvette_qs_2"}}


def _run(monkeypatch, v, kind="pour", hands=HANDS, line=LINE):
    from rua.host2 import first_text as F
    monkeypatch.setenv("HOST2_POUR_NO_WAYS", v)
    return F.arrange(line, {"kind": kind}, hands)


def test_gone_with_the_vessel_in_hand(monkeypatch):
    s = _run(monkeypatch, "1")
    assert "forward-right" not in s and "within reach of" in s and "0.16 m ahead" in s and "0.45 m to the right" in s, s


@pytest.mark.parametrize("v, kind", [("0", "pour"), ("1", "place")])
def test_else_as_before(monkeypatch, v, kind):
    assert "forward-right, palm left-forward" in _run(monkeypatch, v, kind)


def test_empty_hands_keep_it(monkeypatch):
    H = {h: dict(d, holding=None) for h, d in HANDS.items()}
    assert _run(monkeypatch, "1", hands=H) == _run(monkeypatch, "0", hands=H)


def test_one_hand_only(monkeypatch):
    s = _run(monkeypatch, "1", line="- The mouth of b_1: within reach of the right hand (fingers forward with palm down).")
    assert "palm down" not in s and "within reach of the right hand" in s, s
