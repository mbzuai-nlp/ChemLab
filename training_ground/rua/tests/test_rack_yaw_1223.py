"""HOST2_RACK_YAW: a hand turned about the vertical between a rack's neighbours."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F


def rack(monkeypatch, low, on="1", reach=lambda h, yaw: True, r=0.0035):
    for k, v in (("HOST2_THIN_FACT", "1"), ("HOST2_RACK_FACT", "1"), ("HOST2_PART_OPEN", "1"), ("HOST2_ALONG_FACT", "1"), ("HOST2_RACK_YAW", on)):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda sess: {k: np.zeros(3) for k in ("tip", "nip", "pinch", "power")})
    asked = []

    def turn(R):
        R = np.asarray(R)
        p = round(np.degrees(np.arcsin(-R[2, 0])))
        return (round(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) if abs(p) < 80 else 0), p, (0 if abs(p) > 80 else round(np.degrees(np.arctan2(R[2, 1], R[2, 2]))))

    def low_clear(bs, h, xy, zz, rows, wide, names, opens=None, over=False):
        return [low(h, k, turn(R), bool(opens)) for k, _g, R in rows]

    def would(bs, h, xyz, R):
        y = turn(R)[0]
        asked.append((h, y))
        return {"free": True, "why": None} if reach(h, y) else {"free": False, "why": "IK_UNREACHABLE"}
    ad = types.SimpleNamespace(low_clear=low_clear, would=would, hands=lambda bs: ("left", "right"))
    d = dict(n="nmr_tube_3", base=np.array([0.457, -0.085, 0.943]), top=np.array([0.457, -0.085, 1.126]), r=r, h=0.183, tilt=0.0, held=False, cap=None)
    return F.low_in_rack(types.SimpleNamespace(ad=ad, bs=None), "nmr_tube_3", d, C, {"name": "Rack", "z": 1.06}, 0.943, 1.126), asked


def lab(h, k, turn, part):
    """The rack turned a quarter: straight ahead only tip, palm down, part open; turned to the left with pitch 15 it goes in too, level."""
    y, p, r = turn
    if not part or k != "tip" or r:
        return None
    if y == 0:
        return 1.102 if p == 0 else None
    return {30: 1.095, 35: 1.077, 40: 1.077}.get(y) if p == 15 and h == "right" else None


def test_the_level_way_is_said_behind_the_list(monkeypatch):
    s, asked = rack(monkeypatch, lab)
    assert "fingers forward, palm down: tip 1.102. Turned about the vertical too a hand goes below its top there" in s and s.endswith(".")
    assert ": right hand yaw_deg 35, pitch_deg 15, roll_deg 0: tip 1.077 (value -0.3: 18 mm open; thumb and finger at one height)." in s
    assert "yaw_deg 40" not in s and "yaw_deg 30" not in s and "left hand yaw" not in s and asked == [("right", 35)]      # turns next to each other are one


def test_off_nothing_changes(monkeypatch):
    s, asked = rack(monkeypatch, lab, on="0")
    assert "Turned about" not in s and s.endswith("fingers forward, palm down: tip 1.102.") and not asked


def test_only_what_the_arm_reaches(monkeypatch):
    s, asked = rack(monkeypatch, lab, reach=lambda h, y: False)                        # the room as it is: said as before
    assert "Turned about" not in s and asked == [("right", 35)]
    s, _ = rack(monkeypatch, lambda h, k, t, part: 1.09 if t[0] else lab(h, k, t, part), reach=lambda h, y: h == "left" and y == 45)
    assert "Turned about" not in s                                                    # three are asked, no more
    s, _ = rack(monkeypatch, lambda h, k, t, part: (1.09 if t[0] == 45 else None) if t[0] else lab(h, k, t, part), reach=lambda h, y: h == "left")
    assert "left hand yaw_deg 45" in s and "right hand yaw" not in s


def test_a_level_way_named_already_wants_a_gain(monkeypatch):
    """R1: the palm sideways fits and presses level: a turned hand is worth a word only where it is 15 mm lower."""
    side = lambda z: lambda h, k, t, part: (1.090 if abs(t[2]) == 90 else None) if t[0] == 0 else (z if t[0] == 35 and k == "tip" and t[1] == 15 else None)      # noqa: E731
    assert "Turned about" not in rack(monkeypatch, side(1.080))[0] and "yaw_deg 35" in rack(monkeypatch, side(1.074))[0]


@pytest.mark.parametrize("bad", ["raise", "none"])
def test_a_body_that_does_not_answer(monkeypatch, bad):
    def low(h, k, t, part):
        if t[0]:
            if bad == "raise":
                raise RuntimeError("no")
            return None
        return lab(h, k, t, part)
    s, _ = rack(monkeypatch, low)
    assert "Turned about" not in s and "tip 1.102" in s
