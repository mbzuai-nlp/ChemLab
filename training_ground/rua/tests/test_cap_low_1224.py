"""HOST2_CAP_LOW_TOLD (rua/skills/_levels.py middle_words, held_low): how far the ends of the digits hang below a cap's lower edge, on a vessel as wide as its cap."""
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F
from rua.skills import _levels as L
from rua.skills import _now as N

VIAL = dict(lo=1.012, hi=1.022, wide=0.020, rim=1.012, on=True, level=lambda _d: 0.947)          # the 20 mL vial on the hood pad, as the lab gives it


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for n in ("HOST2_CAP_APART", "HOST2_CAP_LOW_END", "HOST2_CAP_LOW_TOLD"):
        monkeypatch.setenv(n, "1")


def _line(k):
    rows, none = L.ways(C, k)
    return L.line_text("the cap", k, rows, none, C=C)


def test_the_first_message_says_what_the_middle_is():
    s = _line(VIAL)
    assert "The cap's own middle, z 1.017, is not among these heights" in s
    assert "pitch_deg 25: nip by 2 mm" in s and "nip by 3 mm" in s                       # closing.meets: 1.7 and 2.6 mm


def test_off_nothing_changes(monkeypatch):
    new = _line(VIAL)
    rows, _none = L.ways(C, VIAL)
    said = L.middle_words(C, VIAL, rows)
    monkeypatch.setenv("HOST2_CAP_LOW_TOLD", "0")
    assert said and new.replace(said, "") == _line(VIAL)


@pytest.mark.parametrize("k", [dict(VIAL, rim=None), dict(VIAL, on=False), dict(VIAL, lid=True)])
def test_only_where_the_glass_is_as_wide_as_its_cap(k):
    assert L.middle_words(C, k, [("fingers forward, palm down with pitch_deg 25", [("nip", 1.021, 1.024)])]) == ""


def test_not_when_the_middle_is_named():
    assert L.middle_words(C, VIAL, [("fingers forward, palm down with pitch_deg 25", [("nip", 1.016, 1.024)])]) == ""


def _sess(monkeypatch, dz, shape="nip"):
    monkeypatch.setattr(L, "_scene_of", lambda sess, d: VIAL)
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "shape_points", lambda sess: {})
    from rua.host2 import hand_words as HW
    import numpy as np
    R, half = np.array(HW.rot_ypr(0.0, 25.0, 0.0)), 0.5 * 25.0 * np.pi / 180.0
    xyz = np.array([0.494, -0.055, 1.017 + 1e-3 * dz]) - R @ np.array(C.of_hand(C.grip_from_point(shape), "right"))
    v = {"xyz": [float(x) for x in xyz], "quat_xyzw": [0.0, float(np.sin(half)), 0.0, float(np.cos(half))], "shape": shape}
    return types.SimpleNamespace(bs=None, ad=types.SimpleNamespace(observe=lambda bs: {"hands": {"right": v}}))


def test_the_hand_that_grips_it_low(monkeypatch):
    e = L.held_low(_sess(monkeypatch, 0), None, "right")
    assert e and round(e["thumb"]) == 1 and round(e["finger"]) == 2
    s = N._t_grip({"on": True, "held_low": e}, "in the right hand")
    assert s.startswith(", in the right hand's grip (its thumb's end hangs 1 mm below the cap's lower edge, its finger's end hangs 2 mm") and s.endswith("(on its thread the container goes where that hand goes)")


def test_at_a_named_height_nothing_is_said(monkeypatch):
    assert L.held_low(_sess(monkeypatch, 5), None, "right") is None
    assert N._t_grip({"on": True, "held_low": None}, "in the right hand") == ", in the right hand's grip (on its thread the container goes where that hand goes)"


def test_off_the_hand_says_nothing(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_LOW_TOLD", "0")
    assert L.held_low(_sess(monkeypatch, 0), None, "right") is None


@pytest.mark.parametrize("go,wide,said", [("1", 0.020, True), ("0", 0.020, False), ("1", 0.0205, True), ("1", 0.018, False), ("1", 0.0118, False), ("2", 0.020, False), ("3", 0.020, False)])
def test_the_count_stands_only_where_it_was_counted(monkeypatch, go, wide, said):
    """by hand with HOST2_TURN_LETS_GO=1, on the 20 mL vial's cap (20.5 mm wide; 10 to 11 mm tall in the action frame, by how it leans: read live 14:18)"""
    monkeypatch.setenv("HOST2_TURN_LETS_GO", go)
    k = dict(VIAL, wide=wide)
    s = L.middle_words(C, k, L.ways(C, k)[0])
    assert "own middle" in s and ("0 of 9 opened" in s and "36 of 38" in s) is said


def test_level_with_the_edge_is_said_too(monkeypatch):
    """read live 12-24 14:16: the hand stood 1 mm higher than asked, its ends 0.2 mm from the edge"""
    e = L.held_low(_sess(monkeypatch, 1), None, "right")
    assert e and "level with the cap's lower edge" in L.held_words(e)
    assert L.held_low(_sess(monkeypatch, 4), None, "right") is None                     # a named height


@pytest.mark.parametrize("hand,asked", [("right", ["right"]), ("left", ["left"]), (None, [])])
def test_the_target_line_asks_the_hand_that_has_it(monkeypatch, hand, asked):
    """read live 12-24 14:16: the scene calls the hand "right", not "in the right hand"; the first form of the question never asked"""
    import numpy as np
    got = []
    cap = dict(p=np.array([0.494, -0.055, 1.017]), c=np.array([0.494, -0.055, 1.017]), lo=np.array([0.494, -0.055, 1.012]), hi=np.array([0.494, -0.055, 1.022]), axis=np.array([0.0, 0.0, 1.0]), r=0.010, h=0.010, on=True)
    monkeypatch.setattr(F, "item", lambda sess, n: dict(n=n, cap=cap, base=np.zeros(3), top=np.ones(3), r=0.0114, tilt=0.0, held=None))
    monkeypatch.setattr(F, "at", lambda sess, p: [float(x) for x in p])
    monkeypatch.setattr(F, "holder", lambda sess, n: hand)
    monkeypatch.setattr(N, "_thing", lambda sess, n: {"name": n})
    monkeypatch.setattr(N, "hands_from", lambda sess, at, n: [])
    monkeypatch.setattr(L, "now_of", lambda sess, it, hands: None)
    monkeypatch.setattr(L, "held_low", lambda sess, it, h: got.append(h) or {"thumb": 1.0, "finger": 2.0, "edge": 1.012})
    sess = types.SimpleNamespace(ctx={"container": "vial"}, reward_mem={}, step={"verb_class": "uncap"})
    d = N._cap(sess, {"cap_on": True, "container": "vial"}, {"need_deg": 360.0})
    assert got == asked and bool(d.get("held_low")) is bool(asked)


@pytest.mark.parametrize("hi", [1.022, 1.0225, 1.023])
def test_the_count_does_not_hang_on_a_rounding(monkeypatch, hi):
    monkeypatch.setenv("HOST2_TURN_LETS_GO", "1")
    k = dict(VIAL, wide=0.0205, hi=hi)
    assert "36 of 38" in L.middle_words(C, k, L.ways(C, k)[0])
