"""HOST2_LOW_ROUND: a round thing too low for a grip point to get into it (watch glass, 60 mm across, 8 mm tall): the heights at which thumb and fingers meet its side."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F, _flat as FL, _levels as LV, _low_round as LR

Z = 0.900


def glass(h=0.008, r=0.030, cap=None, tilt=0.0, z=Z):
    return {"n": "g", "base": np.array([0.66, 0.41, z]), "top": np.array([0.66, 0.41, z + h]), "r": r, "h": h, "cap": cap, "held": None, "tilt": tilt, "spec": {}, "axis": np.array([0.0, 0.0, 1.0]), "R": np.eye(3)}


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "ring_top", lambda s, d: Z)
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    monkeypatch.setattr(FL, "_size", lambda s, d: (0.060, 0.060, 0.008))
    monkeypatch.setattr(LV, "levels", lambda s, c, skip: (lambda d: Z))
    monkeypatch.setenv("HOST2_LOW_ROUND", "1")


SESS = NS(ad=None, bs=None, ctx={}, inner=None, step={"verb_class": "pick"})


def test_off_the_line_is_as_before(lab, monkeypatch):
    on = F.low_line(SESS, "glass", glass())
    for v in ("0", ""):
        monkeypatch.setenv("HOST2_LOW_ROUND", v)
        off = F.low_line(SESS, "glass", glass())
        assert "All of these are above its top" in off and "Where the digits meet it" not in off and on.startswith(off)


def test_it_names_the_heights_the_hand_gripped_at(lab):
    s = F.low_line(SESS, "glass", glass())
    assert "Where the digits meet it: its side goes from z 0.900 to 0.908" in s
    got = LR.heights(C, 0.060, Z, Z + 0.008, lambda d: Z, LR.GIVE_M)
    by = {(p, k): (a - Z, b - Z) for p, k, a, b in got}
    assert (20.0, "pinch") in by and by[(20.0, "pinch")][0] <= 0.025 <= by[(20.0, "pinch")][1] < 0.027                    # by hand 24 and 25 mm over its base; 27 mm (model: 13 deg off level) no more
    assert not [1 for (p, k), (a, b) in by.items() if k == "pinch" and p in (0.0,)]                                 # a level hand: the thumb is under it, the finger over it
    assert "pinch z 0.924" in s.split("pitch_deg 20: ")[1].split(";")[0] and "at no height with pitch_deg 0" in s
    assert "when the grip point is at: fingers forward, palm down, pitch_deg 20: pinch z" in s                       # 12-24 rehearsal: 4 of 7 picks took pitch_deg 20 with the palm to the side, all four lost


def test_other_things_keep_their_line(lab, monkeypatch):
    for d in (glass(h=0.060), glass(cap={"on": True, "r": 0.03, "lo": np.zeros(3), "hi": np.ones(3)}), glass(tilt=20.0), dict(glass(), held="left")):
        assert LR.behind(SESS, "x", d, "All of these are above its top (0.908): .") == "All of these are above its top (0.908): ."
    assert LR.behind(SESS, "x", glass(), "It reaches from z 0.900 to 0.908; fingers forward: tip 0.905.") == "It reaches from z 0.900 to 0.908; fingers forward: tip 0.905."
    monkeypatch.setenv("HOST2_FLAT_FACT", "1")
    monkeypatch.setattr(FL, "_size", lambda s, d: (0.050, 0.035, 0.002))
    p = glass(h=0.002, r=0.0305)
    assert FL.sides(SESS, p) and LR.behind(SESS, "x", p, "All of these are above its top (0.902): .") == "All of these are above its top (0.902): ."


def test_in_an_instrument_the_question_with_the_grip_point_on_it_is_not_asked(lab, monkeypatch):
    s0 = "glass and the hand's shapes: pinch. It reaches from z 0.900 to 0.908. glass stands in bal. With its grip point on glass (from its middle to 4 mm under its top) no hand stands clear with the fingers forward (yaw_deg 0), in any of these shapes; nor turned."
    monkeypatch.setattr(LR, "turned", lambda *a: [("right", 90, 20.0, "pinch", 0, 0), ("right", 0, 20.0, "pinch", -10, 0)])
    s = LR.behind(SESS, "glass", glass(), s0)
    assert "no hand stands clear" not in s and "glass stands in bal. Where the digits meet it" in s
    assert "fingers forward, palm down, pitch_deg 20, pinch open 126 mm (value 1.00): yaw_deg 90, 0 with the grip point 10 mm to the right of its middle." in s and "Left hand, open and closing at that height clear of what is beside it" in s and "in none. Right hand" in s


class Body:
    """low_clear that finds a wall on the left (+y) of the thing: a hand with its fingers forward is clear 10 mm to the right of the middle, one turned 90 deg over it."""
    calls = 0

    def hands(self, bs):
        return ["left", "right"]

    def low_clear(self, bs, h, xy, zs, rows, wide, skip=()):
        Body.calls += 1
        turned = lambda R: abs(float(R[1][0])) > 0.9                                                              # noqa: E731 - the fingers to the left or right
        return [zs[-1] if turned(R) or xy[1] < 0.405 else None for _k, _g, R in rows]


def test_a_wall_beside_it_is_counted_while_the_hand_closes(lab, monkeypatch):
    monkeypatch.setattr(F, "shape_points", lambda s: {k: [0.0, 0.0, -0.05] for k in ("pinch", "power", "tip", "nip")})
    sess = NS(ad=Body(), bs=None, ctx={}, inner=None, step={"verb_class": "pick"}, reward_mem={})
    got = LR.heights(C, 0.060, Z, Z + 0.008, lambda d: Z, LR.GIVE_M)
    v = LR.turned(sess, glass(), got)
    assert {w[1] for w in v} == {0, 90, -90} and {w[4] for w in v if w[1] == 0} == {-10} and {w[4] for w in v if w[1]} == {0}
    s = F.low_line(sess, "glass", glass())
    n = Body.calls
    assert "10 mm to the right of its middle" in s and F.low_line(sess, "glass", glass()) == s and Body.calls == n          # once a verb
    monkeypatch.setattr(Body, "low_clear", lambda self, bs, h, xy, zs, rows, wide, skip=(): [zs[-1]] * len(rows))
    assert LR.turned(sess, glass(), got) is None


def test_where_an_open_hand_is_clear_nowhere_one_open_part_of_the_way_is_asked(lab, monkeypatch):
    """By hand 12-24 13:27 (k 311, a hotplate 22 mm behind the glass): open 126 mm nowhere, open 65 mm gripped and lifted."""
    monkeypatch.setattr(F, "shape_points", lambda s: {k: [0.0, 0.0, -0.05] for k in ("pinch", "power", "tip", "nip")})
    body, seen = Body(), []

    def low_clear(bs, h, xy, zs, rows, wide, skip=(), opens=None):
        seen.append(opens)
        return [zs[-1] if opens and opens[k] < 0.071 and h == "right" and abs(float(R[1][0])) < 0.1 else None for k, _g, R in rows]

    body.low_clear = low_clear
    sess = NS(ad=body, bs=None, ctx={}, inner=None, step={"verb_class": "pick"}, reward_mem={})
    v = LR.turned(sess, glass(), LR.heights(C, 0.060, Z, Z + 0.008, lambda d: Z, LR.GIVE_M))
    assert v and {(w[0], w[1], w[4], w[5]) for w in v} == {("right", 0, 0, 70)} and seen[0] is None
    s = LR.words("glass", 0.060, Z, Z + 0.008, [(20.0, "pinch", 0.924, 0.925)], v, {k: r["opens_mm"] for k, r in C.low_table().items()})
    assert "fingers forward, palm down, pitch_deg 20, pinch open 70 mm (value 0.1" in s and "Left hand" in s and "in none" in s


def test_an_error_never_ends_the_opening(lab, monkeypatch):
    monkeypatch.setattr(LV, "levels", lambda *a: 1 / 0)
    assert LR.behind(SESS, "g", glass(), "All of these are above its top (0.908): .") == "All of these are above its top (0.908): ."
