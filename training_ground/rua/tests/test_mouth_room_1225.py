"""HOST2_MOUTH_ROOM (rua/skills/_mouth_room.py): in which turns a hand has room at the cap's place on the mouth, as the container stands now."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _cap_room as CR, _facts as F, _levels as LV, _mouth_room as MO

CAP, FOOT = [0.475, 0.082, 0.9135], [0.70, 0.03, 1.10]


def body(name):
    import importlib
    if name != "unitree_g1d_dex3":
        pytest.importorskip("warp")
        pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    return importlib.import_module(f"rua.bodies.{name}.closing")


def scene(monkeypatch, clear, knows=True, on=False, axis=(0.0, 0.0, 1.0), reach=True, holder=None, C=C, sh="pinch"):
    """a cap 58 mm across, 27 mm tall on the bench; its container's mouth at FOOT"""
    asked = []

    def yaw_of(r):
        return int(round(np.degrees(np.arctan2(r[1][0], r[0][0]))))

    def look(bs, h, shape, open_m):
        def hand(X, R):
            for x, r in zip(X, R):
                asked.append((h, shape, round(open_m, 4), np.round(HW.shift(list(x), HW.quat(r), C.of_hand(C.grip_from_point(shape), h)), 4).tolist(), yaw_of(r)))
            return [bool(clear(h, yaw_of(r), open_m)) for r in R]
        return NS(hand=hand, whole=lambda x, r: reach) if knows else None

    def so(bs, h, x, r, s, o):
        good = bool(clear(h, yaw_of(r), o))
        return {"room": good} if good else {"room": False, "part": f"{h}_hand_middle_1_link", "thing": "mt_xpr204e", "mm": 10.4}
    k = dict(lo=0.900, hi=0.927, wide=0.058, level=0.900, rim=None, on=on)
    monkeypatch.setenv(MO.ENV, "1")
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "holder", lambda s, n: (holder or {}).get(n))
    monkeypatch.setattr(F, "shape_points", lambda s: {q: C.grip_from_point(q) for q in (sh, "power", "tip", "nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(LV, "_scene", lambda s, d: k)
    monkeypatch.setattr(LV, "_words_of", lambda w: {"pitch 15": "fingers forward, palm down with pitch_deg 15", "pitch 25": "fingers forward, palm down with pitch_deg 25", "palm sideways": "palm left or right"}.get(w, w))
    monkeypatch.setattr(LV, "ways", lambda c, q: ([("palm left or right", [(sh, 0.920, 0.930)]), ("fingers forward, palm down with pitch_deg 15", [("power", 0.946, 0.955), (sh, 0.929, 0.945)]),
                                                   ("fingers forward, palm down with pitch_deg 25", [(sh, 0.929, 0.945)])], []))
    from rua.skills.recap import reward as RR
    monkeypatch.setattr(RR, "seat", lambda _i, _n: (FOOT, NS(cfg=NS(thread_start_m=0.005))))
    d = {"n": "tube_1", "axis": list(axis), "cap": {"c": CAP, "h": 0.027, "r": 0.029, "on": on, "axis": [0, 0, 1], "p": CAP}}
    def room_so(bs, h, shape, opens):
        return lambda X, R: [all(clear(h, yaw_of(r), o) for o in opens) for r in R]
    return NS(ad=NS(stand_look=look, stands_so=so, **({} if knows else {"room_so": room_so})), bs=None, inner=None), d, asked


def test_the_place_is_the_mouth_and_the_hand_holds_the_cap(monkeypatch):
    s, d, asked = scene(monkeypatch, lambda h, y, o: True)
    t = MO.line(s, d)
    mid = FOOT[2] + 0.5 * 0.027 + 0.005
    assert f"its middle at [0.700, 0.030, {mid:.3f}]" in t and "as tube_1 stands now" in t
    assert all(np.allclose(p[:2], FOOT[:2], atol=1e-3) for _h, _s, _o, p, _y in asked)
    up = {q: round(p[2] - mid, 3) for _h, q, _o, p, _y in asked}
    assert up["pinch"] == pytest.approx(0.937 - 0.9135, abs=2e-3) and up["power"] == pytest.approx(0.9505 - 0.9135, abs=2e-3)            # as far over its middle as half way up the loose cap's heights
    assert {o for _h, q, o, _p, _y in asked if q == "pinch"} == {0.058, 0.076} and {y for *_a, y in asked} == set(CR.turned())             # on the cap, and as turn() opens between two grips
    assert "left hand pitch_deg 15: yaw -90, -60, -30, 0, 30, 60, 90 (power and pinch); pitch_deg 25: yaw -90, -60, -30, 0, 30, 60, 90 (pinch)" in t and "has none there" not in t and "palm left" not in t


@pytest.mark.parametrize("name", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_the_balance(monkeypatch, name):
    """the right hand has room turned to its left only, the left one in no turn: both are said, and what stands there; the same words for both robots"""
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    s, d, _a = scene(monkeypatch, lambda h, y, o: h == "right" and y >= 60, C=body(name), knows=name == "unitree_g1d_dex3", sh="pinch" if name == "unitree_g1d_dex3" else "tripod")          # (the H2 Plus has no look at many places in one go)
    t = MO.line(s, d).replace("tripod", "pinch")
    assert "left hand in none of the turns looked at; right hand pitch_deg 15: yaw 60, 90 (power and pinch); pitch_deg 25: yaw 60, 90 (pinch)" in t
    assert t.count("with fingers forward (yaw 0) has none there") == 2 and "middle finger would be 10 mm inside mt_xpr204e" in t and "_link" not in t
    for w in ("use", "take the", "both hands", "better", "should", "try"):
        assert f" {w} " not in t


def test_room_on_the_cap_but_not_to_open_is_no_room_and_an_arm_that_does_not_get_there_neither(monkeypatch):
    s, d, _a = scene(monkeypatch, lambda h, y, o: o < 0.06)
    assert "left hand in none of the turns looked at; right hand in none of the turns looked at" in MO.line(s, d)
    s, d, _a = scene(monkeypatch, lambda h, y, o: True, reach=False)
    assert "right hand in none" in MO.line(s, d)


@pytest.mark.parametrize("kw", [dict(on=True), dict(axis=(0.5, 0.0, 0.86)), dict(holder={"tube_1_cap": "left"})])
def test_when_nothing_is_said(monkeypatch, kw):
    s, d, _a = scene(monkeypatch, lambda h, y, o: True, **kw)
    assert MO.line(s, d) is None


def test_a_container_in_a_hand(monkeypatch):
    s, d, asked = scene(monkeypatch, lambda h, y, o: True, holder={"tube_1": "left"})
    t = MO.line(s, d)
    assert "as tube_1 is in the left hand now" in t and "left hand pitch_deg" not in t and "right hand pitch_deg 15" in t and {h for h, *_r in asked} == {"right"}


def test_off_is_as_before(monkeypatch):
    s, d, asked = scene(monkeypatch, lambda h, y, o: True)
    monkeypatch.setenv(MO.ENV, "0")
    assert MO.line(s, d) is None and not asked


def test_both_robots_can_say_it(monkeypatch):
    from rua.host2 import bodies as B
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    assert "stand_look" in vars(B.G1D) and "stands_so" in vars(B.G1D) and "stands_so" in vars(B.H2Plus) and "room_so" in vars(B.H2Plus)


def test_h2_plus_on_its_own_model(monkeypatch):
    """the second robot's own look, whole robot: beside a post fewer turns, and those the move's own look has (stands_so); nothing moves"""
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    c = body("unitree_h2plus")
    from rua.host2 import bodies as B
    from rua.tests.test_h2plus7_1223 import body as robot, box
    s, _d, _a = scene(monkeypatch, None, C=c, sh="tripod")
    s.ad, s.bs = B.H2Plus(), robot(box("/L/post", -1, (0.36, -0.10, 1.22), (0.10, 0.20, 0.20)))
    was = s.bs.q_cmd.copy(), s.bs.q.copy()
    rows, front = MO.turns(s, "right", {"p": [0.50, -0.10, 1.10], "wide": 0.058, "rows": [("fingers forward, palm down with pitch_deg 15", [("tripod", 0.012)])]})
    assert np.array_equal(s.bs.q_cmd, was[0]) and np.array_equal(s.bs.q, was[1])
    got = rows[(15, 0, "tripod")]
    assert 0 not in got and 90 in got and "inside" in front and "post" in front
    for y in (-60, 60, 90):
        q = HW.quat(HW.rot_ypr(float(y), 15.0, 0.0))
        x = HW.shift([0.50, -0.10, 1.112], q, c.of_hand(c.grip_from_point("tripod"), "right"), -1.0)
        assert (y in got) == all(s.ad.stands_so(s.bs, "right", x, HW.rot(q), "tripod", o)["room"] for o in (0.058, 0.076)), (y, got)
