"""HOST2_CAP_ROOM_ENDS: a turn is named only where the whole closing comes onto the cap, and what a hand in another shape goes into, closed straight from there, is said."""
import numpy as np
import pytest

from rua.skills import _cap_room as CO
from rua.tests.test_cap_room_1224 import scene, words

FREE = {"on": True, "digit": None, "mm": 0.0, "thing": None}


def lay(monkeypatch, shape="open", ends="1", way=None):
    monkeypatch.setenv(CO.ENV, "1")
    monkeypatch.setenv(CO.ENDS, ends)
    words(monkeypatch)
    s, d, _a = scene(monkeypatch, lambda h, y, o: h == "left" and y in (0, 60))
    asked = []

    def shut_way(bs, h, sh, R, at, grip, cap, now=False):
        yaw = int(round(np.degrees(np.arctan2(R[1][0], R[0][0]))))
        asked.append((h, sh, yaw, now, cap, [round(v, 4) for v in at]))
        return way(h, sh, yaw, now)
    s.ad.shut_way = shut_way
    s.bs = type("B", (), {"shape": {"left": shape, "right": shape}})()
    return CO.line(s, d), asked


def test_the_grip_point_and_the_cap_are_asked_as_named(monkeypatch):
    t, asked = lay(monkeypatch, way=lambda h, s, y, now: {"on": True, "digit": "index", "mm": 9.0, "thing": "pad_hood_pad_P3"} if not now else FREE)
    assert "left hand ypr [0, 15, 0] (power and pinch), ypr [60, 15, 0] (power and pinch)" in t and "straight from there" not in t      # run6: such closings gripped 10 of 12, they stay named
    assert {a[4] for a in asked} == {"m_cap"} and all(abs(a[5][0] - 0.475) < 1e-6 for a in asked)      # the cap by its name, the grip point over its middle


def test_a_closing_that_misses_the_cap_is_not_named(monkeypatch):
    t, _a = lay(monkeypatch, way=lambda h, s, y, now: dict(FREE, on=y != 60))
    assert "left hand ypr [0, 15, 0] (power and pinch);" in t


def test_what_the_open_hand_goes_into_is_said_and_only_then(monkeypatch):
    on_pad = lambda h, s, y, now: {"on": True, "digit": "index", "mm": 8.4, "thing": "pad_hood_pad_P3"} if now and s == "pinch" and y == 0 else FREE      # noqa: E731
    t, _a = lay(monkeypatch, way=on_pad)
    assert "left hand ypr [0, 15, 0] (power and pinch), ypr [60, 15, 0] (power and pinch)" in t
    assert t.endswith("The left hand now has the shape open: closed to pinch straight from there its index finger would go 8 mm into hood_pad:P3 on the way to the cap at ypr [0, 15, 0].")
    t2, asked = lay(monkeypatch, shape="pinch", way=on_pad)
    assert "straight from there" not in t2 and not [a for a in asked if a[3] and a[1] == "pinch"]              # it stands in that shape already


@pytest.mark.parametrize("way", [lambda *a: None, None])
def test_off_or_without_an_answer_the_line_is_as_before(monkeypatch, way):
    off, asked = lay(monkeypatch, ends="0", way=lambda *a: {"on": False, "digit": "index", "mm": 20.0, "thing": "x"})
    assert not asked and "left hand ypr [0, 15, 0] (power and pinch), ypr [60, 15, 0] (power and pinch)" in off
    if way:
        assert lay(monkeypatch, way=way)[0] == off


def test_the_picture_of_a_cap_in_front_of_a_plate(monkeypatch):
    """Lab 5's hood in boxes (the bench, one plate 40 mm over it, a cap 58 mm across at x 0.467): closed to pinch from pinch all the way open the fingers meet only the cap, from the open hand they go into the plate."""
    pytest.importorskip("warp")
    from types import SimpleNamespace

    from rua.bodies._twohand import around as AR, roomshapes as RS
    from rua.bodies.unitree_g1d_dex3 import around as AW, closes as CL, closing as C, kin as KM, spec as S
    from rua.host2 import hand_words as HW

    def row(name, b, xyz, size, kind="Cube", d=None):
        m = np.eye(4)
        m[0, 0], m[1, 1], m[2, 2] = size
        m[3, :3] = xyz
        return name, b, kind, d or {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m
    cap = "/lab/RigidObjects_Labware_methanol_cap"
    room = RS.RoomShapes.of_rows([row("/lab/bench/geo", -1, [0.83, 0.0, 0.88], (0.8, 1.4, 0.04)), row("/lab/pad_hood_pad_P3/geo", -1, [0.628, 0.0, 0.943], (0.15, 0.15, 0.005)),
                                  row(cap + "/geo", 0, [0, 0, 0], (1, 1, 1), "Cylinder", {"axis": 2, "r": 0.029, "h": 0.0135, "a": 0.0135})], [cap], [(np.eye(3), np.array([0.467, 0.0, 0.9135]))], ())
    f = AR.Finder(AW.body_of(KM.Kin(), KM.ROOT), lambda: room, name=lambda p: p.split("/")[2])
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(AW, "finder", lambda _s: f)
    q = {n: v for h in ("left", "right") for n, v in S.shape_joint_q(h, "open", 0.0).items()}
    ses = SimpleNamespace(RA=np.eye(3), oA=np.zeros(3), M={s: np.array(S.PALM_IN_HAND[s]) for s in ("left", "right")}, tgt=None, qdict=lambda _q=None: q)
    for hand in ("left", "right"):
        ask = lambda now, at=(0.467, 0.0, 0.937), c="methanol_cap": CL.shut_way(ses, hand, "pinch", HW.rot_ypr(0.0, 15.0, 0.0), at, C.of_hand(C.grip_from_point("pinch"), hand), c, now)      # noqa: E731,B023
        assert ask(False) == {"on": True, "digit": None, "mm": 0.0, "thing": None}
        w = ask(True)
        assert w["on"] and w["thing"] == "pad_hood_pad_P3" and w["digit"] in ("index", "middle") and 4.5 < w["mm"] < 12
        assert not ask(False, at=(0.40, 0.30, 0.937))["on"]                      # a hand beside the cap
        assert ask(False, c="styrene_cap") is None                                # a cap that is not in the picture


def test_both_hands_say_from_which_shape_once():
    """PLGA k 131: the sentence stood twice, once a hand."""
    from rua.skills import _cap_room as CR

    a, b = f"{CR.FROM_SHAPE} The left hand now has the shape open: x.", f"{CR.FROM_SHAPE} The right hand now has the shape open: y."
    assert CR.once(a + b) == f"{CR.FROM_SHAPE} The left hand now has the shape open: x. The right hand now has the shape open: y."
    assert CR.once(b) == b and CR.once("") == ""
