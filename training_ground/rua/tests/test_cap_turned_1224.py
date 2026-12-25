"""HOST2_CAP_TURNED=1: a loose cap open side up in the hand, and one held from under (rua/skills/_cap_turned.py, rua/bodies/unitree_g1d_dex3/hand_over.py); default 0"""
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _cap_over as CO
from rua.skills import _cap_turned as CU
from rua.skills import _facts as F
from rua.tests.test_cap_over_1223 import line

HO = pytest.importorskip("rua.bodies.unitree_g1d_dex3.hand_over")


def sess_of(monkeypatch, body, axis, roll=0.0, other=None):
    """a right hand at [0.5, 0.1, 1.0], fingers forward, turned by roll; a cap 58 x 27 mm with its middle 20 mm under it"""
    hands = {"right": {"xyz": [0.5, 0.1, 1.0], "quat_xyzw": HW.quat(HW.rot_ypr(0.0, 0.0, roll)), "shape": "pinch"}, "left": {"holding": other}}
    s = types.SimpleNamespace(bs=None, reward_mem={}, inner=None, ad=types.SimpleNamespace(observe=lambda bs: {"hands": hands}))
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.5, 0.1, 1.0])
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda _s, a, n=2: [float(c) for c in a])
    monkeypatch.setattr(CU, "body", lambda _s: body)
    monkeypatch.setattr(CU, "rows", lambda *a: [("pinch", 15.0, 0.0, 0.97, 1.0)])
    from rua.skills import _wall as W
    monkeypatch.setattr(W, "body", lambda _s: types.SimpleNamespace(paths_of=lambda bs, names: names))
    z = 0.0135 * axis[2]
    return s, {"axis": list(axis), "lo": [0.5, 0.1, 0.98 - z], "hi": [0.5, 0.1, 0.98 + z], "r": 0.029, "h": 0.027}


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_CAP_TURNED", raising=False)
    assert not CU.on()


def test_open_side_up_the_place_takes_the_cap_there_top_up(monkeypatch):
    asked = []
    D = np.diag([1.0, -1.0, -1.0])
    body = types.SimpleNamespace(turn_over=lambda bs, h, mid, a, paths: asked.append(h) or {"D": D, "at": np.array([0.42, 0.0, 1.16]), "p": None, "R": None})
    s, c = sess_of(monkeypatch, body, (0.0, 0.0, -1.0))
    r = CU.of(s, "right", "b", c)
    g = r["over"]
    assert g["xyz"] == [0.42, 0.0, 1.14] and g["ypr"][:2] == [0, 0] and abs(g["ypr"][2]) == 180 and g["under"]      # the grip point 20 mm over the cap's middle comes 20 mm under it
    assert CU.of(s, "right", "b", c) == r and asked == ["right"]                                                                                   # asked once while the hand keeps it so
    w = CU.words(r, "right")
    assert w.startswith("; its top is up with the right hand at [0.420, 0.000, 1.140], ypr [0, 0, ") and "under it" in w


def test_held_from_under_the_other_hand(monkeypatch):
    got = {"hand": "left", "shape": "pinch", "xyz": [0.42, 0.0, 1.18], "ypr": [-45, 15, 0]}
    body = types.SimpleNamespace(other_hand=lambda bs, h, mid, wide, rows, paths: (got if h == "left" else None, 13, 2))
    s, c = sess_of(monkeypatch, body, (0.0, 0.0, 1.0), roll=180.0)
    r = CU.of(s, "right", "b", c)
    assert r == {"under": got, "other": "left", "busy": False}
    assert CU.words(r, "right") == ("; the right hand is under it, so it does not get onto the mouth in that hand; the left hand has room round it from above, open and closing: pinch, grip point [0.420, 0.000, 1.180], "
                                    "ypr [-45, 15, 0]")
    s, c = sess_of(monkeypatch, body, (0.0, 0.0, 1.0), roll=180.0, other="beaker_1")
    assert CU.of(s, "right", "b", c) == {"under": None, "other": "left", "busy": True}


def test_nothing_for_a_cap_held_top_up_from_above(monkeypatch):
    s, c = sess_of(monkeypatch, types.SimpleNamespace(), (0.0, 0.0, 1.0))
    assert CU.of(s, "right", "b", c) is None and CU.words(None, "right") == ""


def test_in_the_line(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_UP_SAID", "1")
    s = line(closing=True, turned_over={"over": {"xyz": [0.42, 0.0, 1.14], "ypr": [0, -15, 180], "under": True}})
    assert "; its top is up with the left hand at [0.420, 0.000, 1.140], ypr [0, -15, 180] (that hand is then under it)" in s
    s = line(closing=True, turned_over={"over": {"xyz": [0.42, 0.0, 1.14], "ypr": [0, 0, 90], "under": False}})             # one that lay on its side comes top up with the hand beside it
    assert "ypr [0, 0, 90]" in s and "under it" not in s
    assert "its top is up with" not in line(closing=True)


def test_the_turn_brings_the_axis_upright():
    for a in ((0.0, 0.0, -1.0), (0.3, -0.2, -0.93), (0.9, 0.0, -0.2)):
        a = np.array(a) / np.linalg.norm(a)
        U = HO._up(a)
        assert np.allclose(U @ a, [0, 0, 1], atol=1e-6) and np.isclose(np.linalg.det(U), 1.0)
