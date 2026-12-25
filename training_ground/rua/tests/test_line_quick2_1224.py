"""HOST2_LINE_QUICK=2: the way into the stand asked once for a hold, and no place asked that a deeper overlap beside it already answers; the same words."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _stand as SD, _tool_words as TW
from rua.tests.test_stand_notch_1223 import FREE, UP, lean

SIDE = np.array([-1.0, 0.0, 0.0])


def sash(depth_mm, clear_turn=-30, front=None):
    """the head inside a sash: so deep at the place in the stand, a millimetre less for each millimetre towards the open side; clear when turned"""
    def look(p, turn, home):
        out = 1e3 * float((np.asarray(p) - home) @ SIDE)
        left = depth_mm - out
        if turn == clear_turn or left <= 0 or (front is not None and out >= front):
            return FREE
        return {"free": False, "why": "goal_inside", "part": "head", "thing": "sash", "mm": round(left)}
    return look


@pytest.fixture
def case(monkeypatch):
    u, st = lean(2, 0), {"g": np.array([0.4, -0.1, 0.9]) + 0.32 * lean(2, 0), "R": np.eye(3), "asked": [], "root": np.zeros(3), "slip": np.zeros(3)}
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [float(c) for c in st["g"]])
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda _s, d, k=2: [round(float(c), k) for c in d])
    monkeypatch.setattr(SD, "ring", lambda inner, n: {"home": None, "open": SIDE, "lo_m": 0.25, "hi_m": 0.278, "who": "s"})
    home = np.array([0.7, -0.1, 0.9 + SD.LIFT_M]) + 0.32 * u
    s = NS(inner=None, reward_mem={}, bs=NS(hand_pose=lambda h: (st["g"].copy(), st["R"]), root_p=st["root"]))

    def go(value, look):
        monkeypatch.setenv("HOST2_LINE_QUICK", value)

        def would(_b, h, p, R):
            st["asked"].append(np.asarray(p, float))
            return look(p, round(math.degrees(math.atan2(R[1][0], R[0][0]))), home)
        s.ad = NS(would=would, observe=lambda b: {"hands": {"right": {"quat_xyzw": UP}}})
        tip = st["g"] - 0.32 * u + st["slip"]
        n = {"what": "back", "open": "[-1.0, 0.0, 0.0] (back)", "way": [float(c) for c in np.array([0.7, -0.1, 0.9]) - tip], "hand_at": None, "hand_ypr": None}
        st["asked"].clear()
        TW.into_the_stand(s, NS(name="p10", verb="pipette"), "right", n, [float(c) for c in tip], tip, 0.32 * u)
        return n, TW.stand_words(n, "right"), len(st["asked"])
    return go, st, s


@pytest.mark.parametrize("depth, front", [(49, None), (49, 80), (12, None), (30, 60), (7, None), (150, None)])
@pytest.mark.parametrize("fronts", ["0", "1"])
def test_the_same_words_with_fewer_questions(case, monkeypatch, depth, front, fronts):
    monkeypatch.setenv("HOST2_STAND_FRONT", fronts)
    go, _st, s = case
    look = sash(depth, front=front)
    n1, w1, k1 = go("1", look)
    s.reward_mem.clear()
    n2, w2, k2 = go("2", look)
    assert w1 == w2 and n1["ways"] == n2["ways"] and k2 <= k1
    if depth == 49 and front is None and fronts == "0":
        assert (k1, k2) == (7, 5)                          # the place, 60 mm before it, three turns; not the two within 25 mm of the stand's own


def test_asked_once_for_a_hold_and_the_places_move_with_the_line(case):
    go, st, _s = case
    look = sash(12)
    n, _w, k = go("2", look)
    mm = n["ways"]["short"][0]
    assert k and 5 <= mm <= 15
    st["g"] = st["g"] + [0.0, 0.0, 0.019]                  # straight up out of the vessel
    m, _w, k = go("2", look)
    assert k == 0 and np.allclose(m["ways"]["short"][1], np.add(m["hand_at"], 1e-3 * mm * SIDE), atol=2e-3) and m["ways"]["front"][0] == n["ways"]["front"][0]
    st["g"] = st["g"] + [0.0, 0.0, 0.004]
    assert go("1", look)[2] > 0                            # value 1: asked anew at each place


def test_a_turn_is_named_from_where_the_tool_is_now(case):
    go, st, _s = case
    look = sash(49)
    a = go("2", look)[0]["ways"]["turned"]
    st["g"] = st["g"] + [0.05, 0.0, 0.019]
    n, _w, k = go("2", look)
    assert k == 0 and n["ways"]["turned"]["turn"] == a["turn"] and np.allclose(n["ways"]["turned"]["hand_at"], a["hand_at"], atol=2e-3)


@pytest.mark.parametrize("what", ["slip", "turned", "wheels"])
def test_another_hold_or_place_is_asked_anew(case, what):
    go, st, _s = case
    look = sash(49)
    go("2", look)
    if what == "slip":
        st["slip"] = np.array([0.0, 0.0, 0.012])
    elif what == "turned":
        a = math.radians(4.0)
        st["R"] = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    else:
        st["root"] += [0.02, 0.0, 0.0]
    st["g"] = st["g"] + [0.0, 0.0, 0.003]
    assert go("2", look)[2] > 0


def test_a_deep_place_answers_for_the_ones_close_by_only():
    asked = []
    look = TW.known_deep(lambda x, R: asked.append(x) or {"free": False, "why": "goal_inside", "part": "head", "thing": "sash", "mm": 30})
    R = np.eye(3)
    look(np.zeros(3), R)
    assert look(np.array([0.02, 0.0, 0.0]), R) == {"free": False, "why": "goal_inside", "part": "head", "thing": "sash", "mm": 10} and len(asked) == 1
    look(np.array([0.027, 0.0, 0.0]), R)                                    # 3 mm to spare: asked
    look(np.zeros(3), np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))      # another turn: asked
    assert len(asked) == 3
