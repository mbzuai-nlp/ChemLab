"""HOST2_TOOL_HOME: whether the hand that holds a spatula has room at its place in the stand.  No simulator."""
import contextlib
from types import SimpleNamespace as NS

import numpy as np

from rua.skills import _tool_home as T

IN = {"why": "goal_inside", "part": "wrist yaw", "mm": 18.0, "thing": "tool_tweezers_bench"}
AT = {"turn": -45, "hand_at": [0.58, -0.28, 1.04], "ypr": [-45, 15, 0]}


def ask(free):
    seen = []

    def look(t, mm):
        seen.append((t, mm))
        ok = free(t, mm)
        return ok, {} if ok else IN
    return look, seen


def test_room_as_it_is_says_nothing():
    look, seen = ask(lambda t, mm: True)
    assert T.ways(look, 66) is None and seen == [(0, 0.0), (0, 66.0)] and T.words({"home": None}, "left") == ""


def test_a_turn_counts_only_with_room_over_the_ring_too():
    look, _ = ask(lambda t, mm: t == -45 or t == 30 and mm == 0 or t == 0 and mm >= 35)
    k = T.ways(look, 66)
    assert (k["at"], k["from_mm"], k["turned"]) == ("place", 40, -45)
    assert T.words({"home": dict(k, turned=AT)}, "left") == (
        "; there, turned as now, the wrist yaw would be 18 mm inside tool_tweezers_bench (it stands clear 40 mm higher); with the tool turned 45 deg about the upright to the right the left hand stands clear "
        "over the ring and in the tool's place: there at [0.580, -0.280, 1.040], ypr [-45, 15, 0]")


def test_no_room_over_the_ring_alone():
    look, _ = ask(lambda t, mm: mm == 0)
    k = T.ways(look, 66)
    s = T.words({"home": k}, "left")
    assert k["at"] == "over" and k["from_mm"] is None and s.startswith("; over the ring, turned as now, the wrist yaw") and "nor does it stand clear with the tool turned 30 to 90 deg" in s


def test_out_of_time_is_not_told_as_none():
    look, _ = ask(lambda t, mm: False)
    clock = iter(range(0, 1000, 5))
    k = T.ways(look, 66, now=lambda: next(clock))
    assert not k["all"] and "nor does it" not in T.words({"home": k}, "left") and "inside tool_tweezers_bench" in T.words({"home": k}, "left")


def test_out_of_reach_and_upright():
    k = T.ways(lambda t, mm: (False, {"why": "end_of_reach", "mm": 40}), 66)
    assert T.words({"home": k}, "right") == "; that place is out of the arm's reach by 40 mm"
    look, _ = ask(lambda t, mm: False)
    assert "turned so," in T.words({"home": T.ways(look, 66), "hand_ypr": [0, 0, 0]}, "left")


def test_the_turn_is_kept_and_the_place_made_anew(monkeypatch):
    """after a slip of a few mm the old numbers stood beside the ring's fresh ones."""
    from rua.skills import _facts as F, _tool_words as TW

    monkeypatch.setenv(T.ENV, "1")
    hand, asked = [0.50, 0.0, 1.05], []

    def would(bs, h, x, R):
        asked.append(1)
        return {"free": abs(R[1][0]) > 0.4 or x[2] > 1.08, **IN}
    monkeypatch.setattr(F, "model_xyz", lambda s, h: list(hand))
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(TW, "place_only", lambda bs, thin=False: contextlib.nullcontext())
    bs = NS(station="pads_bench", root_p=np.zeros(3), hand_pose=lambda h: (np.array(hand), np.eye(3)))
    sess = NS(bs=bs, ad=NS(would=would, observe=lambda bs: {"hands": {"left": {"quat_xyzw": [0, 0, 0, 1]}}}), reward_mem={})
    tu, tip = NS(name="tool_spatula_bench", verb="scrape"), [0.50, 0.001, 0.92]
    n = lambda: {"ring": {"up_mm": 66.0}, "way": [0.10, 0.0, -0.01], "hand_at": [hand[0] + 0.10, hand[1], hand[2] - 0.01], "hand_ypr": None}      # noqa: E731
    a, c = T.room(sess, tu, "left", n(), tip, tip, [0.0, 0.0, 0.1]), len(asked)
    hand[2] += 0.001
    b = T.room(sess, tu, "left", n(), tip, tip, [0.0, 0.0, 0.1])
    assert a["turned"]["turn"] == b["turned"]["turn"] == 30 and len(asked) == c                  # not asked again
    assert b["turned"]["hand_at"][2] == round(a["turned"]["hand_at"][2] + 0.001, 3)
    bs.root_p = np.array([0.0, 0.05, 0.0])
    T.room(sess, tu, "left", n(), tip, tip, [0.0, 0.0, 0.1])
    assert len(asked) > c                                                                         # the wheels stand elsewhere: asked again


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(T.ENV, raising=False)
    assert not T.on()
    monkeypatch.setenv(T.ENV, "1")
    assert T.on()
