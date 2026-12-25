"""HOST2_TURN_CLOSES: how many of the degrees of one grip close the cap from how the hand stands, before it has to let go: in the state's line and behind the ways of HOST2_TURN_OVER.
Both robots' own models; no simulator."""
import math

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.skills import _turn_over as TO
from rua.tests.test_doors6_1223 import ses  # noqa: F401
from rua.tests.test_turn_over_1224 import MOUTH, UP, WAYS, g1d, h2, h2_at, sess_of

ENV = "HOST2_TURN_CLOSES"


def test_the_words(monkeypatch):
    assert SS._turn_room({"turn_a_grip_deg": 52}) == ", from here the hand can turn 52 deg a grip" and SS._turn_room({"turn_closes_deg": 3}) == ""
    assert SS._turn_room({"turn_a_grip_deg": 52, "turn_closes_deg": 0}) == ", from here the hand can turn 52 deg a grip, 0 the closing way and 52 the opening way, before it has to let go"
    assert SS._turn_room({"turn_a_grip_deg": 52, "turn_closes_deg": 53}).endswith("deg a grip, 52 the closing way and 0 the opening way, before it has to let go")      # (rounded one by one)
    st = SS.compact_state({"hands": {"right": {"xyz": [0.5, 0.1, 1.0], "turn_a_grip_deg": 52, "turn_closes_deg": 35}}})
    assert st["hands"]["right"]["turn_closes_deg"] == 35


def test_the_line_with_and_without(monkeypatch):
    d = {"hand": "right", "turn_over": {"there": False, "ways": WAYS}}
    was = TO.text(d)
    e = {"hand": "right", "turn_over": {"there": False, "ways": [dict(w, closes=c) for w, c in zip(WAYS, (0, 7, 200))]}}
    now = TO.text(e)
    k = ", in brackets how many of them the closing and how many the opening way from how the hand then stands, before it has to let go"
    import re
    assert k in now and re.sub(r" \((over )?\d+ closing, (over )?\d+ opening\)", "", now.replace(k, "")) == was
    assert "turned as now 20 deg (0 closing, 20 opening); " in now and now.count(" opening)") == 3, now


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_ways_carry_it_only_with_the_switch(monkeypatch, on):
    pytest.importorskip("warp")
    s, d, _h, _a = sess_of(monkeypatch)
    look = TO.body(None).look
    import types
    monkeypatch.setattr(TO, "body", lambda _s: types.SimpleNamespace(look=lambda *a, **k: [dict(g, closes=5) for g in look(*a, **k)], trunk=lambda bs: list(bs.trunk)))
    monkeypatch.setenv(ENV, on)
    TO.add(s, d)
    assert [w.get("closes") for w in d["turn_over"]["ways"]] == ([5, 5] if on == "1" else [None, None])


def test_g1d_the_state_and_the_line_tell_the_closing_side(ses, monkeypatch):  # noqa: F811
    from rua.bodies.unitree_g1d_dex3 import regrip as RG, session as SM, turn_over as T
    from rua.tests.test_around_1222 import rod
    H, floor = "right", [rod("floor", -1, (2.5, 0.0, 0.0), 0.02, 0.02)]
    monkeypatch.setenv("HOST2_TURN_ROOM", "1")
    seen = []
    for yaw in (-60.0, 0.0, 60.0):
        s = g1d(ses, floor, H, yaw, MOUTH)
        p, R = s.hand_pose(H)
        A = RG._Arc(s, H, SM._Task(H, s.grasp_local, p, R, p, R), UP, MOUTH).best(-1.0, 2 * math.pi)[0]                  # what turn() with a negative (closing) angle reckons
        s._turn_room = {H: (("k",), round(math.degrees(max(A) - min(A))), max(0, round(math.degrees(-min(A)))))}
        monkeypatch.setenv(ENV, "0")
        assert RG.closes(s, H) is None
        monkeypatch.setenv(ENV, "1")
        c = RG.closes(s, H)
        assert 0 <= c <= s._turn_room[H][1] + 1
        w = {x["turn"]: x for x in T.look(s, H, MOUTH, UP, MOUTH, ("jar_cap",))}[0]
        if w["deg"] is not None and max(math.degrees(max(A)), math.degrees(-min(A))) < 100:
            assert abs(w["closes"] - c) <= 12, (yaw, w, c)
        seen.append(c)
    assert seen[0] < seen[1] < seen[2], seen                                                                               # a hand turned to its left has more way back clockwise


def test_room_itself_keeps_both(ses, monkeypatch):  # noqa: F811
    """regrip.room as observe() calls it"""
    from rua.bodies.unitree_g1d_dex3 import around as AW, regrip as RG, session as SM
    import types
    H = "right"
    from rua.tests.test_around_1222 import rod
    s = g1d(ses, [rod("floor", -1, (2.5, 0.0, 0.0), 0.02, 0.02)], H, 30.0, MOUTH)
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(AW, "_cap_sits", lambda _s, _v: True)
    s.obj_names, s._rperm, s._turn_room = ["jar", "jar_cap"], [0, 1], {}
    s.rv_obj = types.SimpleNamespace(get_transforms=lambda: np.array([[0, 0, 0, 0, 0, 0, 1.0]] * 2))
    s.RA, s.turn_centre = np.eye(3), lambda side, n: np.asarray(MOUTH, float)
    monkeypatch.setattr(SM, "_np", lambda v: np.asarray(v))
    total = RG.room(s, H, SM._Task)
    c = RG.closes(s, H)
    assert 0 < c < total and total == s._turn_room[H][1]


def test_h2_plus_the_same(monkeypatch):
    pytest.importorskip("warp")
    pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    from rua.bodies.unitree_h2plus import around as AW, regrip as RG, turn_over as T
    from rua.tests.test_around_h2_1222 import box
    H, mouth = "right", np.array([0.50, -0.15, 1.15])
    seen = []
    for yaw in (-30.0, 30.0):
        s = h2([box("/World/far", -1, (3.0, 0.0, 0.5), (0.1, 0.1, 0.1))], H, yaw, mouth)
        lo, hi, _p = RG._Arc(s, H, UP, mouth).best(-1.0, 2 * math.pi)
        monkeypatch.setattr(AW, "_cap_sits", lambda _s, _v: True)
        monkeypatch.setattr(s, "objects", {"jar": 0, "jar_cap": 1}, raising=False)
        monkeypatch.setattr(s, "_obj_pose_b", lambda _n: (mouth, np.eye(3)), raising=False)
        monkeypatch.setattr(s, "grip_centre", lambda _h: mouth, raising=False)
        monkeypatch.setenv(ENV, "1")
        total, c = RG.room(s, H), RG.closes(s, H)
        assert abs(c - math.degrees(-lo)) <= 1.0 and abs(total - math.degrees(hi - lo)) <= 1.0
        monkeypatch.setenv(ENV, "0")
        assert RG.closes(s, H) is None
        w = {x["turn"]: x for x in T.look(s, H, mouth, UP, mouth, ("jar_cap",))}[0]
        assert w["deg"] is None or w["closes"] <= c + 12
        seen.append(c)
    assert seen[0] < seen[1], seen
