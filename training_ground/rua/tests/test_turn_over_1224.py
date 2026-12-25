"""HOST2_TURN_OVER (rua/skills/_turn_over.py, rua/bodies/<body>/turn_over.py): how far a hand turns a cap in one grip, told while the hand's turn is still to be chosen.
The two robots' own models and made-up rooms; no simulator."""
import math
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _cap_over as CO, _facts as F, _now as N, _turn_over as TO

MOUTH, UP = np.array([0.55, -0.10, 1.12]), np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------------------- words
WAYS = [{"turn": 0, "xyz": [0.55, -0.1, 1.12], "ypr": None, "deg": 20}, {"turn": 30, "xyz": [0.549, -0.1, 1.12], "ypr": [30, 15, 0], "deg": 12}, {"turn": -30, "xyz": [0.551, -0.1, 1.12], "ypr": [-30, 15, 0], "deg": 48}]


def test_the_line():
    d = {"hand": "right", "turn_over": {"there": False, "ways": WAYS}}
    assert TO.text(d) == ("; in one grip the right hand would turn it there (the arm's joints, to about 15 deg, as far as it is clear): turned as now 20 deg; at [0.549, -0.100, 1.120], ypr [30, 15, 0] 12 deg; "
                          "at [0.551, -0.100, 1.120], ypr [-30, 15, 0] 48 deg")
    assert TO.text({"hand": "right"}) == "" and TO._way({"ypr": None, "deg": 121}) == "turned as now over 100 deg"
    s = TO.text({"hand": "left", "turn_least": (12.0, 15.0), "turn_over": {"there": True, "ways": WAYS[1:]}})
    assert s.startswith("; a turn() with regrip is refused under 15 deg a grip, as here; let go and gripped again, in one grip the left hand would turn it (the arm's joints, to about 15 deg, as far as it is clear, looked at with the fingers as they are, not opened): at [")


def test_the_limit_is_the_one_the_turn_goes_by(monkeypatch):
    pytest.importorskip("warp")
    from rua.bodies.unitree_g1d_dex3 import regrip as RG, spec as G
    from rua.bodies.unitree_h2plus import spec as H
    assert G.REGRIP_MIN_STROKE_DEG == H.REGRIP_MIN_STROKE_DEG
    from rua.skills import _terms as TM
    monkeypatch.setattr(TM, "body_of", lambda _s: "unitree_g1d_dex3")
    for last in "01":
        monkeypatch.setenv("HOST2_LAST_DEGREES", last)
        for left in (450.0, 40.0, 9.0, 2.0):
            assert TO.least(None, {"asked": 450.0, "turned": 450.0 - left}) == pytest.approx(math.degrees(RG.least(math.radians(left))[0]))


def test_the_manual_says_it_once_and_only_with_the_switch(monkeypatch):
    pytest.importorskip("warp")
    from rua.host2 import manual as M
    for body in ("unitree_g1d_dex3", "unitree_h2plus"):
        monkeypatch.delenv(TO.ENV, raising=False)
        was = M.serve(body, "recap")
        monkeypatch.setenv(TO.ENV, "1")
        monkeypatch.setenv("HOST2_LAST_DEGREES", "0")
        now = M.serve(body, "recap")
        assert "under 15 deg for one grip" not in was["controls"]["turn"] and now["controls"]["turn"].count("and IK_UNREACHABLE where the arm has under 15 deg for one grip there;") == 1
        assert {k: v for k, v in was.items() if k != "controls"} == {k: v for k, v in now.items() if k != "controls"}
        assert {k: v for k, v in was["controls"].items() if k != "turn"} == {k: v for k, v in now["controls"].items() if k != "turn"}


# ---------------------------------------------------------------------------------------------------------- when it is asked, and how often
def sess_of(monkeypatch, on=False, seated=False, now_deg=20, turns_more=()):
    q, asked = HW.quat(HW.rot_ypr(0.0, 0.0, 0.0)), []
    hands = {"right": {"xyz": [0.5, 0.1, 1.0], "quat_xyzw": q, "shape": "pinch", "turn_a_grip_deg": now_deg if on or seated else None}}
    s = types.SimpleNamespace(bs=types.SimpleNamespace(trunk=[0.1, 0.2, 0.0]), reward_mem={}, inner=None, ctx={"container": "jar"}, ad=types.SimpleNamespace(observe=lambda bs: {"hands": hands}))
    monkeypatch.setenv(TO.ENV, "1")
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: hands[h]["xyz"])
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "item", lambda _s, _c: {"n": "jar", "axis": [0.0, 0.0, 1.0], "cap": {"p": [0.51, 0.1, 0.98], "axis": [0.0, 0.0, 1.0]}})

    def look(bs, h, p, a, goal, paths, level=False, turns=()):
        from rua.bodies.unitree_g1d_dex3.held_over import _rz
        asked.append([round(float(c), 4) for c in goal])
        return [{"turn": t, "D": _rz(t), "deg": g} for t, g in ((0, 20), (30, None), (-30, 48), *turns_more)]
    monkeypatch.setattr(TO, "body", lambda _s: types.SimpleNamespace(look=look, trunk=lambda bs: list(bs.trunk)))
    monkeypatch.setattr(TO, "limit", lambda _s: 15.0)
    from rua.skills import _wall as W
    monkeypatch.setattr(W, "body", lambda _s: types.SimpleNamespace(paths_of=lambda bs, names: names))
    from rua.skills.recap import reward as RR
    monkeypatch.setattr(RR, "seat", lambda _i, _n: ([0.6, 0.0, 1.05], types.SimpleNamespace(cfg=types.SimpleNamespace(thread_start_m=0.005))))
    d = {"kind": "recap", "name": "jar", "on": on, "seated": seated, "hand": "right", "closing": True, "asked": 450.0, "turned": 0.0}
    return s, dict(d, **({} if on or seated else {"hand_at": [0.59, 0.0, 1.075]})), hands, asked


def test_a_held_cap_names_the_hand_turned_otherwise(monkeypatch):
    pytest.importorskip("warp")
    s, d, hands, asked = sess_of(monkeypatch)
    TO.add(s, d)
    assert asked == [[0.6, 0.0, 1.055]] and "turn_least" not in d                                               # over the mouth, on the thread start
    a, b = d["turn_over"]["ways"]
    assert a == {"turn": 0, "xyz": [0.59, 0.0, 1.075], "ypr": None, "deg": 20}                                  # as _cap_over.hand_at names it
    assert b["ypr"] == [-30, 0, 0] and b["deg"] == 48 and np.allclose(np.array(b["xyz"]) - [0.6, 0.0, 1.055], [-0.01 * math.cos(math.radians(30)), 0.005, 0.02], atol=1e-3)      # the hand goes round the cap
    TO.add(s, dict(d))
    hands["right"]["xyz"] = [0.40, 0.2, 1.1]                                                                   # hand and cap gone on together
    monkeypatch.setattr(F, "item", lambda _s, _c: {"n": "jar", "axis": [0.0, 0.0, 1.0], "cap": {"p": [0.41, 0.2, 1.08], "axis": [0.0, 0.0, 1.0]}})
    TO.add(s, dict(d))
    assert len(asked) == 1                                                                                      # the same hold, the same trunk: not asked again
    for k in range(6):
        s.bs.trunk = [0.1 * k, 0.5, 0.0]
        e = dict(d)
        e.pop("turn_over")
        TO.add(s, e)
    assert len(asked) == TO.ASKS and "turn_over" not in e                                                       # the trunk has gone on: asked again, at most ASKS times, then nothing old is told


@pytest.mark.parametrize("on", [False, True])
def test_the_hand_has_followed_the_line(monkeypatch, on):
    """hand and cap turned -30 since: the hold, the trunk and the goal are the same, nothing is looked at anew, and 'as now' is what the hand is now"""
    pytest.importorskip("warp")
    s, d, hands, asked = sess_of(monkeypatch, on=on)

    def turned(yaw):
        a, x, r = math.radians(yaw), hands["right"]["xyz"], (0.01, 0.0, -0.02)
        hands["right"]["quat_xyzw"] = HW.quat(HW.rot_ypr(float(yaw), 0.0, 0.0))
        if on:                                                                                                  # round the cap where it is
            x = hands["right"]["xyz"] = [0.51 - math.cos(a) * r[0], 0.1 - math.sin(a) * r[0], 1.0]
        p = [x[0] + math.cos(a) * r[0], x[1] + math.sin(a) * r[0], x[2] + r[2]]
        monkeypatch.setattr(F, "item", lambda _s, _c: {"n": "jar", "axis": [0.0, 0.0, 1.0], "cap": {"p": p, "axis": [0.0, 0.0, 1.0]}})
        e = dict(d)
        TO.add(s, e)
        return [(w["turn"], w["ypr"], w["deg"]) for w in e["turn_over"]["ways"]], e
    a, first = turned(0)
    b, after = turned(-30)
    if on:                                                                                                      # (the number of the hand as it is stands in the state)
        assert a == [(-30, [-30, 0, 0], 48)] and b == [(30, [0, 0, 0], 20)]
    else:
        assert a == [(0, None, 20), (-30, [-30, 0, 0], 48)] and b == [(0, None, 48), (30, [0, 0, 0], 20)]
        assert np.allclose(after["turn_over"]["ways"][0]["xyz"], first["turn_over"]["ways"][1]["xyz"], atol=1e-3) and np.allclose(after["turn_over"]["ways"][1]["xyz"], first["turn_over"]["ways"][0]["xyz"], atol=1e-3)
    assert len(asked) == 1
    turned(28)                                                                                                  # near one that was looked at and had no room: known, not looked at again
    assert len(asked) == 1
    c, _e = turned(-75)                                                                                         # turned as none of those looked at: looked at anew
    assert len(asked) == 2 and (on or c[0] == (0, None, 20))


def test_90_deg_only_where_60_has_no_room(monkeypatch):
    pytest.importorskip("warp")
    s, d, _h, _a = sess_of(monkeypatch, turns_more=((60, 80), (-60, None), (90, 90), (-90, 95)))
    TO.add(s, d)
    assert [w["turn"] for w in d["turn_over"]["ways"]] == [0, -30, 60, -90]


def test_when_nothing_is_said(monkeypatch):
    pytest.importorskip("warp")
    for change in ({"hand": None}, {"closing": False}, {"hand_at": None}, {"start_z": 1.05}, {"kind": "place"}):
        s, d, _h, asked = sess_of(monkeypatch)
        d.update(change)
        TO.add(s, d)
        assert not asked and "turn_over" not in d, change
    s, d, _h, asked = sess_of(monkeypatch)
    monkeypatch.setenv(TO.ENV, "0")
    TO.add(s, d)
    assert not asked and "turn_over" not in d


@pytest.mark.parametrize("deg,least,said", [(12, True, True), (20, False, True), (44, False, False), (None, False, False)])
def test_a_cap_on_its_thread(monkeypatch, deg, least, said):
    pytest.importorskip("warp")
    s, d, _h, asked = sess_of(monkeypatch, on=True, now_deg=deg)
    TO.add(s, d)
    assert ("turn_least" in d) is least and ("turn_over" in d) is said and asked == ([[0.51, 0.1, 0.98]] if said else [])        # round the cap where it is
    if said:
        assert [w["turn"] for w in d["turn_over"]["ways"]] == [-30]


def test_it_stands_in_the_target_line_as_the_host_sends_it(monkeypatch):
    """the whole way: measure() on the host, the wire, text() in the line; the same line without the switch but for the sentence"""
    pytest.importorskip("warp")
    from rua.skills import _wall as W
    from rua.skills.recap import reward as RC
    from rua.tests import test_target_line_1222 as L
    cap = {"p": [1.40, 0.10, 1.10], "c": [1.40, 0.10, 1.10], "axis": [0.0, 0.0, 1.0], "in": "right", "lean": 0.0, "tilt": 0.0}
    w = L.World(monkeypatch, "recap", L.thing([1.41, 0.10, 1.0], cap=cap), holder="right")
    monkeypatch.setattr(RC, "seat", lambda inner, n: ([1.41, 0.1, 1.2], L.NS(cfg=L.NS(thread_start_m=0.005))))
    monkeypatch.setattr(N, "_on", lambda sess, n, where: ("on the bench or a shelf", 0.0))
    monkeypatch.setattr(N, "CAP_HAND_AT", True)
    monkeypatch.setattr(N, "cap_hand_at", lambda *_a: ([0.41, 0.09, 1.23], None))
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.40, 0.09, 1.125])
    monkeypatch.setattr(TO, "body", lambda _s: types.SimpleNamespace(trunk=lambda bs: [0.0], look=lambda *a, **k: [{"turn": t, "D": HW.rot_ypr(float(t), 0.0, 0.0), "deg": g} for t, g in ((0, 24), (60, 96))]))
    monkeypatch.setattr(W, "body", lambda _s: types.SimpleNamespace(paths_of=lambda bs, names: names))
    w.sess.bs, w.sess.ad = types.SimpleNamespace(), types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"xyz": [0.40, 0.09, 1.125], "quat_xyzw": HW.quat(HW.rot_ypr(0.0, 15.0, 0.0)), "shape": "pinch"}}})
    for k in ("HOST2_CAP_OVER", TO.ENV):
        monkeypatch.setenv(k, "0")
    was = w.line({"cap_on": False}, twist_deg=0.0, need_deg=450.0)
    monkeypatch.setenv(TO.ENV, "1")
    now = w.line({"cap_on": False}, twist_deg=0.0, need_deg=450.0)
    said = "; in one grip the right hand would turn it there (the arm's joints, to about 15 deg, as far as it is clear): turned as now 24 deg; at [0.419, 0.095, 1.230], ypr [60, 15, 0] 96 deg"
    assert said in now and now.replace(said, "") == was, now


# ---------------------------------------------------------------------------------------------------------- the reckoning, on the robots' own models
from rua.tests.test_doors6_1223 import ses  # noqa: E402,F401


def g1d(ses, rows, H, yaw, at, posture=None):  # noqa: F811
    """A G1-D whose hand H has a cap at `at`, palm down, fingers turned by yaw"""
    from rua.bodies.unitree_g1d_dex3 import closing as CL, session as SM, spec as S
    from rua.tests.test_around_1222 import finder
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    o = HW.quat(HW.rot_ypr(yaw, 15.0, 0.0))
    p, R = np.array(HW.shift(list(at), o, CL.of_hand(CL.grip_from_point("pinch"), H), -1.0)), np.array(HW.rot(o)) @ np.array(S.PALM_IN_HAND[H])
    ok, q, _p, _r = s._ik_model([SM._Task(H, s.grasp_local, p, R, p, R)], s.torso + s.arm[H], s.qdict(s.tgt if posture is None else posture), seeds=s._seeds({H}))
    assert ok
    s.tgt = np.array([{**(s.qdict(s.tgt) if posture is None else s.qdict(posture)), **q, **S.shape_joint_q(H, "pinch", S.aperture_to_t("pinch", 0.045))}[n] for n in s.names])
    s.q, s.root_R, s.root_p, s._finder, s.logged = s.tgt.copy(), np.eye(3), s.pAc - [0, 0, S.FLOOR_BELOW_ORIGIN_M], finder(rows), []
    s.log, s.on_fixed, s.objects, s.model_margin = s.logged.append, lambda h: None, {}, lambda q, loads=True: 0.2       # (balance is the simulated body's own reading)
    s.M = {a: np.array(S.PALM_IN_HAND[a]) for a in ("left", "right")}
    s.gripped = s.holding = lambda h: "jar_cap" if h == H else None
    s.hand_pose = lambda side, local=None: s._model_pose(s.qdict(s.tgt), side, s.grasp_local)[:2]
    return s


def own_arc(s, H, at):
    """what turn() itself would reckon with that hand there"""
    from rua.bodies.unitree_g1d_dex3 import regrip as RG, session as SM
    p, R = s.hand_pose(H)
    A = RG._Arc(s, H, SM._Task(H, s.grasp_local, p, R, p, R), UP, np.asarray(at, float)).best(1.0, 2 * math.pi)[0]
    return math.degrees(max(A) - min(A))


def test_g1d_the_number_told_is_the_one_the_turn_has_there(ses):  # noqa: F811
    from rua.bodies.unitree_g1d_dex3 import turn_over as T
    from rua.tests.test_around_1222 import rod
    H, bench = "right", np.array([0.45, -0.25, 0.98])
    s = g1d(ses, [rod("floor", -1, (2.5, 0.0, 0.0), 0.02, 0.02)], H, 0.0, bench)
    got = {w["turn"]: w for w in T.look(s, H, bench, UP, MOUTH, ("jar_cap",))}
    assert set(got) == set(T.TURNS) and sum(w["deg"] is not None for w in got.values()) >= 4, {t: w["deg"] for t, w in got.items()}
    for t, w in got.items():
        if w["deg"] is None:
            continue
        there = g1d(ses, [rod("floor", -1, (2.5, 0.0, 0.0), 0.02, 0.02)], H, float(t), MOUTH, posture=s.tgt)      # the hand taken there by the same solver, from the same posture
        assert abs(min(own_arc(there, H, MOUTH), T_MOST) - min(w["deg"], T_MOST)) <= 12, (t, w["deg"], own_arc(there, H, MOUTH))


T_MOST = 105.0


def test_g1d_no_room_no_number(ses):  # noqa: F811
    """a wall on the hand's right: the hand turned into it is left out"""
    from rua.bodies.unitree_g1d_dex3 import turn_over as T
    from rua.tests.test_around_1222 import rod
    H, bench = "right", np.array([0.45, -0.25, 0.98])
    wall = [rod(f"wall {i}", -1, (0.35 + 0.04 * i, -0.24, 1.12), 0.02, 0.30) for i in range(12)]
    s = g1d(ses, [rod("floor", -1, (2.5, 0.0, 0.0), 0.02, 0.02)], H, 0.0, bench)
    free = {w["turn"]: w["deg"] for w in T.look(s, H, bench, UP, MOUTH, ("jar_cap",))}
    from rua.tests.test_around_1222 import finder
    s._finder = finder(wall)
    walled = {w["turn"]: w["deg"] for w in T.look(s, H, bench, UP, MOUTH, ("jar_cap",))}
    assert sum(v is not None for v in walled.values()) < sum(v is not None for v in free.values())
    assert all(v is None or free[t] is None or v <= free[t] + 8 for t, v in walled.items()), (free, walled)


# ---------------------------------------------------------------------------------------------------------- the second body
def h2(rows, H, yaw, at):
    pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    from rua.tests.test_around_h2_1222 import _Body
    s = _Body(None, None, "/World/robot", base_yaw=0.0).start(rows)
    h2_at(s, H, yaw, at)
    s.gripped[H] = "jar_cap"
    return s


def h2_at(s, H, yaw, at):
    """hand H with its grasp point at `at`, palm down, fingers turned by yaw, by the body's own look for joints"""
    from rua.bodies.unitree_h2plus import around as AW, session as SM
    q = AW.arm_at(s, H, at, np.array(HW.rot_ypr(yaw, 15.0, 0.0)) @ SM.R_REF)
    assert q is not None
    for n, v in q.items():
        s.q_cmd[s.idx[n]] = v
    s._tick()


def test_h2_plus_says_it_in_the_same_words_and_the_number_is_the_turns_own(monkeypatch):
    pytest.importorskip("warp")
    pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    from rua.bodies.unitree_h2plus import regrip as RG, turn_over as T
    from rua.tests.test_around_h2_1222 import box
    H, bench, mouth = "right", np.array([0.45, -0.25, 1.05]), np.array([0.50, -0.15, 1.15])
    s = h2([box("/World/far", -1, (3.0, 0.0, 0.5), (0.1, 0.1, 0.1))], H, 0.0, bench)
    was = s.q_cmd.copy()
    got = {w["turn"]: w for w in T.look(s, H, bench, UP, mouth, ("jar_cap",))}
    assert set(got) == set(T.TURNS) and sum(w["deg"] is not None for w in got.values()) >= 4, {t: w["deg"] for t, w in got.items()}
    assert np.array_equal(s.q_cmd, was)                                                                         # nothing moves
    for t, w in got.items():
        if w["deg"] is None:
            continue
        s.q_cmd[:] = was
        h2_at(s, H, float(t), mouth)
        lo, hi, _path = RG._Arc(s, H, UP, mouth).best(1.0, 2 * math.pi)
        assert w["deg"] <= math.degrees(hi - lo) + 1.0 and (w["deg"] >= math.degrees(hi - lo) - 12 or w["deg"] > 0), (t, w["deg"], math.degrees(hi - lo))
