"""the facts of a place name a turn of the hand that move()'s own check finds clear (HOST2_PLACE_TURN, default 0; rua/skills/_facts.py clear_turn, _clear_turn.py)."""
import types

import numpy as np
import pytest

from rua.skills import _clear_turn as CT, _facts as F, _now as N

WAS = "With the right hand turned as now it is there when that hand's xyz is [0.55, 0.41, 1.05]."


def sess_of(would=lambda *a: None):
    return types.SimpleNamespace(ad=types.SimpleNamespace(would=would, observe=lambda bs: {"hands": {"right": {"quat_xyzw": [0, 0, 0, 1]}}}), bs=None, inner=None)


@pytest.fixture
def facts(monkeypatch):
    """hand_at with the hand 0.1 m behind the thing's foot and 0.05 m above it (fingers forward, level), the place at (0.65, 0.41, 1.0)."""
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.4, -0.2, 1.05])
    monkeypatch.setattr(N, "upright_at", lambda q, a, b: (0, 5, 0))

    def say(rows, on="1", tilt=0.0, sess=None, side=0.0):
        monkeypatch.setenv("HOST2_PLACE_TURN", on)
        monkeypatch.setattr(CT, "ask_body", rows if callable(rows) else (lambda *a, **k: rows))
        d = dict(n="cr", base=np.array([0.5, -0.2, 1.0]), top=np.array([0.5, -0.2, 1.036]), tilt=tilt)
        return F.hand_at(sess or sess_of(), d, [0.65, 0.41, 1.0], side)
    return say


BLOCKED = {"turn": 0, "free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "mt_xpr204e", "mm": 120}


def test_the_point_is_named_at_a_turn_the_hand_can_have(facts):
    s = facts([BLOCKED, dict(BLOCKED, turn=30), {"turn": 90, "free": True}])
    assert "yaw_deg 90, pitch_deg 5, roll_deg 0" in s and "[0.65, 0.31, 1.05]" in s and s.startswith("It stands upright with the right hand at")      # the form the facts have had


def test_the_sentence_stays_where_the_hand_can_have_it(facts):
    assert facts([{"turn": 0, "free": True}]) == WAS
    assert "yaw_deg 0, pitch_deg 5" in facts([{"turn": 0, "free": True}], tilt=15.0)


@pytest.mark.parametrize("row,words", [(BLOCKED, "the right wrist yaw would be 120 mm inside mt_xpr204e"), ({"turn": 0, "free": False, "why": "IK_UNREACHABLE", "mm": 48.2}, "out of the arm's reach by 48 mm"),
                                       ({"turn": 0, "free": False, "why": "in_the_way", "thing": "tube_rack"}, "the hand stands clear, but no way to it was found from where it is now (in the way: tube_rack)")])
def test_where_no_turn_is_clear_it_says_what_stops_it_and_names_no_point(facts, row, words):
    s = facts([row] + [{"turn": t, "free": False, "why": "goal_inside"} for t in CT.TURNS_DEG[1:]])
    assert words in s and "xyz" not in s and "by 30, -30, 60, -60, 90, -90 deg: not clear either" in s and "at exactly that point" in s and "that exact point only" in s


def test_a_clear_pose_without_a_way_is_not_called_no_clear_pose(facts):
    """The 1 l jar at the balance's pan (simulator): clear at 30 deg, no way found; by hand it goes in at 75 deg, 22 mm in front of the middle."""
    s = facts([BLOCKED] + [dict(BLOCKED, turn=t) if t != 30 else {"turn": 30, "free": False, "why": "in_the_way"} for t in CT.TURNS_DEG[1:]])
    assert "by 30 deg: it stands clear, but no way to it was found from where it is now; by -30, 60, -60, 90, -90 deg: not clear either." in s and "xyz" not in s


def test_that_clear_pose_is_said_in_numbers_and_goes_to_the_target_line(facts, monkeypatch):
    """"by -30, -60 deg: it stands clear" and no number of it; the same rows, HOST2_PLACE_HAND_AT=1."""
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    sess = sess_of()
    sess.ctx = {}
    rows = lambda *a, **k: [dict(BLOCKED, turn=t) if t != 90 else {"turn": 90, "free": False, "why": "in_the_way"} for t in k.get("turns", CT.TURNS_DEG)]     # noqa: E731
    pose = "yaw_deg 90, pitch_deg 5, roll_deg 0 and its xyz [0.65, 0.31, 1.05]"                       # the numbers of test_the_point_is_named_at_a_turn_the_hand_can_have
    assert f"by 90 deg: it stands clear, but no way to it was found from where it is now (by 90 deg: {pose});" in facts(rows, sess=sess)
    assert sess.ctx["place_turn"]["stop"].endswith(f"inside mt_xpr204e; it stands clear there with {pose}, but no way to that was found from where it is now")


def test_off_it_is_word_for_word_as_before_and_nothing_is_asked(facts):
    def never(*a, **k):
        raise AssertionError("asked")
    assert facts(never, on="0") == WAS and facts(never, on="") == WAS
    s = sess_of()
    del s.ad.would                                                  # a body that cannot be asked
    assert facts(never, sess=s) == WAS


def test_an_error_of_the_check_never_costs_the_verb(facts, capsys):
    def bad(*a, **k):
        raise RuntimeError("x")
    assert facts(bad) == WAS and "not asked" in capsys.readouterr().out


def test_the_geometry():
    p, R = CT.hand_goal([0.195, -0.23, 1.286], np.eye(3), [0.2, -0.229, 1.0], [0, 0, 1], [0.644, 0.261, 1.34])
    assert np.allclose(p, [0.639, 0.26, 1.626], atol=1e-6) and np.allclose(R, np.eye(3))      # the point the facts named for Autosorb port 1
    u = np.array([0.0, np.sin(0.26), np.cos(0.26)])
    p, R = CT.hand_goal([0.0, 0.0, 1.0] + 0.1 * u, np.eye(3), [0.0, 0.0, 1.0], u, [0.5, 0.0, 1.0])
    assert np.allclose(p, [0.5, 0.0, 1.1], atol=1e-6) and np.allclose(R @ u, [0, 0, 1], atol=1e-6)      # a leaning thing is brought upright
    p, R = CT.hand_goal([0.1, 0.0, 1.0], np.eye(3), [0.0, 0.0, 0.9], [0, 0, 1], [0.5, 0.0, 0.9], 90)
    assert np.allclose(p, [0.5, 0.1, 1.0], atol=1e-6)                                                  # turned about the upright axis only


NONE = [BLOCKED] + [dict(BLOCKED, turn=t) for t in CT.TURNS_DEG[1:]]


@pytest.mark.parametrize("free", (True, False))
def test_a_spot_beside_the_middle_is_named_with_its_pose(facts, monkeypatch, free):
    asked = []
    monkeypatch.setattr(CT, "beside", lambda inner, bs, ad, n, h, g, offs, *a: asked.append(offs) or {"turn": 90, "off": (-0.02, 0.0), "free": free})
    s = facts(NONE, side=lambda: 0.04)
    assert "yaw_deg 90, pitch_deg 5, roll_deg 0" in s and "its base centre is 20 mm nearer to the robot than that point, at [0.63, 0.41, 1.0], when that hand's xyz is [0.63, 0.31, 1.05]" in s
    assert ("no way to it was found" in s) is (not free) and asked == [[(-0.02, 0.0), (0.02, 0.0), (0.0, 0.02), (0.0, -0.02)]]


def test_beside_is_asked_only_where_the_middle_is_not_clear_and_there_is_room(facts, monkeypatch):
    monkeypatch.setenv("HOST2_ABOVE_TURNS", "0")                         # (at 1 the other turns are asked over the point too: test_above_turns_1223.py)
    assert facts([{"turn": 0, "free": True}], side=lambda: pytest.fail("asked")) == WAS
    asked = []
    monkeypatch.setattr(CT, "beside", lambda inner, bs, ad, n, h, g, offs, *a: asked.append((offs, *a)))
    for side in (0.0, 0.01, lambda: 0.0):
        assert "xyz" not in facts(NONE, side=side)
    assert asked == [([(0.0, 0.0, u) for u in CT.ABOVE_M], (0,))] * 3    # over the point only


def test_the_height_over_the_point_is_named_from_which_the_hand_is_clear(facts, monkeypatch):
    """The photometer's cell (simulator, lid open): the index finger 15 mm inside at the point, no turn clear, and 6 of 10 went in, let go some 20 mm above it."""
    monkeypatch.setattr(CT, "beside", lambda inner, bs, ad, n, h, g, offs, *a: {"turn": 0, "off": offs[1], "free": True} if len(offs[0]) == 3 else None)
    s = facts(NONE, side=0.0)
    assert "the right wrist yaw would be 120 mm inside mt_xpr204e" in s and s.endswith("With its base centre 20 mm above that point the hand stands clear as it is turned now: that hand's xyz is then [0.55, 0.41, 1.07].")
    s = facts(NONE, side=0.0, tilt=15.0)
    assert s.endswith("the hand stands clear at yaw_deg 0, pitch_deg 5, roll_deg 0: that hand's xyz is then [0.55, 0.41, 1.07].")


def test_beside_takes_the_first_pose_move_would_go_to(monkeypatch):
    monkeypatch.setattr(CT, "hand_goal", lambda ph, Rh, a, u, goal, t=0.0: (np.asarray(goal, float), t))
    for m, f in (("rua.host2.room.carry", "q2R"), ("rua.skills._reward", "base_offset")):
        monkeypatch.setattr(__import__(m, fromlist=["x"]), f, (lambda q: np.eye(3)) if f == "q2R" else (lambda *a: 0.0))
    inner = types.SimpleNamespace(env_index=0, env=types.SimpleNamespace(scene=types.SimpleNamespace(env_origins=[[0.0, 0.0, 0.0]])), pose=lambda n: ([0.2, 0.0, 1.0], [0, 0, 0, 1]))
    bs = types.SimpleNamespace(to_action=lambda p: p, hand_pose=lambda h: (np.zeros(3), np.eye(3)))
    tried = []

    def ad(clear, free):
        return types.SimpleNamespace(stands_clear=lambda b, h, x, R, skip: clear(round(x[0] - 0.5, 3), R),
                                     would=lambda b, h, x, R: tried.append((round(x[0] - 0.5, 3), R)) or ({"free": True} if free(round(x[0] - 0.5, 3), R) else {"free": False, "why": "in_the_way"}))
    offs = [(-0.02, 0.0), (0.02, 0.0)]
    r = CT.beside(inner, bs, ad(lambda x, t: t in (60, 90), lambda x, t: x > 0 and t == 60), "jar", "right", [0.5, 0.0, 1.0], offs)
    assert r["free"] and r["off"] == (0.02, 0.0) and r["turn"] == 60 and tried == [(-0.02, 60), (-0.02, 90), (0.02, 60)]
    r = CT.beside(inner, bs, ad(lambda x, t: t == 60, lambda x, t: False), "jar", "right", [0.5, 0.0, 1.0], offs)
    assert not r["free"] and r["off"] == (-0.02, 0.0)                    # clear, no way found: the first such one
    assert CT.beside(inner, bs, ad(lambda x, t: False, lambda x, t: True), "jar", "right", [0.5, 0.0, 1.0], offs) is None
    assert CT.beside(inner, bs, types.SimpleNamespace(), "jar", "right", [0.5, 0.0, 1.0], offs) is None      # a body that does not say


@pytest.mark.parametrize("under,offered", [(lambda x: True, True), (lambda x: False, False), (lambda x: x > 0.64, False)])
def test_a_spot_beside_is_offered_only_where_something_is_under_it(facts, monkeypatch, under, offered):
    """HOST2_BESIDE_SEAT: under(x): is there something below the thing's foot at x; the place is at x 0.65, the spot 20 mm nearer to the robot."""
    from rua.isaac import clearance as CL

    monkeypatch.setenv("HOST2_BESIDE_SEAT", "1")
    monkeypatch.setattr(CL, "_prim_path", lambda inner, n: f"/World/{n}")
    monkeypatch.setattr(CL, "_rays", lambda o, d, length: [(0.02, "/World/cr/body", "/World/cr/body")] + ([(0.03, "/World/bench", "/World/bench/c")] if under(o[0]) else []))
    monkeypatch.setattr(CT, "beside", lambda inner, bs, ad, n, h, goal, offs, turns=CT.TURNS_DEG: {"turn": 60, "off": (-0.02, 0.0), "free": True} if len(offs[0]) == 2 else None)
    sess = sess_of()
    sess.inner = types.SimpleNamespace(env=types.SimpleNamespace(scene=types.SimpleNamespace(env_origins=[[0.0, 0.0, 0.0]])), env_index=0)
    sess.ad.stands_clear = lambda *a: False
    d = dict(n="cr")
    side = 0.0 if F.stands_on_nothing(sess, d, [0.65, 0.41, 1.0]) else 0.04
    s = facts([BLOCKED] + [dict(BLOCKED, turn=t) for t in CT.TURNS_DEG[1:]], sess=sess, side=side)
    assert ("nearer to the robot than that point" in s) == offered and ("to any side of it" in s) is False
    monkeypatch.setenv("HOST2_BESIDE_SEAT", "0")
    assert F.stands_on_nothing(sess, d, [0.65, 0.41, 1.0]) is False
