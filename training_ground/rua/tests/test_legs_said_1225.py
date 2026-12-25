"""HOST2_LEGS_SAID (rua/host2/left_behind.py, rua/skills/recap/above.py): what a part of a carry onto the mouth finds out about things is in the whole move's answer."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import left_behind as LB
from rua.host2 import step_session as SS
from rua.skills.recap import above as AB

BODIES = ("unitree_g1d_dex3", "unitree_h2plus")
CAP, MOVE = "nmr_tube_1_cap", {"control": "move", "hand": "right", "xyz": [0.53, 0.28, 1.14]}


def room(monkeypatch, body, legs, stays=0, on="1", held=False, cap_end=None):
    """A hand that grips a cap at [0.46, 0.28, 0.96] and goes to the ends of `legs`; the cap comes along until leg `stays` (0: never) and lies at cap_end afterwards.  act() is what the session does
    round one part: left_behind.before / after and moved_mm."""
    monkeypatch.setenv(LB.ENV, "1")
    monkeypatch.setenv(LB.LEGS, on)
    s = NS(bs=None, spec=NS(name=body), hand=[0.46, 0.28, 0.965], cap=[0.46, 0.28, 0.96], grip=CAP, held=held, n=0)
    s.ad = NS(name=body, gripped=lambda bs, h: s.grip if h == "right" else None, holding=lambda bs, h: s.grip if s.held and h == "right" else None, grasp_w=lambda bs, h: s.hand,
              hands=lambda bs: ("left", "right"))
    s.inner = NS(pose=lambda n: (list(s.cap), [0, 0, 0, 1]))

    def act(a):
        g0 = LB.before(s, a)
        d = [x - y for x, y in zip(a["xyz"], s.hand)]
        s.hand, s.n = list(a["xyz"]), s.n + 1
        if s.grip and s.n > stays:
            s.grip, s.cap = None, list(cap_end or s.cap)
        elif s.grip:
            s.cap = [x + y for x, y in zip(s.cap, d)]
        o = {"control": "move", "status": "reached", "steps": 10}
        if g0 and (n := LB.after(s, a, g0)):
            o["left_behind"] = n
            if (mm := LB.moved_mm(s, g0)) is not None:
                o["left_mm"] = mm
        return o
    monkeypatch.setattr(AB, "first", lambda _s, a: [dict(a, xyz=x) for x in legs] or None)
    return s, act


UP, OVER = [0.46, 0.28, 1.18], [0.53, 0.28, 1.18]


@pytest.mark.parametrize("body", BODIES)
def test_a_cap_that_stayed_when_the_hand_rose_is_named(monkeypatch, body):
    s, act = room(monkeypatch, body, [UP, OVER], cap_end=[0.443, 0.300, 0.957])
    out = AB.run(s, MOVE, act)
    assert s.n == 3 and out["steps"] == 30 and out["over_mouth"] == "from there down" and out["left_behind"] == CAP and out["left_mm"] == 26 and "left_late" not in out
    assert SS.say(MOVE, out).endswith(f"; {CAP}, which the right hand's fingers gripped when this call began, did not come with it: it is 26 mm from where it was then")
    s, act = room(monkeypatch, body, [UP, OVER])
    assert SS.say(MOVE, AB.run(s, MOVE, act)).endswith("did not come with it: it is where it was then")


@pytest.mark.parametrize("body", BODIES)
def test_without_the_setting_all_is_as_before(monkeypatch, body):
    s, act = room(monkeypatch, body, [UP, OVER], on="0", cap_end=[0.443, 0.300, 0.957])
    out = AB.run(s, MOVE, act)
    assert "left_behind" not in out and "left_mm" not in out and "did not come" not in SS.say(MOVE, out)
    s, act = room(monkeypatch, body, [], on="0")
    out = AB.run(s, MOVE, act)
    assert out["left_behind"] == CAP and "left_mm" not in out and SS.say(MOVE, out).endswith("gripped when this call began, did not come with it")


@pytest.mark.parametrize("body", BODIES)
def test_a_cap_that_came_along_first_is_not_said_to_have_stayed(monkeypatch, body):
    for stays, legs in ((1, [UP, OVER]), (2, [UP, OVER]), (1, [OVER])):
        s, act = room(monkeypatch, body, legs, stays=stays, cap_end=[0.53, 0.28, 0.957])
        out = AB.run(s, MOVE, act)
        t = SS.say(MOVE, out)
        assert out["left_late"] and "did not come" not in t
        assert t.endswith(f"; {CAP} came along part of the way and is not between the right hand's fingers any more: it is 70 mm from where it was when this call began")
    s, act = room(monkeypatch, body, [UP, OVER], stays=9)
    out = AB.run(s, MOVE, act)
    assert not any(k in out for k in AB.HEARD) and "left_mm" not in out                      # it arrives: not a word more than before


@pytest.mark.parametrize("body", BODIES)
def test_the_limit(monkeypatch, body):
    """the hand rose 18 mm and the cap stayed (sensi_282_1, k 291): said; 10 mm: not"""
    for dz, on, want in ((0.018, "1", CAP), (0.018, "0", None), (0.010, "1", None)):
        s, act = room(monkeypatch, body, [], on=on)
        monkeypatch.setenv("HOST2_ONE_WORD", "1")
        assert act(dict(MOVE, xyz=[0.46, 0.28, 0.965 + dz])).get("left_behind") == want


def test_what_the_parts_heard():
    a = AB.heard({"left_hand": {"right": "x"}, "knocked": ["v1"], "status": "reached", "went_around": ["y"]}, {})
    assert a == {"left_hand": {"right": "x"}, "knocked": ["v1"]}
    assert AB.heard({"left_hand": {"left": "z"}, "knocked": ["v1", "v2"]}, a) == {"left_hand": {"right": "x", "left": "z"}, "knocked": ["v1", "v2"]} and a["knocked"] == ["v1"]
    assert AB.heard({"left_behind": "c"}, {"left_behind": "b"})["left_behind"] == "b" and AB.heard({}, {}) == {}


def test_what_one_part_knocked_over_is_in_the_answer(monkeypatch):
    s, _ = room(monkeypatch, BODIES[0], [UP, OVER])
    outs = iter([{"status": "reached", "steps": 1, "knocked": ["vial_2"]}, {"status": "reached", "steps": 1}, {"status": "reached", "steps": 1}])
    assert AB.run(s, MOVE, lambda a: next(outs))["knocked"] == ["vial_2"]


def test_the_session_measures_it():
    import inspect

    from rua.host2 import session as SE
    assert "_LB.moved_mm(self, grip0)" in inspect.getsource(SE.TwoHandSession._act_main)
