"""HOST2_KEEP_LOOSE (rua/bodies/_twohand/keep_loose.py): base()'s text and its refusals say that a hand which is not kept takes along what it holds."""
import importlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand import keep_loose as KL
from rua.bodies.unitree_g1d_dex3 import basekeep as BK, led as LED

ALONG = " A hand that is not kept takes what it holds along with the robot (a tool, a bottle, a cap)."


@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_the_text_of_base(body, monkeypatch):
    M = importlib.import_module(f"rua.bodies.{body}.manual")
    monkeypatch.setenv("HOST2_BASE_KEEP", "1")
    monkeypatch.delenv("HOST2_KEEP_LOOSE", raising=False)
    old = M.short("pipette")
    assert ALONG not in old["controls"]["base"] and "with what it holds" in old["controls"]["base"]
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "1")
    new = M.short("pipette")
    assert new["controls"]["base"].count(ALONG) == 1 and new["controls"]["base"].replace(ALONG, "") == old["controls"]["base"]
    assert {k: v for k, v in new["controls"].items() if k != "base"} == {k: v for k, v in old["controls"].items() if k != "base"} and new["robot"] == old["robot"]
    monkeypatch.setenv("HOST2_BASE_KEEP", "0")                   # without keep_hands there is nothing to say
    assert ALONG not in M.short("pipette")["controls"]["base"]


def _ses(fixed, holds):
    return NS(carried=True, root_p=np.zeros(3), yaw=0.0, torso=["w"], arm={"left": ["a"], "right": ["b"]}, on_fixed=lambda h: h in fixed, gripped=lambda h: "a thing" if h in holds else None,
              push_level={}, _refuse=lambda c, r, m, **k: {"status": "refused", "reason": r, "message": m})


@pytest.mark.parametrize("points", [12, 1])                       # the first turn is not to be had whole; nothing of the way is
def test_the_refusals(points, monkeypatch):
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (len(Q), None))
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {}, [0] * points))
    ask = lambda s, k: BK.run(s, {"keep_hands": k}, (0.0, 0.1), 0.0)["message"]      # noqa: E731
    monkeypatch.delenv("HOST2_KEEP_LOOSE", raising=False)
    old = ask(_ses((), ("left",)), "left")
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "1")
    assert ask(_ses((), ("left",)), "left") == old + "; not kept, the left hand takes what it holds along with the robot"
    assert ask(_ses((), ("left", "right")), True).endswith("; not kept, the hands take what they hold along with the robot")
    assert ask(_ses((), ()), "left") == old                       # an empty hand: nothing goes along
    assert ask(_ses(("left",), ("left",)), "left") == old         # a door's bar does not go along


def test_nothing_with_the_switch_off(monkeypatch):
    monkeypatch.delenv("HOST2_KEEP_LOOSE", raising=False)
    assert KL.manual() == "" and KL.said(["left"]) == ""


def test_how_far_the_kept_place_would_be(monkeypatch):
    from rua.skills import _now as N
    assert KL.FAR_M == N.FAR_M
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (len(Q), None))
    at = np.array([0.5, 0.2, 1.3])                                 # the hand's place in the room: 3.4 m from (0, 3.9), 0.54 m from (0, 0)
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {h: (at, np.eye(3)) for h in kept}, [0]))
    ask = lambda s, k, xy: BK.run(s, {"keep_hands": k}, xy, 0.0)["message"]      # noqa: E731
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "1")
    old, near = ask(_ses((), ("left",)), "left", (0.0, 3.5)), ask(_ses((), ("left",)), "left", (0.0, 0.1))
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "2")
    new = ask(_ses((), ("left",)), "left", (0.0, 3.5))
    words = "; where that drive ends, the left hand's place here is 3.3 m from the robot (a move goes no farther than 1.5 m from where the robot stands)"
    assert words in new and new.replace(words, "") == old and new.endswith("; not kept, the left hand takes what it holds along with the robot")
    assert ask(_ses((), ("left",)), "left", (0.0, 0.1)) == near    # within reach: letter for letter value 1
    assert words in ask(_ses((), ()), "left", (0.0, 3.5))          # an empty kept hand is as far away
    monkeypatch.delenv("HOST2_KEEP_LOOSE", raising=False)
    assert KL.far({"left": (at, None)}, (0.0, 3.5)) == ""


BASE = {"control": "base", "station": "pads_analysis", "u_m": 0.27, "v_m": 0.05, "keep_hands": "left"}


def test_the_line_the_policy_reads_is_whole(monkeypatch):
    """say() ends a refusal after 260 letters: value 2's words were cut in the middle, and with them went "not kept, .." (seen before it was served)."""
    from rua.host2 import step_session as SS
    m = ("the base drives only straight ahead or back, so to get there it first turns by 90 deg, and with the left hand kept at its place the arm's joints, with column and waist, allow 24 deg of that")
    line = lambda x: SS.say(BASE, {"control": "base", "status": "refused", "reason": "IK_UNREACHABLE", "message": x}).split("nothing moved: ")[1]      # noqa: E731
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "2")
    whole = m + KL.said(["left"], KL.far({"left": ([0.5, 0.2, 1.3], None)}, (0.0, 3.5)))
    assert len(whole) > 260 and line(whole) == whole
    at = "; the robot stands 1.43 m to the left of the middle of vacuubrand_pc3001_vario_select's line"
    assert line(m + KL.said(["left"], "") + at) == m + KL.said(["left"], "") + at      # (value 1 pushed this over the end)
    assert line("x" * 400) == "x" * 260 and line(m + at * 2) == (m + at * 2)[:260]      # every other refusal as before


def test_a_drive_that_stops_on_its_way(monkeypatch):
    from rua.host2 import step_session as SS
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (len(Q), None))
    monkeypatch.setattr(BK, "Keeper", lambda *a: None)
    at = np.array([0.5, 0.2, 1.3])
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {h: (at, np.eye(3)) for h in kept}, [0] * (len(pts) // 3)))

    def ask(holds, xy, fixed=()):
        s = _ses(fixed, holds)
        s._drive = lambda legs, yaw: {"control": "base", "status": "reached", "reason": None}
        o = BK.run(s, {"keep_hands": "left"}, xy, 0.0)
        assert (o["status"], o["reason"]) == ("stopped", "end_of_reach")
        return SS.say(BASE, o)
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "1")
    old, near = ask(("left",), (4.0, 0.0)), ask(("left",), (1.2, 0.0))
    monkeypatch.setenv("HOST2_KEEP_LOOSE", "2")
    words = "; where the whole way ends, the left hand's place here is 3.5 m from the robot (a move goes no farther than 1.5 m from where the robot stands)"
    assert old.endswith("no further") and ask(("left",), (4.0, 0.0)) == old + words + "; not kept, the left hand takes what it holds along with the robot"
    assert ask(("left",), (1.2, 0.0)) == near
    assert ask(("left",), (4.0, 0.0), ("left",)) == old + words       # a door's bar: it does not go along


def test_the_far_place_comes_first_and_nothing_moves(monkeypatch):
    """=3: a loose thing in a kept hand whose place is out of reach from the drive's end: that is the refusal, before anything moves; everywhere else as value 2."""
    from rua.host2 import step_session as SS
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (len(Q), None))
    monkeypatch.setattr(BK, "Keeper", lambda *a: None)
    at = np.array([0.5, 0.2, 1.3])
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {h: (at, np.eye(3)) for h in kept}, [0] * (len(pts) // 3)))
    drove = []

    def ask(v, holds, xy, fixed=()):
        monkeypatch.setenv("HOST2_KEEP_LOOSE", v)
        s = _ses(fixed, holds)
        s._drive = lambda legs, yaw: drove.append(1) or {"control": "base", "status": "reached", "reason": None}
        return BK.run(s, {"keep_hands": "left"}, xy, 0.0)
    o = ask("3", ("left",), (4.0, 0.0))
    want = ("a hand that is kept stays at its place in the room, and that drive ends 3.5 m from the left hand's (a move goes no farther than 1.5 m from where the robot stands); not kept, the left hand takes "
            "what it holds along with the robot")
    assert (o["status"], o["reason"], o["message"]) == ("refused", "IK_UNREACHABLE", want) and not drove
    assert SS.say(BASE, dict(o, control="base")).endswith("nothing moved: " + want)
    for holds, xy, fixed in ((("left",), (1.2, 0.0), ()), ((), (4.0, 0.0), ()), (("left",), (4.0, 0.0), ("left",))):          # within reach; an empty hand; a door's bar
        assert ask("3", holds, xy, fixed) == ask("2", holds, xy, fixed)
