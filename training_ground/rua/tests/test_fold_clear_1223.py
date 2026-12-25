"""HOST2_FOLD_CLEAR=1: an arm whose fold has no free way stays where it is and says what stands in the way (rua/bodies/_twohand/around.py shut();
G1-D: session._tuck_one, comein.come_in; H2 Plus: session._c_tuck, which _fold before a walk uses too).  Before, it went into it until the contact rule felt it."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("warp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_come_in_1222 as G  # noqa: E402
from test_around_h2_1222 import body, box, go  # noqa: E402,F401
from rua.bodies._twohand import around as AR, roomshapes as RS  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW, comein as CI, kin as KM, spec as S  # noqa: E402

PLATE = box("/r/plate", -1, (0.38, 0.0, 1.20), (0.02, 2.4, 2.2))          # the arm stands through it: no way back for the hand
NONE = types.SimpleNamespace(Q=None, goals=None, info={"in_the_way": ["the robot's torso"], "runs_into": True})
RUB = types.SimpleNamespace(Q=None, goals=None, info={"in_the_way": ["a bottle"]})


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_FOLD_CLEAR", "1")


def g1d(*rows, held=False):
    s = G.robot(0.2, 0.0, 0.0, "left", (0.56, 0.20, 1.15), (0.0, 0.0, 0.0, 1.0))
    s.gripped = lambda x: "thing" if held and x == "left" else None
    s.objects, s.fitted, s.push_level, s.only_free = {}, lambda h: [], None, False
    s.root_R, s.root_p = np.eye(3), np.zeros(3)
    s.legs, servo = [], s._servo

    def went(control, tasks, joints, n, **k):
        s.legs.append(np.asarray(k["path"]))
        return servo(control, tasks, joints, n, path=k["path"])
    s._servo = went
    room = RS.RoomShapes.of_rows(list(rows), (), [], ())
    s._finder = AR.Finder(AW.body_of(s.K, KM.ROOT), lambda: room, name=lambda p: p.split("/")[-1], log=print)
    return s


def test_g1d_no_free_way_is_not_begun(monkeypatch):
    s = g1d(PLATE)
    q = s.q.copy()
    o = s._tuck_one("left")
    assert (o["status"], o["reason"], o["steps"]) == ("stopped", "in_the_way", 0) and np.array_equal(q, s.q) and not s.legs, o
    assert "plate" in o["in_the_way"] and "stays where it is" in o["message"] and "plate; no way around was found" in o["message"], o
    monkeypatch.setenv("HOST2_FOLD_CLEAR", "0")
    o = s._tuck_one("left")
    assert s.legs and o["status"] == "reached"               # as before: driven (this model has no contacts)


def test_g1d_a_free_way_is_gone_as_before():
    s = g1d()
    o = s._tuck_one("left")
    assert o["status"] == "reached" and s.legs and "in_the_way" not in o, o
    assert max(abs(s.q[s.J[n]] - v) for n, v in zip(s.arm["left"], S.TUCKED_ARM_RAD["left"])) < 1e-6


def test_g1d_the_joints_straight_in_are_the_second_chance(monkeypatch):
    s = g1d()
    monkeypatch.setattr(AW, "tuck_way", lambda *a, **k: NONE)
    monkeypatch.setattr(AW, "swing_way", lambda *a, **k: None)
    o = s._tuck_one("left")
    assert o["status"] == "reached" and len(s.legs) == 1, o
    s = g1d()
    monkeypatch.setattr(AW, "swing_way", lambda *a, **k: NONE)
    o = s._tuck_one("left")
    assert (o["status"], o["reason"]) == ("stopped", "in_the_way") and "the robot's torso" in o["message"] and not s.legs, o
    monkeypatch.setattr(AW, "tuck_way", lambda *a, **k: RUB)                                      # it only rubs along something: on until the contact, as before
    assert s._tuck_one("left")["status"] == "reached" and s.legs


@pytest.mark.parametrize("first_look", [False, True])
def test_g1d_a_lift_that_only_grazes_gives_way_to_the_joints_straight_in(monkeypatch, first_look):
    """Clean exam, ester k 167: the hand beside the robot's own head, the lift meets it by less than RUN_INTO_M, the joints straight in are free."""
    monkeypatch.setattr(AW, "tuck_way", lambda *a, **k: RUB)
    monkeypatch.setattr(AW, "swing_way", lambda *a, **k: None)
    s = g1d()
    s.only_free = first_look                                 # the walk's first look: a free way is taken there already
    o = s._tuck_one("left")
    assert o["status"] == "reached" and len(s.legs) == 1, o  # no lift
    assert max(abs(s.q[s.J[n]] - v) for n, v in zip(s.arm["left"], S.TUCKED_ARM_RAD["left"])) < 1e-6
    monkeypatch.setattr(AW, "swing_way", lambda *a, **k: RUB)
    s = g1d()
    s.only_free = first_look
    o = s._tuck_one("left")                                  # not free either: as before (the first look goes nowhere, the second its usual way)
    assert (o["status"] == "refused" and not s.legs) if first_look else (o["status"] == "reached" and len(s.legs) > 1), o
    monkeypatch.setenv("HOST2_FOLD_CLEAR", "0")
    monkeypatch.setattr(AW, "swing_way", lambda *a, **k: pytest.fail("not asked with the switch off"))
    s = g1d()
    assert s._tuck_one("left")["status"] == "reached" and len(s.legs) > 1


def test_g1d_the_torso_and_a_full_hand(monkeypatch):
    monkeypatch.setattr(AW, "look", lambda *a, **k: NONE)
    s = G.robot(*G.SEEN[0][1:])
    s._outcome = lambda c, st, n, reason=None, message="", **k: dict(control=c, status=st, steps=n, reason=reason, message=message, **k)
    q = s.q.copy()
    o = CI.come_in(s, ["right"])
    assert (o["status"], o["reason"]) == ("stopped", "in_the_way") and np.array_equal(q, s.q) and "stay where they are; in the way: the robot's torso" in o["message"], o
    monkeypatch.setattr(AW, "look", lambda *a, **k: RUB)
    assert CI.come_in(s, ["right"])["status"] == "reached"


def test_h2plus_no_free_way_is_not_begun(body, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    s = body()
    assert go(s, "right", (0.62, -0.20, 1.20))["status"] == "reached"
    room = RS.RoomShapes.of_rows([box("/r/plate", -1, (0.42, 0.0, 1.20), (0.02, 2.4, 2.2))], (), [], ())
    s._finder = type(s._finder)(s._finder.b, lambda: room, name=lambda p: p.split("/")[-1], log=s.log)
    q = s.q.copy()
    o = s.act({"control": "tuck", "hand": "right"})["outcome"]
    assert (o["status"], o["reason"]) == ("stopped", "in_the_way") and np.abs(q - s.q).max() < 1e-9 and "plate" in o["message"], o
    assert o["clear_for_base"] is False
    n, said = s._fold(0.0)
    assert np.abs(q - s.q).max() < 1e-9 and "in_the_way" in said, said                             # the walk's own fold as well
    monkeypatch.setenv("HOST2_FOLD_CLEAR", "0")
    s.act({"control": "tuck", "hand": "right"})
    assert np.abs(q - s.q).max() > 0.1                       # as before


def test_h2plus_a_way_blocked_by_little_gives_way_to_the_joints_straight_in(body, monkeypatch):  # noqa: F811
    from rua.bodies.unitree_h2plus import around as AW2
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    asked = []
    monkeypatch.setattr(AW2, "tuck_way", lambda ses, side, plan: asked.append(plan["way"]) or (None if plan["way"] == "swing" else RUB))
    for flag, ways in (("1", True), ("0", False)):
        monkeypatch.setenv("HOST2_FOLD_CLEAR", flag)
        s = body()
        assert go(s, "right", (0.62, -0.20, 1.20))["status"] == "reached"
        asked.clear()
        o = s.act({"control": "tuck", "hand": "right"})["outcome"]
        assert o["status"] == "reached" and ("swing" in asked) is ways and asked[0] != "swing", (o, asked)
