"""HOST2_IDLE_ARM (the empty other arm comes in before a leaf that a turn swings meets it).  On the robot's model; the hand tries are in the row of the switch."""
import numpy as np
import pytest
from rua.tests.test_doors6_1223 import bar, ses  # noqa: F401 - the session on the model alone

from rua.bodies._twohand.roomshapes import BOX
from rua.bodies.unitree_g1d_dex3 import idle as IA
from rua.bodies.unitree_g1d_dex3 import leafway as LW
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S

UP = (0.0, 0.0, 1.0)


def leaf_at(x, y, ang=-1.5):
    """A leaf 0.5 m wide whose hinge line stands at (x, y), its shut plane square to the robot's x; it swings toward the robot."""
    return LW.Leaf([(BOX, np.concatenate([np.eye(3), [[0.01], [0.25], [0.5]]], 1), np.array([x, y - 0.25, 1.0]), np.zeros(3), 0.0, 0.0)], np.array(UP), np.array([x, y, 0.0]), ang)


def way(ses, n=16):  # noqa: F811
    """A plan in which the joints stay where they are: only the leaf goes round."""
    js = ses.torso + ses.arm["right"]
    return js, np.tile([ses.tgt[ses.J[k]] for k in js], (n, 1))


def raised(ses, side="left"):  # noqa: F811
    """The session with one hand before the breast (as a verb begins), the other as it was."""
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    s.M = {a: np.eye(3) for a in ("left", "right")}
    R = SM.hand_rotation(0.0, 0.0, 90.0 if side == "left" else -90.0) @ np.array(S.PALM_IN_HAND[side])
    p = np.array([0.22, 0.25 if side == "left" else -0.25, 1.15])           # G1D.READY_XY_M, READY_Z_M
    ok, q, *_ = s._ik_model([SM._Task(side, s.grasp_local, p, R, p, R)], s.arm[side], s.qdict(s.tgt), seeds=s._seeds({side}))
    assert ok
    s.tgt = np.array([q[n] for n in s.names])
    s.q, s.logs, s.tucked = s.tgt.copy(), [], []
    s.log, s.holding, s.on_fixed = s.logs.append, (lambda h: None), (lambda h: h == "right")
    s._do_tuck = lambda a: s.tucked.append(a["hand"]) or {"status": "reached", "message": "x"}
    return s


def test_the_leaf_that_would_meet_the_empty_arm_sends_it_in_first(ses):  # noqa: F811
    s = raised(ses)
    js, Q = way(s)
    said = IA.comes_in(s, "right", js, Q, 1.0, leaf_at(0.60, 0.45))
    assert s.tucked == ["left"] and said == "the left arm came in first (the leaf would have met it)" and "tuck reached" in s.logs[0]


def test_an_arm_the_leaf_does_not_come_to_stays(ses):  # noqa: F811
    s = raised(ses)
    js, Q = way(s)
    assert IA.comes_in(s, "right", js, Q, 1.0, leaf_at(1.60, 0.45)) is None and not s.tucked
    assert IA.comes_in(s, "right", js, Q, 1.0, None) is None and not s.tucked          # no leaf known: as before
    assert IA.met(s, "right", js, s.qdict(s.tgt), Q[:3], leaf_at(0.60, 0.45), 0.01) is None      # only as far as the way goes


@pytest.mark.parametrize("busy", ["gripped", "holding", "on_fixed"])
def test_a_hand_that_has_something_stays_where_it_is(ses, busy):  # noqa: F811
    s = raised(ses)
    js, Q = way(s)
    setattr(s, busy, lambda h: "vial_1")
    assert IA.comes_in(s, "right", js, Q, 1.0, leaf_at(0.60, 0.45)) is None and not s.tucked


def test_an_arm_that_does_not_come_in_is_said_and_the_turn_goes_on(ses):  # noqa: F811
    s = raised(ses)
    js, Q = way(s)
    s._do_tuck = lambda a: {"status": "stopped", "message": "left arm: met the hood"}
    assert IA.comes_in(s, "right", js, Q, 1.0, leaf_at(0.60, 0.45)) == "the left arm, which the leaf would meet, did not come in: left arm: met the hood"


@pytest.mark.parametrize("value, tucks", [("0", 0), ("1", 1)])
def test_the_turn_asks_only_with_the_switch(ses, monkeypatch, value, tucks):  # noqa: F811
    monkeypatch.setenv("HOST2_IDLE_ARM", value)
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    from rua.bodies.unitree_g1d_dex3 import led as LED
    task, _ref, q = bar(ses)
    s = raised(ses)
    s.tgt = np.array([q[n] if n in ses.torso + ses.arm["right"] else v for n, v in zip(s.names, s.tgt)])
    s.q = s.tgt.copy()
    s.hand_pose, s.grip_centre = (lambda side, local=None: (task.p0, task.R0)), (lambda h: task.p0)
    s._plan = lambda tasks, js, q0, rf, q_goal=None, m=None: (np.tile([s.tgt[s.J[k]] for k in js], (m + 1, 1)), 1.0)
    s._timing = lambda *a, **k: 1
    s._servo = lambda c, tasks, js, n, **k: {"status": "reached"}
    monkeypatch.setattr(LED, "longer", lambda ses_, side, t, rf, m, now, swing=False, leaf=None: (*now, None))
    monkeypatch.setattr(LED, "recall", lambda *a: None)
    monkeypatch.setattr(LW, "in_hand", lambda *a: leaf_at(0.60, 0.45))
    o = s._do_turn({"control": "turn", "hand": "right", "axis": [0, 0, -1.0], "center": [0.87, 0.36, 0.0], "angle_deg": 89.5, "speed_deg_s": 30.0, "max_steps": 400})
    assert len(s.tucked) == tucks and ("idle_arm" in o) == bool(tucks)
    from rua.host2 import step_session as SS
    t = SS.say({"control": "turn", "hand": "right", "axis": [0, 0, -1.0], "center": [0.87, 0.36, 0.0], "angle_deg": 89.5}, o)
    assert ("the left arm came in first" in t) == bool(tucks)


def test_the_text_says_it_only_with_both_switches(monkeypatch):
    from rua.host2 import bodies as B
    ad = next(c for c in vars(B).values() if isinstance(c, type) and "idle_arm_comes_in" in vars(c))
    for a, b, want in (("0", "1", False), ("1", "0", False), ("1", "1", True)):
        monkeypatch.setenv("HOST2_IDLE_ARM", a)
        monkeypatch.setenv("HOST2_TURN_LED", b)
        assert ad.idle_arm_comes_in() is want
