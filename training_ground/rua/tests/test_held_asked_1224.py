"""HOST2_HELD_ASKED: how far a hold goes round with its leaf, reckoned from the joints move() itself brings the hand there with (rua/skills/door/far.py, rua/host2/bodies.py comes_so, follow.py q_from)."""
import numpy as np
import pytest

from rua.skills.door import far as FAR
from rua.tests import test_doors5_1223 as T5

Q = [0.0, 0.0, 0.0, 1.0]
SEEN = [("left", "left", "forward", [0.6, 0, 1], Q, "pinch", 0.05), ("right", "left", "forward", [0.6, 0, 1], Q, "pinch", 0.05)]


def held(monkeypatch, best, there, room=True, comes=True):
    """held_lines with a body whose IK finds joints good for best deg, whose move() ends in joints good for there deg."""
    asked = []
    P, s = T5.room(monkeypatch, follows=lambda bs, h, p, R, c, k, a, q_from=None, **kw: asked.append((h, "ik" if q_from is None else "move")) or (best if q_from is None else there)[h],
                   clear=lambda bs, h, p, R, *a: {"room": room, "part": None if room else "head_link"})
    if comes is not None:
        s.ad.comes_so = lambda bs, h, p, R: asked.append((h, "comes")) or ({"j": 1.0} if comes else None)
    out = FAR.held_lines(s, P, 0.0, T5.GOAL, SEEN, 0.016)
    return (out[0] if out else ""), asked, s


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    monkeypatch.setenv("HOST2_HELD_ASKED", "1")


def test_the_number_is_that_of_the_joints_move_ends_in(monkeypatch):
    t, asked, s = held(monkeypatch, {"left": 70.0, "right": 90.0}, {"left": 69.0, "right": 25.0})
    assert "69 deg in the left hand, 25 deg in the right hand (up to 90 with trunk and elbow placed otherwise)." in t
    assert [k[5] for k in s.reward_mem["door_holds"][1]] == [69.0, 25.0]                        # pose.py compares the holds by the same numbers


def test_a_hold_that_goes_all_the_way_is_not_reckoned_twice(monkeypatch):
    t, asked, _s = held(monkeypatch, {"left": 90.0, "right": 90.0}, {"left": 90.0, "right": 90.0})
    assert asked == [(h, w) for h in ("left", "right") for w in ("comes", "move")] and "up to" not in t and "from here (as a move() straight from here leaves trunk and elbow; the room not counted; 90 deg asked)" in t


def test_what_move_does_not_answer_stays_as_it_was(monkeypatch):
    best = {"left": 70.0, "right": 90.0}
    t0 = held(monkeypatch, best, {"left": None, "right": None})[0]
    t1, asked, _s = held(monkeypatch, best, best, comes=False)
    t2 = held(monkeypatch, best, best, comes=None)[0]                                           # a body without comes_so
    monkeypatch.setenv("HOST2_HELD_ASKED", "0")
    t3, asked3, _s = held(monkeypatch, best, {"left": 1.0, "right": 1.0})
    assert t0 == t1 == t2 == t3 and "70 deg in the left hand, 90 deg in the right hand." in t3 and asked3 == [("left", "ik"), ("right", "ik")]


def test_no_room_for_the_robot_asks_no_move(monkeypatch):
    t, asked, _s = held(monkeypatch, {"left": 70.0, "right": 90.0}, {"left": 1.0, "right": 1.0}, room=False)
    assert "none in the left hand" in t and not [a for a in asked if a[1] == "comes"]


def test_the_open_hand_is_asked_with_its_own_grip_point_at_the_grip(monkeypatch):
    """The first move() of a try brings the open hand's grip point to the grip, not that of the shape it closes in."""
    from types import SimpleNamespace as NS
    from rua.skills import _facts as AF
    P, s = T5.room(monkeypatch)
    monkeypatch.setattr(AF, "closing", lambda _s: NS(of_hand=lambda g, h: g, grip_from_point=lambda _x: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "shape_points", lambda _s: {"pinch": [0.02, 0.0, 0.0], "open": [-0.01, 0.0, 0.0]})
    assert FAR._open_at(s, "left", [0.6, 0.0, 1.0], Q, "pinch") == pytest.approx([0.63, 0.0, 1.0])


def test_from_given_joints_no_other_place_of_the_elbow_is_tried(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import follow as FO
    asked = []
    monkeypatch.setattr(FO, "_at_grip", lambda ses, side, p, R1, q: dict(q, there=1.0))
    monkeypatch.setattr(FO, "_follow_one", lambda *a: asked.append(a[-1]) or 33.0)
    from types import SimpleNamespace as NS
    ses = NS(M={"left": np.eye(3)})
    assert FO._follow_deg(ses, "left", [0.6, 0, 1], np.eye(3), [0.7, 0.6, 0.0], [0, 0, -1.0], 90.0, q_from={"a": 0.5}) == 33.0 and asked == [{"a": 0.5, "there": 1.0}]
    monkeypatch.setattr(FO, "_at_grip", lambda *a: None)
    assert FO._follow_deg(ses, "left", [0.6, 0, 1], np.eye(3), [0.7, 0.6, 0.0], [0, 0, -1.0], 90.0, q_from={"a": 0.5}) is None


def test_the_closing_says_how_far_the_turn_goes_from_the_joints_as_they_are(monkeypatch):
    """6 of run5's 9 false numbers were true for the first move; others came between.  The reply of the closing asks the turn's own plan."""
    P, s = T5.room(monkeypatch)
    m, got = (P, "cabinet", "door", 0.0, T5.GOAL), []
    assert FAR.held_now(s, m, "right") == ""                                                    # a body that does not answer
    s.ad.goes_now = lambda bs, h, c, k, deg: got.append((h, deg)) or 33.6
    assert FAR.held_now(s, m, "right") == "; from the joints the robot stands in now the hand goes round the hinge line with it 34 deg of the 90 deg to go (the room not counted)"
    assert got[0][0] == "right" and got[0][1] == pytest.approx(-90.0)
    assert FAR.held_now(s, (P, "cabinet", "door", T5.GOAL + 0.02, T5.GOAL), "right") == "" and len(got) == 1      # it stands there already
    monkeypatch.setenv("HOST2_HELD_ASKED", "0")
    assert FAR.held_now(s, m, "right") == "" and len(got) == 1


def test_the_turn_is_asked_and_nothing_moves():
    from rua.host2 import bodies as BO
    from types import SimpleNamespace as NS
    seen = []
    ses = NS(_do_turn=lambda a: seen.append((ses.only_ask, a)) or {"status": "asked", "reachable_deg": -33.5})
    assert BO.G1D.goes_now(None, ses, "right", [0.87, 0.36, 0.15], [0, 0, 1.0], -90.0) == 33.5 and seen[0][0] is True and seen[0][1]["angle_deg"] == -90.0 and ses.only_ask is False
    ses._do_turn = lambda a: {"status": "refused"}
    assert BO.G1D.goes_now(None, ses, "right", [0.87, 0.36, 0.15], [0, 0, 1.0], -90.0) is None


def test_the_turn_goes_no_less_far_than_the_closing_was_told():
    """Rigaku's door (lab 3, by hand 12-24): 59 deg told for the 67 to go, 69 asked: 44, because the ends looked at are shares of the angle asked."""
    from types import SimpleNamespace as NS
    from rua.bodies.unitree_g1d_dex3 import led as LED
    p, tgt, ax, c = np.zeros(3), np.zeros(4), np.array([0, 0, 1.0]), np.array([0.7, -0.4, 0.0])
    ses = NS(hand_pose=lambda side: (p, np.eye(3)), tgt=tgt)
    LED.remember(ses, "right", ax, c, 67.0, ("Q", 59.0 / 67.0, ["a"], ["t"]))
    told = ses._led_told
    ask = lambda now, ang=69.0, side="right": LED.told_more(ses, side, "task", ax, c, ang, told, now)      # noqa: E731
    assert ask(44.0 / 69.0) is None                                                      # a plan a refusal kept serves recall() only
    told["asked"] = True
    Q, s, js, tasks = ask(44.0 / 69.0)
    assert (Q, js, tasks) == ("Q", ["a"], ["task"]) and s == pytest.approx(59.0 / 69.0)
    assert ask(0.9) is None and ask(0.1, -69.0) is None and ask(0.1, 69.0, "left") is None and ask(0.1, 50.0) is None      # it goes further already; the other way; the other hand; less than told: recall()
    ses.tgt = tgt + 0.01
    assert ask(0.1) is None                                                              # the arm has moved since
