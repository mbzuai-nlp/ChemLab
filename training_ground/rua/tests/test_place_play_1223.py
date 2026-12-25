"""HOST2_PLACE_PLAY (rua/skills/_place_play.py): where no turn is clear exactly at the place, the spots inside the play it allows are looked at too, for places that allow less than 30 mm."""
import math
import types

import numpy as np
import pytest

from rua.skills import _clear_turn as CT, _place_play as PP
from rua.tests.test_place_turn_1223 import BLOCKED, WAS, facts, sess_of      # noqa: F401 - the hand 0.1 m behind the foot; the place at (0.65, 0.41, 1.0)


@pytest.fixture
def body(monkeypatch):
    """A body whose hand alone is clear only 15 to 19 mm nearer to the robot, turned 30 deg."""
    from rua.skills import _reward as RW, _terms as TM
    import importlib

    seen = []

    def room(ses, hand, xyz, R, names, pics):
        t = round(math.degrees(math.atan2(R[1, 0], R[0, 0])))
        seen.append((t, len(xyz)))
        foot = xyz[:, 0] + 0.1 * math.cos(math.radians(t))
        return np.where((t == 30) & (foot < 0.635) & (foot > 0.631), 0.004, -0.01)
    monkeypatch.setattr(importlib, "import_module", lambda name: types.SimpleNamespace(room=room) if name.endswith("play_room") else __import__(name, fromlist=["x"]))
    monkeypatch.setattr(TM, "body_of", lambda sess: "unitree_g1d_dex3")
    monkeypatch.setattr(RW, "base_offset", lambda inner, n: 0.0)
    s = sess_of(lambda *a: {"free": True, "why": None})
    s.ctx = {}
    s.inner = types.SimpleNamespace(env=types.SimpleNamespace(scene=types.SimpleNamespace(env_origins=[[0.0, 0.0, 0.0]])), pose=lambda n: ([0.5, -0.2, 1.0], [0.0, 0.0, 0.0, 1.0]))
    s.bs = types.SimpleNamespace(to_action=lambda p: p, hand_pose=lambda h: (np.array([0.4, -0.2, 1.05]), np.eye(3)))
    s.seen = seen
    return s


NONE = [BLOCKED] + [dict(BLOCKED, turn=t) for t in CT.TURNS_DEG[1:]]


@pytest.mark.parametrize("val", [None, "0"])
def test_off_nothing_is_looked_at_and_the_words_are_as_before(monkeypatch, body, facts, val):     # noqa: F811
    monkeypatch.delenv("HOST2_PLACE_PLAY", raising=False) if val is None else monkeypatch.setenv("HOST2_PLACE_PLAY", val)
    s = facts(NONE, sess=body, side=0.022)
    assert not body.seen and "not clear either" in s and "It stands upright" not in s


def test_the_spot_inside_the_play_is_named_in_the_sentence_that_was_always_said(monkeypatch, body, facts):      # noqa: F811
    monkeypatch.setenv("HOST2_PLACE_PLAY", "1")
    s = facts(NONE, sess=body, side=0.022)
    assert s.startswith("It stands upright with the right hand at yaw_deg ") and " mm beside and 4 mm above that point, at [0.63" in s and ", 1.004], when that hand's xyz is [" in s and "when that hand's xyz is [" in s and "that exact point only" not in s
    assert s.split("that hand's xyz is [")[1].split("]")[0].split(", ")[2] == "1.054"          # 4 mm of air under it: the hand was 50 mm over the foot
    assert body.ctx["place_turn"]["off"][2] == PP.UP_M                            # the [target] line's point is the same one (_now.py says how far above)
    n = float(s.split("its base centre is ")[1].split(" mm")[0])
    assert 15 <= n <= 18                                                          # inside the play that is allowed, with room for the hand's own error


def test_a_seat_and_a_wide_place_are_not_asked_here(monkeypatch, body):
    monkeypatch.setenv("HOST2_PLACE_PLAY", "1")
    for side in (0.0, 0.004, 0.03, 0.052):
        assert PP.beside(body, "cr", "right", [0.65, 0.41, 1.0], side) is None
    assert not body.seen


def test_what_move_would_refuse_is_not_named_and_a_body_that_does_not_say_leaves_the_text(monkeypatch, body):
    monkeypatch.setenv("HOST2_PLACE_PLAY", "1")
    asked = []
    body.ad.would = lambda *a: asked.append(1) or {"free": False, "why": "goal_inside"}
    assert PP.beside(body, "cr", "right", [0.65, 0.41, 1.0], 0.022) is None and 1 <= len(asked) <= PP.ASKED
    body.ad.would = lambda *a: {"free": False, "why": "in_the_way"}
    r = PP.beside(body, "cr", "right", [0.65, 0.41, 1.0], 0.022)
    assert r["free"] is False and r["turn"] == 30                                 # it stands clear, no way found: the sentence says so
    import importlib
    monkeypatch.setattr(importlib, "import_module", lambda name: (_ for _ in ()).throw(ImportError(name)))
    assert PP.beside(body, "cr", "right", [0.65, 0.41, 1.0], 0.022) is None


def test_the_spots_lie_inside_the_play():
    P = PP.spots(0.022)
    assert len(P) == 24 and max(math.hypot(*p) for p in P) <= 0.8 * 0.022 + 1e-4 and PP.apart({"play": True, "mm": 17.6}, 0.022) == 17.6 and PP.apart({}, 0.052) == 26.0
