"""HOST2_DOOR_GAP: a hand in front of the leaf that does not touch it: how far it stands from it.  No simulator."""
import math
import types

import numpy as np
import pytest

from rua.skills.door import far as FAR
from rua.skills.door import facts as DF


def leaf(v):
    """A leaf 600 x 20 x 1800 mm hinged at the origin, along +x when shut, turned by v about z."""
    c, s = math.cos(v), math.sin(v)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R @ np.array([0.3, 0.0, 1.0]), R, np.array([0.3, 0.01, 0.9])


P = types.SimpleNamespace(leaf=leaf)


def ses(balls):
    return types.SimpleNamespace(bs=None, _o0=lambda: np.array([5.0, 6.0, 0.0]),
                                 ad=types.SimpleNamespace(to_action=lambda bs, p: np.asarray(p, float) - np.array([5.0, 6.0, 0.0]), hand_balls=lambda bs, h: np.array(balls[h], float)))


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_GAP", "1")


@pytest.mark.parametrize("v", [0.0, 0.7, math.pi / 2])
def test_the_nearest_ball_is_measured_in_the_leafs_own_frame(v):
    R = leaf(v)[1]
    at = lambda x, y, z=1.0: (R @ np.array([x, y, 0.0]) + np.array([0.0, 0.0, z])).tolist()      # noqa: E731
    s = ses({"left": [at(0.4, 0.075) + [0.02], at(0.4, 0.2) + [0.05]], "right": [at(0.4, 0.035) + [0.02]]})
    assert FAR.off_leaf(s, P, v, "left") == 45                        # 75 - 10 (half the leaf) - 20 (the ball)
    assert FAR.off_leaf(s, P, v, "right") is None                     # 5 mm: that is an open hand lying on it
    assert FAR.off_leaf(ses({"left": [at(0.4, 0.0) + [0.02]]}), P, v, "left") is None      # in the leaf
    assert FAR.off_leaf(ses({"left": [at(0.63, 0.05) + [0.0]]}), P, v, "left") == 50       # past the free edge: to the edge, not to the plane


def test_off_or_a_body_without_it_says_nothing(monkeypatch):
    s = ses({"left": [[0.4, 0.5, 1.0, 0.02]]})
    assert FAR.off_leaf(s, P, 0.0, "left") == 470
    del s.ad.hand_balls
    assert FAR.off_leaf(s, P, 0.0, "left") is None
    monkeypatch.setenv("HOST2_DOOR_GAP", "0")
    assert FAR.off_leaf(ses({"left": [[0.4, 0.5, 1.0, 0.02]]}), P, 0.0, "left") is None


def test_the_words(monkeypatch):
    monkeypatch.setattr("rua.skills._now._t_hands", lambda d, w: "")
    d = {"what": "its grip", "name": "door", "unit": "cab", "value": 1.48, "asked": 1.57, "side": "inner", "there": ["left", "right"], "hands": []}
    words = lambda **k: DF.now_text(dict(d, **k)).split("side now: ")[1]      # noqa: E731
    assert words() == "both hands" and words(there=["left"]) == "the left hand"
    assert words(off_leaf={"left": 45}) == "the left hand (45 mm from the leaf) and the right hand"
    assert words(there=["left"], off_leaf={"left": 45}) == "the left hand (45 mm from the leaf)"
