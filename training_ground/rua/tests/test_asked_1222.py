"""a leaf gives way to a moving hand only when the open step asks for it to be moved, and only the way it is asked to go (rua/host2/asked.py, _twohand/around.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.host2 import asked as ASK
from rua.tests.test_around_1222 import BENCH, Z0, box, finder, go, with_hand_at

R, P = np.eye(3), np.array([0.62, -0.05, 1.0 - Z0])


@pytest.fixture(scope="module")
def F():
    """A leaf across the left hand's way (its free edge at the near end), hinged at its far end; its value grows as its free edge goes to the right (-y)."""
    j = ("PhysicsRevoluteJoint", "", "/r/door", 2, (R, P + [0.2, 0.3, 0]), (R, P + [0.2, 0.3, 0]), -2.0, 2.0)
    return finder([BENCH, box("/r/door", 0, (0.62, 0.25, 1.00), (0.40, 0.02, 0.30))], ["/r/door"], [j])


@pytest.mark.parametrize("y0", [0.31, 0.33, 0.38])                    # the hand's nearest part 7, 27, 60 mm before the leaf
@pytest.mark.parametrize("y1", [0.24, 0.12])                          # sent 70 .. 260 mm on
def test_pushed_the_asked_way_only(F, y0, y1):
    q = with_hand_at(F, "left", (0.40, y0, 1.00))
    assert go(F, q, "left", (0.40, y1, 1.00), asks=[("r", {"door"}, 1)])[0] is None                    # a door step: the leaf is pushed
    assert go(F, q, "left", (0.40, y1, 1.00), asks=[("r", {"door"}, 0)])[0] is None
    assert go(F, q, "left", (0.40, y1, 1.00))[0] is None                                               # nobody says what the step asks: as before
    for a in ([("r", {"door"}, -1)], [("r", {"lid"}, 1)], [("other", {"door"}, 1)], []):               # the other way, another part, another instrument, no such step
        w = go(F, q, "left", (0.40, y1, 1.00), asks=a)[0]
        assert w is not None and "door" in w.info["in_the_way"]


def test_what_the_body_is_told():
    assert AR.asked(NS()) is None and AR.asked(NS(asked=list)) == []
    said = []
    assert AR.asked(NS(asked=lambda: 1 / 0, log=said.append)) is None and "ZeroDivisionError" in said[0]


def step(cls, **k):
    return NS(step=dict(verb_class=cls, instrument="oven", **k), inner=NS(attach_gestures=lambda: NS(runner=NS(_art=lambda i: NS(cfg=NS(prim_path="/World/envs/env_0/Art_oven"))))))


def test_which_steps_ask_for_what(monkeypatch):
    assert ASK.parts(step("pick")) == [] and ASK.parts(step("pour")) == [] and ASK.parts(step("valve")) is None
    assert ASK.parts(step("press", gesture={"key": "key_door_left"})) == [("Art_oven", {"key_door_left", "key_door_left_link"}, 0)]
    from rua.skills import _reward as RW
    from rua.skills.door import facts as DF
    monkeypatch.setattr(RW, "part_links", lambda inner, ctx, iid, j: ("Art_oven", ("door", "door_handle")))
    monkeypatch.setattr(RW, "_lookups", lambda s: None)
    for v, goal, v0, want in ((0.1, 1.5, 0.0, 1), (1.5, 0.0, 1.5, -1), (1.505, 1.5, 0.0, 1), (-0.001, 0.0, 1.5, -1), (0.5, 1.5, 1.5, 1)):       # (there already: the way it was asked at the start)
        monkeypatch.setattr(DF, "moving", lambda s, v=v, g=goal: (None, "oven", "door", v, g))
        s = step("door", gesture={"joint": "door_joint"})
        s.ctx = {"door_v0": v0}
        assert ASK.parts(s) == [("Art_oven", {"door", "door_handle"}, want)]
    s.door_latch = NS(state="latched", row={"button": "door_button_joint"})
    assert ASK.parts(s)[1] == ("Art_oven", {"door_button"}, 0)
    s.door_latch.state = "free"
    assert len(ASK.parts(s)) == 1
