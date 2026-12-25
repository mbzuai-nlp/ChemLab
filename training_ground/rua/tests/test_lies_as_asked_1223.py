"""(PLGA k 98; HOST2_LIES_AS_ASKED): a syringe let go in the mixer's port lies because the place asks it to; it was called "fell over", the step's turns were cut and the
signal read "fallen", while the judge said OK."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.host2 import step_session as SS
from rua.skills import _reward as RW
from rua.tests.test_rl_reward_1222 import MISS, bottle, boxes, claw, run  # noqa: F401 - boxes is a fixture used by all

ENV = "HOST2_LIES_AS_ASKED"
SIDE, UP = [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)], [0.0, 0.0, 0.0, 1.0]
TO = {"at": [0.5, 0.0, 0.9]}


def scene(tilt, rot, by=(0.0, 0.0, 0.0)):
    b = bottle(tilt=tilt, by=by)
    b.scene.target = lambda loc, cid: NS(kind="instrument", rest_w=tuple(loc["at"]), item_rot_w=rot, grasp=None, key="mixer:syringe_1")
    b.scene.containers = {"bottle": "bottle"}
    return b


def events(b, to=TO):
    s = NS(inner=b, reward_seen={}, reward_mem={"own_state0": "held"}, ctx={"container": "bottle", "plan": {"to": to}})
    b.env.scene = {"bottle": 1}
    return RW.events_of(s, {"container": "bottle"})


@pytest.mark.parametrize("on, tilt, rot, by, fell", [("0", 90.0, SIDE, (0, 0, 0), True), ("1", 90.0, SIDE, (0, 0, 0), False), ("1", 90.0, SIDE, (0, 0, 0.02), False),
                                                     ("1", 90.0, SIDE, (0, 0.2, 0), True),        # it lies the asked way, but beside its place
                                                     ("1", 90.0, UP, (0, 0, 0), True), ("1", 90.0, None, (0, 0, 0), True),          # a place where it stands
                                                     ("1", -90.0, SIDE, (0, 0, 0), True)])        # it lies the wrong way round
def test_what_is_called_fallen(monkeypatch, on, tilt, rot, by, fell):
    monkeypatch.setenv(ENV, on)
    ev = events(scene(tilt, rot, by))
    assert [e["kind"] for e in ev] == (["knocked_over"] if fell else [])
    assert bool(SS.lost_what("place", {"events": ev, "stage": "fallen" if fell else "release", "now": {}})) == fell


def test_the_signal_of_a_thing_let_go_where_it_lies_as_asked(monkeypatch):
    phi = lambda b: run("place", b, [claw([0.3, 0.0, 1.0])], MISS, {}, container="bottle", plan={"to": TO})          # noqa: E731
    monkeypatch.setenv(ENV, "0")
    assert phi(scene(90.0, SIDE))["stage"] == "fallen"
    monkeypatch.setenv(ENV, "1")
    o = phi(scene(90.0, SIDE))
    assert o["stage"] == "release" and o["phi"] == pytest.approx(0.9)
    assert phi(scene(90.0, UP))["stage"] == "fallen" and phi(scene(0.0, None))["stage"] == "release"


def test_without_a_place_nothing_is_asked(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert events(scene(90.0, SIDE), to=None)[0]["kind"] == "knocked_over"
