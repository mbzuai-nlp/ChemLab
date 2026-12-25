"""HOST2_LIGHT_BODY_WHEN=1: the many solver passes of the 2 mL vials stand only in a step that has to do with one of them (cause counted by an earlier check: a 20 mL cap slid out of the fingers in 6 of 7 plays)."""
import types

import pytest

from rua.host2 import light_bodies as LB


class Attr:
    def __init__(self, v): self.v, self.n = v, 0
    def Get(self): return self.v
    def Set(self, v): self.v, self.n = v, self.n + 1


class Prim:
    def __init__(self): self.at = Attr(16)
    def GetAttribute(self, _name): return self.at


@pytest.fixture
def room(monkeypatch):
    monkeypatch.setenv("HOST2_LIGHT_BODY", "64")
    monkeypatch.setenv("HOST2_LIGHT_BODY_WHEN", "1")
    prims, order, held = {"obj_vial": Prim(), "obj_vial_cap": Prim()}, [], set()
    env = object()
    inner = types.SimpleNamespace(env=env, scene=types.SimpleNamespace(containers={"vial_2ml_1": "obj_vial", "hs_vial_20ml_1": "obj_big"}),
                                  pose=lambda n: ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), held=lambda n: False)

    def bodies(_inner, _e, names):
        names.update(prims)
        out = [(p, n, 16) for n, p in prims.items()]
        for p in prims.values():
            p.at.Set(64)
        return {"bodies": 2, "shapes": 0, "prims": out}
    monkeypatch.setattr(LB, "_bodies", bodies)
    monkeypatch.setattr(LB, "_write_pose", lambda p, x, q: order.append((p, p.at.v)))
    LB._DONE.clear()
    monkeypatch.setattr(LB, "_WANT", [True])
    from rua.host2.labtask import assist as AS
    monkeypatch.setattr(AS, "hands_hold", lambda _port: sorted(held))
    yield types.SimpleNamespace(inner=inner, port=types.SimpleNamespace(_inner=lambda: inner, Q=types.SimpleNamespace(submit=lambda job, timeout=None: job())), prims=prims, order=order, held=held)
    LB._DONE.clear()


def _n(room):
    return {p.at.v for p in room.prims.values()}


def test_before_any_step_is_told_as_before(room):
    LB.follow(room.inner)
    assert _n(room) == {64} and not room.order


def test_a_step_with_the_big_vial_has_the_builds_number_and_the_small_one_gets_its_own_back(room):
    assert LB.before_verb(room.port, {"item": "hs_vial_20ml_1", "args": ["hs_vial_20ml_1", "hs_vial_20ml_1_cap"]}) is False
    LB.follow(room.inner)
    assert _n(room) == {16} and len(room.order) == 2 and all(was == 64 for _p, was in room.order)      # the pose is written before the number
    n = [p.at.n for p in room.prims.values()]
    LB.follow(room.inner)
    assert n == [p.at.n for p in room.prims.values()]                                                    # and only once
    for spec in ({"item": "vial_2ml_1"}, {"args": ["vial_2ml_1_cap", "x"]}, {"plan": {"into": ["vial_2ml_1:mouth"]}}, {"target": "pad:P1 vial_2ml_1"}):
        assert LB.before_verb(room.port, spec) is True, spec
    LB.follow(room.inner)
    assert _n(room) == {64}


def test_one_that_a_hand_brings_along_counts(room):
    """a walk names only the place it goes to; between two verbs inner.held() says no for every thing"""
    walk = {"verb_class": "base", "args": ["pads_analysis"], "target": "pads_analysis", "held": None, "plan": {"to": "pads_analysis"}}
    assert LB.before_verb(room.port, walk) is False
    room.held.add("obj_vial")
    assert LB.before_verb(room.port, walk) is True


def test_a_name_that_only_begins_alike_is_another_vial(room):
    assert LB.before_verb(room.port, {"item": "vial_2ml_12"}) is False


def test_off_is_as_before(room, monkeypatch):
    monkeypatch.setenv("HOST2_LIGHT_BODY_WHEN", "0")
    assert LB.before_verb(room.port, {"item": "hs_vial_20ml_1"}) is None
    LB.follow(room.inner)
    assert _n(room) == {64} and not room.order


def test_a_room_that_cannot_be_read_keeps_the_passes(room):
    assert LB.before_verb(types.SimpleNamespace(_inner=lambda: 1 / 0), {"item": "hs_vial_20ml_1"}) is True


def test_value_2_only_a_vessel_that_is_taken_up(room, monkeypatch):
    """the pipette's tip jumped aside at the mouth of the resting vial while its 64 passes stood"""
    monkeypatch.setenv("HOST2_LIGHT_BODY_WHEN", "2")
    goes_to = {"verb_class": "pipette", "item": "hs_vial_20ml_1", "args": ["hs_vial_20ml_1", "vial_2ml_1"], "target": "vial_2ml_1", "plan": {"into": "vial_2ml_1"}}
    assert LB.before_verb(room.port, goes_to) is False
    LB.follow(room.inner)
    assert _n(room) == {16}
    assert LB.before_verb(room.port, dict(goes_to, item="vial_2ml_1", target="hs_vial_20ml_1")) is False       # drawn out of it: it stands
    assert LB.before_verb(room.port, {"verb_class": "pour", "item": "hs_vial_20ml_1", "target": "vial_2ml_1"}) is False
    for spec in ({"verb_class": "uncap", "item": "vial_2ml_1"}, {"verb_class": "recap", "item": "vial_2ml_1_cap"}, {"verb_class": "pick", "item": "vial_2ml_1"}):
        assert LB.before_verb(room.port, spec) is True, spec
    room.held.add("obj_vial")
    assert LB.before_verb(room.port, goes_to) is False                                                          # one hand took it up at 16: it keeps them (see the last test)
    room.held.clear()
    assert LB.before_verb(room.port, {"args": ["vial_2ml_1"], "plan": {"specs": []}}) is True                  # a helper's call: as 1


@pytest.mark.parametrize("value", ["1", "2"])
def test_the_number_never_changes_on_a_vessel_in_a_hand(room, monkeypatch, value):
    """a pipetting leaves the vials at 16; a hand takes one up in it; the next step begins with it in the hand"""
    monkeypatch.setenv("HOST2_LIGHT_BODY_WHEN", value)
    assert LB.before_verb(room.port, {"verb_class": "pipette", "item": "hs_vial_20ml_1", "args": ["hs_vial_20ml_1"]}) is False
    LB.follow(room.inner)
    room.held.add("obj_vial")
    for spec in ({"verb_class": "recap", "item": "vial_2ml_1"}, {"args": ["vial_2ml_1"], "plan": {"specs": []}}):
        assert LB.before_verb(room.port, spec) is False
        LB.follow(room.inner)
        assert _n(room) == {16}
    room.held.clear()
    assert LB.before_verb(room.port, {"verb_class": "recap", "item": "vial_2ml_1"}) is True                    # it stands again: with the passes
    LB.follow(room.inner)
    room.held.add("obj_vial")
    assert LB.before_verb(room.port, {"verb_class": "pipette", "item": "hs_vial_20ml_1"}) is True               # taken up with them: it keeps them
