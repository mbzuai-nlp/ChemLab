"""HOST2_TONGS_ALONG: held tongs with a vessel in their closed jaws: the vessel moves with them wherever the held things are set (rua/host2/room/carry.py movers), and every look
for a way takes it along (bodies/unitree_g1d_dex3/around.py jaws)."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import scene as SC
from rua.host2.room import carry as CY

TG, CR = "tool_tongs_mf_analysis", "crucible_2"


@pytest.fixture
def room(monkeypatch):
    objs = {n: object() for n in (TG, CR, "crucible_1", "bottle_1", "tool_tongs_other")}
    inner = NS(tongs_hold={CR: {"tongs": TG}})
    monkeypatch.setitem(SC.STATE, "inner", inner)
    monkeypatch.setattr(SC, "semantics_of", lambda env, kind: [])
    return NS(scene=NS(rigid_objects=objs)), inner, objs


def test_off_as_before(room, monkeypatch):
    env, _inner, objs = room
    for v in (None, "0"):
        monkeypatch.delenv("HOST2_TONGS_ALONG", raising=False) if v is None else monkeypatch.setenv("HOST2_TONGS_ALONG", v)
        assert CY.movers(env, [TG]) == {TG: objs[TG]}


def test_the_vessel_in_the_jaws_goes_along(room, monkeypatch):
    env, _inner, objs = room
    monkeypatch.setenv("HOST2_TONGS_ALONG", "1")
    assert CY.movers(env, [TG]) == {TG: objs[TG], CR: objs[CR]}
    assert CY.movers(env, [CR, TG]) == {TG: objs[TG], CR: objs[CR]}


@pytest.mark.parametrize("held, hold", [([TG], {}), ([TG], None), (["bottle_1"], {CR: {"tongs": TG}}), (["tool_tongs_other"], {CR: {"tongs": TG}}), ([], {CR: {"tongs": TG}})])
def test_nothing_else_goes_along(room, monkeypatch, held, hold):
    env, inner, objs = room
    monkeypatch.setenv("HOST2_TONGS_ALONG", "1")
    inner.tongs_hold = hold
    assert CY.movers(env, held) == {n: objs[n] for n in held}


def test_no_scene_no_fault(room, monkeypatch):
    env, _inner, objs = room
    monkeypatch.setenv("HOST2_TONGS_ALONG", "1")
    monkeypatch.setitem(SC.STATE, "inner", None)
    assert CY.movers(env, [TG]) == {TG: objs[TG]}


def test_a_vessel_that_is_no_body_of_the_scene_is_driven(room, monkeypatch):
    env, inner, _objs = room
    monkeypatch.setenv("HOST2_TONGS_ALONG", "1")
    inner.tongs_hold = {"nobody": {"tongs": TG}}
    assert CY.movers(env, [TG]) is None



@pytest.mark.parametrize("v, want", [("1", [CR]), ("0", []), (None, [])])
def test_every_look_for_a_way_takes_the_vessel_along(room, monkeypatch, v, want):
    from rua.bodies.unitree_g1d_dex3 import around as AW, turn_room as TR

    monkeypatch.delenv("HOST2_TONGS_ALONG", raising=False) if v is None else monkeypatch.setenv("HOST2_TONGS_ALONG", v)
    assert AW.jaws(TG) == want and AW.jaws("bottle_1") == []
    ses = NS(gripped=lambda s: TG if s == "right" else None, fitted=lambda h: (), objects={TG: "/tongs", CR: "/crucible"})
    assert TR._hold(ses) == {"right": ["/tongs"] + ["/crucible"] * len(want)}


def test_the_three_looks_ask_the_same():
    """moves (around.look), the step straight back (comein.sweep) and a turn's room (turn_room._hold): each lists what a hand holds itself."""
    import inspect

    from rua.bodies.unitree_g1d_dex3 import around as AW, comein as CI, turn_room as TR

    for f in (AW.look, CI.sweep, TR._hold):
        assert "jaws(h)" in inspect.getsource(f)
