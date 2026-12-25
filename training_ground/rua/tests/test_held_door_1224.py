"""HOST2_HELD_DOOR_STAND: a door verb that begins with a thing in a hand begins where the same verb begins with empty hands."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as AS
from rua.host2.labtask import stand_clear as SCL


@pytest.fixture
def port(monkeypatch):
    ad = NS(name="b", v_default=0.06)
    inner = NS(env=NS(scene=NS(rigid_objects={"plate": 1})))
    p = NS(_inner=lambda: inner, body=[None, None, "xrd"], SC=NS(STATE={"adapter": ad}, stations=lambda i: {"xrd": {"facing_yaw": 0.0, "direction_xy": [0.0, -1.0]}}))
    monkeypatch.setattr(AS, "hands_hold", lambda q: ["plate"])
    monkeypatch.setattr(AS, "_Hold", lambda q: nullcontext())
    from rua.host2.labtask import stands, start_reach
    monkeypatch.setattr(stands, "begin", lambda *a: None)
    monkeypatch.setattr(start_reach, "begin", lambda *a: None)
    return p


def test_door_with_a_thing_in_the_hand(port, monkeypatch):
    got = []
    monkeypatch.setattr(SCL, "_door", lambda *a: got.append(a[1]["verb_class"]) or {"u_m": 0.1})
    monkeypatch.delenv("HOST2_HELD_DOOR_STAND", raising=False)
    assert SCL._before(port, {"verb_class": "door"}) == {} and not got                       # as before: it stays
    monkeypatch.setenv("HOST2_HELD_DOOR_STAND", "1")
    assert SCL._before(port, {"verb_class": "door"}) == {"u_m": 0.1} and got == ["door"]
    assert SCL._before(port, {"verb_class": "valve"}) == {} and got == ["door"]              # doors only


def test_the_thing_goes_with_the_body(port, monkeypatch):
    asked = []
    monkeypatch.setattr(SCL, "stand_at", lambda p, s, st, u, v, info: asked.append((round(u, 3), round(v, 3))) or dict(info, u_m=u, **({"why_not": "no floor"} if len(asked) < 2 else {})))
    monkeypatch.setattr(AS, "stand", lambda *a, **k: pytest.fail("the body was placed without the thing"))
    monkeypatch.setenv("HOST2_HELD_DOOR_STAND", "1")
    r = SCL._stand(port, "xrd", {"facing_yaw": 0.0, "direction_xy": [0.0, 1.0]}, 0.174, (0.25, 0.30, 0.35), {"met": "leaf"})
    assert asked == [(0.174, 0.31), (0.174, 0.36)] and "why_not" not in r and r["met"] == "leaf"


def test_empty_hands_as_before(port, monkeypatch):
    monkeypatch.setattr(AS, "hands_hold", lambda q: [])
    monkeypatch.setattr(AS, "stand", lambda *a, **k: {"ok": True, "back_m": 0.25})
    monkeypatch.setattr(AS, "ready_pose", lambda q: {})
    monkeypatch.setattr(SCL, "stand_at", lambda *a: pytest.fail("not for empty hands"))
    monkeypatch.setenv("HOST2_HELD_DOOR_STAND", "1")
    assert SCL._stand(port, "xrd", {"facing_yaw": 0.0, "direction_xy": [0.0, 1.0]}, 0.174, (0.25,), {})["back_m"] == 0.25


def test_what_comes_next_with_the_thing_begins_at_the_walks_place(port, monkeypatch):
    """0.25 m back and less than 0.10 m along the line: the place verb after it stood too far away."""
    asked, at = [], [(0.05, 0.25, 0.0)]
    monkeypatch.setattr(SCL, "stand_at", lambda p, s, st, u, v, info: asked.append((u, v)) or dict(info, u_m=u))
    monkeypatch.setattr(SCL, "_where", lambda *a: at[0])
    monkeypatch.setattr(SCL, "_HELD_AT", {})
    monkeypatch.setattr(SCL, "_BESIDE", {})
    monkeypatch.setenv("HOST2_HELD_DOOR_STAND", "1")
    st = port.SC.stations(None)["xrd"]
    assert SCL._before(port, {"verb_class": "place"}) == {} and not asked                    # a walk that stopped there itself: as before
    SCL._stand(port, "xrd", st, 0.05, (0.25,), {})
    assert SCL._before(port, {"verb_class": "place"})["was"] == [0.05, 0.25] and asked[-1] == (0.0, None)
    n = len(asked)
    assert SCL._before(port, {"verb_class": "place"}) == {} and len(asked) == n              # once
    SCL._stand(port, "xrd", st, 0.05, (0.25,), {})
    at[0] = (0.0, 0.40, 0.0)                                                                 # it has walked since
    assert SCL._before(port, {"verb_class": "place"}) == {} and len(asked) == n + 1
