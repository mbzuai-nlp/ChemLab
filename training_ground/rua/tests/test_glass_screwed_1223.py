"""HOST2_GLASS_SCREWED: the reflux tube is screwed on its flask (Radleys Mya 4 manual issue 16 p. 60-61): a hand that carries the flask by the
tube's cap carries both; the tube comes off a flask that stands or that the other hand holds.  Offline."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.host2.room import fitted as FI
from rua.tests.test_picks_1222 import _session

L, R = "left", "right"
CAP = {(1, "tube"): (0, 9.0, 0), (2, "tube"): (0, -9.0, 0)}                      # thumb and index on the connecting cap, nothing on the flask


@pytest.fixture
def on(monkeypatch):
    st = types.SimpleNamespace(seat=set())
    monkeypatch.setattr(SM.Session, "fitted", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    monkeypatch.setattr(SM.Session, "seated", staticmethod(lambda n: n in st.seat))
    monkeypatch.setattr(SM.Session, "screwed", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    return st


def test_a_flask_that_hangs_on_the_tube_is_carried_with_it(on, monkeypatch):
    s = _session(["flask", "tube"], CAP, {})
    assert s._gripped_now(L) == "flask" and s._holding_now(L) == "flask"         # the flask's seat is not told that a hand has taken the tube
    monkeypatch.setattr(SM.Session, "screwed", staticmethod(lambda n: ()))
    assert s._gripped_now(L) == "tube" and s._holding_now(L) == "tube"           # without the switch, or a funnel that only sits in its flask: as before


def test_the_tube_comes_off_a_flask_that_stands(on):
    on.seat = {"flask"}
    s = _session(["flask", "tube"], CAP, {})
    assert s._gripped_now(L) == "tube"
    on.seat = set()
    assert _session(["flask", "tube"], CAP, {"flask": (0, 0, 0.9)})._gripped_now(L) == "tube"        # it stands loose on something
    on.seat = {"flask"}
    s = _session(["flask", "tube"], {**CAP, (3, "flask"): (0, -2.0, 0)}, {})
    assert s._gripped_now(L) == "flask"                                          # a finger on the flask too: the hand has both


def test_a_loose_tube_is_a_thing_of_its_own(on, monkeypatch):
    for a in ("fitted", "screwed"):
        monkeypatch.setattr(SM.Session, a, staticmethod(lambda n: ()))
    s = _session(["flask", "tube"], CAP, {})
    assert s._gripped_now(L) == "tube" and s._holding_now(L) == "tube"


def test_the_module_reads_the_seats(monkeypatch):
    T = types.SimpleNamespace
    ring, top = T(object_names=["flask"], slot_names=["r"], attached=np.array([[0]])), T(object_names=["tube"], slot_names=["top"], attached=np.array([[0]]))
    sem = {"ring/SlotAttach": ring, "flask/SlotAttach": top, "flask/GraspAttach": T()}
    ex = T(env=T(semantic_manager=T(full_semantic_predicates=sem)), scene=T(containers={"f1": "flask", "t1": "tube"}), P=sem.get,
           _candidate_targets=lambda o: [T(kind="seat", scene_obj="flask", holder_seat="top", world_loc={"on": "flask"}, key="f1:top")],
           where=lambda o: (None, "elsewhere", {}), world=T(containers={"f1": T(type_id="flask"), "t1": T(type_id=FI.SCREWED[0])}))

    class Body:
        fitted, screwed, seated = staticmethod(lambda n: ()), staticmethod(lambda n: ()), staticmethod(lambda n: False)
    monkeypatch.setenv("HOST2_GLASS_SCREWED", "1")
    assert FI.install(ex, Body())["screwed"] is True and Body.seated("flask") and Body.seated("tube") and Body.screwed("flask") == ("tube",)
    ring.attached[0, 0] = -1
    assert not Body.seated("flask")
    a, b = FI.said(ex, "flask"), FI.said(ex, "tube")
    assert len(a) == len(b) == 1 and "t1 is screwed on f1" in a[0] and "t1 is screwed on f1" in b[0] and "comes off while f1 stands" in b[0]
    ex.world.containers["t1"].type_id = "labware.some_funnel"                    # a piece that only sits in the neck
    assert Body.screwed("flask") == () and Body.fitted("flask") == ("tube",) and FI.said(ex, "flask") == [] and FI.said(ex, "tube") == []
    ex.world.containers["t1"].type_id = FI.SCREWED[0]
    monkeypatch.setenv("HOST2_GLASS_SCREWED", "0")
    assert FI.said(ex, "flask") == [] and FI.install(ex, Body())["screwed"] is False


def test_touching_the_tube_of_the_held_flask_is_no_collision(on, monkeypatch):
    """the arm's contact rule and the ready posture asked "what does this hand touch besides what it holds" and got the held flask's own tube"""
    s = _session(["flask", "tube"], CAP, {})
    s.objects = {"flask": "/w/flask", "tube": "/w/tube"}
    monkeypatch.setattr(SM.Session, "carried", True)
    s.wc = types.SimpleNamespace(pairs=lambda: [{"link": "left_index", "other": o} for o in ("/w/flask", "/w/tube", "/w/tube_rack", "/w/bench")])
    left = lambda held: [e["other"] for e in s._world_pairs(held)]
    assert left(["flask"]) == ["/w/tube_rack", "/w/bench"] and left(["tube"]) == ["/w/flask", "/w/tube_rack", "/w/bench"]
    monkeypatch.setattr(SM.Session, "screwed", staticmethod(lambda n: ()))
    assert left(["flask"]) == ["/w/tube", "/w/tube_rack", "/w/bench"]            # without the switch: as before


@pytest.mark.parametrize("v, moved", [("1", []), ("0", ["tube"])])
def test_the_tube_that_came_up_with_its_flask_was_not_knocked_over(monkeypatch, v, moved):
    from rua.host2.labtask import assist as A
    from rua.host2.room import carry as CY

    monkeypatch.setenv("HOST2_GLASS_SCREWED", v)
    monkeypatch.delenv("HOST2_ARRIVE", raising=False)
    monkeypatch.setattr(A, "snapshot", lambda port: {})
    monkeypatch.setattr(A, "disturbed", lambda port, snap, held=(): [n for n in ("flask", "tube") if n not in held])
    monkeypatch.setattr(CY, "movers", lambda env, held: {"flask": 1, "tube": 2})
    ad = types.SimpleNamespace(ready_pose=lambda ses, carry, low, restore, said: {"moved": said(["flask"])})
    port = types.SimpleNamespace(SC=types.SimpleNamespace(STATE={"adapter": ad}), body=[None], _inner=lambda: types.SimpleNamespace(env=None))
    assert A.ready_pose(port)["moved"] == moved
