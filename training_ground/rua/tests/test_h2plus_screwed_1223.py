"""12-23: the H2 Plus's hold rule for a flask with its reflux tube screwed on (HOST2_GLASS_SCREWED, a rule for the G1-D: test_glass_screwed_1223.py).  Offline."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_h2plus import session as SM
from rua.bodies.unitree_h2plus import spec as S

GROUPS = ("palm", "forearm") + S.FINGERS
CAP = {("left", "thumb", "tube"): (0, 9.0, 0), ("left", "index", "tube"): (0, -9.0, 0)}                      # thumb and index on the connecting cap, nothing on the flask


def _session(names, on, support):
    """on: force of the object on the finger; support: what else presses on the object."""
    s = object.__new__(SM.Session)
    s.onames, links = list(names), [(sd, g) for sd in ("left", "right") for g in GROUPS]
    s.cl = {lk: [k] for k, lk in enumerate(links)}
    s.mat = np.zeros((len(links), len(names), 3))
    for (sd, g, o), f in on.items():
        s.mat[s.cl[(sd, g)][0], names.index(o)] = f
    s.net = s.mat.sum(1)
    s.onet = np.array([np.asarray(support.get(o, (0, 0, 0)), float) - s.mat[:, k].sum(0) for k, o in enumerate(names)])
    s.grip_keep, s.finger_cmd = {"left": None, "right": None}, {"left": False, "right": False}
    s.hand = {sd: {"shape": "pinch"} for sd in ("left", "right")}
    s.objects = {o: (None, f"/R/{o}") for o in names}
    s.gripped = {sd: s._gripped(sd) for sd in ("left", "right")}
    s.feet = ()
    return s


@pytest.fixture
def on(monkeypatch):
    st = types.SimpleNamespace(seat=set())
    monkeypatch.setattr(SM.Session, "fitted", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    monkeypatch.setattr(SM.Session, "screwed", staticmethod(lambda n: ("tube",) if n == "flask" else ()))
    monkeypatch.setattr(SM.Session, "seated", staticmethod(lambda n: n in st.seat))
    return st


def test_a_flask_that_hangs_on_the_tube_is_carried_with_it(on):
    s = _session(["flask", "tube"], CAP, {})
    assert s.gripped["left"] == "flask" and s._holding("left") == "flask"
    assert np.allclose(s._ext_force("left"), 0.0) and s._grip_load("left") < 1e-9 and s._grip_load("right") == 0.0
    s.wc = types.SimpleNamespace(pairs=lambda: [{"other": "/R/tube", "link": "left_index_DP"}, {"other": "/R/bench", "link": "left_index_DP", "normal_z": 0.0, "at": None}])
    assert [e["other"] for e in s._world_pairs()] == ["/R/bench"]                # the tube on the held flask is not the world


def test_the_tubes_weight_on_its_flask_is_nothing_from_outside(on):
    # the two press on each other with the tube's weight (measured in lab 1, 12-23: 0.5 N, more than the 0.3 N of a thing that stands on something)
    on_neck = {("left", "thumb", "flask"): (0, 20.0, 0), ("left", "index", "flask"): (0, -20.0, 0)}
    s = _session(["flask", "tube"], on_neck, {"flask": (0, 0, -0.5), "tube": (0, 0, 0.5)})
    assert s.gripped["left"] == "flask" and s._holding("left") == "flask" and np.allclose(s._ext_force("left"), 0.0)
    assert _session(["flask", "tube"], CAP, {"flask": (0, 0, 0.5), "tube": (0, 0, -0.5)}).gripped["left"] == "flask"        # hanging on the tube's cap: the same


def test_what_the_tube_meets_is_felt_and_ends_the_hold(on):
    s = _session(["flask", "tube"], CAP, {"tube": (0, 0, 5.0)})
    assert s.gripped["left"] == "flask" and s._holding("left") is None and np.allclose(s._ext_force("left"), (0, 0, 5.0))


def test_the_tube_comes_off_a_flask_that_stands_or_that_the_other_hand_holds(on):
    on.seat = {"flask"}
    assert _session(["flask", "tube"], CAP, {}).gripped["left"] == "tube"
    on.seat = set()
    assert _session(["flask", "tube"], CAP, {"flask": (0, 0, 0.9)}).gripped["left"] == "tube"
    s = _session(["flask", "tube"], {**CAP, ("right", "thumb", "flask"): (0, 5.0, 0), ("right", "index", "flask"): (0, -5.0, 0)}, {})
    assert s.gripped == {"left": "tube", "right": "flask"}
    on.seat = {"flask"}
    assert _session(["flask", "tube"], {**CAP, ("left", "middle", "flask"): (0, -2.0, 0)}, {}).gripped["left"] == "flask"        # a finger on the flask too: the hand has both


def test_without_the_switch_nothing_changes():
    assert SM.Session.fitted("flask") == SM.Session.screwed("flask") == () and SM.Session.seated("flask") is False
    s = _session(["flask", "tube"], CAP, {})
    assert s.gripped["left"] == "tube" and s._holding("left") == "tube" and s._on_vessel("left", "tube") == (None, False)


def test_the_module_finds_this_body(monkeypatch):
    from rua.host2.room import fitted as FI
    assert "fitted" in SM.Session.__dict__ and "screwed" in SM.Session.__dict__ and FI is not None
