"""HOST2_START_HELD (rua/bodies/_twohand/heldroom.py): where a start looks for room, the thing in the hand needs room too.  Without a simulator: the second body's own model in a made-up room (as test_h2plus_nearstart_1223.py),
the first body's functions on the same kind of picture."""
import types

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
from rua.bodies._twohand import heldroom as HR  # noqa: E402
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_h2plus import around as AW, nearstart as N, startreach as SR  # noqa: E402
from rua.bodies.unitree_h2plus.session import R_REF, euler_H  # noqa: E402
from rua.host2.labtask import heldstart as HS  # noqa: E402
from rua.tests.test_around_h2_1222 import _Body, box  # noqa: E402

NS = types.SimpleNamespace
BOTTLE = "/L/bottle"


@pytest.fixture(params=["1", "0"])
def held(request, monkeypatch):
    """The second body with a 60 mm wide, 300 mm long bottle hanging from the right palm; a shelf stands where the bottle goes, not where the hand goes."""
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_START_HELD", request.param)
    s = _Body(None, None, "/R", objects={}, stations={}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None).start([box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2))])
    w = lambda x: s.RA @ np.array(x, float) + s.oA                                               # noqa: E731
    Rp, pp = AW.palm_w(s, "right")
    turn = Rp @ (s.RA @ euler_H(0.0, 0.0, 0.0) @ R_REF).T                                          # from how the palm is when the hand is level to how it is now: the bottle hangs down then
    mid = pp + turn @ np.array([0.0, 0.0, -0.20])                                                 # its middle 200 mm under the palm
    rows = [("/L/bottle/glass", 0, "Cube", {"a": 0.5, "axis": 2, "r": 0.0, "h": 0.0}, np.diag([0.06, 0.06, 0.30, 1.0])), box("/L/shelf", -1, (0.42, -0.20, 0.80), (0.30, 0.30, 0.10))]
    room = RS.RoomShapes.of_rows(rows, (BOTTLE,), [(turn, mid)], ())
    room.poses = lambda: (np.array([turn, np.eye(3)]), np.array([mid, np.zeros(3)]))
    s._finder = AW.AR.Finder(AW.body_of(s.M), lambda: room, name=lambda p: p.split("/")[-1], log=s.log)
    s.objects, s.gripped = {"bottle": (0, BOTTLE)}, {"left": None, "right": "bottle"}
    s.fitted = lambda n: ()
    return s, w, request.param == "1"


def test_the_bottle_in_the_hand_needs_room_too(held):
    s, w, on = held
    R = s.RA @ euler_H(0.0, 0.0, 0.0)
    over = w((0.45, -0.20, 1.10))                                                                 # the hand is 250 mm over the shelf; the bottle hangs 350 mm down from it
    assert N.fits(s, "right", R, over) == ""                                                      # not asked for: as before
    why = N.fits(s, "right", R, over, held=True)
    assert ("bottle" in why and "shelf" in why) if on else why == ""
    assert N.fits(s, "right", R, w((0.45, -0.20, 1.30)), held=True) == ""                          # high enough for both
    poses = [(R, w((0.45, -0.20, z))) for z in (1.30, 1.20, 1.10)]
    why, at = N.through(s, "right", poses[0], poses, held=True)
    assert ("bottle" in why and at < 3) if on else (why, at) == ("", 3)


def test_the_stand_search_sees_it(held):
    s, w, on = held
    root, R = ("here", s.root_R, s.root_p), s.RA @ euler_H(0.0, 0.0, 0.0)
    palm = SR.palm_of(s, "right")
    look = lambda z, **kw: SR.any_way(SR.Hand(s, "right", root, SR.fingers_now(s, "right"), of=(BOTTLE,), **kw), [palm(R, w((0.45, -0.20, z)))])            # noqa: E731
    assert look(1.12)[0] == [0]                                                                    # the thing left out, as before
    got, why = look(1.12, held=True)
    assert (got == [] and "bottle" in why and "shelf" in why) if on else got == [0]
    assert look(1.30, held=True)[0] == [0]


def test_an_empty_hand_and_a_cap_that_lies_beside(held):
    s, _w, on = held
    assert bool(HR.carried(s, "right", AW)) is on and HR.carried(s, "left", AW) == {}
    if on:
        s.objects["bottle_cap"] = (1, "/L/bottle_cap")
        far = NS(finder=AW.finder, palm_w=AW.palm_w, _cap_sits=lambda *_: False)
        sits = NS(finder=AW.finder, palm_w=AW.palm_w, _cap_sits=lambda *_: True)
        assert HR.carried(s, "right", far)["held"] == {"right": [BOTTLE]} and HR.carried(s, "right", sits)["held"] == {"right": [BOTTLE, "/L/bottle_cap"]}
        first = NS(gripped=lambda side: "b" if side == "left" else None, objects={"b": "/L/b"}, fitted=lambda n: ())                                    # the first body: a function, and prims alone
        assert HR.carried(first, "left", NS(finder=lambda _s: NS(), _world=lambda *_: "palm", _cap_sits=None)) == {"held": {"left": ["/L/b"]}, "palm_w": {"left": "palm"}}


def test_a_thing_may_stand_where_it_stands():
    """The held thing on the bench or in its slot: no gap is asked round it, only what it is inside of counts."""
    sc = NS(is_held=np.array([False, True]), half=np.array([[0.03]]), gate=np.array([[0.006]]))
    D = np.array([[0.02, 0.06], [-0.001, -0.02]])
    got = HR.only_inside(sc, D)
    assert np.allclose(got[0], D[0]) and got[1, 0] == 0.06 and np.isclose(got[1, 1], -0.015)
    assert HR.as_move(NS(is_held=np.array([False, False])), D) is D


def test_the_turns_of_a_pipette_ask_it_over_the_opening_only():
    asked = []
    body = NS(fits=lambda bs, s, R, p, **kw: asked.append((round(float(p[2]), 3), kw.get("held", False))) or "")
    go = HS.Go.__new__(HS.Go)
    go.bs, go.body, go.along = NS(), body, {}
    turn = lambda: next(go.turns("right", (np.eye(3), np.zeros(3)), (np.zeros(3), (0.0, 0.0, 1.0)), np.array([0.0, 0.0, 0.2]), then=np.array([0.0, 0.0, 0.1])))            # noqa: E731
    turn()
    assert asked == [(0.1, False), (0.2, False)]
    asked.clear()
    go.along = {"held": True}
    turn()
    assert asked == [(0.1, False), (0.2, True)]                                                    # in the liquid it is inside the vessel by design


def test_the_start_script_has_it_off():
    from pathlib import Path
    assert "HOST2_START_HELD=${HOST2_START_HELD:-0}" in __import__("rua.rl_lab.fleet", fromlist=["x"]).start_script()


# ---- the first body (G1-D with Dex3 hands): its own check and its own search, its real model, no session
def _g1(monkeypatch, value):
    from rua.bodies.unitree_g1d_dex3 import around as GA, nearstart as GN, spec as GS
    from rua.tests import test_around_1222 as T

    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_START_HELD", value)
    q = T.with_hand_at(T.finder([T.box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2))]), "right", (0.45, -0.20, 1.25))
    F = T.finder([T.box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2))])
    link = F.b["palms"]["right"][0]
    P, _ = T.K.fk(q)
    Rp, pp = np.asarray(P[link][0], float), np.asarray(P[link][1], float)
    m = np.diag([0.06, 0.06, 0.30, 1.0])
    room = RS.RoomShapes.of_rows([("/L/bottle/glass", 0, "Cube", {"a": 0.5, "axis": 2, "r": 0.0, "h": 0.0}, m), T.box("/L/shelf", -1, (0.42, -0.20, 0.72), (0.40, 0.40, 0.10))], (BOTTLE,), [(np.eye(3), pp - (0, 0, 0.20))], ())
    room.poses = lambda: (np.array([np.eye(3)] * 2), np.array([pp - (0, 0, 0.20), np.zeros(3)]))
    F = T.AR.Finder(F.b, lambda: room, name=lambda p: p.split("/")[-1])
    monkeypatch.setattr(GA, "finder", lambda _s: F)
    monkeypatch.setattr(GA, "_world", lambda _s, _side: (Rp, pp))
    s = NS(torso=list(F.b["torso"]), arm={x: list(F.b["arms"][x]) for x in ("left", "right")}, root_R=np.eye(3), root_p=np.zeros(3), qdict=lambda *_: dict(q),
           gripped=lambda side: "bottle" if side == "right" else None, objects={"bottle": BOTTLE}, fitted=lambda n: ())
    return s, F, q, GN, T


@pytest.mark.parametrize("value", ["1", "0"])
def test_the_first_body_too(monkeypatch, value):
    s, F, q, GN, T = _g1(monkeypatch, value)
    low = T.with_hand_at(F, "right", (0.45, -0.20, 1.05))                                         # 200 mm further down the bottle stands in the shelf, the hand does not
    assert GN._clear_at(s, "right", q, held=True) == "" and GN._clear_at(s, "right", low) == ""
    why = GN._clear_at(s, "right", low, held=True)
    assert ("bottle" in why and "shelf" in why) if value == "1" else why == ""
    joints = s.torso + s.arm["right"]
    from rua.bodies.unitree_g1d_dex3 import around as GA
    X = np.array([[q[n] for n in joints], [low[n] for n in joints]])
    old = GN._Look(s, F, joints, dict(q), (s.root_R, s.root_p), (BOTTLE,)).gaps(X)[1]
    new = GN._Look(s, F, joints, dict(q), (s.root_R, s.root_p), (BOTTLE,), HR.carried(s, "right", GA)).gaps(X)
    assert old.min() > 0.0 and new[1][0] > 0.0 and (new[1][1] < -0.01) == (value == "1")


def _shape(long, fat, body, wide):
    """What heldpour's vessel knows of its own size and of the receiver's (metres), without a room."""
    from rua.host2.labtask import heldpour as HP
    C = next(c for c in vars(HP).values() if isinstance(c, type) and "ways" in vars(c))
    h = object.__new__(C)
    h.long, h.fat, h.body, h.wide = long, fat, body, wide
    return h


def test_the_last_way_of_a_pour_comes_down_already_leaned(monkeypatch):
    """The 500 mL bottle over a tube on the balance's pan: no room between the walls up to 60 deg, room from 70 deg on 185 mm over the rim (24 of 24 headings)."""
    acid = _shape(0.180, 0.042, 0.015, 0.015)
    monkeypatch.setenv("HOST2_START_HELD", "0")
    before = acid.ways(88.0)
    assert before and all(t <= 60 for t, _a, _c in before)
    monkeypatch.setenv("HOST2_START_HELD", "1")
    assert acid.ways(88.0)[-1] == (75.0, 0.185, False) and [w for w in acid.ways(88.0) if w in before] == before      # asked last; the ways of before in the order of before
    assert acid.ways(90.0)[-1] == (75.0, 0.185, False)                         # 12 deg short of the first drop, never less
    for runs in (40.0, 60.0, 73.0, 76.9):                                      # runs early (a full bottle): no steeper way than before
        monkeypatch.setenv("HOST2_START_HELD", "0")
        b = acid.ways(runs)
        monkeypatch.setenv("HOST2_START_HELD", "1")
        assert [w for w in acid.ways(runs) if w[1] == 0.185] == [w for w in b if w[1] == 0.185]


def test_a_lower_start_leaned_further_is_asked_before_the_highest(monkeypatch):
    """12-23 21:03: a full litre begun at 30 deg, 186 mm over the rim, slipped 6 deg in the fingers, its lip came to 202 mm: POURED_FROM_TOO_HIGH (48.4 of 50 mL were in)."""
    litre, cuvette = _shape(0.225, 0.0505, 0.028, 0.017), _shape(0.045, 0.0062, 0.028, 0.017)
    monkeypatch.setenv("HOST2_START_HELD", "0")
    assert litre.ways(72.55) == [(40.0, 0.150, False), (30.0, 0.185, False)]
    small = cuvette.ways(40.0)
    monkeypatch.setenv("HOST2_START_HELD", "1")
    assert litre.ways(72.55) == [(40.0, 0.150, False), (60.0, 0.150, False), (30.0, 0.185, False)]
    assert cuvette.ways(40.0) == small                                                        # level over the mouth: nothing high, nothing changes
    for h, runs in ((litre, 72.55), (_shape(0.180, 0.042, 0.015, 0.015), 88.0), (_shape(0.119, 0.0085, 0.0505, 0.017), 85.0)):
        for t, a, centre in h.ways(runs):
            assert centre or h.clear(t, a) and t <= runs - 12.0
