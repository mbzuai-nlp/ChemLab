"""HOST2_FAR_U=2 (rua/skills/_far_u.py): where the room's floor map has the named place taken, the line names the nearest place on it that is free."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.host2 import scene as SC
from rua.host2.room import nav as N, place as RP, tables as T
from rua.skills import _far_u as FU
from rua.tests import needs

pytest.importorskip("numpy")


class Body:
    """The walking outline of a robot, as the scene asks it."""
    v_default, front_x, name = 0.06, 0.28, "a body"
    spec = NS(base_v_range_m=(0.0, 0.8))

    def footprint_m(self, ses):
        return (-0.31, 0.31, -0.31, 0.31)

    def frame_from_front(self, ox, oy, u, v, yaw=0.0, direction=(0.0, -1.0)):
        return ox + u * direction[0] - (v + self.front_x) * math.cos(yaw), oy + u * direction[1] - (v + self.front_x) * math.sin(yaw)


@pytest.fixture
def lab1(monkeypatch):
    needs.lab()
    room = T.load("lab1")
    occ = N.Occupancy(room)
    monkeypatch.setattr(SC, "room_nav", lambda: (room, occ))
    monkeypatch.setattr(SC, "env_origin", lambda inner: [0.0, 0.0, 0.0])
    monkeypatch.setattr(RP, "ROOM_OFFSET", (0.0, 0.0))
    monkeypatch.setitem(SC.STATE, "adapter", Body())
    monkeypatch.setitem(SC.STATE, "inner", None)
    return N.stations_for_body(room, occ, Body(), 0.34, footprint=Body().footprint_m(None))


def _ahead(st, u, away=0.6):
    """A point `away` m in front of the station's line, straight ahead of a robot at u."""
    (x, y), v, f = st["origin_xy"], st["direction_xy"], st["facing_yaw"]
    return x + u * v[0] + away * math.cos(f), y + u * v[1] + away * math.sin(f), 1.1


def _say(st, u):
    return FU.words(FU.add(NS(bs=NS(stations={"s": st})), {"m": 3.8, "at": "s"}, _ahead(st, u)))


def test_the_stool_at_the_chromatograph(lab1, monkeypatch):
    st = lab1["ws_gc"]
    monkeypatch.setenv("HOST2_FAR_U", "1")
    assert _say(st, -0.19) == " (straight ahead of the robot there at u_m -0.19)"
    monkeypatch.setenv("HOST2_FAR_U", "2")
    assert _say(st, -0.19) == (" (straight ahead of the robot there at u_m -0.19; the room's floor map has that place taken, the nearest free one on the line is u_m 0)")
    assert _say(st, 0.3) == " (straight ahead of the robot there at u_m 0.3)"                    # free: the words of value 1


def test_a_line_that_is_free_reads_as_before(lab1, monkeypatch):
    for u in (-0.4, 0.0, 0.28):
        monkeypatch.setenv("HOST2_FAR_U", "1")
        old = _say(lab1["pads_analysis"], u)
        monkeypatch.setenv("HOST2_FAR_U", "2")
        assert _say(lab1["pads_analysis"], u) == old != ""


def test_nothing_is_said_where_it_cannot_be_asked(lab1, monkeypatch):
    monkeypatch.setenv("HOST2_FAR_U", "2")
    st = lab1["ws_gc"]
    monkeypatch.setattr(SC, "body_footprint", lambda: None)
    assert _say(st, -0.19) == " (straight ahead of the robot there at u_m -0.19)"
    monkeypatch.setattr(SC, "body_footprint", lambda: 1 / 0)
    assert _say(st, -0.19) == " (straight ahead of the robot there at u_m -0.19)"
    bare = NS(bs=NS(stations={"s": {k: st[k] for k in ("origin_xy", "direction_xy")}}))
    assert FU.words(FU.add(bare, {"m": 3.8, "at": "s"}, _ahead(st, -0.19))) == " (straight ahead of the robot there at u_m -0.19)"


def test_the_named_place_is_free_and_none_is_nearer(lab1, monkeypatch):
    monkeypatch.setenv("HOST2_FAR_U", "2")
    seen = 0
    for n, st in lab1.items():
        if st is None:
            continue
        ok = FU._floor(st)
        for u in (-0.6, -0.35, -0.19, 0.0, 0.22, 0.62):
            got = FU.free_near(st, u).get("free")
            if got is not None:
                seen += 1
                assert not ok(u) and ok(got) and not any(ok(round(i * 0.05, 2)) for i in range(-16, 17) if abs(i * 0.05 - u) < abs(got - u) - 1e-6)
            elif not ok(u):
                assert not any(ok(round(i * 0.05, 2)) for i in range(-16, 17))
    assert seen > 3
