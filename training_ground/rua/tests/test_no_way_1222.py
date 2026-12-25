"""A placed walk for which the room has no way (rua/host2/room/route.py, HOST2_NO_WAY)."""
from rua.host2.room import nav as N  # noqa: F401
from rua.host2.room import route as RT
from rua.tests.test_host2_room_1220 import _fake_act, occ, room  # noqa: F401 - fixtures
from rua.tests.test_walk_place_1221 import PlaceBody, _env, _sems, _setup

WIDE = (-0.3, 0.47, -0.29, 0.61)


class NoWay:
    """the room's map, with no way for anything wider than `most`"""
    def __init__(self, occ, most):
        self._o, self._m = occ, most

    def __getattr__(self, n):
        return getattr(self._o, n)

    def path(self, a, b, r, *x, **k):
        return self._o.path(a, b, r, *x, **k) if r <= self._m else {"ok": False, "why": "no path", "points": []}

    def path_outline(self, a, b, fp, *x, **k):
        return {"ok": False, "points": []}


def _go(monkeypatch, room, occ, on, own_box, most=0.5):
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    monkeypatch.setenv("HOST2_NO_WAY", on)
    _sems(monkeypatch, [], [])
    monkeypatch.setattr(RT, "measure_radius", lambda ad, ses, own=False: {"box_body_m": list(own_box), "farthest_link": "left_elbow_link", "carried": ["pipette"]})
    ad = PlaceBody()
    tab, ses = _setup(room, occ, ad)
    ses._outcome = lambda c, s, n, reason=None, message="", **k: {"control": c, "status": s, "steps": n, "reason": reason, "message": message, **k}
    ses.observe = lambda: {}
    act = _fake_act()
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.2, "v_m": 0.1}, occ=NoWay(occ, most), radius=0.64, table=tab,
                to_room=lambda xy: xy, act=act, footprint=WIDE, env=_env({}))
    return ad, ses, r["outcome"]


def test_measured_closer_the_way_is_there(room, occ, monkeypatch):  # noqa: F811
    ad, ses, o = _go(monkeypatch, room, occ, "1", (-0.26, 0.29, -0.27, 0.30))
    assert o["status"] == "reached" and ad.placed == [RT.VIA + "place"] and o["route"]["own_boxes"] == "left_elbow_link"


def test_no_way_is_refused_before_anything_moves(room, occ, monkeypatch):  # noqa: F811
    ad, ses, o = _go(monkeypatch, room, occ, "1", (-0.26, 0.29, -0.27, 0.70))
    assert o["status"] == "refused" and o["reason"] == "NO_WAY" and ad.placed == [] and ses.calls == [] and ad.followed == []
    assert "0.70 m to the left" in o["message"] and "left_elbow" in o["message"] and "pipette" in o["message"]


def test_off_it_is_as_before(room, occ, monkeypatch):  # noqa: F811
    ad, ses, o = _go(monkeypatch, room, occ, "0", (-0.26, 0.29, -0.27, 0.70))
    assert o["route"].get("direct") is True and ad.placed == []
