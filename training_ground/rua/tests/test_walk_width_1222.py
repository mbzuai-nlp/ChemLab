"""A placed walk whose way is too narrow for the body as measured first is asked again with the body measured link by link (rua/host2/room/route.py own_outline;
the Parr task's vials in the right hand, 0.62 m to the side instead of 0.30: driven into the wall)."""
from rua.host2.room import nav as N
from rua.host2.room import route as RT
from rua.host2.room import setdown as SD
from rua.tests.test_host2_room_1220 import _fake_act, occ, room  # noqa: F401 - fixtures
from rua.tests.test_no_way_1222 import WIDE, NoWay
from rua.tests.test_walk_place_1221 import PlaceBody, _env, _sems, _setup


def go(monkeypatch, room, occ, own_box, most=0.5, footprint=WIDE, radius=0.64):  # noqa: F811
    monkeypatch.setenv("HOST2_WALK_PLACE", "1")
    monkeypatch.delenv("HOST2_NO_WAY", raising=False)
    _sems(monkeypatch, [], [])
    asked = []

    def measure(ad, ses, own=False):
        asked.append(own)
        if own_box is None:
            raise RuntimeError("no scene")
        return {"box_body_m": list(own_box), "farthest_link": "AGV_link", "carried": ["vial"]}
    monkeypatch.setattr(RT, "measure_radius", measure)
    ad = PlaceBody()
    tab, ses = _setup(room, occ, ad)
    ses._outcome = lambda c, s, n, reason=None, message="", **k: {"control": c, "status": s, "steps": n, "reason": reason, "message": message, **k}
    ses.observe = lambda: {}
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.2, "v_m": 0.1}, occ=NoWay(occ, most), radius=radius, table=tab,
                to_room=lambda xy: xy, act=_fake_act(), footprint=footprint, env=_env({}))
    return ad, r["outcome"]["route"], asked


def test_the_narrower_measure_finds_the_way(room, occ, monkeypatch):  # noqa: F811
    ad, rt, asked = go(monkeypatch, room, occ, (-0.26, 0.29, -0.27, 0.30))
    assert ad.placed == [RT.VIA + "place"] and ad.followed == [] and asked == [True]
    assert rt["placed"] and rt["own_boxes"] == "AGV_link" and rt["radius_m"] <= 0.34 and rt["footprint_m"][3] < 0.31


def test_a_way_that_is_there_is_not_measured_again(room, occ, monkeypatch):  # noqa: F811
    ad, rt, asked = go(monkeypatch, room, occ, (-0.26, 0.29, -0.27, 0.30), most=9.0, footprint=(-0.3, 0.3, -0.29, 0.29), radius=0.32)
    assert ad.placed and asked == [] and "own_boxes" not in rt and rt["radius_m"] == 0.32


def test_no_narrower_or_not_measurable_is_as_before(room, occ, monkeypatch):  # noqa: F811
    for box in (WIDE, None):
        ad, rt, _asked = go(monkeypatch, room, occ, box)
        assert ad.placed == [] and rt.get("direct") is True and "own_boxes" not in rt


def test_no_place_to_stand_at_that_width_is_asked_again_too(room, occ, monkeypatch):  # noqa: F811
    was = SD.place_at
    monkeypatch.setattr(SD, "place_at", lambda room_, occ_, ad, line, u, fp, *a, **k: (None, None, ["door"]) if fp[3] > 0.5 else was(room_, occ_, ad, line, u, fp, *a, **k))
    monkeypatch.setattr(N, "approach_at", lambda occ_, ad, ln, u, r, fp=None: (ad.frame_from_front(*ln["origin_xy"], u, 0.1, ln["facing_yaw"], ln["direction_xy"]), 0.1))
    ad, rt, asked = go(monkeypatch, room, occ, (-0.26, 0.29, -0.27, 0.30), most=9.0)
    assert ad.placed and rt["own_boxes"] and asked == [True]


def test_no_standoff_at_that_width_is_asked_again_before_the_stations_own_point(room, occ, monkeypatch):  # noqa: F811
    was = N.approach_at
    monkeypatch.setattr(N, "approach_at", lambda occ_, ad, ln, u, r, fp=None: (None, None) if fp and fp[3] > 0.5 else was(occ_, ad, ln, u, r, fp))
    ad, rt, asked = go(monkeypatch, room, occ, (-0.26, 0.29, -0.27, 0.30), most=9.0)
    assert ad.placed and rt["own_boxes"] and asked == [True]
    ad, rt, asked = go(monkeypatch, room, occ, None, most=9.0)            # not measurable: the station's own approach point, as before
    assert ad.placed and "own_boxes" not in rt
