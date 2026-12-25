"""HOST2_CAP_OWN_STATION (default 0): a cap that the helper lays while the robot stands at another station is laid for the station the container stands before (labtask/cap_spot.station_of),
and two caps laid in one go do not get the same place."""
import math

import pytest

from rua.host2.labtask import assist as A, cap_spot as CS
from rua.tests.test_cap_spot_1223 import NS, gap, lab, world  # noqa: F401 - the same bench

AWAY = {"direction_xy": (1.0, 0.0), "facing_yaw": math.pi / 2, "origin_xy": (-3.0, 4.0)}


@pytest.fixture
def two(lab, monkeypatch):  # noqa: F811
    """The robot stands at the fridge, the bottle on the pads' bench."""
    pads = lab.port.SC.stations(None)["pads"]
    lab.port.SC.stations = lambda i: {"pads": pads, "fridge": AWAY}
    lab.port.body = (0, 0, "fridge")
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "1")
    return lab


def test_the_place_is_looked_for_before_the_containers_own_station(two, monkeypatch):
    s, no = CS.find(two.port, "b1", "bottle")
    assert no is None and 0.045 <= gap(s[0]) <= 0.065 and s[0][0] <= 0.671      # as with the robot before it
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "0")
    s, no = CS.find(two.port, "b1", "bottle")                                                               # as it was: every place too deep for the robot at the fridge
    assert s is None and no["deep"] > 0 and no["no_room"] == no["reach"] == 0


def test_the_robots_own_station_as_long_as_the_container_stands_before_it(two):
    two.port.body = (0, 0, "pads")
    assert CS.station_of(two.port, "b1") == "pads"
    two.port.body = (0, 0, "fridge")
    two.poses["b1"] = ((-3.0, 4.3, 0.90), (0, 0, 0, 1))
    assert CS.station_of(two.port, "b1") == "fridge"


def test_the_station_it_lies_least_aside_of(two):
    st = dict(two.port.SC.stations(None))
    st.update(next_bench=dict(st["pads"], origin_xy=(0.34, 0.5)), behind=dict(st["pads"], origin_xy=(1.30, 0.0), facing_yaw=math.pi), pads_too=dict(st["pads"], alias_of="pads"))
    assert CS.before(st, 0.65, 0.0, "fridge") == "pads" and CS.before(st, 0.65, 0.4, "fridge") == "next_bench"
    assert CS.before(st, 0.65, 0.4, "pads") == "pads"                                                         # it can be served from where the robot is
    assert CS.before(st, 0.98, 0.0, "fridge") == "behind"                                                     # the other side of the bench is nearer
    assert CS.before(st, 0.65, 0.4, "fridge", "pads_too") == "pads_too" and CS.before(st, 0.65, 0.4, "fridge", "unknown") == "next_bench"      # its zone's own station, when it stands before that
    assert CS.before(st, 5.0, 5.0, "fridge", "pads") == "fridge"                                                      # before no station: as it was


def test_the_zone_of_its_place_is_asked_and_may_fail(two):
    pads, seen = two.port.SC.stations(None)["pads"], []
    two.port.SC.stations = lambda i: {"fridge": AWAY, "a_bench": pads, "zone": dict(pads, alias_of="a_bench")}
    two.inner.scene.target = lambda loc, cid: seen.append(cid) or NS(station="zone")
    assert CS.station_of(two.port, "b1") == "zone" and seen == ["bottle"]
    two.inner.scene.target = lambda *_a: (_ for _ in ()).throw(KeyError("no such place"))
    assert CS.station_of(two.port, "b1") == "a_bench"


def test_the_old_places_too_lie_before_the_containers_station(two, monkeypatch):
    d = [(s[0][0] - 0.65, s[0][1], s[1]) for s in A._beside(two.port, "b1")]
    first = d[0]
    assert "beside" in first[2] and abs(first[0]) < 1e-6 and abs(first[1]) > 0.09                             # along the pads' bench, not along the fridge's
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "0")
    first = A._beside(two.port, "b1")[0]
    assert "beside" in first[1] and abs(first[0][1]) < 1e-6 and abs(first[0][0] - 0.65) > 0.09


def test_two_caps_of_one_go_get_two_places(two, monkeypatch):
    world(two, monkeypatch, True)
    two.assets["b2"], two.inner.scene.containers["two"] = "b", "b2"
    two.poses["b2"], two.poses["b2_cap"] = ((0.65, -0.26, 0.90), (0, 0, 0, 1)), ((0.65, -0.26, 1.05), (0, 0, 0, 1))
    scs = {f"{n}/ScrewCap": NS(on=[True], seat_pose_w=lambda: None) for n in ("b1", "b2")}
    for sc in scs.values():
        sc.set_value = lambda v, sc=sc: sc.on.__setitem__(0, False)
    two.inner.P = lambda k: scs[k]
    r = A.set_caps(two.port, {"bottle": "off", "two": "off"})
    a, b = two.poses["b1_cap"][0], two.poses["b2_cap"][0]
    assert "every side" in r["bottle"]["cap_at"] and "every side" in r["two"]["cap_at"]
    assert math.hypot(a[0] - b[0], a[1] - b[1]) >= 2 * 0.029 + CS.ALL_ROUND_M - 1e-6


def test_off_no_place_is_counted_as_taken(two, monkeypatch):
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "0")
    assert CS.planned(two.inner, [{"cap": "b1_cap", "spots": [((0.5, 0.1, 0.9), "x")]}]) == []
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "1")
    assert CS.planned(two.inner, [{"cap": "b1_cap", "spots": [((0.5, 0.1, 0.9), "x")]}, {"cap": "zz_cap", "spots": [((0.7, 0.1, 0.9), "x")]}]) == [(0.5, 0.1, 0.029), (0.7, 0.1, 0.02)]
