"""HOST2_ON_CARRIER: the place on top of a container goes where the container stands."""
import sys
import types

import pytest

from rua.host2.room import on_carrier as OC

UNDER, REST = (7.6625, 2.7, 0.905), (7.6625, 2.7, 1.0243)


def test_shift_is_the_carriers_own():
    assert OC.shift(REST, UNDER, (7.6355, 2.7086, 0.905)) == pytest.approx((-0.027, 0.0086, 0.0))
    assert OC.shift(REST, UNDER, (7.6625, 2.7, 0.9125)) == pytest.approx((0.0, 0.0, 0.0075))


@pytest.mark.parametrize("base", [(7.6630, 2.7, 0.9055), (7.7100, 2.7, 0.905), (7.6625, 2.7, 1.02), (5.0, 1.0, 0.3)])
def test_near_enough_or_not_at_its_place_is_left(base):
    assert OC.shift(REST, UNDER, base) is None


def test_a_seat_beside_the_axis_is_left():
    assert OC.shift((7.70, 2.7, 1.0), UNDER, (7.6355, 2.7086, 0.905)) is None


def room(monkeypatch, base, tilt=0.0):
    T = lambda rest: types.SimpleNamespace(rest_w=rest, kind="seat", key="k")
    kept = {"on": T(REST), "own": T(UNDER)}
    sc = types.SimpleNamespace(containers={"filter_flask_1": "filter_flask_1"}, loc_now=lambda c: {"instrument": "pump", "slot": "filter_flask"},
                               target=lambda loc, cid=None: kept["on" if loc.get("on") else "own"])
    inner = types.SimpleNamespace(scene=sc, pose=lambda n: (base, (0, 0, 0, 1)), tilt_deg=lambda q: tilt)
    from rua.skills import _reward as RW
    monkeypatch.setattr(RW, "base_point", lambda i, n: base)
    return inner, sc, kept


def test_the_place_moves_and_the_labs_own_target_is_not_touched(monkeypatch):
    monkeypatch.setenv(OC.ENV, "1")
    inner, sc, kept = room(monkeypatch, (7.6355, 2.7086, 0.905))
    assert OC.install(inner)
    t = sc.target({"on": "filter_flask_1"}, "buchner_1")
    assert t.rest_w == pytest.approx((7.6355, 2.7086, 1.0243)) and kept["on"].rest_w == REST
    assert sc.target({"instrument": "pump", "slot": "filter_flask"}, "filter_flask_1") is kept["own"]
    OC.install(inner)                                                            # a second room on the same scene: once, not twice
    assert sc.target({"on": "filter_flask_1"}, "buchner_1").rest_w == pytest.approx((7.6355, 2.7086, 1.0243))
    OC.off(inner)
    assert sc.target({"on": "filter_flask_1"}, "buchner_1") is kept["on"]


def test_off_by_default_and_a_leaning_carrier_moves_nothing(monkeypatch):
    monkeypatch.delenv(OC.ENV, raising=False)
    inner, sc, kept = room(monkeypatch, (7.6355, 2.7086, 0.905))
    assert not OC.install(inner) and sc.target({"on": "filter_flask_1"}, "b") is kept["on"]
    monkeypatch.setenv(OC.ENV, "1")
    inner, sc, kept = room(monkeypatch, (7.6355, 2.7086, 0.905), tilt=40.0)
    assert OC.install(inner) and sc.target({"on": "filter_flask_1"}, "b") is kept["on"]
