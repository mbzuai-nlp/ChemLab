"""HOST2_RECAP_TOP_UP: the way of a loose cap to the mouth is paid only with its top up."""
import pytest

from rua.skills.recap import reward as R


@pytest.mark.parametrize("tilt", (None, 0.0, 20.0, 59.0, 90.0, 180.0))
def test_off_is_the_reward_as_before(monkeypatch, tilt):
    monkeypatch.delenv("HOST2_RECAP_TOP_UP", raising=False)
    for way in (0.0, 0.4, 1.0):
        assert R.carried(1, 0.14, way, tilt) == 0.26 + 0.34 * way
        assert R.carried(0, 0.11, way, tilt) == 0.11 + 0.12 * way


def test_a_cap_that_can_go_on_is_paid_as_before(monkeypatch):
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "1")
    for tilt in (None, 0.0, 35.0, 60.0):
        assert R.carried(1, 0.14, 0.5, tilt) == 0.26 + 0.34 * 0.5


def test_wrong_way_up_the_place_is_worth_nothing_and_turning_over_is_worth_something_anywhere(monkeypatch):
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "1")
    over_the_mouth, before_the_chest = R.carried(1, 0.14, 0.9, 180.0), R.carried(1, 0.14, 0.0, 180.0)
    assert over_the_mouth == before_the_chest == 0.21
    assert R.carried(1, 0.14, 0.0, 2.0) > over_the_mouth                       # turned over far from the mouth is more than wrong way up right over it
    assert R.carried(1, 0.14, 0.9, 90.0) == 0.21                               # on its side it does not go on either
    assert R.carried(0, 0.14, 0.9, 180.0) == 0.14 < 0.21                       # let go it is worth less than held


def test_wrong_way_up_at_the_seat_is_not_on_the_thread(monkeypatch):
    """the thread's line stands before the way's: a cap wrong way up within its few mm must not reach it."""
    import types

    monkeypatch.setattr(R, "seat", lambda inner, n: ([0.0, 0.0, 1.0], types.SimpleNamespace(cfg=types.SimpleNamespace(screw_rad=7.85))))
    monkeypatch.setattr(R, "cap_hand", lambda *a: (0.14, 1, {}))
    monkeypatch.setattr(R.CT, "limit_m", lambda *a: 0.007)
    monkeypatch.setattr(R.RW.CH, "scene_name", lambda inner, c: c)
    f = R.phi
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    if f is R.phi:                                                              # judged() keeps the function in its closure
        f = next(c.cell_contents for c in R.phi.__closure__ if callable(c.cell_contents))
    r = dict(cap_on=False, cap_xyz=[0.0, 0.0, 1.003], cap_body="b_cap", container_tilt_deg=0.0, cap_twist_deg=0.0)
    got = lambda tilt: f(None, {"container": "b", "mem": {"seat0": 0.3}}, dict(r, cap_tilt_deg=tilt))
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "0")
    assert got(180.0)["stage"] == got(2.0)["stage"] == "twist"
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "1")
    assert got(2.0)["stage"] == "twist" and got(180.0)["stage"] == "carry" and got(180.0)["phi"] == 0.21
    lying = dict(r, cap_tilt_deg=88.0, container_tilt_deg=88.0)                 # on the thread of a bottle that fell over: as before, its fall is paid by the 0.4
    assert f(None, {"container": "b", "mem": {"seat0": 0.3}}, lying)["stage"] == "twist"
