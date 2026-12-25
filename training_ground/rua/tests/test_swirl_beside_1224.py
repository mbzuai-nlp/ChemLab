"""HOST2_SWIRL_SIDE: how far beside its place the held vessel is, in the swirl's [target] line."""
import pytest

from rua.skills import _now as NW
from rua.skills.swirl import beside as BS

D = {"name": "flask", "kind": "swirl", "hand": "right", "held": True, "tilt": 1.0, "up_mm": 8.7, "side_mm": 15.6, "gap_mm": 8.7, "how": "standing", "rounds": 2.2, "rounds_asked": 2.0, "span_mm": 41.0, "span_asked_mm": 10.0,
     "max_tilt": 9.0, "tilt_limit": 20.0, "more": "; it stands there again with the right hand at [0.541, 0.120, 1.054], turned as now"}


def test_off_nothing_changes(monkeypatch):
    monkeypatch.delenv("HOST2_SWIRL_SIDE", raising=False)
    s = NW._t_swirl(D)
    assert "in the right hand, 8.7 mm above where it stood; it stands there again" in s and "beside" not in s


def test_on_the_held_vessels_distance_is_said_and_nothing_else_changes(monkeypatch):
    monkeypatch.delenv("HOST2_SWIRL_SIDE", raising=False)
    old = NW._t_swirl(D)
    monkeypatch.setenv("HOST2_SWIRL_SIDE", "1")
    new = NW._t_swirl(D)
    assert "in the right hand, 8.7 mm above and 16 mm beside the place where it stood; it stands there again" in new
    assert new.replace("above and 16 mm beside the place where", "above where") == old
    low = NW._t_swirl(dict(D, up_mm=-4.0))
    assert "4 mm below and 16 mm beside the place where it stood" in low


@pytest.mark.parametrize("d", [{"side_mm": 2.9}, {"side_mm": None}, {"hand": None, "held": False}])
def test_near_unmeasured_or_let_go_reads_as_before(monkeypatch, d):
    monkeypatch.delenv("HOST2_SWIRL_SIDE", raising=False)
    old = NW._t_swirl(dict(D, **d))
    monkeypatch.setenv("HOST2_SWIRL_SIDE", "1")
    assert NW._t_swirl(dict(D, **d)) == old


def test_no_verdict_and_no_order_in_it(monkeypatch):
    monkeypatch.setenv("HOST2_SWIRL_SIDE", "1")
    add = BS.say(D, "in the right hand, 8.7 mm above where it stood")
    assert add == "in the right hand, 8.7 mm above and 16 mm beside the place where it stood"
