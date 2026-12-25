"""flask and beaker are handed over by the neck / the rim where they go into the ice bath next (HOST2_GRIP_ICE_BATH, default 0 = the grips as they were)."""
import pytest

from rua.host2.labtask import assist as A
from rua.tests.start_default import stands

BODY, ENV = "unitree_g1d_dex3", "HOST2_GRIP_ICE_BATH"
CASES = [("labutopia.erlenmeyer_100ml", "erlenmeyer_100ml_1", "erlenmeyer100_neck_right", ["bench_pad:P1"], ["hood_pad:P1", "ika_plate_rctdigital:plate", "ice_bath:A", None]),
         ("labutopia.beaker_100ml", "beaker_100ml_1", "beaker100_rim_right", ["bench_pad:P1", "hood_pad:P3"], ["ice_bath:B", "bench_pad:P2", None])]


def ids(kind, item, at):
    return [g["id"] for g in A.grips_for(BODY, kind, False, item, at)]


@pytest.mark.parametrize("kind,item,new,here,not_here", CASES)
def test_first_where_the_bath_is_next_and_nowhere_else(monkeypatch, kind, item, new, here, not_here):
    monkeypatch.delenv(ENV, raising=False)
    was = {at: ids(kind, item, at) for at in here + not_here}
    assert all(v and new not in v for v in was.values())
    monkeypatch.setenv(ENV, "0")
    assert {at: ids(kind, item, at) for at in was} == was
    monkeypatch.setenv(ENV, "1")
    for at in here:
        assert ids(kind, item, at) == [new] + was[at]                    # the side holds stay behind it, for an arm that does not reach
    assert {at: ids(kind, item, at) for at in not_here} == {at: was[at] for at in not_here}


def test_the_holds_are_as_recorded_and_the_start_script_has_them_off():
    for kind, _item, new, here, _no in CASES:
        g = next(g for g in A.grips(BODY)["grips"] if g["id"] == new)
        assert g["hand"] == "right" and g["env"] == ENV and g["at"] == here and g["kinds"] == [kind] and g["evidence"] and g["lean_deg"] < 5.0
    assert stands(ENV)


def test_a_flask_taken_out_of_the_bath_is_poured_next_and_keeps_its_side_hold(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert "erlenmeyer100_neck_right" not in ids("labutopia.erlenmeyer_100ml", "erlenmeyer_100ml_1", "ice_bath:A")
