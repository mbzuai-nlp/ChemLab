"""HOST2_SHELF_FREE_SIDE: the pick of the copper standard alone out of the ICP lab's cabinet begins where the left hand reaches its free side (stands.json); the zinc standard, which the
policy wins with the right hand, keeps its stand.  Offline."""
import pytest

from rua.host2.labtask import stands as ST

B, FREE, STAND = "unitree_g1d_dex3", "HOST2_SHELF_FREE_SIDE", "HOST2_SHELF_STAND"
E2 = "l6_lab2_icp_calibration"
MINE = [("std_cu_1000", "standards_cabinet:S1-01", [-0.1, 0.28])]
OTHERS = [("std_zn_1000", "standards_cabinet:S1-02", E2), ("waste_pdc_spent", "flammables_cabinet:S1-04", "l6_lab5_parr_hydrogenation"), ("isoamyl_alcohol_250ml", "flammables_cabinet:S3-02", "l6_lab1_gc_monitored_ester"),
          ("std_nitrate_1000", "standards_cabinet:S1-04", "l6_lab2_water_panel")]


@pytest.fixture(autouse=True)
def off(monkeypatch):
    for n in (FREE, STAND):
        monkeypatch.delenv(n, raising=False)


@pytest.mark.parametrize("item,place,at", MINE)
@pytest.mark.parametrize("v", [None, "", "0"])
def test_off_is_the_stand_as_before(monkeypatch, item, place, at, v):
    if v is not None:
        monkeypatch.setenv(FREE, v)
    e = ST.find(B, "pick", item, place, E2)
    assert e is None or e.get("env") not in (FREE, STAND)


@pytest.mark.parametrize("item,place,at", MINE)
def test_on_only_this_pick_moves(monkeypatch, item, place, at):
    was = {(c, o): ST.find(B, c, *o) for c in ("pick", "place") for o in OTHERS}
    put = ST.find(B, "place", item, place, E2)
    monkeypatch.setenv(FREE, "1")
    e = ST.find(B, "pick", item, place, E2)
    assert e["env"] == FREE and e["first"] == "left" and e["left"] == at
    assert ST.find(B, "place", item, place, E2) == put                              # the way back into the cabinet is as before
    assert {(c, o): ST.find(B, c, *o) for c in ("pick", "place") for o in OTHERS} == was
    assert (ST.find(B, "pick", item, place, "l6_lab2_water_panel") or {}).get("env") != FREE      # another task's cabinet


def test_beside_the_other_setting_that_one_goes_first(monkeypatch):
    monkeypatch.setenv(FREE, "1")
    monkeypatch.setenv(STAND, "1")
    for item, place, at in MINE:
        e = ST.find(B, "pick", item, place, E2)
        assert e["env"] == STAND and e[e["first"]] == at                            # the same place on the floor


def test_the_zinc_row_is_as_without_the_setting(monkeypatch):
    zn = [e for e in ST.table(B) if "std_zn_1000" in (e.get("items") or []) and "pick" in e["verbs"]]      # (its uncap and recap at the balance: HOST2_ZINC_STAND)
    assert [e.get("env") for e in zn] == [STAND]                                    # no row of it hangs on this setting
    was = ST.find(B, "pick", *OTHERS[0])
    monkeypatch.setenv(FREE, "1")
    assert ST.find(B, "pick", *OTHERS[0]) == was and (was is None or was.get("env") is None)


def test_a_body_without_the_row_knows_nothing_of_it(monkeypatch):
    monkeypatch.setenv(FREE, "1")
    assert all((ST.find("unitree_h2plus", "pick", i, p, E2) or {}).get("env") != FREE for i, p, at in MINE)
