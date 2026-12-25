"""HOST2_CAP_REAL_THREAD with names: the lab writes a kind as labware.NAME."""
import pytest

from rua.host2 import cap_real_thread as RT

V = "agilent_vial_2ml_screw,agilent_hs_vial_20ml,wheaton_scint_vial_20ml_986546"


@pytest.mark.parametrize("v,kind,is_", [(V, "labware.agilent_hs_vial_20ml", True), (V, "agilent_hs_vial_20ml", True), (V, "labware.wheaton_scint_vial_20ml_986546", True),
                                        (V, "labware.bottle_100ml", False), ("0", "labware.agilent_hs_vial_20ml", False), ("1", "labware.bottle_100ml", True)])
def test_a_kind_by_its_name(monkeypatch, v, kind, is_):
    monkeypatch.setenv(RT.ENV, v)
    assert RT.meant(kind) is is_ and RT.on() is (v != "0")
