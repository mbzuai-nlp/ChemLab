"""HOST2_SCREW_UPRIGHT=5,KIND,KIND: 5 (a vessel in the other hand), and vessels of these kinds also when they stand free."""
import types

import pytest

from rua.host2 import free_thing as FT, screw_upright as SU

V = "5,agilent_hs_vial_20ml,wheaton_scint_vial_20ml_986546"


def lab(kind, felt="vial_1"):
    ses = types.SimpleNamespace(felt=None, gripped=lambda h: None)
    sess = types.SimpleNamespace(bs=ses, inner=types.SimpleNamespace(scene=types.SimpleNamespace(assets={"vial_1": kind})))
    return sess, ses


@pytest.mark.parametrize("v,kind,is_", [(V, "labware.agilent_hs_vial_20ml", True), (V, "wheaton_scint_vial_20ml_986546", True), (V, "labware.bottle_100ml", False), (V, "labware.agilent_vial_2ml_screw", False),
                                        ("5", "labware.agilent_hs_vial_20ml", False), ("0", "labware.agilent_hs_vial_20ml", False), ("4", "labware.bottle_100ml", True), ("1", "labware.bottle_100ml", True)])
def test_a_free_vessel_by_its_kind(monkeypatch, v, kind, is_):
    monkeypatch.setenv(SU.ENV, v)
    monkeypatch.setattr(FT, "name", lambda sess, was: "vial_1")
    sess, ses = lab(kind)
    FT.tell(sess, {})
    assert SU.mine(ses, "vial_1_cap", object()) is is_
    assert not SU.mine(ses, "vial_1_cap", None) and not SU.mine(ses, "vial_1", object()) and not SU.mine(ses, "vial_2_cap", object())       # no cap going on; not a cap; another thing's cap


def test_a_held_one_as_with_5_and_all_its_halves(monkeypatch):
    monkeypatch.setenv(SU.ENV, V)
    monkeypatch.setattr(FT, "name", lambda sess, was: None)
    sess, ses = lab("labware.bottle_100ml")
    FT.tell(sess, {})
    assert not SU.free(ses, "bottle_1_cap")
    ses.gripped = lambda h: "bottle_1" if h == "left" else None
    assert SU.free(ses, "bottle_1_cap") and all(SU.part(p) for p in ("closing", "stroke", "askew"))


def test_a_thing_not_in_the_labs_table(monkeypatch):
    monkeypatch.setenv(SU.ENV, V)
    monkeypatch.setattr(FT, "name", lambda sess, was: "other")
    sess, ses = lab("labware.agilent_hs_vial_20ml")
    FT.tell(sess, {})
    assert ses.felt_kept is False and not SU.free(ses, "other_cap")
