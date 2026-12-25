"""the 20 mL headspace vial leaves hood_pad:P1 held high (hs20_high_left), for the Mya's zone behind the hood's sash (HOST2_GRIP_MYA, default 0 = the grips as they were)."""
from rua.host2.labtask import assist as A
from rua.tests.start_default import stands

BODY, KIND, ENV = "unitree_g1d_dex3", "labware.agilent_hs_vial_20ml", "HOST2_GRIP_MYA"
ids = lambda at, cap=True: [g["id"] for g in A.grips_for(BODY, KIND, cap, "hs_vial_20ml_1", at)]      # noqa: E731


def test_off_the_helper_has_the_grips_it_had(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        for at in ("hood_pad:P1", "bench_pad:P3", None):
            assert ids(at) == ["hs20_tip_left", "hs20_tip_right"]


def test_on_it_is_the_first_at_that_pad_and_nowhere_else(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ids("hood_pad:P1") == ["hs20_high_left", "hs20_tip_left", "hs20_tip_right"] and ids("hood_pad:P1", cap=False)[0] == "hs20_high_left"
    for at in ("hood_pad:P2", "bench_pad:P3", "radleys_mya4:zone_2", None):
        assert ids(at) == ["hs20_tip_left", "hs20_tip_right"]


def test_the_grip_is_as_recorded_and_the_start_script_has_it_off():
    g = next(g for g in A.grips(BODY)["grips"] if g["id"] == "hs20_high_left")
    assert g["hand"] == "left" and g["env"] == ENV and g["at"] == ["hood_pad:P1"] and g["kinds"] == [KIND] and g["evidence"] and len(g["item_in_palm"]["p"]) == 3 and len(g["item_in_palm"]["q"]) == 4
    assert g in A.grips(BODY)["grips"][-2:]               # appended (with the desiccator grip of the same day): the order of the others is as it was
    assert stands(ENV)
