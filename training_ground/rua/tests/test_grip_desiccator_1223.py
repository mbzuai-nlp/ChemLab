"""a crucible leaves the furnace's hearth with the hand pitched 45 deg (crucible79mf6_tip_pitched_right), the only way a hand stands clear at the desiccator's places
(HOST2_GRIP_DESICCATOR, default 0 = the grips as they were)."""
from rua.host2.labtask import assist as A
from rua.tests.start_default import stands

BODY, KIND, ENV, NEW = "unitree_g1d_dex3", "labware.haldenwanger_crucible_79mf6", "HOST2_GRIP_DESICCATOR", "crucible79mf6_tip_pitched_right"
ids = lambda at: [g["id"] for g in A.grips_for(BODY, KIND, True, "crucible_2", at)]      # noqa: E731


def test_off_the_helper_has_the_grips_it_had(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ids("nabertherm_l9:hearth_3") == ["crucible79mf6_tip_right", "crucible79mf6_tip_left"]
        assert ids("desiccator_a2:P1-02")[:2] == ["crucible79mf6_pinch_right", "crucible79mf6_pinch_left"] and NEW not in ids("desiccator_a2:P1-02") + ids(None)


def test_on_it_is_the_first_at_a_hearth_and_nowhere_else(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    for at in ("nabertherm_l9:hearth_1", "nabertherm_l9:hearth_3"):
        assert ids(at) == [NEW, "crucible79mf6_tip_right", "crucible79mf6_tip_left"]
    for at in ("desiccator_a2:P1-02", "ws_furnace:P2", "mt_xpr204e:pan", None):
        assert NEW not in ids(at)
    monkeypatch.delenv(ENV)
    was = {at: ids(at) for at in ("desiccator_a2:P1-02", "ws_furnace:P2", None)}
    monkeypatch.setenv(ENV, "1")
    assert {at: ids(at) for at in was} == was


def test_the_grip_is_as_recorded_and_the_start_script_has_it_off():
    g = next(g for g in A.grips(BODY)["grips"] if g["id"] == NEW)
    assert g["hand"] == "right" and g["env"] == ENV and g["at"] == ["nabertherm_l9:hearth_*"] and g["kinds"] == [KIND] and g["evidence"] and len(g["carry_q"]) == 4
    assert g in A.grips(BODY)["grips"][-2:] and stands(ENV)
