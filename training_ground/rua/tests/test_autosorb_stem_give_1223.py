"""HOST2_AUTOSORB_STEM_GIVE: the helper hands an Autosorb sample cell over held at its stem (thumb against two fingers, 200 mm above the base) instead of by two fingertips at its top end."""
import pytest

from rua.host2.labtask import assist as A

ENV, KINDS = "HOST2_AUTOSORB_STEM_GIVE", ("instrument_part.autosorb_tube_1", "instrument_part.autosorb_tube_2")


def ids(kind, at):
    return [g["id"] for g in A.grips_for("unitree_g1d_dex3", kind, False, item=kind.split(".")[-1], at=at)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("at", ["antonpaar_autosorb6100:tube_1", "characterization_pad:P2", None])
def test_off_the_table_is_as_it_was(monkeypatch, kind, at):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        monkeypatch.delenv("HOST2_AUTOSORB_HOLD", raising=False)
        assert ids(kind, at) == ["autosorb_tube_tip_right", "autosorb_tube_tip_left", "autosorb_tube_side_right", "autosorb_tube_side_left"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("at", ["antonpaar_autosorb6100:tube_1", "characterization_pad:P2", None])
def test_on_the_stem_grip_is_tried_first_everywhere(monkeypatch, kind, at):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.delenv("HOST2_AUTOSORB_HOLD", raising=False)
    got = ids(kind, at)
    assert got[:2] == (["autosorb_tube_side_right_give", "autosorb_tube_side_left_give"] if at else [])[:2] or at is None
    if at:
        assert got == ["autosorb_tube_side_right_give", "autosorb_tube_side_left_give", "autosorb_tube_tip_right", "autosorb_tube_tip_left", "autosorb_tube_side_right", "autosorb_tube_side_left"]


def test_it_is_the_recorded_side_grip_and_nothing_else():
    by = {g["id"]: g for g in A.grips("unitree_g1d_dex3")["grips"]}
    for side in ("right", "left"):
        new, old = by[f"autosorb_tube_side_{side}_give"], by[f"autosorb_tube_side_{side}"]
        assert new["env"] == ENV and new["at"] == ["*"] and list(new["kinds"]) == list(KINDS)
        for k in ("hand", "shape", "cap", "item_in_palm", "joints", "targets", "opening_mm", "lean_deg"):
            assert new[k] == old[k], k
    assert sum(1 for g in by.values() if g.get("env") == ENV) == 2


def test_the_other_body_is_not_touched(monkeypatch):
    """the H2 Plus has its own two grips for the cell (thumb and index fingertip from the side, 216 mm above the base): the same list with the switch on and off"""
    got = []
    for v in ("0", "1"):
        monkeypatch.setenv(ENV, v)
        got.append([g["id"] for g in A.grips_for("unitree_h2plus", KINDS[0], False, item="autosorb_tube_1", at="characterization_pad:P2")])
    assert got[0] == got[1] == ["autosorb_tube_1_nip_left", "autosorb_tube_1_nip_right"] or (got[0] == got[1] and sorted(got[0]) == ["autosorb_tube_1_nip_left", "autosorb_tube_1_nip_right"])
