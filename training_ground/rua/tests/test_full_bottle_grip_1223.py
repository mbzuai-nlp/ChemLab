"""with HOST2_CONTENT_MASS=1 (a vessel weighs what is in it) the helper takes a 1 L bottle at 113 mm above its foot and closes 0.2 rad further (rua/bodies/unitree_g1d_dex3/grips.json,
rows gl45_1000_full_side_*); without the switch the grips are the ones of before."""
import pytest

from rua.host2.labtask import assist as AS

BODY = "unitree_g1d_dex3"
KINDS = ("labware.duran_gl45_1000ml_clear", "labware.duran_gl45_1000ml_amber")


def ids(monkeypatch, on, kind, item=None):
    monkeypatch.setenv("HOST2_CONTENT_MASS", on)
    return [g["id"] for g in AS.grips_for(BODY, kind, True, item)]


@pytest.mark.parametrize("kind", KINDS)
def test_only_with_the_switch(monkeypatch, kind):
    old = ids(monkeypatch, "0", kind)
    new = ids(monkeypatch, "1", kind)
    assert old and not any("full" in x for x in old)
    assert [x for x in new if "full" not in x] == old and len(new) == len(old) + 2
    assert "full" in new[0] and new[0].rsplit("_", 1)[1] == old[0].rsplit("_", 1)[1]                 # the same hand as before is first, with the firmer grip


def test_above_the_centre_of_mass_and_firmer():
    G = {g["id"]: g for g in AS.grips(BODY)["grips"]}
    for side in ("right", "left"):
        a, b = G[f"gl45_1000_side_{side}"], G[f"gl45_1000_full_side_{side}"]
        assert b["item_in_palm"]["p"][2] < -0.103 < a["item_in_palm"]["p"][2]                        # the full bottle's centre of mass is 103 mm above its foot
        assert b["joints"] == a["joints"] and b["kinds"] == a["kinds"] and b["env"] == "HOST2_CONTENT_MASS"
        for k, v in a["targets"].items():
            assert abs(b["targets"][k]) == pytest.approx(abs(v) + (0.0 if k.endswith("thumb_0_joint") else 0.2), abs=1e-6)
