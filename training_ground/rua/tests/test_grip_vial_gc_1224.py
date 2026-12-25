"""the 2 mL vial that goes into the GC sampler's hole next is handed over held 4 mm higher on its glass (vial2_tip_right_low4; HOST2_GRIP_VIAL_GC, default 0 = the grips as they were)."""
import json

import pytest

from rua.host2.labtask import assist as A
from rua.tests.start_default import stands

BODY, KIND, ENV, NEW = "unitree_g1d_dex3", "labware.agilent_vial_2ml_screw", "HOST2_GRIP_VIAL_GC", "vial2_tip_right_low4"
HOLE = "agilent_gc8890b:vial"
ids = lambda to, cap=True, at="analysis_pad:P1": [g["id"] for g in A.grips_for(BODY, KIND, cap, "vial_2ml_3", at, to=to)]      # noqa: E731


@pytest.mark.parametrize("v", [None, "0", ""])
def test_off_the_helper_has_the_grips_it_had(monkeypatch, v):
    monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
    for to in (HOLE, "hood_pad:P2", None):
        assert NEW not in ids(to) and NEW not in ids(to, cap=False)


def test_on_it_is_the_first_before_the_hole_and_nowhere_else(monkeypatch):
    """ester takes the vials from the same pad to the hood six times: the next place decides, not the pad."""
    monkeypatch.setenv(ENV, "0")
    before = {to: ids(to) for to in (HOLE, "hood_pad:P2", "analysis_pad:P3", None)}
    monkeypatch.setenv(ENV, "1")
    for at in ("analysis_pad:P1", "hood_pad:P4", "hood_pad:P5"):
        assert ids(HOLE, at=at)[0] == NEW and ids(HOLE, at=at)[1:] == before[HOLE]
    for to in ("hood_pad:P2", "analysis_pad:P3", None):
        assert ids(to) == before[to]


def test_the_grip_is_the_old_one_with_the_vial_4_mm_lower_along_itself():
    G = {g["id"]: g for g in A.grips(BODY)["grips"]}
    a, b = G["vial2_tip_right"], G[NEW]
    d = [y - x for x, y in zip(a["item_in_palm"]["p"], b["item_in_palm"]["p"])]
    x, y, z, w = a["item_in_palm"]["q"]
    up = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    assert abs(sum(c * c for c in d) ** 0.5 - 0.004) < 2e-5 and sum(p * q for p, q in zip(d, up)) == pytest.approx(-0.004, abs=2e-5)
    assert all(a[k] == b[k] for k in ("joints", "targets", "hand", "shape", "kinds", "cap")) and b["env"] == ENV and b["evidence"] and json.dumps(b)
    assert stands(ENV)
