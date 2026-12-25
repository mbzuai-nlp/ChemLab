"""the standing place at the acids cabinet (HOST2_ACID_STAND, default 0 = the middle of the front line as before)."""
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
from pathlib import Path

import pytest

from rua.host2.labtask import stands as ST

BODY, ENV = "unitree_g1d_dex3", "HOST2_ACID_STAND"


@pytest.mark.parametrize("cls,item,slot", [("pick", "acetic_acid_100ml", "S2-02"), ("place", "acetic_acid_100ml", "S2-02"), ("place", "h2so4_96_100ml", "S2-03"), ("pick", "acetic_anhydride_100ml", "S2-01")])
def test_only_with_the_setting(monkeypatch, cls, item, slot):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        assert ST.find(BODY, cls, item, f"acids_cabinet:A:{slot}") is None
    monkeypatch.setenv(ENV, "1")
    e = ST.find(BODY, cls, item, f"acids_cabinet:A:{slot}")
    assert e["first"] == "left" and e["left"] == [-0.24, 0.2] and e["right"] == [-0.28, 0.2]


def test_other_cabinets_and_verbs_stay(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert ST.find(BODY, "place", "isoamyl_alcohol_250ml", "flammables_cabinet:S3-02") is None
    assert ST.find(BODY, "uncap", "acetic_acid_100ml", "acids_cabinet:A:S2-02") is None


def test_the_start_script_has_it_off():
    assert stands("HOST2_ACID_STAND")
