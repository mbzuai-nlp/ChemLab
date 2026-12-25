"""how high the 15 mL tubes hang in the NanoAssemblr's clips (HOST2_IGNITE_SEAT_MM, default 0 = as it was)."""
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import sys
import types
from pathlib import Path

import pytest

from rua.host2 import glass_repairs as GR

ENV = "HOST2_IGNITE_SEAT_MM"


@pytest.mark.parametrize("v,mm", [(None, 0.0), ("", 0.0), ("0", 0.0), ("6", 6.0), ("50", 10.0), ("-3", 0.0), ("x", 0.0)])
def test_the_setting(monkeypatch, v, mm):
    monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
    assert GR.seat_mm() == mm


def test_only_the_two_tube_slots_rise_and_only_once(monkeypatch):
    table = {"instrument.x": {"slots": [{"name": "sample", "pos": [0.0, 0.1, 0.272], "pos_link": [0.02, 0.0, 0.1], "_n140_mouth": True},
                                        {"name": "waste", "pos": [0.04, 0.1, 0.272], "_n140_mouth": True}, {"name": "cartridge", "pos": [0.0, 0.0, 0.3]}]}}
    pk, eq, tk, ce = (types.ModuleType(n) for n in ("matterix_assets", "matterix_assets.equipment", "matterix_tasks", "matterix_tasks.chemlab_embodied"))
    eq.chemsim_slots = types.SimpleNamespace(SLOTS_INDEX_PATH="p", _load=lambda p: table)
    ce.crosswalk = types.SimpleNamespace(_json=lambda n: table)                  # both readers may give the same rows: they rise once
    ce.ignite_tubes = types.SimpleNamespace(ASSET="instrument.x")
    for m in (pk, eq, tk, ce):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setenv(ENV, "6")
    assert sorted(GR.index()) == [("sample", 0.278), ("waste", 0.278)] and GR.index() == []
    s = table["instrument.x"]["slots"]
    assert s[0]["pos_link"] == [0.02, 0.0, 0.106] and s[2]["pos"] == [0.0, 0.0, 0.3]


def test_the_start_script_has_it_off():
    root = Path(GR.__file__).resolve().parents[1]
    assert stands("HOST2_IGNITE_SEAT_MM")
    assert "_GR.seat_mm() > 0" in (root / "host2" / "scene.py").read_text()
