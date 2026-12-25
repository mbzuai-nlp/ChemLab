"""A conical tube's place in a fridge has the build's single-tube holder (HOST2_TUBE_FRIDGE, rua/host2/room/carrier.py cold_tubes)."""
import json
import os
import pathlib
import sys
import types

import pytest

from rua.host2.room import carrier as C

ITEMS = [("tube_3", {"place": "fridge_4c", "position": "S1-03"}), ("jar", {"place": "fridge_4c", "position": "S1-01"}), ("tube_3", {"place": "prep_pad", "position": "P5"})]


@pytest.fixture
def th(monkeypatch):
    pk = types.ModuleType("matterix_tasks")
    ce = types.ModuleType("matterix_tasks.chemlab_embodied")
    H = types.ModuleType("matterix_tasks.chemlab_embodied.holders")
    PS = types.ModuleType("matterix_tasks.chemlab_embodied.phys1214_spawn")
    H.LEVEL_SEATS = {"tube_fridge_4c_s1-03": {"z": 1}}
    out = {"tube_fridge_4c_s1-03": {"seats": {"S1-03": "t15"}}, "tube_prep_pad_p5": {}}
    real = lambda scene, existing: out                                                                  # noqa: E731
    PS._TH_REAL, ce.holders, ce.phys1214_spawn, pk.chemlab_embodied = real, H, PS, ce
    for m in (pk, ce, H, PS):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    TH = types.SimpleNamespace(SEAT_FOR={"labware.falcon_tube_15ml": "t15"}, STORAGE_PLACES={"glassware_cabinet": ("G41",)}, plan=lambda s, e: PS._TH_REAL(s, e))
    monkeypatch.setitem(C.STATE, "inv", {"items": {"tube_3": {"type": "labware.falcon_tube_15ml"}, "jar": {"type": "labware.jar"}}})
    return TH, PS, H, out


def test_off_by_default(th, monkeypatch):
    monkeypatch.delenv("HOST2_TUBE_FRIDGE", raising=False)
    TH, PS, _H, _out = th
    before = TH.plan, PS._TH_REAL
    C.cold_tubes(TH, ITEMS)
    assert TH.STORAGE_PLACES == {"glassware_cabinet": ("G41",)} and (TH.plan, PS._TH_REAL) == before


def test_only_the_tube_and_only_in_the_fridge(th, monkeypatch):
    monkeypatch.setenv("HOST2_TUBE_FRIDGE", "1")
    TH, PS, H, out = th
    C.cold_tubes(TH, ITEMS)
    C.cold_tubes(TH, ITEMS)                                            # a second task open adds nothing
    assert TH.STORAGE_PLACES == {"glassware_cabinet": ("G41",), "fridge_4c": ("S1-03",)}
    got = TH.plan(None, {})
    assert got is out and sorted(out) == ["tube_fridge_4c_s1_03", "tube_prep_pad_p5"]      # a scene entry's name has no hyphen; the planner's own cache is that dict
    assert all(f"holder_{k}".isidentifier() for k in out) and list(H.LEVEL_SEATS) == ["tube_fridge_4c_s1_03"]
    assert PS._TH_REAL(None, {}) is out


def test_the_ten_tasks_have_one_such_place():
    inv = pathlib.Path(C.__file__).parent / "inventories"
    found = set()
    for f in sorted(inv.glob("*.json")):
        d = json.loads(f.read_text())
        for cid, key, *_ in d.get("uses") or []:
            if key.startswith("fridge_") and "falcon_tube" in str((d["items"].get(cid) or {}).get("type")):
                found.add((d["task"], key))
                assert key in (d.get("slot_shift") or {})              # its holder rides that shift (room/place.py)
    assert found == {("l6_lab4_plga_np_size", "fridge_4c:S1-03")}
