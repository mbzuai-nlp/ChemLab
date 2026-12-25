"""the wide-holed tool rack for one zone of one room (field "tool_rack" of the room file), the setting HOST2_TOOL_RACK off."""
import dataclasses
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2 import tool_rack as TR
from rua.host2.room import carrier as C

INV = Path(TR.__file__).parent / "room" / "inventories"


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    monkeypatch.delenv(TR.ENV, raising=False)
    monkeypatch.setitem(C.STATE, "inv", None)


def test_only_the_room_that_asks_and_only_its_zone(monkeypatch):
    assert not TR.here() and not TR.here("fume_hood")
    monkeypatch.setitem(C.STATE, "inv", {"tool_rack": ["fume_hood"]})
    assert TR.here() and TR.here("fume_hood") and not TR.here("bench") and not TR.on()
    monkeypatch.setitem(C.STATE, "inv", {})
    assert not TR.here("fume_hood")
    monkeypatch.setenv(TR.ENV, "1")
    assert TR.here("bench") and TR.here()                                  # the setting: every zone, as before


def test_a_process_puts_the_holes_in_only_when_one_of_its_rooms_asks(monkeypatch):
    task = "l6_lab1_acetanilide_campaign"
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{task}=hood_bench")
    assert not TR.alone()
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"l6_lab1_gc_monitored_ester=tools,{task}=hood_bench_pump")
    assert TR.alone()
    asks = [f.name for f in INV.glob("*.json") if json.loads(f.read_text()).get("tool_rack")]
    assert asks == [f"{task}.hood_bench_pump.json"]


def _build(monkeypatch):
    """the few names of the build that tool_rack.py uses, without the simulator"""
    px, py = 0.03427, 0.03263
    row = {"seats": {f"{r}{c}": {"pos": [round((c - 4) * px, 5), y, 0.003], "fits": ["tube_30mm"]} for r, y in (("A", -py), ("B", 0.0), ("C", py)) for c in (1, 3, 5, 7)}}
    ix = {TR.RACK: row, TR.OLD: {"seats": {"4": {"pos": [0.0, 0.045, 0.003]}}}}
    pk = "matterix_tasks.chemlab_embodied"
    M = {n: types.ModuleType(n) for n in ("matterix_tasks", pk, f"{pk}.assets", f"{pk}.assets.tool_specs", f"{pk}.crosswalk", f"{pk}.tools", f"{pk}.skills_tools", f"{pk}.plugin_acts_spot")}
    for n, m in M.items():
        monkeypatch.setitem(sys.modules, n, m)
        if "." in n:
            setattr(M[n.rpartition(".")[0]], n.rpartition(".")[2], m)
    TS, T, S, P = (M[f"{pk}.{n}"] for n in ("assets.tool_specs", "tools", "skills_tools", "plugin_acts_spot"))
    TS.SPATULA_REST, TS.SPOON_REST = {"asset": TR.OLD}, {"from_rack_m": (0.07, 0.0)}
    M[f"{pk}.crosswalk"].labware_index = lambda: ix
    M[f"{pk}.crosswalk"]._json = lambda _p: ix
    now = lambda *_a, **_k: TS.SPATULA_REST["asset"]                       # what the build would read at that moment
    T.tool_place, S.tool_names, S.tweezers_dock, P.dock = (lambda lay, cap_pad_u=None: None if lay is None else Place(lay.station, now(), ((0.0, 0.0, 0.0), None))), now, now, now
    monkeypatch.setitem(TR.STATE, "done", None)
    return TS, T, S, P


@dataclasses.dataclass
class Place:
    station: str
    rack: str
    spoon_dock: tuple


def test_the_build_gets_the_zones_own_rack(monkeypatch):
    TS, T, S, P = _build(monkeypatch)
    r = TR.index()
    assert r["only_in_rooms_that_ask"] and TS.SPATULA_REST["asset"] == TR.OLD and TS.SPOON_REST["from_rack_m"] == (0.07, 0.0)     # nothing changes until a room asks
    hood, bench = NS(station="fume_hood"), NS(station="bench")
    assert T.tool_place(hood).rack == TR.OLD
    monkeypatch.setitem(C.STATE, "inv", {"tool_rack": ["fume_hood"]})
    h, b = T.tool_place(hood), T.tool_place(bench)
    assert (h.rack, b.rack) == (TR.RACK, TR.OLD) and h.spoon_dock[0][2] == 0.003 and b.spoon_dock[0][2] == 0.0 and TS.SPOON_REST["from_rack_m"] == (0.07, 0.0)
    for f, a in ((S.tool_names, lambda z: z.station), (S.tweezers_dock, lambda z: z), (P.dock, lambda z: z)):
        assert [f(a(z)) for z in (hood, bench, hood)] == [TR.RACK, TR.OLD, TR.RACK]
    monkeypatch.setitem(C.STATE, "inv", {})                                # the next room of the same process
    assert T.tool_place(hood).rack == TR.OLD and S.tool_names("fume_hood") == TR.OLD


def test_the_setting_is_as_before(monkeypatch):
    monkeypatch.setenv(TR.ENV, "1")
    TS, T, S, _P = _build(monkeypatch)
    f = S.tool_names
    r = TR.index()
    assert "only_in_rooms_that_ask" not in r and TS.SPATULA_REST["asset"] == TR.RACK and S.tool_names is f and T.tool_place(NS(station="bench")).rack == TR.RACK
