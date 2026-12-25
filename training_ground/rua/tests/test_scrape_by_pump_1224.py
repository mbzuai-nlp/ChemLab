"""room variant hood_bench_pump of the acetanilide campaign: the vessel a funnel is scraped into stands at the pump, the two spatulas of that rack change holes."""
import dataclasses
import json
from pathlib import Path

from rua.host2 import tool_stand as TS
from rua.host2.room import carrier as C

INV = Path(C.__file__).parent / "inventories"
TASK = "l6_lab1_acetanilide_campaign"


@dataclasses.dataclass(frozen=True)
class TP:
    stand_origin: tuple = (0.0, 0.0, 0.9)
    pipette_dock: tuple = ((0.0, -0.08, 1.3), "rp")
    spatula_dock: tuple = ((7.468, 2.784, 0.978), "rs")
    microspatula_dock: tuple | None = ((7.468, 2.712, 0.980), "rm")


def test_swap_changes_places_only():
    n = TS.swapped(TP(), [["spatula", "microspatula"]])
    assert n.spatula_dock == ((7.468, 2.712, 0.978), "rs") and n.microspatula_dock == ((7.468, 2.784, 0.980), "rm") and n.pipette_dock == TP().pipette_dock


def test_no_field_no_change(monkeypatch):
    monkeypatch.setitem(C.STATE, "inv", {"tool_notches": {}})
    assert TS.swap_of_room("fume_hood") == []
    t = TP()
    assert TS.swapped(t, TS.swap_of_room("fume_hood")) is t and TS.swapped(t, [["spatula", "boat"]]) is t


def test_only_this_variant_asks_for_it(monkeypatch):
    assert [f.name for f in INV.glob("*.json") if f.name.startswith(TASK) and json.loads(f.read_text()).get("tool_swap")] == [f"{TASK}.hood_bench_pump.json"]
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{TASK}=hood_bench")
    assert TS.alone() is False
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{TASK}=hood_bench_pump")
    assert TS.alone() is True


def test_what_the_variant_changes():
    a, b = (json.loads((INV / f"{TASK}.{v}.json").read_text()) for v in ("hood_bench", "hood_bench_pump"))
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"uses", "pads", "gold_changes", "arrange", "notes", "tool_swap", "tool_rack", "held_on_rod", "text_world_spots"}
    assert [g for g in a["gold_changes"] if g not in b["gold_changes"]] and len([g for g in b["gold_changes"] if g not in a["gold_changes"]]) == 1
    assert {k for k in b["arrange"] if b["arrange"][k] != a["arrange"].get(k)} == {"vacuubrand_pc3001_vario_select"}


def test_step_numbers_stay():
    d = Path(C.__file__).resolve().parents[1] / "checks" / "room"
    a, b = ([v["instruction"] for c in json.loads((d / f"lab1_acetanilide_{n}_verbs.json").read_text())["commands"] for v in c.get("verbs") or []] for n in ("hood_bench", "hood_bench_pump"))
    assert len(a) == len(b) == 431
    assert [k + 1 for k in range(431) if a[k] != b[k]] == [192, 193, 208, 209, 210, 211, 212, 213, 288, 289, 310]
