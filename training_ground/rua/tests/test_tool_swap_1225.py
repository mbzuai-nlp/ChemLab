"""inventory field tool_swap (host2/tool_stand.py): two tools of a station's rack in each other's holes, by the task's room file; lab 5's spray-dried mannitol has it."""
import dataclasses
import json
from pathlib import Path

from rua.host2 import tool_stand as TS

INV = Path(TS.__file__).resolve().parent / "room" / "inventories"


@dataclasses.dataclass(frozen=True)
class Place:
    station: str = "bench"
    stand_origin: tuple = (0.0, 0.0, 0.9)
    spatula_dock: tuple = ((1.0, 0.10, 0.903), "rs")
    microspatula_dock: tuple | None = ((1.0, 0.172, 0.905), "rm")
    spoon_dock: tuple = ((1.02, 0.09, 0.901), "ro")


def test_two_tools_change_holes_and_keep_their_height_and_turn():
    p = TS.swapped(Place(), [["spatula", "microspatula"]])
    assert p.spatula_dock == ((1.0, 0.172, 0.903), "rs") and p.microspatula_dock == ((1.0, 0.10, 0.905), "rm")
    assert p.spoon_dock == Place().spoon_dock


def test_without_the_field_or_without_one_of_the_two_nothing_moves():
    p = Place()
    assert TS.swapped(p, []) is p and TS.swapped(p, None) is p
    q = Place(microspatula_dock=None)
    assert TS.swapped(q, [["spatula", "microspatula"]]) is q


def test_the_field_stands_in_lab_5s_mannitol_room_and_only_that_room_file_brings_it(monkeypatch):
    a = json.loads((INV / "l6_lab5_spray_dried_mannitol.aside.json").read_text())
    assert a["tool_swap"] == {"bench": [["spatula", "microspatula"]]}
    assert "tool_swap" not in json.loads((INV / "l6_lab5_spray_dried_mannitol.json").read_text())
    assert a["held_on_rod"] == {"spatula": 10}          # 04:55: the field (host2/held_on_rod.py): held 5 mm nearer to the spoon, on the rod and not half on the blade
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "l6_lab5_spray_dried_mannitol=aside")
    assert TS.alone()
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "l6_lab1_gc_monitored_ester=tools")
    assert not TS.alone()


def test_the_step_list_stays_the_one_of_the_room_aside():
    from rua.rl_lab import fleet
    f = fleet.verbs_file("l6_lab5_spray_dried_mannitol", {"HOST2_ROOM_INVENTORY": "l6_lab5_spray_dried_mannitol=aside"})
    assert "_aside" in f.name                       # its numbers differ from k 43 on
