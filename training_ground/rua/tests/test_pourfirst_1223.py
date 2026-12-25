"""the water panel's room variant "pourfirst" (HOST2_ROOM_INVENTORY=l6_lab2_water_panel=pourfirst): the IC blank is drawn from a tube
that was filled from the stock bottle first, not from the bottle (rua/host2/room/inventories/l6_lab2_water_panel.pourfirst.json)."""
import json
from pathlib import Path

from rua.host2.room import gold as G

ROOM = Path(G.__file__).resolve().parent
INV = ROOM / "inventories"
VERBS = ROOM.parent / "checks" / "room" / "lab2_water_panel_pourfirst_verbs.json"


def test_the_variant_is_the_base_room_plus_one_tube_and_three_lines():
    a, b = json.loads((INV / "l6_lab2_water_panel.json").read_text()), json.loads((INV / "l6_lab2_water_panel.pourfirst.json").read_text())
    assert set(b["items"]) - set(a["items"]) == {"qtube15_8"} == set(b["add"]) - set(a["add"])
    assert b["items"]["qtube15_8"]["location"] == {"place": "quant_rack", "position": "Q8"} and ["qtube15_8", "quant_rack:Q8", "pads_analysis"] in b["uses"]
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"items", "add", "uses", "gold_changes", "notes"}
    assert len(b["gold_changes"]) == 3 and not a.get("gold_changes")


def test_the_gold_as_this_room_plays_it():
    table = json.loads((INV / "l6_lab2_water_panel.pourfirst.json").read_text())["gold_changes"]
    script = "\n".join(["rq robot uncap $WI", "J=$(ic_start $WI syringe_2ml_1)", "  " + table[1][0], "  done", "    " + table[2][0]])
    out = G.changed(script, table).split("\n")
    i = out.index("rq robot uncap qtube15_8")
    assert out[i + 1] == "rq robot pipette --from $WI --to qtube15_8 --volume 10mL"                    # the portion, by the pipetting the task has anyway
    assert out[i + 2] == "rq robot pipette --from qtube15_8 --to syringe_2ml_1 --volume 1.5mL"          # the amount injected is the task's own
    assert out[i + 3] == "rq robot recap qtube15_8" and "J=$(chemlab run $IC run --json | jq -r .job)" in out
    assert not any("--from $WI --to syringe" in x or "ic_start $WI" in x for x in out)                 # nothing is drawn from the stock bottle
    assert any("qtube15_8:Q8" in x for x in out) and any("value: 87.2" in x for x in out) and not any("78.7" in x for x in out)


def test_the_verb_list_of_the_variant():
    d = json.loads(VERBS.read_text())
    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0 and d["totals"]["robot_verbs"] == 294
    draws = [v for c in d["commands"] for v in c["verbs"] if v.get("verb_class") == "pipette" and str(v.get("target", "")).startswith("syringe_2ml")]
    assert len(draws) == 4 and all(str(v.get("item", "")).startswith("qtube15_") for v in draws)       # every syringe is filled from a tube
