"""the campaign's room variant "hood_bench" (HOST2_ROOM_INVENTORY=l6_lab1_acetanilide_campaign=hood_bench) = "hood" + one change of the answer: the weighed product vial is set down on the
bench before the reagent cabinet is opened, and taken from there.  In "hood" the cabinet is opened first and the robot goes back to the balance beside it: the open leaf bars that way (220 N)."""
import json
from pathlib import Path

from rua.host2.room import gold as G
from rua.rl_lab import fleet as F

ROOM = Path(G.__file__).resolve().parent
INV, CHK, T = ROOM / "inventories", ROOM.parent / "checks" / "room", "l6_lab1_acetanilide_campaign"


def inv(x):
    return json.loads((INV / f"{T}{x}.json").read_text())


def said(name):
    return [v["instruction"] for c in json.loads((CHK / name).read_text())["commands"] for v in c["verbs"]]


def test_one_change_of_the_answer_and_nothing_else():
    a, b = inv(".hood"), inv(".hood_bench")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"gold_changes", "notes"}
    assert b["gold_changes"][:-1] == a["gold_changes"]
    old, new = [x.split("\n") for x in b["gold_changes"][-1][:2]]
    assert [x for x in new if x not in ("r robot place bench_pad:P1",)] == old[:2] + ["r robot pick $PV"] + old[2:]      # one more pick, one place; the rest line by line as it was
    assert ["hs_vial_20ml_3", "bench_pad:P1", "pads_bench"] in b["uses"]                                               # the vial stood there before


def test_no_walk_to_the_balance_past_the_open_cabinet():
    got = said("lab1_acetanilide_hood_bench_verbs.json")
    d = json.loads((CHK / "lab1_acetanilide_hood_bench_verbs.json").read_text())["gold_run"]
    assert d["passed"] and d["score"] == 1.0
    opened = False
    for x in got:
        opened = True if x.startswith("Open the door of reagent_cabinet") else False if x.startswith("Close the door of reagent_cabinet") else opened
        assert not (opened and x == "Move the robot to mt_xpr204e."), x


def test_the_variant_has_its_own_list():
    assert F.verbs_file(T, {"HOST2_ROOM_INVENTORY": f"{T}=hood_bench"}).name.startswith("lab1_acetanilide_hood_bench")
