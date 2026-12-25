"""lab 1's ester with the room variant "near" (HOST2_ROOM_INVENTORY=l6_lab1_gc_monitored_ester=near) = "tools" with the two vessels of every pipetting and the pipette stand within one hand's reach."""
import json
import math
import re
from pathlib import Path

import pytest

from rua.host2.room import gold as G
from rua.rl_lab import fleet as F

ROOM = Path(G.__file__).resolve().parent
CHK, T = ROOM.parent / "checks" / "room", "l6_lab1_gc_monitored_ester"
inv = lambda v: json.loads((ROOM / "inventories" / f"{T}.{v}.json").read_text())      # noqa: E731
doc = lambda n: json.loads((CHK / f"{n}_verbs.json").read_text())      # noqa: E731
verbs = lambda n: [v for c in doc(n)["commands"] for v in c["verbs"]]      # noqa: E731
LISTS = {"near": ("0", "0"), "near_sampler": ("1", "0"), "near_leaves": ("0", "1"), "near_sampler_leaves": ("1", "1")}


def test_the_same_things_only_places_differ():
    a, b = inv("tools"), inv("near")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} <= {"about", "arrange", "gold_changes", "pads", "tools", "uses"}
    assert a["items"] == b["items"] and a["add"] == b["add"] and a["record_shift"] == b["record_shift"]
    ours = [r[0] for r in b["gold_changes"][-4:]]
    assert ours == ["r robot uncap hexane_250ml_gc", "r robot place hood_pad:P4", "r robot place hood_pad:P2", "r robot pick $V\nr robot place hood_pad:P1"]
    assert {k: v for k, v in a["tools"].items() if k != "pads_bench"} == {k: v for k, v in b["tools"].items() if k != "pads_bench"}


@pytest.mark.parametrize("n", LISTS)
def test_every_list_is_a_whole_answer_with_the_same_amounts(n):
    d = doc("lab1_gc_ester_" + n)
    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0
    said = [v["instruction"] for v in verbs("lab1_gc_ester_" + n)]
    amounts = sorted(re.search(r"([\d.]+ m?L) from (\S+) into (\S+?)\.$", x).groups() for x in said if x.startswith("Pipette"))
    want = sorted([("5 mL", "isoamyl_alcohol_250ml", "hs_vial_20ml_1"), ("5 mL", "acetic_acid_100ml", "hs_vial_20ml_1"), ("0.2 mL", "h2so4_96_100ml", "hs_vial_20ml_1"), ("0.3 mL", "dodecane_100ml", "bottle_100ml_1")]
                  + [("10 mL", "hexane_250ml_gc", "bottle_100ml_1")] * 3 + [("1 mL", "hexane_250ml_gc", "vial_2ml_1"), ("1 mL", "gc_cal_isoamyl_acetate", "vial_2ml_1"), ("1.6 mL", "hexane_250ml_gc", "vial_2ml_2"), ("0.4 mL", "gc_cal_isoamyl_acetate", "vial_2ml_2")]
                  + [("1.9 mL", "bottle_100ml_1", f"vial_2ml_{i}") for i in (3, 4, 5, 6)] + [("0.1 mL", "hs_vial_20ml_1", f"vial_2ml_{i}") for i in (3, 4, 5, 6)])
    assert amounts == want
    assert said[-1:] and [x for x in said if "hexane_250ml_gc at" in x] == ["Place hexane_250ml_gc at analysis_pad:P6.", "Place hexane_250ml_gc at ws_gc:P2."]      # brought, and taken back


def test_the_fleet_takes_the_variants_own_list():
    for n, (s, r) in LISTS.items():
        assert F.verbs_file(T, {"HOST2_ROOM_INVENTORY": f"{T}=near", "HOST2_GC_SAMPLER": s, "HOST2_RIGHT_LEAF": r}).name == f"lab1_gc_ester_{n}_verbs.json"


def test_no_pipetting_goes_further_than_half_a_metre():
    at = {k.split(" ", 1)[1]: v for st in inv("near")["arrange"].values() for k, v in st["at"].items() if k.startswith("pad ")}
    at.update({"mt_xpr204e:pan": [0.907, 14.672], "radleys_mya4:zone_2": [13.518, 1.839]})                      # read in the simulator (an earlier version): the pan, the Mya 4's second place
    where, far = {}, {}
    for v in verbs("lab1_gc_ester_near_sampler"):
        if v["verb_class"] == "place":
            where[v["item"]] = str(v["target"])
        elif v["verb_class"] == "pipette":
            a, b = re.search(r"from (\S+) into (\S+?)\.$", v["instruction"]).groups()
            far[(a, b)] = math.dist(at[where[a]][:2], at[where[b]][:2])
    assert len(far) == 17 and max(far.values()) < 0.5, far
