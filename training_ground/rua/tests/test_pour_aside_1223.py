"""what is weighed on the balance leaves the pan for the pour out of a big bottle (room variants "acidrack" of the ICP calibration and "aside" of the spray-dried mannitol)."""
import json
import re
from pathlib import Path

import pytest

from rua.host2.room import gold as G
from rua.rl_lab import fleet as F

INV = Path(G.__file__).resolve().parent / "inventories"
ROOMS = Path(F.__file__).resolve().parents[1] / "host2" / "checks" / "room"
ICP, MAN = "l6_lab2_icp_calibration", "l6_lab5_spray_dried_mannitol"
OLD = {ICP: ("caprack", "lab2_icp_calibration_verbs.json"), MAN: (None, "lab5_spray_dried_mannitol_parts_verbs.json")}
NEW = {ICP: ("acidrack", "lab2_icp_calibration_acidrack_verbs.json"), MAN: ("aside", "lab5_spray_dried_mannitol_aside_parts_verbs.json")}


def inv(task, v=None):
    return json.loads((INV / f"{task}{'.' + v if v else ''}.json").read_text())


def said(name):
    return [v["instruction"] for c in json.loads((ROOMS / name).read_text())["commands"] for v in c.get("verbs") or []]


@pytest.mark.parametrize("task", [ICP, MAN])
def test_the_room_is_the_one_it_starts_from_but_for_the_pours(task):
    a, b = inv(task, OLD[task][0]), inv(task, NEW[task][0])
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"about", "gold_changes"} | ({"tool_swap", "held_on_rod"} if task == MAN else set())       # tool_swap, held_on_rod: 12-25, the short spatula's hole and where it is held (test_tool_swap_1225)
    assert [r[0] for r in a["gold_changes"]] == [r[0] for r in b["gold_changes"]]                          # the same lines of the answer are replaced
    other = [(x, y) for x, y in zip(a["gold_changes"], b["gold_changes"]) if x != y]
    assert len(other) == (2 if task == ICP else 1) and all("robot pour --to" in x[0] for x, _y in other)
    for x, y in other:                                                                                  # what the present line does is all still there, in its order; new is only the vessel's way off the pan and back
        have, i = [ln.strip() for ln in y[1].split("\n")], 0
        for ln in x[1].split("\n"):
            i = have.index(ln.strip(), i) + 1
        extra = [ln.split()[2] for ln in have if ln not in x[1].split("\n")]
        assert extra == ["pick", "place", "pick", "place"]


@pytest.mark.parametrize("task", [ICP, MAN])
def test_no_big_bottle_is_poured_over_the_pan(task):
    d, on, last = json.loads((ROOMS / NEW[task][1]).read_text()), {}, None
    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0
    amounts = lambda f: sorted(re.findall(r"(?:Pour|Pipette|Add) ([\d.]+ \w+) (?:from|of) (\S+)", " ".join(said(f))))      # noqa: E731
    assert amounts(NEW[task][1]) == amounts(OLD[task][1])                                                # the same pours and pipettings, to the millilitre
    seen = 0
    for s in said(NEW[task][1]):
        if m := re.match(r"Place (\S+) at (\S+)\.$", s):
            on[m[1]] = m[2]
        elif m := re.match(r"Pick up (\S+)\.$", s):
            on.pop(m[1], None)
        elif m := re.match(r"Pour .* from (acid_2pct_bench|water_purified_1l) .*into (\S+)\.$", s):
            assert on.get(m[2]) not in (None, "mt_xpr204e:pan")
            seen, last = seen + 1, m[2]
        elif s.startswith("Press the key_door") and last:                                                 # and it is back on the pan before the doors close for the reading
            assert on.get(last) == "mt_xpr204e:pan"
            last = None
    assert seen == 2                                                                                      # ICP: 45 and 30 mL; mannitol: 49.97 mL and the 10 mL of rinse at the dryer


def test_no_cap_is_turned_on_the_pan_of_the_icp_task():
    on = {}
    for s in said(NEW[ICP][1]):
        if m := re.match(r"Place (\S+) at (\S+)\.$", s):
            on[m[1]] = m[2]
        elif m := re.match(r"(?:Uncap|Recap) (qtube50_\d)\.$", s):
            assert on[m[1]] != "mt_xpr204e:pan"


@pytest.mark.parametrize("task", [ICP, MAN])
def test_the_training_finds_the_list(task):
    env = {"HOST2_ROOM_INVENTORY": f"{task}={NEW[task][0]}", "HOST2_HAND_PARTS": "1"}
    assert F.verbs_file(task, env).name == NEW[task][1]
    assert F.verbs_file(task, {"HOST2_HAND_PARTS": "1"}).name == OLD[task][1]                               # nobody asks for it: as before
    n = json.loads((ROOMS / NEW[task][1]).read_text())["totals"]["robot_verbs"]
    assert n == len(said(NEW[task][1])) == {ICP: 299, MAN: 178}[task]
