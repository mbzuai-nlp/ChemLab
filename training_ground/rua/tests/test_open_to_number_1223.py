"""An "open the door to N" step names one number: the sentence the model reads, the facts' "Asked:" and the judge's goal, in every written verb list of the ten
whole-lab tasks, with the balances' real door travel (host2/balance_repairs.py) on and off."""
import json
import math
import re
import sys
import types

import pytest

from rua.host2 import balance_repairs as BR
from rua.rl_lab import fleet as FL
from rua.skills import _facts as AF
from rua.skills.door import judge as J

NUMBER = re.compile(r" to (-?[\d.]+) (m|rad)\.")
ROOT = {t: re.sub(r"_verbs(_v2)?\.json$", "", f.name) for t, f in FL.VERBS.items()}
LISTS = sorted({f for t, first in FL.VERBS.items() for f in [first, *first.parent.glob(f"{ROOT[t]}*_verbs*.json")]})


@pytest.fixture(autouse=True)
def _tolerances(monkeypatch):
    """The simulator's module the judge takes its two tolerances from (it imports Isaac)."""
    G = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")
    G.SLIDE_TOL_M, G.SWING_TOL_RAD = 0.006, 0.06
    P, E = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    P.chemlab_embodied, E.gestures = E, G
    for n, m in (("matterix_tasks", P), ("matterix_tasks.chemlab_embodied", E), ("matterix_tasks.chemlab_embodied.gestures", G)):
        monkeypatch.setitem(sys.modules, n, m)


def steps(x):
    if isinstance(x, dict):
        if isinstance(x.get("gesture"), dict) and "verb_class" in x and NUMBER.search(x.get("instruction") or ""):
            yield x
        x = list(x.values())
    for y in x if isinstance(x, list) else ():
        yield from steps(y)


def as_the_host_has_it(row):
    row = json.loads(json.dumps(row))
    BR.verb_row(row)                                     # labtask/host_side.py does this with every row before anything reads it
    return row


def asked_in_facts(monkeypatch, row):
    monkeypatch.setattr(AF, "at", lambda *a, **k: "here")
    monkeypatch.setattr(AF, "way", lambda *a, **k: "there")
    monkeypatch.setattr(AF, "part_force", lambda *a, **k: "")
    g, slide = row["gesture"], row["gesture"]["kind"] == "slide"
    part = {"type": "prismatic" if slide else "revolute", "v": 0.0, "lo": 0.0, "hi": None, "axis": [1.0, 0.0, 0.0], "point": [0.0, 0.0, 0.0]}
    line = AF.door_lines(None, row["instrument"], "j", float(g["target"]), J.tolerance(g), "The door", part)[0]
    return re.search(r"Asked: (\S+ (?:mm|deg))", line).group(1)


def the_same(facts, said, unit) -> bool:
    """The facts give whole mm and deg, the sentence three decimals of m or rad (1.562 rad is 89.5 deg, told as 90): the same up to that rounding."""
    n, u = facts.split()
    return u == ("mm" if unit == "m" else "deg") and abs(float(n) - (1e3 * said if unit == "m" else math.degrees(said))) <= 0.55


def judged(row, value):
    runner = types.SimpleNamespace(joint_value=lambda iid, joint: value)
    inner = types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=runner))
    return J.check_door(inner, {"gesture": row["gesture"], "instrument": row["instrument"], "door_v0": 0.0 if value else 0.05})


def test_the_ten_tasks_are_all_there():
    assert len(FL.VERBS) == 10 and len(LISTS) >= 10 and all(f.is_file() for f in LISTS)
    assert sum(1 for f in FL.VERBS.values() for _ in steps(json.loads(f.read_text())["commands"])) >= 150


@pytest.mark.parametrize("real_travel", ["1", "0"])
def test_sentence_facts_and_judge_name_one_number(monkeypatch, real_travel):
    for e in BR.ENVS.values():
        monkeypatch.setenv(e, real_travel)
    seen, wrong = {}, []
    for f in LISTS:
        for row in map(as_the_host_has_it, steps(json.loads(f.read_text())["commands"])):
            g = row["gesture"]
            said, unit = NUMBER.search(row["instruction"]).groups()
            typ = "prismatic" if unit == "m" else "revolute"
            facts, verdict = asked_in_facts(monkeypatch, row), judged(row, float(said))
            seen[row["instrument"], row["instruction"].split()[0], said] = facts
            if (typ == "prismatic") != (g["kind"] == "slide") or not the_same(facts, float(said), unit) or verdict["goal"] != g["target"] or abs(verdict["goal"] - float(said)) > 6e-4 or not verdict["success"]:
                wrong.append((f.name, row.get("k"), row["instruction"], facts, verdict["goal"], verdict["code"]))
    assert not wrong, wrong[:5]
    assert seen["mt_xpr204e", "Open", "0.150" if real_travel == "1" else "0.109"] == ("150 mm" if real_travel == "1" else "109 mm")


def test_the_old_number_does_not_pass_where_the_door_goes_further(monkeypatch):
    """Without this the test above would say nothing about the judge."""
    monkeypatch.setenv(BR.ENV, "1")
    row = as_the_host_has_it({"verb_class": "door", "instrument": "mt_xpr204e", "instruction": "Open the door_top of mt_xpr204e to 0.109 m.",
                              "gesture": {"kind": "slide", "part": "door_top", "target": 0.109, "joint": "door_top_joint"}})
    assert row["instruction"].endswith("0.150 m.") and judged(row, 0.150)["success"] and not judged(row, 0.109)["success"]


def test_every_way_a_row_reaches_the_host_goes_through_the_one_place():
    src = (FL.REPO / "rua/host2/labtask/host_side.py").read_text()
    assert src.count("BR.verb_row(") >= 2
