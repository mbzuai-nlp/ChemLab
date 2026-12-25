"""rua/rl_lab/lists_agree.py: the driver's own list of verbs is the plan's list (12-23: run3's sensitiser counted by the list of another room, 137 of 418 rows carried another verb's number)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "rua/rl_lab"), str(REPO)]
import lists_agree as LA  # noqa: E402

LAB4 = "l6_lab4_sensitiser_qc_photoox"
ROOMS = "l6_lab1_gc_monitored_ester=tools,l6_lab2_water_panel=icbench11,l6_lab4_sensitiser_qc_photoox=reactor"


def plan(env=None, **slot):
    return {"slots": {"25": {"card": 4, "port": 19125, "driver": {"task": LAB4}, **slot}, "1": {"card": 4, "port": 19101}}, "driver": {"task": "l6_lab1_gc_monitored_ester"},
            "host_env": {"HOST2_ROOM_INVENTORY": ROOMS, **(env or {})}, "policy": ["http://127.0.0.1:1/v1"]}


def test_every_room_and_task():
    for t in LA.FL.VERBS:
        p = plan()
        p["slots"]["25"]["driver"]["task"] = t
        assert set(LA.check(p).values()) == {""}, t
        assert LA.check(dict(p, host_env={})) == {k: "" for k in LA.check(p)}


def test_the_fault_of_run3_is_seen(monkeypatch):
    monkeypatch.setattr(LA, "ASK", LA.ASK.replace("import json, sys;", "import json, sys, os; os.environ.pop('HOST2_ROOM_INVENTORY', None);"))      # what places.of_task did: the room not looked at
    x = LA.check(plan())
    assert x["l6_lab1_gc_monitored_ester"] == "" or "part at" in x["l6_lab1_gc_monitored_ester"]
    assert "they part at verb" in x[LAB4]


def test_a_start_behind_the_list():
    n = len(LA.plans_list(plan(), LAB4)[1])
    assert "behind the end" in LA.check(plan(start_verb=n + 1))[LAB4]
    assert LA.check(plan(start_verb=n, stop_verb=n + 1))[LAB4] == ""


def test_records(tmp_path):
    p, vs = plan(), LA.plans_list(plan(), LAB4)[1]
    d = tmp_path / "drivers/slot25"
    d.mkdir(parents=True)
    rows = [{"n": 5, "round": 1, "instruction": vs[4][1]}, {"n": 0, "round": 1, "instruction": "not in the list"}, {"n": 6, "round": 2, "instruction": "another verb"}]
    (d / "verbs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"n": 7, "rou')
    n, wrong, first = LA.records(tmp_path, p)[LAB4]
    assert (n, wrong) == (2, 1) and "another verb" in first


def test_the_start_asks_it():
    s = (REPO / "rua/rl_lab/start_run.sh").read_text()
    assert s.index("fleet.py plan") < s.index("lists_agree.py") < s.index("--hosts-only")
