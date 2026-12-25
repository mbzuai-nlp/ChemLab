"""12-20 lab-level tasks on host2 (no simulator, no model): the index-free lab-task session against the stand-in host.

* the whole gold command list of l6_lab1_gc_monitored_ester runs to TASK_FINISHED with every verb judged success -> every
  milestone met, score 1.0, every robot verb went to the host as one step;
* one verb judged failed (the H2 valve) -> only the milestone that rests on it fails and the record says where;
* a physical end read-out that disagrees with the text world (a bottle not at its home place) takes that milestone's credit;
* the host's lab-task routes: TASK_FINISHED after the last command, unknown class refused, no step index involved;
* the worklist file (checks/room/lab1_gc_ester_verbs.json) is consistent; the new code names no robot.
The two whole-task runs are separate processes (the L6 lab inventory switch is per process), run side by side."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_gc_monitored_ester"
PY = sys.executable
NEW_FILES = ["rua/host2/labtask/" + f for f in ("__init__.py", "expand.py", "executor.py", "compile.py", "milestones.py", "scene_port.py",
                                                 "host_side.py", "run.py", "standin_host.py", "standin_run.py")]
STOCK = "bottles back at their own places, capped (the standard in the fridge)"
H2 = "GC flame and H2 off before the H2 cylinder was closed; no flame-out"


def _env():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CHEMLAB_INVENTORY", None)
    env.pop("CHEMLAB_INVENTORY_STATE", None)
    return env


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    needs.lab()
    d = tmp_path_factory.mktemp("labtask")
    jobs = {"ok": ["--rescore", 'acetic_acid_100ml={"place": "hood_pad:P3", "capped": true}'],
            "valve": ["--fail", "valve"]}
    procs = {k: subprocess.Popen([PY, "-B", "-m", "rua.host2.labtask.standin_run", "--task", TASK, "--out", str(d / k)] + extra,
                                 cwd=str(ROOT), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for k, extra in jobs.items()}
    out = {}
    for k, p in procs.items():
        log, _ = p.communicate(timeout=1500)
        assert p.returncode == 0, log[-3000:]
        out[k] = json.loads((d / k / "labtask.json").read_text())
    return out


def test_gold_list_runs_to_task_finished_with_every_milestone(runs):
    r = runs["ok"]
    assert r["end"] == "task_finished" and r["task_finished"] is True and r["failed_at"] is None
    assert r["finish"]["code"] == "TASK_FINISHED"
    assert r["chemlab"]["passed"] is True
    sc = r["score"]
    assert sc["score"] == 1.0 and sc["score_text"] == 1.0
    assert all(m["met"] for m in sc["milestones"]) and len(sc["milestones"]) == 13
    # every robot verb reached the host as one step, judged by its own class; base moves are explicit
    assert len(r["verbs"]) == r["port_rows"] == len(r["host_rows"][0]["verbs"]) > 300
    assert all(v["verdict"]["success"] for v in r["verbs"])
    classes = {v["verb_class"] for v in r["verbs"]}
    assert {"base", "pick", "place", "uncap", "recap", "pipette", "pour", "valve", "door", "press"} <= classes
    # the physical milestones got their end read-out and agreed
    phys = [m for m in sc["milestones"] if m["kind"] == "readout"]
    assert len(phys) == 3 and all(not m["physical"]["disagree"] for m in phys)


def test_one_failed_verb_fails_its_milestone_and_is_located(runs):
    r = runs["valve"]
    f = r["failed_at"]
    assert f["verb_class"] == "valve" and f["item"] == "cyl_h2_1" and f["code"] == "VALVE_FAILED"
    assert f["command"].strip() == "r robot valve cyl_h2_1 close" and f["station"] == "gas_cabinet_flammable"
    bad = [m["name"] for m in r["score"]["milestones"] if not m["met"]]
    assert bad == [H2]
    assert r["score"]["score"] < 1.0 and r["task_finished"] is True          # the remaining commands still ran


def test_physical_readout_disagreeing_takes_the_credit(runs):
    sc = runs["ok"]["rescored"]
    bad = [m for m in sc["milestones"] if not m["met"]]
    assert [m["name"] for m in bad] == [STOCK]
    assert "acetic_acid_100ml" in bad[0]["physical"]["disagree"] and bad[0]["met_text"] is True
    assert sc["score"] < 1.0


def test_worklist_file_is_consistent():
    d = json.loads((ROOT / "rua/host2/checks/room/lab1_gc_ester_verbs.json").read_text())
    t = d["totals"]
    verbs = [v for c in d["commands"] for v in c["verbs"]]
    assert t["commands"] == len(d["commands"]) == d["gold_run"]["commands"] and d["gold_run"]["passed"] is True
    assert t["robot_verbs"] == len(verbs) == sum(t["verbs_by_class"].values())
    assert t["commands_needing_robot"] == sum(1 for c in d["commands"] if c["verbs"])
    # an explicit base move before every change of room station; never a base to where the body already stands
    at = d["start_station"]
    for v in verbs:
        if v["verb_class"] == "base":
            assert v["station"] != at
            at = v["station"]
        else:
            assert v["station"] == at, v
            if v.get("stations"):
                at = v["stations"][-1]


def test_host_routes_finish_and_refusals(tmp_path):
    from rua.host2.client import HostError
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask import standin_host as SH
    h = SH.StandInHost(SP.StandInPort(), str(tmp_path))
    with pytest.raises(HostError) as e:
        h.post("/rua/labtask/open", {"task": "l4_gc_calibration_curve_1"})
    assert e.value.body["error"] == "CONTRACT"
    ep = h.post("/rua/labtask/open", {"task": TASK, "start_station": "pads_bench"})["ep"]
    with pytest.raises(HostError) as e:
        h.post("/rua/labtask/verb", {"ep": ep, "spec": {"verb_class": "teleport"}})
    assert e.value.body["error"] == "CONTRACT"
    st = h.post("/rua/labtask/verb", {"ep": ep, "spec": {"verb_class": "base", "verb": "base", "args": ["pads_storage"],
                                                         "station": "pads_storage", "instruction": "Move the robot to pads_storage."}})
    assert st["verb_class"] == "base" and st["instruction"].startswith("Move") and st["labtask"] is True
    assert h.post("/rua/act", {"ep": ep, "action": {"control": "done"}})["outcome"]["status"] == "done"
    assert h.post("/rua/labtask/end_verb", {"ep": ep})["verdict"]["success"] is True
    with pytest.raises(HostError) as e:
        h.post("/rua/next", {"ep": ep})
    assert e.value.body["error"] == "CONTRACT"
    assert h.post("/rua/labtask/finish", {"ep": ep})["code"] == "TASK_FINISHED"
    with pytest.raises(HostError) as e:
        h.post("/rua/labtask/verb", {"ep": ep, "spec": {"verb_class": "pick"}})
    assert e.value.body["error"] == "TASK_FINISHED" and e.value.status == 409
    c = h.post("/rua/close", {"ep": ep})
    assert c["task_finished"] is True and [s["verb_class"] for s in c["steps"]] == ["base"]
    assert (tmp_path / "rua_episodes" / ep / "labtask.json").is_file()


def test_lab_task_code_names_no_robot():
    words = ("unitree", "g1d", "g1_d", "g1-d", "h2plus", "h2_plus", "h2 plus", "dex3", "franka", "panda")
    for f in NEW_FILES:
        text = (ROOT / f).read_text().lower()
        assert not [w for w in words if w in text], (f, [w for w in words if w in text])
