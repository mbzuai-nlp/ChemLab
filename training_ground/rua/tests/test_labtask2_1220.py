"""12-20 lab-task round 2 (no simulator, no model): instrument operations mapped from the build's own asset, what a failed verb
leaves behind, the resolved place targets.

* GC 8890B lid.set_angle (the oven door) -> the door pack through the build's own _door_to and the executor's index_gesture;
  the asset facts it rests on are read from the build (URDF joint, contract component);
* the operations with no physical counterpart stay text-side, each with its reason;
* worklist v2 (checks/room/lab1_gc_ester_verbs_v2.json) is consistent and differs from v1 only by the oven-door verbs and the
  base moves they need;
* a failed verb: the refusal tells what was not achieved; the objects are where the read-out says (a later pick works from there);
  after a failed base move the next verb gets an explicit base move."""
from rua import where as WH
from rua.tests.start_default import live_lists
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(f"{WH.SNAPSHOT}")
GC_ASSET = BUILD / "chemsim/assets/basic40_batch02/t3_analytical/agilent_gc8890b"
V1 = ROOT / "rua/host2/checks/room/lab1_gc_ester_verbs.json"
V2 = ROOT / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json"
TASK = "l6_lab1_gc_monitored_ester"


@pytest.fixture(scope="module")
def planner():
    if not BUILD.is_dir():
        pytest.skip("default build not on this machine")
    from rua.isaac import index as IX
    return IX._ops()


def test_asset_gesture_rests_on_the_builds_own_asset(planner):
    from matterix_tasks.chemlab_embodied import instrument_ops as IO

    from rua.host2.labtask import expand as EXP
    a = EXP.ASSET_GESTURES[("agilent_gc8890b", "lid.set_angle")]
    j = {x.get("name"): x for x in ET.parse(GC_ASSET / "model.urdf").getroot().iter("joint")}[a["joint"]]
    assert j.get("type") == "revolute" and float(j.find("limit").get("upper")) == pytest.approx(1.92)
    con = json.loads((GC_ASSET / "asset.contract.json").read_text())
    assert "lid.set_angle" in con["components"]["oven_door"]["capability_ids"]
    assert a["state"] in con["state_slots"]
    assert ("agilent_gc8890b", "lid.set_angle") not in IO.OPS            # the planner itself has no gesture for it
    assert callable(getattr(IO, a["fn"]))                                 # the build's own gesture function


def test_lid_set_angle_becomes_a_door_verb(planner, monkeypatch):
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    state = {"lid.angle_rad": 0.0}
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: dict(state))
    ex = EXP.Expander(world=None, gesture_planner=planner)
    out = ex.instrument_op("agilent_gc8890b", {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": 1.4}}],
                                               "verb": "open"})
    assert len(out) == 1 and not ex.symbolic
    v = out[0]
    assert v["verb_class"] == "door" and v["source"] == "asset gesture" and v["capability"] == "lid.set_angle"
    assert v["gesture"]["joint"] == "oven_door_joint" and v["gesture"]["target"] == pytest.approx(1.4)
    assert v["instruction"].startswith("Open the oven_door of agilent_gc8890b")
    # the door already there (within the build's 0.02 rad): nothing to do, and nothing text-only either
    state["lid.angle_rad"] = 1.39
    assert ex.instrument_op("agilent_gc8890b", {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": 1.4}}]}) == []
    assert not ex.symbolic
    out = ex.instrument_op("agilent_gc8890b", {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": 0.0}}]})
    assert out[0]["gesture"]["target"] == 0.0 and out[0]["instruction"].startswith("Close")


@pytest.mark.parametrize("iid,cap,args", [("agilent_gc8890b", "sample.load", {"vial_id": "v"}), ("agilent_gc8890b", "run.start", {}),
                                          ("agilent_gc8890b", "method.configure", {}), ("radleys_mya4", "stirring.set_enabled", {"enabled": True}),
                                          ("radleys_mya4", "thermal.set_temperature", {"temperature_K": 388.15})])
def test_ops_without_a_physical_counterpart_stay_text_side_with_a_reason(planner, monkeypatch, iid, cap, args):
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    monkeypatch.setattr(G, "runtime_state", lambda world, i: {})
    ex = EXP.Expander(world=None, gesture_planner=planner)
    assert ex.instrument_op(iid, {"calls": [{"capability": cap, "arguments": args}]}) == []
    assert len(ex.symbolic) == 1 and any("text-side: " in n for n in ex.symbolic[0]["notes"])


@live_lists
def test_worklist_v2():
    d1, d2 = json.loads(V1.read_text()), json.loads(V2.read_text())
    t = d2["totals"]
    verbs = [v for c in d2["commands"] for v in c["verbs"]]
    assert d2["gold_run"]["passed"] is True and t["robot_verbs"] == len(verbs) == sum(t["verbs_by_class"].values())
    assert t["asset_gesture_verbs"] == {"agilent_gc8890b lid.set_angle -> door": 24}
    assert t["text_side_ops"] == 24 and all(s.get("text_side_because") for s in d2["symbolic_instrument_ops"])
    assert {(s["instrument"], s["capability"]) for s in d2["symbolic_instrument_ops"]} == {
        ("agilent_gc8890b", c) for c in ("sample.load", "run.start", "method.configure", "thermal.set_temperature")} | {
        ("radleys_mya4", c) for c in ("stirring.set_enabled", "stirring.set_speed", "thermal.set_enabled", "thermal.set_temperature")}
    # v1 and v2 differ only by the oven-door verbs and base moves; place targets now carry the text world's position
    v1 = [(v["verb_class"], v.get("item")) for c in d1["commands"] for v in c["verbs"] if v["verb_class"] != "base"]
    v2 = [(v["verb_class"], v.get("item")) for v in verbs if v["verb_class"] != "base" and v["source"] != "asset gesture"]
    assert v1 == v2
    assert all(":" in v["target"] for v in verbs if v["verb_class"] == "place")
    at = d2["start_station"]
    for v in verbs:
        if v["verb_class"] == "base":
            assert v["station"] != at
            at = v["station"]
        else:
            assert v["station"] == at, v
            if v.get("stations"):
                at = v["stations"][-1]


def test_refusal_message_states_what_was_not_achieved():
    from rua.host2.labtask.executor import refusal_message
    m = refusal_message({"verb_class": "place", "instruction": "Place vial_2ml_1 at analysis_pad:P1."}, "PLACE_FAILED")
    assert m == "not achieved: Place vial_2ml_1 at analysis_pad:P1 (the robot's place step was judged PLACE_FAILED)."
    low = m.lower()
    assert not any(w in low for w in ("try", "should", "instead", "hint", "grip", "approach"))


def test_station_after_a_failed_verb():
    from rua.host2.labtask import expand as EXP
    from rua.host2.labtask.executor import LabTaskExecutor
    ex = LabTaskExecutor()
    ex.ex = EXP.Expander(world=None, start_station="pads_bench")
    ex.ex.station = "ws_gc"
    ex._where_now({"verb_class": "base", "station": "ws_gc"}, {"code": "NOT_AT_STATION"})
    assert ex.ex.station is None                                     # not known: the next verb gets an explicit base move
    assert ex.ex._base_to("ws_gc", "pick")[0]["verb_class"] == "base"
    ex._where_now({"verb_class": "pick", "station": "ws_gc"}, {"code": "PICK_FAILED"})
    assert ex.ex.station == "ws_gc"


def test_timing_aid_is_off_by_default():
    import inspect

    from rua.host2.labtask import run as LR
    from rua.host2.labtask.executor import LabTaskExecutor
    assert LabTaskExecutor().timing_aid is False
    assert inspect.signature(LR.run_labtask).parameters["timing_aid_commit_failed"].default is False


C_PROG = r"""
import json, sys
from rua.host2 import step_session as SS
from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
fail = {"item": None}
def verdict(row):
    if row.get("verb_class") == "place" and fail["item"] is None:
        fail["item"] = row.get("item")
        return {"code": "PLACE_FAILED"}
    return True
port = SP.StandInPort(verdict=verdict, overrides={"hs_vial_20ml_1": {"place": "hood_pad:P3", "upright": True, "capped": False,
                                                                   "held": False}})
host = SH.StandInHost(port, sys.argv[2] + "/host")
keep = {}
def on_start(s):
    port.world = lambda: s.world
    keep["s"] = s
rec = LR.run_labtask(host, sys.argv[1], lambda _st: SS.StandIn(["```python\ndone()\n```"]), out_dir=sys.argv[2], on_start=on_start,
                     max_commands=40, log=lambda m: None)
w = keep["s"].world
steps = [json.loads(x) for x in open(sys.argv[2] + "/chemlab/steps.jsonl") if x.strip()]
reply = next(s.get("reply") for s in steps if s.get("exit") == 3)
picks = [v for v in rec["verbs"] if v["verb_class"] == "pick" and v["item"] == fail["item"]]
print(json.dumps({"failed_at": rec["failed_at"], "item": fail["item"], "reply": reply, "where": w.containers[fail["item"]].where(),
                  "picks": [(v["k"], v["station"], v["verdict"]["success"]) for v in picks], "end": rec["end"]}))
"""


def test_failed_place_leaves_the_object_where_physics_put_it(tmp_path):
    needs.lab()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CHEMLAB_INVENTORY", None)
    env.pop("CHEMLAB_INVENTORY_STATE", None)
    p = subprocess.run([sys.executable, "-B", "-c", C_PROG, TASK, str(tmp_path / "run")], cwd=str(ROOT), env=env, capture_output=True,
                       text=True, timeout=900)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["failed_at"]["verb_class"] == "place" and r["item"] == "hs_vial_20ml_1"
    assert "error[refused/PLACE_FAILED]: not achieved: Place hs_vial_20ml_1 at hood_pad:P1" in r["reply"]
    assert "hs_vial_20ml_1 is at hood_pad:P3" in r["reply"]                        # the side-effects line: where it really is
    # the gold goes on; its later pick of the vial is expanded and run from where the vial is
    later = [p for p in r["picks"] if p[0] > r["failed_at"]["k"]]
    assert later and all(ok for _k, _st, ok in later)


# ---------------------------------------------------------------------------------------------- E: command time / shell kept
E_PROG = r"""
import json, sys, time
from rua.host2.labtask import run as LR
from rua.host2.labtask.executor import StandInRunner
CMDS = ["f() { echo got-$X; }", "X=7", "exit 3", "f", "for i in 1 2 3; do sleep 1; done; echo loop-done"]
class T:
    name = "test"
    def __init__(self, task, session):
        self.i = 0
    def start(self, intro):
        pass
    def act(self, obs):
        self.i += 1
        return {"tool": "submit"} if self.i > len(CMDS) else {"tool": "bash", "command": CMDS[self.i - 1]}
class R(StandInRunner):
    def __init__(self):
        super().__init__(lambda s: True)
    def readout(self, names):
        return {}
rec = LR.run_labtask(None, sys.argv[1], None, out_dir=sys.argv[2], runner=R(), terminal=T, cmd_timeout_s=float(sys.argv[3]),
                     log=lambda m: None)
steps = [json.loads(x) for x in open(sys.argv[2] + "/chemlab/steps.jsonl") if x.strip()]
print(json.dumps({"replies": [s.get("reply") for s in steps], "commands": rec["commands"], "limit": rec["cmd_limit"]}))
"""


def _e_run(tmp_path, base_s):
    needs.lab()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CHEMLAB_INVENTORY", None)
    env.pop("CHEMLAB_INVENTORY_STATE", None)
    p = subprocess.run([sys.executable, "-B", "-c", E_PROG, TASK, str(tmp_path / "e"), str(base_s)], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_a_lost_shell_gets_the_sessions_functions_and_variables_back(tmp_path):
    r = _e_run(tmp_path, 600)
    rep = r["replies"]
    assert "a new shell" in rep[2] or "shell ended" in rep[2]                     # the shell really was lost
    assert "restored the session's functions, variables and directory" in r["commands"][2]["shell_restored"]
    assert "got-7" in rep[3]                                                      # function and variable work in the new shell
    assert r["limit"]["shell_limit"].startswith("lifted")


def test_time_outside_robot_verbs_is_the_limit(tmp_path):
    r = _e_run(tmp_path, 1.5)                                    # the 3 s loop has no robot verb: stopped by the driver budget
    last = r["commands"][-1]
    assert last.get("stopped", "").endswith("outside robot verbs (limit 2 s)") and "loop-done" not in r["replies"][-1]
    assert "got-7" in r["replies"][3]


def test_command_watch_counts_only_time_outside_verbs():
    from rua.host2.labtask.shellkeep import CommandWatch

    class Ex:
        verb_wall_s, verb_since = 0.0, None
    ex = Ex()
    w = CommandWatch(None, ex, base_s=10, verb_cap_s=100)
    w.t0, w.verb0 = 1000.0, 0.0
    ex.verb_wall_s = 500.0                                        # 500 s of robot verbs in a 505 s command: fine
    assert w.over(now=1505.0) is None
    assert "outside robot verbs" in w.over(now=1511.0)
    ex.verb_wall_s, ex.verb_since = 0.0, 1000.0                   # one verb in flight past its cap
    assert "one robot verb" in w.over(now=1101.0)
