"""12-21 lab-task round 3 (no simulator, no model): what a lab-task verb hands to its pack, and what a failed door / press tells the
text world.

* index_form: a lab-task verb gets the fields an index step of its class has (valve args [cylinder, open|close]; pour plan
  container / target; pick / uncap / recap args [container]; base args [station]); all 7 pours of the worklist name a source and a
  receiver the room inventory holds (round 2's v274 SCENE_BUILD_FAILED: KeyError 'None' = a pour row with no source);
* a failed door / press verb: the part's physical value is read out and the text world is told it (sash, storage door, balance
  draft-shield door key);
* a refused uncap is never followed by a robot recap of the same container in normal mode (the text world refuses the recap of a
  capped container before any robot verb)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_gc_monitored_ester"
WL = ROOT / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json"
INV = ROOT / "rua/host2/room/inventories/l6_lab1_gc_monitored_ester.json"
sys.path.insert(0, str(ROOT))


def _verbs():
    d = json.loads(WL.read_text())
    return [v for c in d["commands"] for v in c.get("verbs") or []]


def test_index_form_fills_the_index_fields():
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask.host_side import index_form

    port = SP.StandInPort()
    vs = _verbs()
    valve = index_form([v for v in vs if v["verb_class"] == "valve"][0], port)
    assert valve["args"] == ["cyl_h2_1", "close"]
    pick = index_form([v for v in vs if v["verb_class"] == "pick"][0], port)
    assert pick["args"] == [pick["item"]] and pick["container"] == pick["item"]
    base = index_form([v for v in vs if v["verb_class"] == "base"][0], port)
    assert base["args"] == [base["station"]]
    # never overrides what the verb already carries
    full = {"verb_class": "valve", "item": "cyl_h2_1", "target": "close", "args": ["cyl_h2_1", "close"], "plan": {"open": False}}
    assert index_form(full, port)["args"] == ["cyl_h2_1", "close"] and index_form(full, port)["plan"] == {"open": False}


def test_all_seven_pours_name_source_and_receiver():
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask.host_side import index_form

    inv = json.loads(INV.read_text())
    have = set(inv.get("items") or {}) | set(inv.get("add") or {}) | set(inv.get("bring") or {})
    pours = [index_form(v, SP.StandInPort()) for v in _verbs() if v["verb_class"] == "pour"]
    assert len(pours) == 7
    for p in pours:
        args, plan = p["args"], p["plan"]
        src = plan.get("container") or (args[0] if args else None)        # = rua/skills/pour/scene.py begin
        tgt = plan.get("target") or (args[1] if len(args) > 1 else None)
        assert src == p["item"] and tgt == p["target"] == "waste_org_rotavap", p
        assert src in have and tgt in have, (src, tgt)


PROG = r"""
import json, math, sys
from rua.host2 import step_session as SS
from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
which, out = sys.argv[1], __import__("os").path.abspath(sys.argv[2])
FAIL = {"sash": ("door", "esco_efa5uduvw"), "storage": ("door", "flammables_cabinet"), "press": ("press", "key_door_left"),
        "uncap": ("uncap", "isoamyl_alcohol_250ml")}[which]
OVR = {"sash": {"esco_efa5uduvw:sash": {"joint": {"sash_joint": 0.2}, "open": True}},
       "storage": {"flammables_cabinet": {"joint": {"door_left_joint": 0.7, "door_right_joint": 0.0}, "open": True}},
       "press": {"mt_xpr204e:door_left": {"joint": {"door_left_joint": 0.05}, "open": True}}, "uncap": {}}[which]
hit = {"k": None}
def verdict(row):
    key = row.get("instrument") if row.get("verb_class") == "door" else row.get("item")
    if row.get("verb_class") == FAIL[0] and key == FAIL[1] and (which == "uncap" or hit["k"] is None):
        hit["k"] = hit["k"] or row.get("n")
        return {"code": "DOOR_FAILED" if FAIL[0] == "door" else FAIL[0].upper() + "_FAILED"}
    return True
port = SP.StandInPort(verdict=verdict, overrides=OVR)
host = SH.StandInHost(port, out + "/host")
keep = {}
def on_start(s):
    port.world = lambda: s.world
    keep["s"] = s
    from chemlab.world import part_moves_world as PMW      # (imported only once the text world is up: the L6 inventory switch)
    _am = PMW.apply_measured
    def _rec(world, part, value):
        measured.append([part, value])
        return _am(world, part, value)
    PMW.apply_measured = _rec
measured = []
rec = LR.run_labtask(host, "l6_lab1_gc_monitored_ester", lambda _st: SS.StandIn(["```python\ndone()\n```"]), out_dir=out,
                     on_start=on_start, max_commands=int(sys.argv[3]), log=lambda m: None)
steps = [json.loads(x) for x in open(out + "/chemlab/steps.jsonl") if x.strip()]
refused = [s.get("reply") for s in steps if s.get("exit") == 3]
w = keep["s"].world
from chemlab.world import part_moves_world as PMW
ob = lambda iid: {k: (v.get("value") if isinstance(v, dict) else v) for k, v in
                  ((w.backend.evaluator_read(iid) or {}).get("observations") or {}).items()}
seq = [(v["verb_class"], v.get("item"), v["verdict"]["success"]) for v in rec["verbs"]]
print(json.dumps({"failed_at": rec["failed_at"], "refused": refused, "measured": measured, "seq": seq, "part_state": PMW.state(w),
                  "esco": ob("esco_efa5uduvw"), "xpr": ob("mt_xpr204e")}))
"""
CASES = {"sash": 8, "storage": 13, "press": 26, "uncap": 14}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    needs.lab()
    d = tmp_path_factory.mktemp("lt3")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CHEMLAB_INVENTORY", None)
    env.pop("CHEMLAB_INVENTORY_STATE", None)
    procs = {k: subprocess.Popen([sys.executable, "-B", "-c", PROG, k, str(d / k), str(n)], cwd=str(ROOT), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, n in CASES.items()}
    out = {}
    for k, p in procs.items():
        log, _ = p.communicate(timeout=1500)
        assert p.returncode == 0, log[-3000:]
        out[k] = json.loads(log.strip().splitlines()[-1])
    return out


def test_failed_sash_tells_the_text_world_where_the_sash_stands(runs):
    r = runs["sash"]
    assert r["failed_at"]["verb_class"] == "door"
    k = 1.0038198375433474                                    # the build's instrument_ops._sash joint / height factor
    assert any("sash.set height_m=%s" % round(0.2 / k, 4) in (x or "") for x in r["refused"]), r["refused"][:2]


def test_failed_storage_door_tells_the_text_world_its_angle(runs):
    r = runs["storage"]
    assert r["failed_at"]["verb_class"] == "door"
    assert r["measured"] and r["measured"][0] == ["flammables_cabinet:door", round(__import__("math").degrees(0.7), 1)], r["measured"]


def test_failed_door_key_tells_the_text_world_the_door_opening(runs):
    r = runs["press"]
    assert r["failed_at"]["verb_class"] == "press"
    assert any("scene.set_door opening_m=0.05, side=left" in (x or "") for x in r["refused"]), r["refused"][:3]


def test_no_robot_recap_after_a_refused_uncap(runs):
    seq = runs["uncap"]["seq"]
    uncaps = [i for i, (c, it, ok) in enumerate(seq) if c == "uncap" and it == "isoamyl_alcohol_250ml"]
    assert uncaps and not any(seq[i][2] for i in uncaps)                 # every uncap of the bottle was judged failed
    assert not [s for s in seq if s[0] == "recap" and s[1] == "isoamyl_alcohol_250ml"], seq
