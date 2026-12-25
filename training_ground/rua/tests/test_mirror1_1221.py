"""12-21 mirror1 (no simulator, no model): the lab task's text world -> the scene's world.

In lab-task mode the text world lives in the driver and the host scene's world is a carrier held at its first call, so a command's
effect (a door key pressed and judged OK -> the balance doors open) must be passed to the scene's world, where the build's joint
mirror moves the parts.  The stand-in scene's own world here is a second text world of the same task at its start (the carrier's
role).  Checked: after the door-key command the stand-in world's door opening changed (0 -> the runtime's open value); the sash
moved by a door verb is not pushed (the robot moved it); a failed press pushes nothing of its command; lab time is passed too."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROG = r"""
import json, sys
from rua.host2 import step_session as SS
from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
which, out, n = sys.argv[1], __import__("os").path.abspath(sys.argv[2]), int(sys.argv[3])
def verdict(row):
    if which == "pressfail" and row.get("verb_class") == "press" and row.get("item") == "key_door_left":
        return {"code": "PRESS_FAILED"}
    return True
port = SP.StandInPort(verdict=verdict)
host = SH.StandInHost(port, out + "/host")
keep = {}
def on_start(s):
    from robot_harness.core.session import Session
    from rua.host2.labtask.executor import LabTaskExecutor
    port.world = lambda: s.world
    keep["s"] = s
    c = Session("l6_lab1_gc_monitored_ester", out + "/carrier", LabTaskExecutor(), budgets={"wall_s": None}, world_seed=101)
    c.start()
    keep["c"] = c
    port.carrier = c.world
rec = LR.run_labtask(host, "l6_lab1_gc_monitored_ester", lambda _st: SS.StandIn(["```python\ndone()\n```"]), out_dir=out,
                     on_start=on_start, max_commands=n, log=lambda m: None)
s = keep["s"]
ex = s.executor
print(json.dumps({"failed_at": rec.get("failed_at"),
                  "applied": [{k: c[k] for k in ("instrument", "capability", "result")} for c in port.applied],
                  "mirrored": [{k: v for k, v in m.items() if k != "host"} for m in ex.mirrored],
                  "lt_mirror": len(host.LT.EP.get("labtask", {}).get("mirror", []) if host.LT.EP.get("labtask") else []),
                  "carrier_xpr": SP.runtime_obs(port.carrier, "mt_xpr204e"), "text_xpr": SP.runtime_obs(s.world, "mt_xpr204e"),
                  "carrier_esco": SP.runtime_obs(port.carrier, "esco_efa5uduvw"), "text_esco": SP.runtime_obs(s.world, "esco_efa5uduvw"),
                  "t_text": s.world.backend.now(), "t_carrier": port.carrier.backend.now()}, default=str))
"""
CASES = {"ok": 26, "pressfail": 26}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    needs.lab()
    d = tmp_path_factory.mktemp("mirror1")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    env.pop("CHEMLAB_INVENTORY", None)
    env.pop("CHEMLAB_INVENTORY_STATE", None)
    procs = {k: subprocess.Popen([sys.executable, "-B", "-c", PROG, k, str(d / k), str(n)], cwd=str(ROOT), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for k, n in CASES.items()}
    out = {}
    for k, p in procs.items():
        log, err = p.communicate(timeout=1500)
        assert p.returncode == 0, (log + err)[-3000:]
        out[k] = json.loads(log.strip().splitlines()[-1])
    return out


def test_door_key_command_opens_the_scene_worlds_doors(runs):
    r = runs["ok"]
    assert r["failed_at"] is None
    door = [a for a in r["applied"] if a["instrument"] == "mt_xpr204e" and a["capability"] == "door.operate"]
    assert door and door[-1]["result"]["status"] == "succeeded", r["applied"]
    assert door[-1]["result"]["changed"]["door.left.opening_m"] == [0.0, r["text_xpr"]["door.left.opening_m"]]
    assert r["text_xpr"]["door.left.opening_m"] > 0.0
    for k in ("door.left.opening_m", "door.right.opening_m", "device.standby"):
        assert r["carrier_xpr"][k] == r["text_xpr"][k], k
    # every pushed call was taken by the scene's runtime (lab time is passed before each, so no operation is still busy there)
    assert all(a["result"]["status"] == "succeeded" for a in r["applied"]), r["applied"]
    assert abs(r["t_text"] - r["t_carrier"]) < 1e-6 or r["t_carrier"] >= r["t_text"]


def test_a_door_verbs_part_is_not_pushed(runs):
    r = runs["ok"]
    sash = [m for m in r["mirrored"] if m.get("instrument") == "esco_efa5uduvw" and m.get("capability") == "sash.set"]
    assert sash and all(m.get("skipped") == "door verb: the robot moved the part" for m in sash), sash
    assert not [a for a in r["applied"] if a["capability"] == "sash.set"]
    assert r["text_esco"]["sash.height_m"] > 0.0 and r["carrier_esco"]["sash.height_m"] == 0.0


def test_a_failed_press_pushes_nothing_of_its_command(runs):
    r = runs["pressfail"]
    assert r["failed_at"] and r["failed_at"]["verb_class"] == "press"
    assert not [a for a in r["applied"] if a["capability"] == "door.operate"], r["applied"]
    assert r["carrier_xpr"]["door.left.opening_m"] == 0.0 == r["text_xpr"]["door.left.opening_m"]
