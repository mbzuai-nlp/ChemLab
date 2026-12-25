"""HOST2_VALVE_SHUT4: the step's own limit is a degree inside the room's, and every text says the step's number."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = '''
import json, math, sys
from types import ModuleType, SimpleNamespace as NS
import types
P, E, C = ModuleType("matterix_tasks"), ModuleType("matterix_tasks.chemlab_embodied"), ModuleType("matterix_tasks.chemlab_embodied.cyl_valve_head")
C.TURN_MIN_FRAC, C.JOINTS, C.art_name = 0.8, {"handwheel": "handwheel_joint"}, lambda c: "valvehead_" + c
C.joint_value = lambda inner, cid, part: math.radians(inner.q)
E.cyl_valve_head = C; P.chemlab_embodied = E
sys.modules.update({"matterix_tasks": P, "matterix_tasks.chemlab_embodied": E, "matterix_tasks.chemlab_embodied.cyl_valve_head": C})
from rua.skills.valve import PACK, judge as J, state as S
from rua.host2 import reg_gauge as RG
out = {}
for q in (3.9, 4.0, 4.2, 4.9, 5.0, 5.4):
    i = NS(q=q, _finger_width=lambda: 0.05)
    r = J.check(i, {"cylinder": "c", "part": "handwheel", "sense": -1, "joint0": math.radians(90)})
    out[str(q)] = [r["code"], r["shut_deg"], S.read(i, "c")["open"], J.stands_there(math.radians(q), -1)]
o = J.check(NS(q=73, _finger_width=lambda: 0.05), {"cylinder": "c", "part": "handwheel", "sense": 1, "joint0": 0.0})
print(json.dumps({"q": out, "text": PACK.success, "gauge": RG.SHUT_DEG, "open": [o["code"], o["need_deg"]], "msg": J.check(NS(q=30, _finger_width=lambda: 0.05), {"cylinder": "c", "part": "handwheel", "sense": -1, "joint0": math.radians(90)})["message"]}))
'''


def run(v):
    e = dict(os.environ, HOST2_VALVE_SHUT4=v, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-c", CODE], env=e, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout.splitlines()[-1])


def test_off_is_as_before():
    r = run("0")
    assert [r["q"][k][0] for k in ("3.9", "4.0", "4.2", "4.9", "5.0", "5.4")] == ["OK"] * 5 + ["NOT_SHUT"]
    assert "within 5 deg of its closed stop" in r["text"] and r["gauge"] == 5.0


def test_on_the_step_asks_four_and_the_room_still_reads_five():
    r = run("1")
    assert [r["q"][k][0] for k in ("3.9", "4.0", "4.2", "4.9", "5.0", "5.4")] == ["OK", "OK"] + ["NOT_SHUT"] * 4
    assert all(r["q"][k][1] == 4.0 for k in r["q"])                                    # the number every text and the live line print
    assert [r["q"][k][2] for k in ("4.2", "5.0", "5.4")] == [False, False, True]       # the room's own reading has not moved
    assert [r["q"][k][3] for k in ("4.0", "4.2")] == [True, False]                      # a step already done is one the judge would pass
    assert "within 4 deg of its closed stop" in r["text"] and "within 5 deg" not in r["text"] and r["msg"].endswith("shut is 4 deg or less")
    assert r["open"] == ["OK", 72.0]                                                    # an opening is asked as before
