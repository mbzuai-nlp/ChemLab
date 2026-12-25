"""HOST2_REG_PRESSURE: a regulator step is done by the pressure it sets, not by 72 deg of turning.  The knob angles are run5's own ends.  No simulator."""
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.skills import _now as NW
from rua.skills.regulator import judge as RJ
from rua.skills.regulator import pressure as PR

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def knob(monkeypatch):
    """The build's module the judge reads, with its numbers (cyl_valve_head.py: 0.8 of a quarter turn)."""
    at = {"knob": 0.0, "handwheel": 0.0}
    P, E, C = (types.ModuleType(n) for n in ("matterix_tasks", "matterix_tasks.chemlab_embodied", "matterix_tasks.chemlab_embodied.cyl_valve_head"))
    C.TURN_MIN_FRAC, C.JOINTS, C.joint_value = 0.8, {"handwheel": "handwheel_joint", "knob": "regulator_knob_joint"}, lambda inner, cid, part: math.radians(at[part])
    E.cyl_valve_head, P.chemlab_embodied = C, E
    for m in (P, E, C):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    return at


def ctx(asked, start):
    return {"cylinder": "cyl_h2_1", "part": "knob", "sense": 1 if asked else -1, "joint0": math.radians(start), "reg_bar": PR.bar_of(["cyl_h2_1", f"{asked}bar"])}


INNER = NS(_finger_width=lambda: 0.04)


def run(monkeypatch, knob, mode, asked, start, end, valve=0.0):
    monkeypatch.setattr(PR, "MODE", mode)
    knob.update(knob=end, handwheel=valve)
    return RJ.check(INNER, ctx(asked, start))


@pytest.mark.parametrize("args, bar", [(["c", "10bar"], 10.0), (["c", "0bar"], 0.0), (["c", "2 bar"], 2.0), (["c", "1.5"], 1.5), (["c", "off"], 0.0), (["c"], None), (["c", "up"], None)])
def test_what_is_asked(args, bar):
    assert PR.bar_of(args) == bar


@pytest.mark.parametrize("mode, asked, start, end, valve, code", [
    (0, 10, 0, 86, 0, "OK"),                 # run5: 0.48 bar, done
    (2, 10, 0, 86, 0, "OK"),                 # 1: the valve is shut, no gauge shows it: as before
    (2, 10, 0, 86, 90, "TURN_SHORT"),        # .. with the valve open it reads 0.5
    (2, 10, 0, 1760, 90, "OK"),
    (3, 10, 0, 86, 0, "TURN_SHORT"),
    (3, 10, 0, 1750, 0, "TURN_SHORT"),
    (3, 10, 0, 1756, 0, "OK"),
    (3, 10, 0, 1800, 0, "OK"),
    (2, 2, 0, 90, 90, "TURN_SHORT"),         # lab 3: half a bar for two
    (2, 2, 0, 330, 90, "OK"),
    (2, 2, 0, 420, 90, "TURNED_PAST"),
    (2, 2, 1800, 700, 90, "TURN_SHORT"),     # from above
    (2, 2, 1800, 400, 90, "OK"),
    (0, 0, 90, 17, 0, "OK"),                 # run5: 17 deg off the stop, done
    (2, 0, 90, 17, 0, "TURN_SHORT"),
    (2, 0, 90, 4, 0, "OK"),
    (2, 0, 40, 3, 0, "OK"),                  # 40 deg were left, not 72
    (2, 0, 3, 0, 0, "TURN_SHORT"),           # backed off before it began: as before
    (3, 10, 90, 60, 0, "WRONG_WAY"),
    (1, 10, 0, 86, 90, "OK"),                # 1: 0 bar only; a pressure as before, the valve open or not
    (1, 0, 90, 17, 90, "TURN_SHORT"),
    (1, 0, 90, 4, 0, "OK"),
    (1, 0, 40, 3, 0, "OK"),
    (1, 0, 3, 0, 0, "TURN_SHORT"),
])
def test_the_reading_decides(monkeypatch, knob, mode, asked, start, end, valve, code):
    r = run(monkeypatch, knob, mode, asked, start, end, valve)
    assert r["code"] == code and r["success"] is (code == "OK") and (r["progress"] == 1.0) is (code == "OK" or mode == 0 and False)


def test_the_way_is_paid_by_what_is_left(monkeypatch, knob):
    a, b = (run(monkeypatch, knob, 3, 10, 0, e) for e in (180, 900))
    assert a["need_deg"] == 1755.0 and 0.0 < a["progress"] < b["progress"] < 1.0 and a["set_bar"] == 1.0 and "set to 1.00 bar" in a["message"]


def test_never_looser_than_72_deg_for_a_pressure_from_the_stop(monkeypatch, knob):
    for bar in (1, 2, 5, 10):
        monkeypatch.setattr(PR, "MODE", 3)
        assert PR.goal(float(bar), 0.0)["lo"] >= 72.0


def test_the_live_line(monkeypatch, knob):
    r = run(monkeypatch, knob, 3, 10, 0, 180)
    d = {"name": "adjusting knob of cyl_h2_1", "turned": 180.0, "asked": 1755.0, "ccw": False, "seen": "from its front", "ok": False, "stands": r["value_deg"], "knob_band": r["goal_deg"], "set_bar": r["set_bar"]}
    assert NW.text(json.loads(json.dumps(dict(d, kind="turn")))) == NW._t_turn(d)          # as it comes over the wire (12-24 13:58: "band" is a word of the capped things)
    assert NW._t_turn(d) == "adjusting knob of cyl_h2_1: stands at 180 deg = set to 1.00 bar (asked: 1755 to 1800 deg), turned 180 deg clockwise seen from its front in this step"


def test_the_fact_says_what_is_asked(monkeypatch, knob):
    monkeypatch.setattr(PR, "MODE", 3)
    w = PR.asked_words(INNER, ctx(10, 0))
    assert "set to 10 bar, within 0.25 bar: the knob between 1755 and 1800 deg" in w and "the cylinder's valve is shut" in w
    knob["knob"] = 90.0
    assert "within 5 deg of its counter-clockwise stop" in PR.asked_words(INNER, ctx(0, 90))
    monkeypatch.setattr(PR, "MODE", 0)
    assert PR.asked_words(INNER, ctx(10, 0)) is None


def test_where_the_helper_leaves_it(monkeypatch, knob):
    monkeypatch.setattr(PR, "MODE", 3)
    monkeypatch.setitem(PR._ASKED, "c", 10.0)
    assert round(math.degrees(PR.start_rad("c", 0.0, 0.0))) == 1800
    monkeypatch.setattr(PR, "MODE", 2)
    assert PR.start_rad("c", 0.0, 0.0) is None and PR.start_rad("c", 0.0, 90.0) is not None
    monkeypatch.setattr(PR, "MODE", 1)
    assert PR.start_rad("c", 0.0, 90.0) is None and PR.asked_words(INNER, ctx(10, 0)) is None and "counter-clockwise stop" in PR.asked_words(INNER, ctx(0, 90))


def test_the_rule_is_said_only_with_the_switch():
    out = {}
    for v in ("0", "1", "2", "3"):
        code = "import json; from rua.host2 import manual as M; from rua.skills import regulator as R; print(json.dumps([M.success_short('regulator', 'unitree_g1d_dex3'), R.PACK.success, list(R.PACK.codes)]))"
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, HOST2_REG_PRESSURE=v, PYTHONPATH=str(ROOT)), cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr[-800:]
        out[v] = json.loads(r.stdout.strip().splitlines()[-1])
    assert "at least 72 deg" in out["0"][1] and "TURNED_PAST" not in out["0"][2] and "0.25 bar" not in out["0"][0]
    assert "within 5 deg of its counter-clockwise stop" in out["1"][0] and "at least 72 deg clockwise" in out["1"][0] and "0.25 bar" not in out["1"][0]
    assert "within 0.25 bar" in out["2"][0] and "While the cylinder's valve is shut" in out["2"][0] and "within 0.25 bar" in out["3"][0] and "72" not in out["3"][1]
