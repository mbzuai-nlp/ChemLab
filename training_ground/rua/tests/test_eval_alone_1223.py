"""evaluate.py --alone: hand verbs in a row without help.  The reading of rows (alone.py), who plays what, and both ways of going on (rescue, stop) through the real driver on the stand-in host.  No simulator, no model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rua.rl_lab import alone as AL
from rua.rl_lab import evaluate as EV
from rua.rl_lab import fleet as FL
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
PY = os.environ.get("RL_SIM_PY") or sys.executable
TASK = "l6_lab1_gc_monitored_ester"
OFF = {f"HOST2_{x}": "0" for x in ("HAND_PARTS", "PARTS_TOLD", "RIGHT_LEAF", "GC_SAMPLER", "COVER_REPAIR", "PARR_VENT")}


def r(n, cls="pick", ok=True, code=None, **kw):
    row = {"ep": "e", "n": n, "k": n, "key": f"{n}|do {n}", "command": n, "verb_class": cls, "turns": 1, "assisted": False, "verdict": {"success": ok, "code": code or ("OK" if ok else "PICK_FAILED")},
           "reward": [{"turn": 0, "phi": 0.0}, {"turn": 1, "phi": 1.0 if ok else 0.3}]}
    return {**row, **kw}


def walk(n, **kw):
    return {"ep": "e", "n": n, "k": n, "key": f"{n}|walk", "verb_class": "base", "by": "auto", "assisted": False, "verdict": {"success": not kw, "code": "OK"}, "reward": [], **kw}


def helped(n, because, cls="place"):
    return r(n, cls, False, "ASSISTED", assisted=True, because=because, turns=None, reward=[], assist={"done": True})


def test_a_chain_ends_where_somebody_else_did_the_work_and_nowhere_else():
    w = AL.walk_through([helped(1, "start_command"), walk(2), r(3), walk(4, event="walk_failed"), r(5, "place"), r(6, ok=False), r(7), helped(8, "impossible: recap|vial_2ml|*", "recap"), helped(9, 6),
                         r(10), walk(11, event="item_dropped"), r(12, "place"), r(13, "press"), {"kind": "episode", "end": "stop_verb"}])
    assert [c["in_a_row"] for c in w["chains"]] == [2, 1, 0, 1, 2]                       # a walk that found no way does not end one, a thing lost on the way does
    assert w["in_a_row"] == 2 and w["ended_by"] == {"n": 6, "key": "6|do 6", "verb_class": "pick", "why": "PICK_FAILED"} and w["from"]["n"] == 3
    assert [c["ended_by"] and c["ended_by"]["why"] for c in w["chains"]] == ["PICK_FAILED", "not asked: impossible: recap|vial_2ml|*", "not asked: its thing was with the helper", "lost on the walk", None]
    assert (w["own"], w["rescued"], w["walks_put_right"]) == (6, 3, 1)


def test_what_is_nobodys_doing_counts_neither_way():
    given = r(2, reward=[{"turn": 0, "phi": 1.0}, {"turn": 1, "phi": 1.0}])               # done already when it began
    broken = r(3, ok=False, code="HOST_ERROR", verdict={"success": False, "code": "HOST_ERROR", "infra": True})      # the simulator broke: asked again after it came back
    w = AL.walk_through([r(1), given, broken, r(3), helped(4, "already there", "door"), r(5, ok=False)])
    assert w["in_a_row"] == 2 and w["simulator_broke"] == 1 and (w["own"], w["rescued"]) == (2, 1)
    blind = r(2, ok=False, reward=[{"turn": 0, "phi": None, "lost": "x"}])                # its progress could not be read, the judge's word stands
    assert AL.walk_through([r(1), blind])["ended_by"]["why"] == "PICK_FAILED" and AL.walk_through([r(1), dict(blind, verdict={"success": False, "code": "DIVERGED"}), r(2)])["in_a_row"] == 2
    assert AL.walk_through([r(1), r(2, start="held")])["ended_by"]["why"] == "near start"      # a training's row that began with the thing in the hand
    assert AL.walk_through([]) == {"from": None, "in_a_row": 0, "ended_by": None, "own": 0, "rescued": 0, "chains": [], "walks_put_right": 0, "simulator_broke": 0}


def test_the_numbers_of_several_simulators():
    a = AL.walk_through([r(1), r(2), r(3, ok=False), r(4)])                               # chains 2 and 1 (not ended)
    b = AL.walk_through([r(5, ok=False), r(6), r(7)])                                      # chains 0 and 2 (not ended)
    s = AL.summary([a, b], first_n=1)
    assert s["first"] == {"tries": 2, "median": 1.0, "mean": 1, "best": 2, "how_often": {0: 1, 2: 1}} and s["from_verb_1"]["mean"] == 2 and s["from_verb_1"]["tries"] == 1
    assert s["chains"]["how_often"] == {0: 1, 1: 1, 2: 2} and s["first_not_ended"] == 0
    assert s["from_any"]["tries"] == s["hand_verbs"] == 7 and s["from_any"]["mean"] == round((2 + 1 + 0 + 1 + 0 + 2 + 1) / 7, 2)
    assert (s["own"], s["rescued"], s["ended_by"], s["why"]) == (5, 2, {"pick": 2}, {"PICK_FAILED": 2})
    assert "nothing played" in AL.line("x", AL.summary([]))


def test_off_by_default_and_who_plays_what():
    vs = EV.verb_list(TASK, FL.verbs_file(TASK, OFF))
    hand = [v["n"] for v in vs if v["verb_class"] != "base"]
    assert EV.jobs(vs, range(1, 9), 2, 1, each=10) == EV.jobs(vs, range(1, 9), 2, 1, each=10, alone=0) and not any(d.get("alone") for d in EV.jobs(vs, range(1, 9), 2, 2).values())
    j = EV.jobs(vs, range(1, 13), 0, 1, alone=12)
    assert len(j) == 12 and j[1]["start_verb"] == hand[0] and j[12]["stop_verb"] == len(vs) + 1 and {d["on_fail"] for d in j.values()} == {"assist"}
    assert all(j[s]["stop_verb"] == j[s + 1]["start_verb"] for s in range(1, 12))        # together: the whole task once
    k = EV.jobs(vs, range(1, 13), 0, 1, alone=12, then="stop")
    assert [d["start_verb"] for d in k.values()] == [d["start_verb"] for d in j.values()] and all(d["on_fail"] == "stop" and "stop_verb" not in d for d in k.values())
    m = EV.jobs(vs, range(1, 13), 0, 1, alone=12, alone_verbs=5)
    assert all(sum(d["start_verb"] <= n < d["stop_verb"] for n in hand) == 5 for d in m.values())
    mix = EV.jobs(vs, range(1, 13), 1, 1, each=10, alone=3)                               # strict, alone and the skill exam side by side: the skill list is the skill simulators' alone
    assert [d["on_fail"] for d in mix.values()][:4] == ["refuse", "assist", "assist", "assist"] and sum(bool(d.get("alone")) for d in mix.values()) == 3
    assert EV.asked_list(vs, mix.values()) == EV.asked_list(vs, [d for d in mix.values() if not d.get("alone")])
    two = EV.jobs(vs, range(1, 7), 0, 2, alone=6)
    assert [d["try"] for d in two.values()] == [0, 0, 0, 1, 1, 1] and two[1]["start_verb"] == two[4]["start_verb"]


CHILD = """
import json, sys
from pathlib import Path
a = json.loads(sys.argv[1])
from rua.host2 import step_session as SS
from rua.host2.labtask import doable as DO, gate as GT, scene_port as SP, standin_host as SH
bad = set(a["bad"])
port = SP.StandInPort(verdict=lambda row: {"code": "SHORT", "message": "(stand-in)"} if row.get("instruction") in bad and row.get("verb_class") != "base" else True, overrides={})
port.assist_fails, port.keeps = (lambda s: None), True
port.grips = type("Any", (), {"__contains__": lambda self, n: True})()
host = SH.StandInHost(port, a["out"] + "/host")
d = a["driver"]
def on_start(s):
    port.world = lambda: s.world
end = GT.drive(host, a["task"], lambda _s: SS.StandIn(["```python\\ndone()\\n```"]), out_dir=a["out"], gate_dir=a["gate"], on_start=on_start, log=lambda m: None, episodes=d["episodes"], on_fail=d["on_fail"],
               start_verb=d["start_verb"], stop_verb=d.get("stop_verb") or 0, impossible=DO.impossible(a["doable"], a["task"]) if d["on_fail"] == "assist" else None)
print(json.dumps(end, default=str))
"""


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    """Both ways through the real driver (gate.drive, run_labtask, executor, text world) on the stand-in host: the first two of eight simulators (their stretches: the first quarter of the task); some instructions are never managed."""
    needs.lab()
    d = tmp_path_factory.mktemp("alone")
    vs = EV.verb_list(TASK, FL.verbs_file(TASK, OFF))
    hand = [v for v in vs if v["verb_class"] != "base"]
    says = lambda v: v["key"].split("|", 1)[1]
    bad = {says(v) for v in hand[4::17] if v["verb_class"] != "recap"}                                                  # the same instruction may stand at several places: then it is never managed at any of them
    (d / "body.json").write_text(json.dumps({"recap|isoamyl_alcohol_250ml|*": {"state": "impossible", "note": "test"}}))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT), **OFF)
    for k in ("CHEMLAB_INVENTORY", "CHEMLAB_INVENTORY_STATE"):
        env.pop(k, None)
    out, procs = {"dir": d, "vs": vs, "bad": bad}, []
    for then in ("rescue", "stop"):
        R, job = d / then, {s: x for s, x in EV.jobs(vs, range(1, 9), 0, 1, alone=8, then=then).items() if s < 3}
        (R / "gate").mkdir(parents=True)
        FL.write(R / "gate" / "gate.json", {"round": 0, "quota_verbs": 10 ** 9, "state": "run"})
        plan = {"slots": {str(s): {"card": 0, "port": 1, "driver": x} for s, x in job.items()}, "driver": {"task": TASK, "model": "rl"}, "host_env": OFF}
        FL.write(R / "fleet.json", plan)
        out[then] = (R, plan)
        for s, x in job.items():
            o = R / "drivers" / f"slot{s}"
            o.mkdir(parents=True)
            procs.append(subprocess.Popen([PY, "-B", "-c", CHILD, json.dumps({"bad": sorted(bad), "out": str(o), "gate": str(R / "gate"), "task": TASK, "driver": x, "doable": str(d / "body.json")})],
                                          cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for p in procs:
        log, _ = p.communicate(timeout=1500)
        assert p.returncode == 0, log[-3000:]
    return out


def fits(v, bad, cannot=()):
    """Would this verb of the list end a chain here?"""
    return v["key"].split("|", 1)[1] in bad or any(v["verb_class"] == c and str(v["item"]).startswith(i) for c, i in cannot)


def test_rescue_goes_on_to_the_next_start_and_counts_every_rescue(played):
    R, plan = played["rescue"]
    vs, bad, cannot = played["vs"], played["bad"], [("recap", "isoamyl_alcohol")]
    res = EV.full(R, plan, {TASK: vs})
    end = plan["slots"]["2"]["driver"]["stop_verb"]
    assert plan["slots"]["1"]["driver"]["stop_verb"] == plan["slots"]["2"]["driver"]["start_verb"] < end
    hand = [v for v in vs if v["verb_class"] != "base" and v["n"] < end]
    breaks = [v for v in hand if fits(v, bad, cannot)]
    assert res["not_finished"] == [] and res["skill"] is None and res["strict"] is None
    a = res["alone"]
    assert a["hand_verbs"] == len(hand) and a["rescued"] == len(breaks) >= 4 and a["own"] == len(hand) - len(breaks)
    assert a["why"]["SHORT"] == sum(fits(v, bad) for v in breaks) and a["why"]["not asked"] == sum(not fits(v, bad) for v in breaks) > 0
    for x in res["alone_simulators"]:                                                     # each: from its start to the first of the breaks, as the list says
        mine = [v for v in hand if plan["slots"][str(x["slot"])]["driver"]["start_verb"] <= v["n"] < plan["slots"][str(x["slot"])]["driver"]["stop_verb"]]
        first = next(i for i, v in enumerate(mine) if fits(v, bad, cannot))
        assert x["in_a_row"] == first and x["ended_by"]["n"] == mine[first]["n"] and x["own"] + x["rescued"] == len(mine)
    assert a["from_verb_1"]["tries"] == 1 and a["from_verb_1"]["mean"] == next(i for i, v in enumerate(hand) if fits(v, bad, cannot))
    assert "alone, hand verbs in a row" in EV.table([res])


def test_stop_ends_the_task_at_the_first_verb_that_is_not_done(played):
    R, plan = played["stop"]
    vs, bad = played["vs"], played["bad"]
    res = EV.full(R, plan, {TASK: vs})
    assert res["not_finished"] == [] and res["alone"]["rescued"] == 2 and res["alone"]["first"]["tries"] == 2
    hand = [v for v in vs if v["verb_class"] != "base"]
    for x in res["alone_simulators"]:
        mine = [v for v in hand if v["n"] >= x["start_verb"]]
        first = next(i for i, v in enumerate(mine) if fits(v, bad))
        assert x["then"] == "stop" and x["in_a_row"] == first and x["ended_by"]["n"] == mine[first]["n"] and len(x["chains"]) == 1
        rows = [json.loads(s) for s in (R / "drivers" / f"slot{x['slot']}" / "verbs.jsonl").read_text().splitlines()]
        asked = [y for y in rows if y.get("kind") != "episode" and y["verb_class"] != "base" and y.get("because") != "start_command"]
        assert len(asked) == first + 1 and not any(y.get("assist") for y in asked)       # nobody helped, nothing was asked after it
        assert rows[-1]["kind"] == "episode" and rows[-1]["end"] == "verb_failed"


def test_the_two_ways_agree_up_to_the_first_break(played):
    got = {t: {x["slot"]: (x["in_a_row"], x["ended_by"]["n"], x["ended_by"]["why"]) for x in EV.full(played[t][0], played[t][1], {TASK: played["vs"]})["alone_simulators"]} for t in ("rescue", "stop")}
    same = [s for s, x in got["rescue"].items() if not x[2].startswith("not asked")]     # a verb the body cannot do: with stop it is asked (here the stand-in does it), so that chain is longer
    assert same and all(got["rescue"][s] == got["stop"][s] for s in same) and all(got["rescue"][s][0] <= got["stop"][s][0] for s in got["rescue"])


def test_the_reading_of_an_exam_folder_from_the_command_line(played, capsys):
    assert AL.main([str(played["rescue"][0])]) == 0
    assert TASK[:20] in capsys.readouterr().out
    assert AL.main([str(played["stop"][0]), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d[str(played["stop"][0])][TASK]["summary"]["rescued"] == 2


def test_the_command_line_reaches_the_plan_and_the_result(tmp_path, monkeypatch, capsys):
    """evaluate.py run --alone: no simulator is started here, every driver is said to be done at once."""
    def ensure(argv):
        R = Path(argv[argv.index("--run") + 1])
        for s in FL.read(R / "fleet.json")["slots"]:
            (R / "drivers" / f"slot{s}").mkdir(parents=True, exist_ok=True)
            FL.write(R / "drivers" / f"slot{s}" / "progress.json", {"state": "done"})
    monkeypatch.setattr(FL, "main", ensure)
    monkeypatch.setattr(FL, "health", lambda port: None)
    other = "l6_lab2_icp_calibration"
    say = ["run", "--run", str(tmp_path), "--slots", "1-8", "--task", f"{TASK},{other}", "--strict", "0", "--poll-s", "0", *[x for k, v in OFF.items() for x in ("--host-env", f"{k}={v}")]]
    assert EV.main([*say, "--name", "a", "--alone", "4", "--then", "stop"]) == 0 and EV.main([*say, "--name", "b"]) == 0
    a, b = (json.loads((tmp_path / n / "fleet.json").read_text())["slots"] for n in "ab")
    assert len(a) == 8 and all(v["driver"]["alone"] == "stop" and v["driver"]["on_fail"] == "stop" for v in a.values()) and {v["driver"]["task"] for v in a.values()} == {TASK, other}
    assert not any("alone" in v["driver"] for v in b.values())
    ra, rb = (json.loads((tmp_path / n / "result.json").read_text()) for n in "ab")
    assert ra["alone"]["first"] == {"tries": 0} and set(ra["tasks"]) == {TASK, other} and "alone" not in rb and not any("alone" in k for t in rb["tasks"].values() for k in t)
