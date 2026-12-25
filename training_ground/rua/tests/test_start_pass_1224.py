"""(found by an earlier check): HOST2_PASS_ANEW (rua/host2/labtask/startpass.py, gate.py): a start whose own pass by the helper ended "not done" is thrown away before any model call and begun
anew; three failed passes of a step (all simulators of the run together) and the step is given up as a start.  Offline; the last test plays the real driver on the stand-in host."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua.host2.labtask import gate as GT, startpass as SP
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_gc_monitored_ester"
CART = "stands at elsewhere (8.802, 3.024, 1.206; tilt 90 deg) (every write at the place was pushed out of a body)"      # run6, slots 45 and 46, 12-24 16:05
PASS = {"done": False, "why_not": f"nxgen_cartridge_1: {CART}", "station": "pads_characterization", "body": {"ok": True}, "caps": {}, "doors": {},
        "items": {"nxgen_cartridge_1": {"ok": False, "why_not": CART}, "cuvette_dls_1": {"ok": True}}}
QS = {"done": False, "station": "pads_fume_hood", "body": {"ok": True}, "items": {f"cuvette_qs_{i}": {"ok": False, "why_not": "stands at elsewhere (11.6, 15.0, 0.926; tilt 90 deg)"} for i in (1, 2, 3)},
      "why_not": "; ".join(f"cuvette_qs_{i}: stands at elsewhere (11.6, 15.0, 0.926; tilt 90 deg)" for i in (1, 2, 3))}                                                      # run4, slots 37 to 42
VERBS = [("1", t) for t in ("Move the robot to pads_prep.", "Pick up a_1.", "Move the robot to ignite.", "Place a_1 at ignite:slot.", "Close the block of ignite to 0.000 rad.", "Uncap b_1.",
                            "Open the block of ignite to 1.350 rad.", "Pick up a_1.", "Place a_1 at drawer:X9.", "Recap b_1.", "Pick up b_1.", "Place b_1 at pad:P1.")]
A = ["item", "a_1", "stands at elsewhere"]


@pytest.fixture(autouse=True)
def off(monkeypatch):
    for n in [n for n in os.environ if n.startswith("HOST2_")]:
        monkeypatch.delenv(n)


def step(n, item=None, done=True, cls="place", because="impossible: resting", **kw):
    return dict({"n": n, "k": n, "item": item, "verb_class": cls, "because": because, "assisted": True, "assist": {"done": done}, "verdict": {"success": False}}, **kw)


def executor(ahead, verbs=(), n_verb=0, names=None):
    return types.SimpleNamespace(ahead_done=ahead, trace=[{"verbs": list(verbs)}], n_verb=n_verb, places=types.SimpleNamespace(verbs=names) if names else None, stopping=None, paused_s=0.0, paused_since=None)


# ------------------------------------------------------------------------------------------------ what the helper's answer says
@pytest.mark.parametrize("v,on", [(None, 0), ("", 0), ("0", 0), ("1", 1), ("2", 2), ("yes", 0)])
def test_the_switch(monkeypatch, v, on):
    if v is not None:
        monkeypatch.setenv(SP.SWITCH, v)
    assert SP.level() == on


def test_what_a_pass_left_wrong():
    assert SP.wrong(PASS) == [["item", "nxgen_cartridge_1", CART]]
    assert [t[1] for t in SP.wrong(QS)] == ["cuvette_qs_1", "cuvette_qs_2", "cuvette_qs_3"]
    assert SP.wrong(dict(PASS, done=True)) == SP.wrong(None) == []
    assert SP.wrong({"done": False, "infra": True, "why_not": "HostError: 500"}) == [["all", "", "HostError: 500"]]
    a = {"done": False, "station": "hood", "body": {"ok": False, "why_not": "no room"}, "items": {"x": {"ok": False, "where": "in the robot's hand"}, "t": {"ok": False, "text_only": "no body"}}, "caps": {"v_1": {"ok": False, "why_not": "the cap is on"}},
         "doors": {"fridge_4c:door": {"ok": False, "why_not": "the part did not stay"}}, "why_not": "v_1 cap: the cap is on; fridge_4c:door: the part did not stay; cyl_n2_rb valve: closed; no room"}
    assert [t[:2] for t in SP.wrong(a)] == [["cap", "v_1"], ["door", "fridge_4c:door"], ["body", "hood"], ["valve", "cyl_n2_rb"]]


def test_put_right_by_the_helper_before_the_model_is_asked():
    th = SP.wrong(PASS)[0]
    assert SP.put_right(th, [step(152, "nxgen_cartridge_1")]) and SP.put_right(th, [step(150, "nxgen_cartridge_1", cls="pick")])
    assert not SP.put_right(th, [step(152, "nxgen_cartridge_1", done=False)])                      # the helper did not manage it there either
    assert not SP.put_right(th, [step(150, "nxgen_cartridge_1", cls="uncap"), step(151, "cuvette_dls_1")])
    assert not SP.put_right(th, [step(140, "nxgen_cartridge_1", because="start_command")])         # the pass itself
    d = ["door", "ignite:rotating_block", ""]
    assert SP.put_right(d, [step(154, "x", cls="door", instrument="ignite", gesture={"joint": "rotating_block"})]) and not SP.put_right(d, [step(154, "x", cls="door", instrument="ignite", gesture={"joint": "lid"})])


def test_a_step_to_come_names_it():
    assert SP.to_come(A, VERBS, 9) and not SP.to_come(A, VERBS, 10)
    assert SP.to_come(["door", "ignite:block", ""], VERBS, 7) and not SP.to_come(["door", "ignite:block", ""], VERBS, 8)
    assert SP.to_come(["body", "x", ""], VERBS, 12) and SP.to_come(["all", "", ""], VERBS, 12) and SP.to_come(A, None, 12)
    assert not SP.to_come(["item", "a_10", ""], VERBS, 1)                                          # whole names, not pieces


@pytest.mark.parametrize("at,things,up,to", [
    (5, [A], (), 2),                          # set at 4: the pass that ends before it was taken up (2) is nearer than behind its next place (10)
    (8, [A], (), 10), (8, [A], (10,), 2),     # behind the next place; given up too: the other way
    (11, [A], (), 8),                         # its last place was 9, taken up at 8; no place to come
    (8, [["cap", "b_1", ""]], (), 6), (9, [["cap", "b_1", ""]], (), 11),
    (6, [["door", "ignite:block", ""]], (), 5), (8, [["body", "ignite", ""]], (), 3),
    (8, [A, ["cap", "b_1", ""]], (), 11), (8, [["all", "", "x"]], (), 0), (5, [["item", "z", ""]], (), 0), (5, [], (), 0)])
def test_the_other_start(at, things, up, to):
    assert SP.elsewhere(at, things, VERBS, up) == to


def test_no_list_no_other_start_but_the_first_command():
    assert SP.elsewhere(5, [A], None) == 0


# ------------------------------------------------------------------------------------------------ one driver, several drivers
def test_judged_once_a_run_and_written_down(tmp_path, monkeypatch):
    monkeypatch.setenv(SP.SWITCH, "1")
    out = tmp_path / "drivers" / "slot45"
    out.mkdir(parents=True)
    p = SP.Passes("t", out, tmp_path, log=lambda m: None)
    a = dict(PASS, items={"a_1": {"ok": False, "why_not": "lies"}}, why_not="a_1: lies")
    assert p.judge(executor(None), 1, 8) is None and not (out / SP.FILE).exists()                   # a run from the first command: no pass
    assert p.judge(executor(dict(a, done=True), n_verb=7, names=VERBS), 2, 8) is None and not (out / SP.FILE).exists()
    assert p.judge(executor(a, n_verb=7, names=VERBS), 3, 8) == {"step": 8, "why": "a_1: lies", "nth": 1}
    assert p.judge(executor(a, n_verb=7, names=VERBS), 3, 8) is None                                 # asked again in the same run: said once
    assert p.judge(executor(a, [step(8, "a_1", cls="pick")], 8, VERBS), 4, 8) is None                # put right meanwhile: played
    assert p.judge(executor(a, n_verb=10, names=VERBS), 5, 11) is None                               # nobody needs it any more: played ..
    monkeypatch.setenv(SP.SWITCH, "2")
    assert p.judge(executor(a, n_verb=10, names=VERBS), 6, 11)["nth"] == 1                           # .. thrown away all the same
    rows = [json.loads(l) for l in open(out / SP.FILE)]
    assert [(r["step"], r.get("played")) for r in rows] == [(8, None), (8, "put right by the helper before the model was asked"), (11, "no step to come names it"), (11, None)]
    assert all(r["things"] == [["item", "a_1", "lies"]] and r["task"] == "t" for r in rows)


def _failed(run, slot, n, step=8, **kw):
    d = run / "drivers" / slot
    d.mkdir(parents=True, exist_ok=True)
    with open(d / SP.FILE, "a") as f:
        for i in range(n):
            f.write(json.dumps(dict({"t": i, "task": "t", "step": step, "why": "a_1: lies", "things": [A], "made": SP.made()}, **kw)) + "\n")


def test_three_failed_passes_of_all_simulators_and_the_step_is_given_up(tmp_path, monkeypatch):
    (tmp_path / "loop.log").write_text("[12-24 17:00:00] round 6 open\n")
    p = SP.Passes("t", tmp_path / "drivers" / "slot45", tmp_path, log=lambda m: None)
    at = lambda s: p.start({"start_verb": s}, lambda: VERBS)
    _failed(tmp_path, "slot46", 2)
    _failed(tmp_path, "slot44", 5, played="no step to come names it")
    _failed(tmp_path, "slot43", 5, task="another")
    _failed(tmp_path, "slot42", 5, made="the code before")
    assert at(8) == {"start_verb": 8}
    _failed(tmp_path, "slot45", 1)
    assert at(8) == {"start_verb": 10} and at(9) == {"start_verb": 9}
    _failed(tmp_path, "slot45", 3, step=10)
    assert at(8) == {"start_verb": 2} and p.start({"start_command": 0}, None) == {"start_command": 0}
    _failed(tmp_path, "slot45", 3, step=2)
    assert at(8) == {"start_command": 0}
    log = (tmp_path / "loop.log").read_text().splitlines()
    assert len(log) == 4 and log[0].endswith("round 6 open") and "slot45, t: step 8 is given up as a start after 3 failed passes of the helper (a_1: lies); this simulator begins at step 10" in log[1] and log[3].endswith("the task's first command")
    monkeypatch.setenv("HOST2_CAP_HANGS", "1")                                                       # another code or setting: the step gets its chance again
    assert SP.Passes("t", tmp_path / "drivers" / "slot45", tmp_path, log=lambda m: None).start({"start_verb": 8}, lambda: VERBS) == {"start_verb": 8}


# ------------------------------------------------------------------------------------------------ the driver's loop
def _drive(tmp, passes, monkeypatch, level="1", start=8, trains=True, **kw):
    """passes: each run's answer of the helper; a run that is played asks two steps."""
    monkeypatch.setattr(GT.PL, "of_task", lambda task, log=None: types.SimpleNamespace(verbs=VERBS))
    monkeypatch.setenv(SP.SWITCH, level)
    (tmp / "gate").mkdir(parents=True)
    (tmp / "loop.log").write_text("")
    GT.write_json(tmp / "gate" / "gate.json", {"round": 3, "pool": 100, "state": "run"})
    if trains:
        (tmp / "gate" / "near.json").write_text("{}")
    seen = []

    def run(client, task, model_for, *, out_dir, gate, on_verb, on_start, start_verb=0, start_command=0, **_kw):
        i = len(seen)
        seen.append([start_verb, 0])
        n = max(0, start_verb - 1)
        ex = executor(passes[i] if n else None, n_verb=n)
        on_start(types.SimpleNamespace(executor=types.SimpleNamespace(runner=types.SimpleNamespace(ep=f"E{i + 1}"))))
        ex.places = types.SimpleNamespace(verbs=VERBS)
        for _ in range(2):
            spec = {"instruction": VERBS[min(ex.n_verb, 11)][1], "verb_class": "pick", "k": ex.n_verb + 1}
            if gate(ex, spec, types.SimpleNamespace(step=1)) is False:
                return {"end": ex.stopping, "verbs": [], "score": {"score": 5}}
            ex.n_verb += 1
            seen[-1][1] += 1
            on_verb(dict(spec, step=1, n=ex.n_verb, verdict={"success": True, "code": "OK"}, turns=1))
        return {"end": "task_finished", "verbs": []}
    GT.drive(object(), TASK, None, out_dir=tmp / "drivers" / "slot45", gate_dir=str(tmp / "gate"), run=run, log=lambda m: None, episodes=1, start_verb=start, **kw)
    rows = [json.loads(l) for l in open(tmp / "drivers" / "slot45" / "verbs.jsonl")]
    return seen, [r for r in rows if r.get("kind") == "episode"], rows


BAD, OK = dict(PASS, items={"a_1": {"ok": False, "why_not": "lies"}}, why_not="a_1: lies"), {"done": True, "items": {}}


def test_off_the_start_is_played_as_before(tmp_path, monkeypatch):
    seen, eps, _ = _drive(tmp_path, [BAD], monkeypatch, level="0")
    assert seen == [[8, 2]] and [e["end"] for e in eps] == ["task_finished"] and not (tmp_path / "drivers" / "slot45" / SP.FILE).exists()


def test_an_exam_keeps_its_stretch(tmp_path, monkeypatch):
    assert _drive(tmp_path, [BAD], monkeypatch, trains=False)[0] == [[8, 2]]


def test_thrown_away_without_a_model_call_and_begun_anew(tmp_path, monkeypatch):
    seen, eps, rows = _drive(tmp_path, [BAD, OK], monkeypatch)
    assert seen == [[8, 0], [8, 2]]
    assert [e["end"] for e in eps] == ["pass_not_done step 8 (1 of 3): a_1: lies", "task_finished"]
    assert eps[0]["round"] == 3 and eps[0]["verbs_asked"] == 0 and eps[0]["score"] is None and len(rows) == 4 and (tmp_path / "loop.log").read_text() == ""      # the round that runs, also before the driver's first asked step


def test_after_three_the_step_goes_to_another_start(tmp_path, monkeypatch):
    seen, eps, _ = _drive(tmp_path, [BAD, BAD, BAD, OK], monkeypatch)
    assert seen == [[8, 0], [8, 0], [8, 0], [10, 2]]
    assert [e["end"] for e in eps][2] == "pass_not_done step 8 (3 of 3): a_1: lies" and eps[3]["start"] == {"start_verb": 10}
    assert len((tmp_path / "loop.log").read_text().splitlines()) == 1


def test_it_ends_also_when_every_pass_fails(tmp_path, monkeypatch):
    broke = {"done": False, "why_not": "no answer"}                                                  # nothing named: no other step is better, the first command needs no pass
    seen, eps, _ = _drive(tmp_path, [broke] * 20, monkeypatch)
    assert seen == [[8, 0]] * 3 + [[0, 2]] and eps[-1]["end"] == "task_finished"


def test_a_pass_the_host_broke_is_none_of_the_three(tmp_path, monkeypatch):
    """at a change of the program all simulators open at once; three breaks at one step must not strike it out for the whole run."""
    broke = {"done": False, "infra": True, "why_not": "HostError: 500"}
    seen, eps, _ = _drive(tmp_path, [broke, OK], monkeypatch)
    assert seen == [[8, 0], [8, 2]] and [e["end"] for e in eps] == ["infra_error", "task_finished"] and eps[0]["error"] == "HostError: 500"      # ended and begun again as every run the simulator broke
    p = SP.Passes(TASK, tmp_path / "drivers" / "slot45", tmp_path, log=lambda m: None)
    _failed(tmp_path, "slot46", 9, task=TASK, infra=True)
    assert p.rows() == [] and p.start({"start_verb": 8}, lambda: VERBS) == {"start_verb": 8} and (tmp_path / "loop.log").read_text() == ""


def test_a_host_that_stays_broken_ends_the_driver_as_before(tmp_path, monkeypatch):
    broke = {"done": False, "infra": True, "why_not": "HostError: 500"}
    seen, eps, _ = _drive(tmp_path, [broke] * 20, monkeypatch)
    assert len(seen) == GT.MAX_BROKEN and {e["end"] for e in eps} == {"infra_error"} and GT.read_json(tmp_path / "drivers" / "slot45" / "progress.json")["state"] == "failed"


# ------------------------------------------------------------------------------------------------ the real driver, and what stats.json says
CHILD = """
import json, sys
from pathlib import Path
a = json.loads(sys.argv[1])
from rua.host2 import step_session as SS
from rua.host2.labtask import gate as GT, scene_port as SP, standin_host as SH
port = SP.StandInPort(verdict=lambda row: True, overrides={})
port.keeps, port.grips = True, type("Any", (), {"__contains__": lambda self, n: True})()
real, n = port.assist, [0]
def assist(specs, *x, **kw):
    r = real(specs, *x, **kw)
    if len(specs) > 1:
        n[0] += 1
        if n[0] <= a["fails"]:
            r.update(done=False, why_not=a["item"] + ": lies on its side", items={a["item"]: {"ok": False, "why_not": "lies on its side"}})
    return r
port.assist = assist
host = SH.StandInHost(port, a["run"] + "/host")
def on_start(s):
    port.world = lambda: s.world
rests = set(a["rests"])
end = GT.drive(host, a["task"], lambda _s: SS.StandIn(["```python\\ndone()\\n```"]), out_dir=a["run"] + "/drivers/slot1", gate_dir=a["run"] + "/gate", on_start=on_start, log=lambda m: None, episodes=1,
               on_fail="assist", start_verb=a["at"], max_verbs=2, impossible=lambda s: "test" if s.get("k") in rests else None)
print(json.dumps(end, default=str))
"""


@pytest.mark.parametrize("fails,healed", [(1, False), (3, False), (1, True)])
def test_the_real_driver(tmp_path, fails, healed):
    needs.lab()
    from rua.rl_lab import evaluate as EV, fleet as FL, reward as RW
    vs = EV.verb_list(TASK, FL.verbs_file(TASK, {}))
    says = [(v["key"].split("|")[0], v["key"].split("|", 1)[1]) for v in vs]
    # a thing that is placed, stands for some steps and is placed again: the start lies between the two
    first = next(n for n, (_c, t) in enumerate(says, 1) if t.startswith("Place ") and n > 8 and any(u.startswith(f"Place {t.split()[1]} ") for _d, u in says[n + 3:]))
    item, at = says[first - 1][1].split()[1], first + 1
    again = next(n for n, (_c, t) in enumerate(says, 1) if n > at and t.startswith(f"Place {item} "))
    (tmp_path / "gate").mkdir()
    (tmp_path / "loop.log").write_text("")
    (tmp_path / "gate" / "near.json").write_text("{}")
    GT.write_json(tmp_path / "gate" / "gate.json", {"round": 1, "pool": 1000, "state": "run"})
    GT.write_json(tmp_path / "fleet.json", {"slots": {"1": {"driver": {"task": TASK}}}})
    a = {"run": str(tmp_path), "task": TASK, "item": item, "at": at, "fails": fails, "rests": list(range(at, again + 1)) if healed else []}
    env = dict({k: v for k, v in os.environ.items() if not k.startswith(("HOST2_", "RL_"))}, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT), HOST2_PASS_ANEW="1")
    p = subprocess.run([sys.executable, "-B", "-c", CHILD, json.dumps(a)], cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    d = tmp_path / "drivers" / "slot1"
    rows = [json.loads(l) for l in open(d / "verbs.jsonl")]
    eps = [r for r in rows if r.get("kind") == "episode"]
    asked = [r for r in rows if r.get("kind") != "episode" and not r["assisted"] and r.get("by") != "auto"]
    kept = [json.loads(l) for l in open(d / SP.FILE)]
    said = [e["end"] for e in RW.stats([], {}, {}, {}, RW.new_round(tmp_path, 1))["episodes_ended"]]
    assert said == [e["end"] for e in eps]                                                          # stats.json: the step and the reason
    log = (tmp_path / "loop.log").read_text().splitlines()
    if healed:
        assert len(eps) == 1 and [r["played"] for r in kept] == ["put right by the helper before the model was asked"] and asked and min(r["k"] for r in asked) > again
        return
    assert [e["verbs_asked"] for e in eps] == [0] * fails + [2] and len(kept) == fails and not any("played" in r for r in kept)
    assert [e["end"] for e in eps][:-1] == [f"pass_not_done step {at} ({i} of 3): {item}: lies on its side" for i in range(1, fails + 1)]
    assert {r["ep"] for r in asked} == {eps[-1]["ep"]}                                             # the model was asked in the last run alone
    start = eps[-1]["start"].get("start_verb", 0)
    assert (start == at and not log) if fails < 3 else (start != at and len(log) == 1 and f"step {at} is given up as a start" in log[0])
