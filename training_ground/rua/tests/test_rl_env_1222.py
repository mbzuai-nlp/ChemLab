"""12-22 the lab task as a long-horizon training environment (no simulator, no model): what happens after a failed verb (refuse / stop /
assist), automatic walks, starting further on, the rounds (gate), the pool, RuaLabEnv + its HTTP front, the evaluation protocol.
Whole tasks run against the stand-in host, each in its own process (the lab's inventory switch is per process), side by side."""
from rua.tests.start_default import OWN_LISTS, live_lists
import json
import os
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = "l6_lab1_gc_monitored_ester"
VERBS = ROOT / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json"
PY = sys.executable
from rua.host2.labtask import doable as DO  # noqa: E402
from rua.host2.labtask import gate as GT  # noqa: E402
from rua.rl_lab import env as EV  # noqa: E402
from rua.rl_lab import evaluate as EVAL  # noqa: E402
from rua.rl_lab import fleet as FL  # noqa: E402
from rua.tests import needs  # noqa: E402

ALL = len(FL.verb_list(TASK, FL.verbs_file(TASK, {f"HOST2_{x}": "0" for x in ("HAND_PARTS", "PARTS_TOLD", "RIGHT_LEAF", "GC_SAMPLER", "COVER_REPAIR", "PARR_VENT")}))) if OWN_LISTS else 407      # every verb of the task with all switches off


def _env():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT))
    for k in ("CHEMLAB_INVENTORY", "CHEMLAB_INVENTORY_STATE"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    needs.lab()
    d = tmp_path_factory.mktemp("rl_env")
    (d / "body.json").write_text(json.dumps({"door|esco_efa5uduvw:sash|*": {"state": "impossible", "note": "test"}, "pick|*|*": {"state": "shown"}}))
    jobs = {"assist": ["--on-fail", "assist", "--fail", "pick@2", "--fail", "place@3", "--fail", "base@4", "--fail", "door@1"],
            "refuse": ["--on-fail", "refuse", "--fail", "pick@2", "--fail", "base@2"],
            "drop": ["--on-fail", "refuse", "--fail", "base@3=CARRY_LOST", "--max-commands", "20"],
            "stop": ["--on-fail", "stop", "--fail", "pick@2"],
            "start": ["--on-fail", "assist", "--start-command", "120"],
            "stretch": ["--on-fail", "assist", "--start-verb", "43", "--stop-verb", "58"],
            "doable": ["--on-fail", "assist", "--doable", str(d / "body.json"), "--max-verbs", "10"],
            "walk_model": ["--on-fail", "assist", "--walk", "model", "--max-verbs", "5"],
            # the hand-over: every pick fails; the body has a grip for everything / for nothing (above) / for the small vials only / switched off
            "hands": ["--on-fail", "assist", "--fail", "pick", "--grips", "*"],
            "hands_some": ["--on-fail", "assist", "--fail", "pick", "--grips", "vial_2ml_*", "--start-verb", "101", "--max-verbs", "40"],
            "hands_off": ["--on-fail", "assist", "--fail", "pick", "--grips", "*", "--hand-over", "off", "--max-verbs", "60"],
            "hands_walk": ["--on-fail", "refuse", "--fail", "base@3=CARRY_LOST", "--grips", "*", "--max-commands", "20"],
            "hands_late": ["--on-fail", "refuse", "--fail", "base@3=LOST_LATE", "--grips", "*", "--max-commands", "20"],
            "hands_start": ["--on-fail", "assist", "--start-verb", "59", "--max-verbs", "2", "--grips", "*"],
            "nohelp": ["--on-fail", "assist", "--fail", "pick@1", "--assist-fail", "pick@1", "--max-verbs", "6"],
            "gate": ["--gate", str(d / "gate_dir"), "--rounds", "5,7,3", "--fail", "pick@2"]}
    procs = {k: subprocess.Popen([PY, "-B", "-m", "rua.host2.labtask.standin_run", "--task", TASK, "--out", str(d / k)] + x, cwd=str(ROOT), env=_env(),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, x in jobs.items()}
    out = {"dir": d}
    for k, p in procs.items():
        log, _ = p.communicate(timeout=1500)
        assert p.returncode == 0, log[-3000:]
        out[k] = json.loads((d / k / "labtask.json").read_text()) if k != "gate" else json.loads(log.strip().splitlines()[-1])
    return out


hand = lambda r: [v for v in r["verbs"] if v["verb_class"] != "base"]


# ------------------------------------------------------------------------------------------------ after a failed verb
def test_assist_carries_the_whole_task_and_marks_everything_it_did(runs):
    r = runs["assist"]
    assert r["end"] == "task_finished" and r["task_finished"] is True and r["score"]["score"] == 1.0
    assert r["task_success"] is False                                  # with assistance: never reported as done
    assert len(r["verbs"]) == ALL and r["on_fail"] == "assist" and r["walk"] == "auto"
    failed = [v for v in hand(r) if not v["verdict"]["success"] and not v.get("assisted")]
    assert sorted(v["verb_class"] for v in failed) == ["door", "pick", "place"]
    assert all(v["verdict"]["code"].endswith("_FAILED") and v["assist"]["done"] for v in failed)      # the verdict stays, the helper finished it
    # the failed pick's item stays with the helper: the verbs that need it in the hand are not asked and name the pick
    pick = next(v for v in failed if v["verb_class"] == "pick")
    dep = [v for v in r["verbs"] if v.get("assisted")]
    assert dep and all(v["because"] == pick["k"] and v["item"] == pick["item"] and v["verdict"]["code"] == "ASSISTED" for v in dep)
    # at the end the scene shows what the lab's record says of everything the task touched (14 vessels, 6 doors / lids / sashes, a valve ...)
    assert r["agreement"]["differ"] == {} and r["agreement"]["checked"] == r["agreement"]["agree"] >= 20
    assert r["assists"]["after_fail"] == 3 and r["assists"]["not_asked"] == len(dep) and r["assists"]["not_done"] == 0


def test_the_item_of_a_failed_pick_is_set_into_the_hand_and_what_follows_is_asked(runs):
    """12-22 (hand-over): the pick stays failed; its place, pour ... are asked and judged like any verb; nothing is left with the helper."""
    r = runs["hands"]
    assert r["end"] == "task_finished" and len(r["verbs"]) == ALL and r["hand_over"] is True and r["task_success"] is False
    picks = [v for v in r["verbs"] if v["verb_class"] == "pick"]
    assert len(picks) == 58 and all(v["verdict"]["code"] == "PICK_FAILED" and not v["verdict"]["success"] and not v.get("assisted") for v in picks)
    assert all(v["assist"]["handed"]["ok"] and v["assist"]["held"] == v["item"] and "helper" not in v["assist"] for v in picks)
    assert r["assists"] == {"after_fail": 58, "not_asked": 0, "not_done": 0, "handed": 58, "not_handed": 0} and not any(v.get("assisted") for v in r["verbs"])
    after = [v for v in r["verbs"] if v["verb_class"] in ("place", "pour")]
    assert len(after) == 65 and all(v["verdict"]["success"] and v["verdict"]["by"] == "host" for v in after)
    assert all(x["hand_over"] for x in r["port_assists"]) and r["agreement"]["differ"] == {}


def test_no_grip_or_no_hand_over_is_as_before(runs):
    some, off = runs["hands_some"], runs["hands_off"]
    assert some["assists"]["handed"] > 0 and some["assists"]["not_handed"] > 0
    for v in (v for v in some["verbs"] if v.get("because") != "start_command"):     # a kind without a grip: its place is not asked, because of the pick
        if v["verb_class"] == "pick":
            small = v["item"].startswith("vial_2ml_")
            assert v["assist"]["handed"]["ok"] is small and v["assist"].get("helper") == (None if small else v["item"])
        if v["verb_class"] == "place":
            assert bool(v.get("assisted")) is not v["item"].startswith("vial_2ml_")
    assert off["hand_over"] is False and off["assists"]["handed"] == off["assists"]["not_handed"] == 0 and off["assists"]["not_asked"] > 0
    assert all(v.get("assisted") for v in off["verbs"] if v["verb_class"] == "place") and not any(x["hand_over"] for x in off["port_assists"])
    assert not any((v.get("assist") or {}).get("handed") for v in off["verbs"])


def test_what_a_walk_drops_and_a_start_in_a_carry_go_back_into_the_hand(runs):
    for run in ("hands_walk", "hands_late"):           # lost on the walk itself; held to the station and lost when the arms went to their posture
        r = runs[run]
        walk = next(v for v in r["verbs"] if v.get("event") == "item_dropped")      # the environment's doing, and it stays said
        assert walk["verdict"]["code"] == "CARRY_LOST" and walk["k"] == 5
        assert walk["assist"]["handed"]["ok"] and "helper" not in walk["assist"] and not any(v.get("assisted") for v in r["verbs"])
        place = next(v for v in r["verbs"][r["verbs"].index(walk) + 1:] if v["verb_class"] == "place")
        assert place["item"] == walk["assist"]["held"] and place["verdict"]["success"]
    s = runs["hands_start"]
    first = next(v for v in s["verbs"] if v.get("because") != "start_command")
    assert first["verb_class"] == "place" and not first.get("assisted") and s["ahead"]["held"] == first["item"] and s["ahead"]["handed"]["ok"]


def test_the_grip_library_of_a_body():
    """rua/bodies/<body>/grips.json: every kind of item the task picks up has a grip; the grips are numbers of that body only."""
    from rua.host2.labtask import assist as AS
    lib = AS.grips("unitree_g1d_dex3")
    assert AS.grips("no_such_body") == {} and AS.grips_for("no_such_body", "x", True) == []
    inv = json.loads((ROOT / "rua/host2/room/inventories/l6_lab1_gc_monitored_ester.tools.json").read_text())
    ids = [g["id"] for g in lib["grips"]]
    assert len(ids) == len(set(ids)) and inv
    for g in lib["grips"]:
        assert g["hand"] in ("left", "right") and g["cap"] in ("on", "off", "any") and abs(sum(x * x for x in g["item_in_palm"]["q"]) - 1.0) < 1e-3
        assert set(g["joints"]) == set(g["targets"]) and len(g["joints"]) == 7 and all(k.startswith(g["hand"]) for k in g["joints"]) and g["evidence"]
    kinds = ("labware.agilent_vial_2ml_screw", "labware.agilent_hs_vial_20ml", "labware.duran_gl45_100ml_clear", "labware.duran_gl45_100ml_amber", "labware.duran_gl45_250ml_clear")
    assert all({g["hand"] for g in AS.grips_for("unitree_g1d_dex3", k, True)} == {"left", "right"} for k in kinds)
    c = "labware.duran_gl45_100ml_clear"
    assert AS.grips_for("unitree_g1d_dex3", c, True, "bottle_100ml_1")[0]["hand"] == "right" and AS.grips_for("unitree_g1d_dex3", c, True, "dodecane_100ml")[0]["hand"] == "left"
    assert {g["cap"] for g in AS.grips_for("unitree_g1d_dex3", c, False)} == {"off"}
    # an open vial or bottle is on its way to the waste bottle, which the left hand reached; closed vials go to the trays (right hand)
    v = "labware.agilent_vial_2ml_screw"
    assert [AS.grips_for("unitree_g1d_dex3", v, on, "vial_2ml_3")[0]["hand"] for on in (True, False)] == ["right", "left"]
    assert AS.grips_for("unitree_g1d_dex3", c, False, "bottle_100ml_1")[0]["hand"] == "left"


def test_a_stopper_or_valve_without_a_body_is_nothing_to_move():
    """12-22 (rooms): quartz cuvettes have a stopper only in the text world, two gas cylinders no valve head in the scene: such a verb is done
    when the text world says so; the scene says nothing about it at the end either."""
    from types import SimpleNamespace as NS

    from rua.host2.labtask import assist as AS, run as LR
    inner = NS(scene=NS(containers={"cuvette_qs_1": "cuv1", "vial_1": "v1"}), cap_on=lambda n: None if n == "cuv1" else True)
    N = {"items": {}, "caps": {"cuvette_qs_1": "off", "vial_1": "on"}, "doors": {}, "valves": {"cyl_1": True}}
    out = lambda: {"items": {}, "caps": {"cuvette_qs_1": {"ok": True, "text_only": "no cap body in this scene"}, "vial_1": {"ok": True}}, "doors": {},
                   "valves": {"cyl_1": {"missing": True, "why": "no valve head"}}, "body": {"ok": True}}
    port = NS(_inner=lambda: inner)
    assert AS.verify(port, N, out())["done"]
    assert "the cap is on" in AS.verify(port, dict(N, caps=dict(N["caps"], vial_1="off")), out())["why_not"]      # a cap with a body is still read back
    from rua.host2.labtask import milestones as MS
    w = NS(containers={"cuvette_qs_1": 1})
    vs = [{"verb_class": "uncap", "item": "cuvette_qs_1", "verdict": {"success": False}, "assist": {"done": True}},
          {"verb_class": "valve", "item": "cyl_1", "target": "open", "args": ["cyl_1", "open"], "verdict": {"success": False}, "assist": {"done": True}}]
    old, MS.container_fact = MS.container_fact, lambda w_, c: {"place": "hood_pad:P1", "capped": False}
    try:
        a = LR.agreement(w, vs, lambda names: {n: {"missing": True} if n == "cyl_1" else {"place": "hood_pad:P1", "upright": True, "capped": None} for n in names})
    finally:
        MS.container_fact = old
    assert a["differ"] == {} and a["checked"] == 1 and len(a["no_body"]) == 1


def test_walks_are_the_drivers_own_and_a_failed_one_is_an_event(runs):
    r = runs["assist"]
    walks = [v for v in r["verbs"] if v["verb_class"] == "base"]
    assert len(walks) == 136 and all(v["by"] == "auto" for v in walks)
    assert all(v.get("arrival") for v in walks if not v.get("event"))                       # the row says where the hands wait at the station
    bad = [v for v in walks if v.get("event")]
    assert len(bad) == 1 and bad[0]["event"] == "walk_failed" and bad[0]["assist"]["done"] and r["walks"] == {"auto": 136, "put_right": 1}
    assert r["failed_at"]["verb_class"] != "base"
    n = {k: sum(v["verb_class"] == "base" and v.get("by") == "auto" for v in runs[k]["verbs"]) for k in ("walk_model", "refuse")}
    assert n["walk_model"] == 0 and n["refuse"] > 0                    # --walk model asks the model; the other modes walk by themselves too
    assert next(v for v in runs["refuse"]["verbs"] if v.get("event"))["assist"]["done"]      # a failed walk is put right in every mode


def test_what_a_walk_drops_is_the_environments_doing(runs):
    """12-22: the driver's own walk lost the picked vial: an event in every mode; the vial's place is the helper's (because: that walk),
    the task goes on, nothing is charged to the policy."""
    r = runs["drop"]
    w = next(v for v in r["verbs"] if v.get("event"))
    assert (w["event"], w["verdict"]["code"], w["by"], w["k"]) == ("item_dropped", "CARRY_LOST", "auto", 5) and w["assist"]["done"]
    p = r["verbs"][r["verbs"].index(w) + 1]
    assert p["verb_class"] == "place" and p["assisted"] and p["because"] == 5 and p["assist"]["done"]
    after = r["verbs"][r["verbs"].index(p) + 1:]
    assert after and not any(v.get("assisted") for v in after) and r["failed_at"] is None and r["end"] == "max_commands"
    assert r["task_success"] is False


def test_refuse_and_stop(runs):
    r = runs["refuse"]
    assert r["task_success"] is False and r["assisted_verbs"] == 0 and r["failed_at"]["code"] == "PICK_FAILED"
    assert len(r["verbs"]) < ALL and not any(v.get("assisted") for v in r["verbs"]) and len(r["commands"]) > r["failed_at"]["step"]
    s = runs["stop"]
    assert s["end"] == "verb_failed" and s["verbs"][-1]["verdict"]["code"] == "PICK_FAILED" and len(s["commands"]) == s["failed_at"]["step"]


def test_a_helper_that_cannot_is_said_and_the_command_is_refused(runs):
    r = runs["nohelp"]
    v = hand(r)[1]
    assert v["verb_class"] == "pick" and v["assist"]["done"] is False and "could not" in v["assist"]["why_not"]
    assert r["assists"]["not_done"] == 1 and r["failed_at"]["code"] == "PICK_FAILED"


# ------------------------------------------------------------------------------------------------ starting further on
def test_what_comes_before_the_start_is_one_call_without_the_model(runs):
    r = runs["start"]
    before = [v for v in r["verbs"] if v.get("because") == "start_command"]
    asked = [v for v in r["verbs"] if v not in before]
    assert len(r["port_assists"]) == 1 and len(r["port_assists"][0]["specs"]) == len(before) == r["ahead"]["verbs"] and r["port_assists"][0]["mirror"] > 0
    assert {v["step"] for v in asked} and min(v["step"] for v in asked) >= 120 and max(v["step"] for v in before) < 120
    assert r["end"] == "task_finished" and all(v["verdict"]["success"] for v in asked)


def test_a_stretch_of_the_verb_list(runs):
    r = runs["stretch"]
    asked = [v for v in r["verbs"] if v.get("because") != "start_command"]
    assert r["end"] == "stop_verb" and [v["k"] for v in asked] == list(range(43, 58))


def test_impossible_verbs_are_not_asked(runs):
    r = runs["doable"]
    assert all(v.get("from_place") for v in r["verbs"] if v["verb_class"] == "pick")          # so a key can name the place it is picked from
    sash = [v for v in hand(r) if v["item"] == "sash"]
    assert sash and all(v["assisted"] and v["because"].startswith("impossible: door|") for v in sash)
    asked = [v for v in hand(r) if not v.get("assisted")]
    assert len(asked) == 10 and r["end"] == "max_verbs"                # counted: the verbs the model was asked


def test_a_doable_row_for_one_task_only(tmp_path):
    """12-22 (rooms): the same cabinet stands free in one lab and in a cage in another."""
    (tmp_path / "b.json").write_text(json.dumps({"door|gas_cabinet_flammable:door|*|l6_lab5_*": {"state": "impossible"}}))
    v = {"verb_class": "door", "instrument": "gas_cabinet_flammable", "gesture": {"part": "door"}, "target": "open"}
    f = str(tmp_path / "b.json")
    assert DO.impossible(f, "l6_lab5_parr_hydrogenation")(v) and DO.impossible(f, TASK)(v) is None and DO.impossible(f)(v) is None


def test_doable_keys(tmp_path):
    table = {"pick|flask_*|*": {"state": "impossible"}, "place|vial_2ml|agilent_gc8890b": {"state": "impossible"}, "uncap|bottle|*": {"state": "not_shown"},
             "pick|water_1l|rshelf_A1:T1-03": {"state": "impossible"}}
    (tmp_path / "b.json").write_text(json.dumps(table))
    f = DO.impossible(str(tmp_path / "b.json"))
    assert f({"verb_class": "pick", "item": "flask_500ml_2"}) == "pick|flask_*|*"
    assert f({"verb_class": "place", "item": "vial_2ml_4", "target": "agilent_gc8890b:tray"}) == "place|vial_2ml|agilent_gc8890b"
    assert f({"verb_class": "place", "item": "vial_2ml_4", "target": "analysis_pad:P1"}) is None
    assert f({"verb_class": "uncap", "item": "bottle"}) is None        # only "impossible" is taken from the model
    assert f({"verb_class": "pick", "item": "water_1l", "from_place": "rshelf_A1:T1-03"}) and not f({"verb_class": "pick", "item": "water_1l", "from_place": "bench_pad:P1"})


def test_a_pour_starts_with_what_the_lab_has_in_the_vessel():
    """The scene is never told what was pipetted: the pour's plan names the volume of the lab's record (else 0 mL, and no pour can flow)."""
    from types import SimpleNamespace as NS
    from rua.host2.labtask.expand import Expander
    flask = NS(phases=lambda: ({"water": 2e-3}, {}, {}), liquid_volume_m3=lambda: 2.0e-6)
    e = Expander(NS(containers={"vial_2ml_1": flask}, robot=NS(spot="pads_fume_hood")))
    assert e.fill_before("vial_2ml_1") == {"src_liquid_ml_before": 2.0, "src_liquid_basis": "the lab's record"}
    assert e.fill_before("not_there") == {}


def test_net_effect_of_a_stretch():
    from rua.host2.labtask import assist as AS

    specs = [v for c in json.loads(VERBS.read_text())["commands"] for v in c.get("verbs") or []]
    N = AS.net(specs)
    assert N["station"] == specs[-2]["station"] and N["held"] is None
    places = {}
    for s in specs:
        if s["verb_class"] == "place":
            places[s["item"]] = s["target"]
    assert {k: v["target"] if isinstance(v, dict) else v for k, v in N["items"].items()}.keys() == places.keys()
    upto = [s for s in specs if s["k"] <= 4]
    assert AS.net(upto)["held"] == "hs_vial_20ml_1"                    # after the pick: with the helper


# ------------------------------------------------------------------------------------------------ rounds
def test_rounds_in_one_episode(runs):
    g = runs["gate"]
    assert [r["verbs_in_round"] for r in g["rounds"]] == [5, 7, 3] and {r["episode"] for r in g["rounds"]} == {1}
    assert g["end"]["state"] == "stopped" and g["end"]["verbs_total"] == 15
    rows = [json.loads(x) for x in (runs["dir"] / "gate" / "verbs.jsonl").read_text().splitlines()]
    end = [r for r in rows if r.get("kind") == "episode"]
    rows = [r for r in rows if r.get("kind") != "episode"]
    asked = [r for r in rows if not r["assisted"] and r.get("by") != "auto"]
    assert len(end) == 1 and end[0]["end"] == "gate_stop" and "score" in end[0]
    assert len(asked) == 15 and [sum(r["round"] == k for r in asked) for k in (1, 2, 3)] == [5, 7, 3]       # walks and assisted verbs are not counted
    assert any(r["assisted"] and isinstance(r["because"], int) for r in rows) and any(r.get("by") == "auto" for r in rows)
    keys = [v["key"] for v in EVAL.verb_list()]
    assert [r["key"] for r in rows] == keys[:len(rows)] and [r["n"] for r in rows] == list(range(1, len(rows) + 1))
    assert all({"round", "ep", "verdict", "reward", "turns", "wall_s", "command_index", "timing"} <= set(r) for r in asked)


class _Ex:
    def __init__(self):
        self.n_verb, self.stopping, self.paused_s, self.paused_since = 0, None, 0.0, None


def _fake_run(script, seen):
    """run_labtask's stand-in for the loop over episodes: script = what each episode does [(verbs, end, n of the verb that broke)]."""
    def run(client, task, model_for, *, out_dir, gate, on_verb, on_start, start_verb=0, start_command=0, **kw):
        n_ok, end, at = script[len(seen)] if len(seen) < len(script) else (0, "infra_error", start_verb or 1)
        seen.append((start_command, start_verb))
        ex = _Ex()
        on_start(types.SimpleNamespace(executor=types.SimpleNamespace(runner=types.SimpleNamespace(ep=f"E{len(seen)}"))))
        for i in range(n_ok):
            spec = {"instruction": f"v{i}", "verb_class": "door"}
            if gate(ex, spec, types.SimpleNamespace(step=1)) is False:
                return {"end": "gate_stop", "verbs": []}
            ex.n_verb += 1
            on_verb(dict(spec, step=1, n=(start_verb or 1) + i, verdict={"success": True}, turns=2))
        return {"end": end, "verbs": [], "infra_at": {"n": at} if end == "infra_error" else None}
    return run


def _gate(d, **kw):
    d.mkdir(parents=True, exist_ok=True)
    GT.write_json(d / "gate.json", dict({"round": 1, "quota_verbs": 100, "state": "run"}, **kw))
    return str(d)


def test_after_a_broken_simulator_the_task_goes_on_where_it_broke(tmp_path):
    seen = []
    script = [(3, "infra_error", 4), (0, "infra_error", 4), (2, "task_finished", None), (100, "task_finished", None)]
    stop = threading.Timer(1.5, lambda: _gate(tmp_path / "g", state="stop"))
    stop.start()
    end = GT.drive(object(), TASK, None, out_dir=tmp_path / "o", gate_dir=_gate(tmp_path / "g", quota_verbs=7), run=_fake_run(script, seen), log=lambda m: None)
    # the verb that broke twice is stepped over; a finished task starts again from its first command
    assert [s[1] for s in seen] == [0, 4, 5, 0] and end["state"] == "stopped" and end["verbs_in_round"] == 7


def test_a_driver_started_again_goes_on_where_it_was(tmp_path):
    g, seen = _gate(tmp_path / "g"), []
    GT.drive(object(), TASK, None, out_dir=tmp_path / "o", gate_dir=g, run=_fake_run([(4, "task_finished", None)], seen), log=lambda m: None, episodes=1)
    p = GT.read_json(tmp_path / "o" / "progress.json")
    assert p["state"] == "done" and p["verbs_total"] == 4 and p["calls_total"] == 8 and p["n"] == 5
    seen2 = []
    end = GT.drive(object(), TASK, None, out_dir=tmp_path / "o", gate_dir=g, run=_fake_run([(1, "task_finished", None)], seen2), log=lambda m: None, episodes=1)
    assert seen2 == [(0, 5)] and end["verbs_total"] == 5 and end["episode"] == 2


def test_a_simulator_that_never_works_ends_the_driver(tmp_path):
    seen = []
    end = GT.drive(object(), TASK, None, out_dir=tmp_path / "o", gate_dir=_gate(tmp_path / "g"), run=_fake_run([], seen), log=lambda m: None)
    assert end["state"] == "failed" and len(seen) == GT.MAX_BROKEN


# ------------------------------------------------------------------------------------------------ the pool
def _main(capsys, *a):
    rc = FL.main(list(a))
    return rc, capsys.readouterr().out


def test_pool_plan_ensure_status(tmp_path, monkeypatch, capsys):
    R, up, calls = tmp_path / "run", {}, []
    monkeypatch.setattr(FL, "health", lambda port, timeout=5: up.get(port))
    monkeypatch.setattr(FL, "host_up", lambda R_, s, card, env=None: (calls.append(("up", s, card)), up.__setitem__(FL.PORT0 + s, {"ok": True}))[0] is None)
    monkeypatch.setattr(FL, "host_down", lambda R_, s: calls.append(("down", s)) or up.pop(FL.PORT0 + s, None))
    pids = {}
    monkeypatch.setattr(FL, "driver_up", lambda R_, s, v, plan: (calls.append(("driver", s, v["start_verb"])), pids.__setitem__(s, 1),
                                                                 (R_ / "drivers" / f"slot{s}").mkdir(parents=True, exist_ok=True)))
    monkeypatch.setattr(FL, "driver_pid", lambda R_, s: pids.get(s))
    monkeypatch.setattr(FL, "driver_down", lambda R_, s, wait_s=10.0: pids.pop(s, None) is not None)
    rc, out = _main(capsys, "plan", "--run", str(R), "--slots", "1-8", "--cards", "4,5", "--starts", "4", "--policy", "http://127.0.0.1:1/v1", "--turns", "12")
    plan = json.loads((R / "fleet.json").read_text())
    starts = [plan["slots"][str(s)]["start_verb"] for s in range(1, 9)]
    assert rc == 0 and starts[::2] == starts[1::2] == [1] + [a for a, _ in FL.stretches(FL.verb_list(), 4)][1:] and {plan["slots"][str(s)]["card"] for s in (1, 2)} == {4, 5} and plan["driver"]["turns"] == 12
    rc, out = _main(capsys, "ensure", "--run", str(R))
    r = json.loads(out)
    assert rc == 0 and r["alive"] == 8 and r["drivers"] == 8 and sorted(r["hosts_started"]) == list(range(1, 9)) == sorted(r["drivers_started"])
    # nothing to do: nothing is touched; one died: only that one comes back
    calls.clear()
    assert json.loads(_main(capsys, "ensure", "--run", str(R))[1])["hosts_started"] == [] and calls == []
    up.pop(FL.PORT0 + 3), pids.pop(3)
    _main(capsys, "ensure", "--run", str(R))
    assert [c[:2] for c in calls] == [("up", 3), ("driver", 3)]
    # a hung verb: driver and simulator are restarted
    calls.clear()
    FL.write(R / "drivers" / "slot5" / "progress.json", {"state": "running", "t": time.time() - 9e4, "t_verb": time.time() - 9e4, "round": 1})
    assert "one verb for" in str(json.loads(_main(capsys, "ensure", "--run", str(R))[1])["hung"]) and [c[:2] for c in calls] == [("down", 5), ("up", 5), ("driver", 5)]
    # one at a time per folder
    lock = FL.locked(R)
    assert json.loads(_main(capsys, "ensure", "--run", str(R))[1])["busy"] is True
    assert "nothing started" in _main(capsys, "up", "--run", str(R), "--slots", "9", "--card", "4")[1]
    lock.close()
    rc, out = _main(capsys, "status", "--run", str(R))
    assert len(out.strip().splitlines()) == 9 and "hosts ok 8/8" in out
    calls.clear()
    assert json.loads(_main(capsys, "down", "--run", str(R), "--drivers-only")[1])["drivers_stopped"] == 8 and calls == []
    assert json.loads(_main(capsys, "down", "--run", str(R))[1])["stopped"] == 8


def test_pool_never_takes_a_waiting_driver_for_a_hung_one():
    now = time.time()
    plan = {"driver": {}}
    assert FL.hung(plan, {"state": "waiting", "t": now - 9e5, "t_verb": now - 9e5}, now) == ""
    assert FL.hung(plan, {"state": "running", "t": now - 100, "t_verb": now - 3000}, now) == ""
    assert "opening" in FL.hung(plan, {"state": "opening", "t": now - 4000}, now)


# ------------------------------------------------------------------------------------------------ the environment class
WORKER = '''
import sys
from rua.host2 import client as CL
from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
from rua.rl_lab import env as EV
seen = {"pick": 0}
def verdict(row):
    seen[row.get("verb_class")] = seen.get(row.get("verb_class"), 0) + 1
    return {"code": "PICK_FAILED", "message": "(stand-in)"} if row.get("verb_class") == "pick" and seen["pick"] == 1 else True
port = SP.StandInPort(verdict=verdict)
CL.Client = lambda p: SH.StandInHost(port, sys.argv[3] + "/host")
orig = LR.run_labtask
def run(client, *a, on_start=None, **k):
    def st(s):
        port.world = lambda: s.world
        on_start(s)
    return orig(client, *a, on_start=st, **k)
LR.run_labtask = run
EV.worker(*sys.argv[1:5])
'''


@pytest.fixture
def lab(tmp_path):
    needs.lab()
    (tmp_path / "worker.py").write_text(WORKER)
    env = EV.RuaLabEnv(19199, tmp_path / "env", worker=[PY, "-B", str(tmp_path / "worker.py")])
    yield env
    env.close()
    assert env.proc.poll() is not None


def test_env_one_reply_per_step_over_the_task(lab):
    obs = lab.reset(TASK, doable="off", max_verbs=4, turns=2)            # a done() before any robot call counts on a verb's last turn only
    assert obs["messages"][0]["role"] == "system" and any(p.get("type") == "text" for p in obs["messages"][-1]["content"])
    assert obs["verb"]["verb_class"] == "door" and obs["verb"]["key"].endswith("m.") and obs["verb"]["turn"] == 1
    first = obs["verb"]["key"]
    obs, r, done, info = lab.step("no code block at all")               # a reply that runs nothing: the verb goes on, the reply costs something
    assert obs["verb"]["key"] == first and obs["verb"]["turn"] == 2 and r < 0 and not done and info["verb"] is None and info["turn"]["rejected"]
    seen, total, infos = [], r, []
    while obs is not None:
        obs, r, done, info = lab.step("```python\ndone()\n```")
        total += r
        infos.append(info)
        if info["verb"]:
            seen.append((info["verb"]["verb_class"], info["verb"]["verdict"]["success"]))
    assert done and info["episode"]["end"] == "max_verbs" and info["episode"]["replies"] == 8 and info["episode"]["verbs_asked"] == 4
    assert seen[0] == ("door", True) and ("pick", False) in seen                                      # the verdict of the verb the reply ended
    between = [b for i in infos for b in i["between"]]
    assert any(b.get("by") == "auto" for b in between) and any(b["assisted"] and b["verb_class"] == "place" for b in between)
    assert info["episode"]["S"]["S"] < 1.0 and 2.0 < total < 3.2
    with pytest.raises(EV.EnvError):
        lab.step("again")


@live_lists
def test_env_reset_in_the_middle_and_further_on(lab):
    lab.reset(TASK, doable="off")
    obs = lab.reset(TASK, start_verb=175, on_fail="refuse", doable="off", max_verbs=1)       # the task under way is given up
    assert obs["verb"]["n"] >= 175 and obs["verb"]["command"] == 96
    with pytest.raises(TypeError):
        lab.reset(TASK, speed=3)


def test_env_over_http(tmp_path):
    class Fake:
        proc = types.SimpleNamespace(poll=lambda: None)

        def __init__(self, port, out):
            self.obs, self.n = None, 0

        def reset(self, **kw):
            self.obs = {"messages": [], "verb": {"key": "1|x", **kw}}
            return self.obs

        def step(self, reply):
            if reply == "bad":
                raise EV.EnvError("no")
            return None, 0.5, True, {"episode": {"end": "submit"}}

        def close(self):
            self.n = -1
    srv = EV.serve([19101, 19102], 0, tmp_path, make=Fake, block=False)
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None):
        q = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(q, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    assert [e["env"] for e in call("/envs")[1]["envs"]] == [19101, 19102]
    assert call("/step", {"env": 19101, "reply": "x"})[0] == 409                                      # reset first
    assert call("/reset", {"env": 19101, "task": TASK, "start_command": 3, "junk": 1})[1]["obs"]["verb"] == {"key": "1|x", "task": TASK, "start_command": 3}
    assert call("/step", {"env": 19101, "reply": "x"})[1] == {"obs": None, "reward": 0.5, "done": True, "info": {"episode": {"end": "submit"}}}
    assert call("/step", {"env": 19101, "reply": "bad"})[0] == 500 and call("/reset", {"env": 5})[0] == 404 and call("/nothing", {})[0] == 404
    assert call("/close", {"env": 19101})[1] == {"closed": True}
    srv.shutdown()


# ------------------------------------------------------------------------------------------------ evaluation
@live_lists
def test_evaluation_stretches_cover_the_list_and_never_cut_a_carry():
    vs = EVAL.verb_list()
    assert len(vs) == 407 and sum(v["verb_class"] != "base" for v in vs) == 271
    for m in (1, 7, 38):
        cut = EVAL.stretches(vs, m)
        assert len(cut) == m and cut[-1][1] == 408 and all(a[1] == b[0] for a, b in zip(cut, cut[1:]))
        for a, _b in cut:
            assert vs[a - 1]["verb_class"] != "base"
            before = [v for v in vs[:a - 1] if v["verb_class"] in ("pick", "place")]
            assert not before or before[-1]["verb_class"] == "place"
        assert all(v["verb_class"] == "base" for v in vs[:cut[0][0] - 1])
    j = EVAL.jobs(vs, range(1, 21), 2, 3)
    assert [s for s, v in j.items() if v["on_fail"] == "refuse"] == [1, 2] and len(j) == 20 and {v.get("try") for s, v in j.items() if s > 2} == {0, 1, 2}


@live_lists
def test_evaluation_counts_over_the_fixed_list(tmp_path):
    vs = EVAL.verb_list()
    hand_ = [v for v in vs if v["verb_class"] != "base"]
    R = tmp_path / "it_0001"
    plan = {"driver": {"model": "rl", "task": TASK}, "slots": {"1": {"driver": {"on_fail": "refuse"}}, "2": {"driver": {"on_fail": "assist", "try": 0}},
                                                                 "3": {"driver": {"on_fail": "assist", "try": 0}}}}

    def row(v, ok, **kw):
        return dict({"ep": "e", "k": v["k"], "n": v["n"], "key": v["key"], "command": v["command"], "verb_class": v["verb_class"], "turns": 1, "assisted": False,
                     "verdict": {"success": ok, "code": "OK" if ok else "SHORT"}, "reward": [{"turn": 0, "phi": 0.1}, {"turn": 1, "phi": 1.0 if ok else 0.5}]}, **kw)
    for s, rows in (("1", [row(vs[0], True, by="auto"), row(hand_[0], True), row(hand_[1], False)]), ("2", [row(v, True) for v in hand_[:100]]),
                    ("3", [row(hand_[100], False, assist={"done": True}), row(next(v for v in vs if v["k"] == 5), False, by="auto", event="item_dropped"),
                           row(hand_[101], False, assisted=True, because=5)])):
        d = R / "drivers" / f"slot{s}"
        d.mkdir(parents=True)
        (d / "verbs.jsonl").write_text("\n".join(json.dumps(r) for r in rows + [{"kind": "episode", "ep": "e", "score": 0.1}]))
        GT.write_json(d / "progress.json", {"state": "done"})
    r = EVAL.summary(R, plan, vs)
    assert r["hand_verbs"] == 271 and r["skill"]["done"] == 100 and r["skill"]["asked"] == 101 and r["not_finished"] == []
    assert r["skill"]["S"] == pytest.approx((100 + 0.5 * 0.4) / 271, abs=1e-3)               # an assisted verb counts 0 and stays in the list
    assert r["environment"] == {"walk_failed": 0, "item_dropped": 1, "simulator_broke": 0, "hand_verbs_lost": 1}      # said beside the score
    assert r["strict"]["episodes"][0]["done"] == 1 and r["strict"]["episodes"][0]["first_failed"]["key"] == hand_[1]["key"] and r["strict"]["score"] == 0.1
    assert "it_0001" in EVAL.table([r]) and sum(b["list"] for b in r["skill"]["by_class"].values()) == 271


def test_the_no_model_baselines_answer_in_the_models_place():
    import ast

    from rua.host2.wholetask import make_model
    assert make_model("nothing").generate([]).text == "```python\ndone()\n```"
    m = make_model("random")
    for _ in range(50):
        code = m.generate([]).text.split("```python\n")[1].split("\n```")[0]
        names = {n.func.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call)}
        assert names <= {"print", "move", "hand", "turn", "press", "tuck", "done"}


def test_a_body_without_a_ready_pose_stays_as_the_walk_left_it():
    from types import SimpleNamespace

    from rua.host2.labtask import assist as AS_
    assert AS_.ready_pose(SimpleNamespace(SC=SimpleNamespace(STATE={"adapter": object()}))) == {"arrival": "tucked"}


@live_lists
def test_a_room_variant_with_its_own_gold_has_its_own_verb_list():
    of = lambda v: FL.verbs_file(FL.TASK, {"HOST2_ROOM_INVENTORY": f"{FL.TASK}={v}"})      # noqa: E731
    assert of("tools") == FL.verbs_file(FL.TASK) == FL.VERBS[FL.TASK]                         # same gold, same numbers
    assert len(FL.verb_list(FL.TASK, of("tools_hexane"))) == 406 != len(FL.verb_list())


def test_every_task_of_a_plan_stands_in_its_own_lab(tmp_path, monkeypatch, capsys):
    """12-22: simulators of a lab 5 task came up in lab 1 ('no station ws_spray'), because only the start script knew a lab and its default was lab 1"""
    R, got = tmp_path / "run", {}
    monkeypatch.setattr(FL, "health", lambda port, timeout=5: None)
    monkeypatch.setattr(FL, "host_up", lambda R_, s, card, env=None, **k: got.__setitem__(s, env) or True)
    monkeypatch.setattr(FL, "driver_up", lambda *a: None)
    monkeypatch.setattr(FL, "driver_pid", lambda R_, s: None)
    _main(capsys, "plan", "--run", str(R), "--slots", "1-3", "--cards", "4", "--task", "l6_lab5_spray_dried_mannitol,l6_lab3_calcination,l6_lab1_gc_monitored_ester", "--starts", "3", "--host-env", "HOST2_PIN_CORES=1")
    _main(capsys, "ensure", "--run", str(R))
    assert {s: e["HOST2_SCENE"] for s, e in got.items()} == {1: "room:lab5", 2: "room:lab3", 3: "room:lab1"} and got[1]["HOST2_PIN_CORES"] == "1"
    # and a simulator refuses the task of another lab
    from rua.host2.labtask import host_side as HS
    H = HS.LabTaskRoutes({"id": None}, threading.Lock(), lambda code, m: RuntimeError(f"{code} {m}"), out_dir=tmp_path, body="b", port=lambda: None)
    monkeypatch.setenv("HOST2_SCENE", "room:lab1")
    with pytest.raises(RuntimeError, match="CONTRACT .*another lab"):
        H.r_open({"task": "l6_lab5_spray_dried_mannitol"})
