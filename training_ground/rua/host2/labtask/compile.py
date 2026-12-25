"""The robot-verb worklist of a lab-level task: the task's gold command list run through the chemlab terminal with the
LabTaskExecutor and the record runner (every robot verb recorded, answered success; no robot, no simulator, no model) ->

    rua/host2/checks/room/<name>.json  {task, totals, commands: [{i, command, needs_robot, verbs, symbolic_ops}], unexpanded, ...}

    python -m rua.host2.labtask.compile --task l6_lab1_gc_monitored_ester --name lab1_gc_ester_verbs [--work DIR]

The text world, its stations and the gold are chemlab's own (read only); the expansion is expand.py on the executor's tables."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CHECKS = REPO / "rua" / "host2" / "checks" / "room"
ITEM_CLASSES = ("pick", "place", "uncap", "recap", "pipette", "pour", "swirl", "scrape", "valve")


def run_gold(task_id, work, runner=None, executor_kw=None):
    """The gold through the harness with a LabTaskExecutor -> (episode dict, executor, steps list)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from robot_harness.core.paths import setup_chemlab
    setup_chemlab()
    from robot_harness.core.runner import run_episode

    from .executor import LabTaskExecutor, RecordRunner
    ex = LabTaskExecutor(runner=runner or RecordRunner(), **(executor_kw or {}))
    ep = run_episode({"executor": "labtask", "agent": "gold", "profile": "shell"}, task_id, work, executor=ex)
    steps = [json.loads(x) for x in (Path(work) / "steps.jsonl").read_text().splitlines() if x.strip()]
    return ep, ex, steps


def worklist(task_id, ep, ex, steps) -> dict:
    by_step = collections.defaultdict(list)
    for t in ex.trace:
        by_step[t["step"]].append(t)
    cmds = []
    for s in steps:
        if s.get("tool") != "bash":
            continue
        ts = by_step.get(s["step"], [])
        verbs = [dict({k: v.get(k) for k in ("k", "verb_class", "verb", "item", "instrument", "target", "station", "instruction",
                                              "source", "capability") if k != "capability" or v.get(k)}, **({"stations": v["stations"]} if v.get("spans_stations") else {}),
                      **({"gesture": {k: v["gesture"].get(k) for k in ("kind", "part", "key", "joint", "target", "keys") if k in v["gesture"]}}
                         if v.get("gesture") else {}), **({"from_station": v["from_station"]} if v.get("from_station") else {}),
                      **({"from_place": v["from_place"]} if v.get("from_place") else {}))      # where a picked item stands: doable.py's keys name it
                 for t in ts for v in t["verbs"]]
        sym = [{"instrument": t["call"].get("instrument"), "capability": t["call"].get("capability"), "op": t["call"].get("op"),
                "why": "; ".join(t.get("notes") or [])[:900]} for t in ts if t["status"] == "symbolic"]
        cmds.append({"i": s["step"], "command": (s.get("command") or "")[:400], "exit": s.get("exit"), "needs_robot": bool(verbs),
                     "verbs": verbs, **({"symbolic_ops": sym} if sym else {})})
    allv = [v for c in cmds for v in c["verbs"]]
    stations = []
    for v in allv:
        if v["station"] and v["station"] not in stations:
            stations.append(v["station"])
    items = sorted({v["item"] for v in allv if v["verb_class"] in ITEM_CLASSES and v.get("item")}
                   | {v["target"] for v in allv if v["verb_class"] in ("pipette", "pour") and v.get("target")})
    instruments = sorted({v["instrument"] for v in allv if v.get("instrument") and v["source"] in ("gesture planner", "asset gesture")})
    units = sorted({v["instrument"] for v in allv if v.get("instrument") and v["source"] == "labtask door map"})
    places = sorted({v["target"] for v in allv if v["verb_class"] == "place" and v.get("target")})
    bridges = set(getattr(ex.world, "bridges", None) or {}) if ex.world is not None else set()
    slot_instruments = sorted({p.split(":", 1)[0] for p in places if p.split(":", 1)[0] in bridges})
    sym = collections.Counter((s["instrument"], s["capability"]) for c in cmds for s in c.get("symbolic_ops") or [])
    sym_text_side = {}
    for c in cmds:
        for s in c.get("symbolic_ops") or []:
            if "text-side: " in s["why"]:
                sym_text_side.setdefault((s["instrument"], s["capability"]), s["why"].split("text-side: ", 1)[1])
    sym_why = {}
    for c in cmds:
        for s in c.get("symbolic_ops") or []:
            sym_why.setdefault((s["instrument"], s["capability"]), s["why"])
    walks = list(getattr(ex.world.robot, "walks", None) or []) if ex.world is not None else []
    return {
        "task": task_id, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "how": ("the task's gold command list run through the chemlab terminal (robot_harness Session + gold agent) with "
                "rua.host2.labtask.executor.LabTaskExecutor and the record runner: every robot verb answered success, the text world "
                "goes on as in text mode; verbs from the executor tables (robot_harness/executors/rua.py VERB_CLASS_OF, index_gesture, "
                "instruction_for) and the frozen lab's offline gesture planner (rua.isaac.index._ops); base moves made explicit from "
                "the room's station table (chemlab world/lab_stations.plan)"),
        "gold_run": {k: ep.get(k) for k in ("passed", "score", "ended", "commands", "lab_time_s", "world_seed")},
        "start_station": ex.ex.start_station,
        "totals": {
            "commands": len(cmds), "commands_needing_robot": sum(1 for c in cmds if c["needs_robot"]),
            "commands_text_only": sum(1 for c in cmds if not c["needs_robot"]),
            "robot_verbs": len(allv), "verbs_by_class": dict(collections.Counter(v["verb_class"] for v in allv).most_common()),
            "base_moves": sum(1 for v in allv if v["verb_class"] == "base"),
            "verbs_spanning_two_stations": sum(1 for v in allv if v.get("stations")),
            "stations_visited": stations, "n_stations": len(stations),
            "items": items, "n_items": len(items), "instruments_gestured": instruments,
            "instruments_with_items_placed_in": slot_instruments,
            "instruments_touched": sorted(set(instruments) | set(slot_instruments)), "storage_units_with_doors": units,
            "places_put_down_at": places,
            "instrument_verbs_by_source": dict(collections.Counter(v["source"] for v in allv if v["verb"] == "instrument")),
            "asset_gesture_verbs": dict(collections.Counter(f"{v['instrument']} {v.get('capability')} -> {v['verb_class']}" for v in allv
                                                            if v["source"] == "asset gesture")),
            "text_side_ops": sum(sym.values()),
            "text_world_walks": len(walks), "text_world_travel_m": round(sum(w.get("m", 0.0) for w in walks), 2),
        },
        "symbolic_instrument_ops": [dict({"instrument": k[0], "capability": k[1], "count": n, "why": sym_why[k]},
                                         **({"text_side_because": sym_text_side[k]} if k in sym_text_side else {}))
                                    for k, n in sym.most_common()],
        "not_expanded_by_the_executor_tables": {
            "robot_verbs": sorted({(u.get("verb") or "") for u in ex.ex.unexpanded if u.get("verb")}),
            "storage_door_verbs": ("open-door / close-door: not in the executor's VERB_CLASS_OF; mapped here to the 'door' pack "
                                   "(the unit's hinged doors to the text world's angle) - source 'labtask door map'"),
            "instrument_ops_without_gesture": sorted({f"{k[0]} {k[1]}" for k in sym}),
        },
        "commands": cmds,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work")
    a = ap.parse_args(argv)
    work = a.work or tempfile.mkdtemp(prefix="labtask_compile_")
    ep, ex, steps = run_gold(a.task, work)
    out = worklist(a.task, ep, ex, steps)
    CHECKS.mkdir(parents=True, exist_ok=True)
    p = CHECKS / f"{a.name}.json"
    p.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({"out": str(p), "gold_run": out["gold_run"], **{k: out["totals"][k] for k in (
        "commands", "commands_needing_robot", "robot_verbs", "verbs_by_class", "n_stations", "n_items")}}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
