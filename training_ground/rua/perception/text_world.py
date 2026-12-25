"""Harness side: WHERE the chemlab text world says each container is at the start of a step (id -> place), from the text
world's own records - never from simulator poses.  Standard library only.

The step observation carries only the instruction ("Pick up acid_2pct."): no place.  The place comes from what an agent in the
whole task has been told by the text world before this step:
  1. start locations: the world trace's `containers_touched[id].location` / `.type` / `.family` (the chemlab world's own day-start
     ledger, written by chemlab when the gold ran; `chemlab robot look` / the inventory answer the same);
  2. every executor call 1..n-1 of the recorded gold row (`verbs[k].verb / .args`, the chemlab commands that ran: `pick X` ->
     X is in the gripper, `place T` -> the held container is at T; the text world's replies say exactly that: "holding X (from
     quant_rack:Q13)", "placed X at T").
Fields read: the row's `task`, `t_start`, `trace` (path of the world trace) and `verbs[*].{n, call, verb, args, ok}`; the trace's
`containers_touched`.  Nothing else of either file is read (the row also stores final poses; they are not touched).
Limits: only pick / place move a container in this ledger (other verbs - pour, pipette, uncap, instrument gestures - leave it);
caps are not containers with ids; a verb whose args do not name the place (none in the executor rows seen) would leave it stale.
"""
from __future__ import annotations

import json
from pathlib import Path

MOVE_VERBS = ("pick", "place")
FAMILY_WORD = {"reagent_bottle": "bottle", "tube": "tube", "vial": "vial", "flask": "flask", "beaker": "beaker",
               "bottle": "bottle", "cylinder": "cylinder", "jar": "jar"}


def loc_key(loc):
    """chemlab location dict -> the place string the text world prints ('analysis_pad:P2', 'mt_xpr204e:pan', 'gripper')."""
    if not loc:
        return None
    if loc.get("robot"):
        return "gripper"
    if loc.get("instrument"):
        return f"{loc['instrument']}:{loc.get('slot')}"
    if loc.get("place"):
        return f"{loc['place']}:{loc['position']}" if loc.get("position") is not None else str(loc["place"])
    if loc.get("on"):
        return f"{loc['on']}:top"
    return None


def _row(row_file, task, t_start=None):
    found = None
    with open(row_file, encoding="utf-8") as f:
        for line in f:
            if f'"{task}"' not in line:
                continue
            r = json.loads(line)
            if r.get("task") != task:
                continue
            if t_start is None or r.get("t_start") == t_start:
                found = r
    if found is None:
        raise LookupError(f"no recorded row of {task} in {row_file}")
    return {"task": found["task"], "trace": found.get("trace"),
            "verbs": [{k: v.get(k) for k in ("n", "call", "verb", "args", "ok")} for v in found.get("verbs") or []]}


def ledger(task, n, row_file, trace_file=None, t_start=None):
    """-> {"where": {id: place}, "objects": {id: {place, type, family, word}}, "held": id | None, "source": str}: the text world's
    ledger just before executor call n (calls 1..n-1 replayed on the day-start locations)."""
    r = _row(row_file, task, t_start)
    tf = trace_file or r["trace"]
    tr = json.loads(Path(tf).read_text())
    objs = {}
    for cid, c in (tr.get("containers_touched") or {}).items():
        fam = c.get("family")
        objs[cid] = {"place": loc_key(c.get("location")), "type": c.get("type"), "family": fam,
                     "word": FAMILY_WORD.get(fam, (fam or "object").replace("_", " "))}
    held = None
    for v in r["verbs"]:
        if v["n"] is None or v["n"] >= n:
            break
        if v["call"] != "execute" or v["verb"] not in MOVE_VERBS or not v.get("ok"):
            continue
        a = v.get("args") or []
        if v["verb"] == "pick" and a:
            held = a[0]
            if held in objs:
                objs[held]["place"] = "gripper"
        elif v["verb"] == "place" and a and held is not None:
            if held in objs:
                objs[held]["place"] = a[0]
            held = None
    return {"where": {k: o["place"] for k, o in objs.items()}, "objects": objs, "held": held,
            "source": (f"chemlab text world: day-start locations of {Path(tf).name} (containers_touched) + the chemlab pick/place "
                       f"commands 1..{n - 1} of the recorded gold row ({Path(row_file).parent.parent.name}/"
                       f"{Path(row_file).parent.name}/{Path(row_file).name})")}


def ledger_for_step(row_meta):
    """The ledger for one index row (rua/isaac/data/step_tasks.jsonl: task, n, source.row_file, source.t_start)."""
    src = row_meta.get("source") or {}
    return ledger(row_meta["task"], int(row_meta["n"]), src["row_file"], t_start=src.get("t_start"))
