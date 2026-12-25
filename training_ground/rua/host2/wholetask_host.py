"""12-19 (whole task on host2): the bookkeeping of one episode that goes through a task's steps one after another on the live scene
(rua/host2/host.py r_reset -> r_next ... -> r_close; the gold side is rua.isaac.step_reset.advance).  Standard library only, no
Isaac: the host calls these with its own objects; rua/tests/test_wholetask_host2.py checks them offline.

The record (episode.json in the episode folder, and one 'task' row in rua_episodes.jsonl at close) carries every step: index id, n,
class, instruction, the actions with their outcome status, the verdict of the step's own skill pack (success, code, progress), sim
time, wall time, how it ended - and the speed settings of the episode (reset.speed, as every reset record)."""
from __future__ import annotations

import json
import time
from pathlib import Path

ACTION_KEEP = ("status", "reason", "steps", "sim_s", "wall_s", "station", "u_m", "v_m", "message")


def step_row(step: dict, captured: dict | None, log=print) -> dict:
    """The served row of an index step: the index row + the gold's captured call (its plan) + the sentence restated from that plan -
    the same for a reset (step 1) and for a later step of the whole task."""
    cap = captured or {}
    row = dict(step, plan=cap.get("plan") or {}, captured=cap)
    try:
        from rua.skills import _transfer as _TR
        row["instruction"] = _TR.restate(step.get("verb_class"), row.get("instruction"), step, row["plan"])
    except Exception as exc:  # noqa: BLE001
        log(f"step {step.get('id')}: sentence not restated ({type(exc).__name__}: {exc})")
    return row


def next_step_of(row: dict, index_rows) -> dict | None:
    """The task's next step in the index after `row` (the smallest n above row's n), or None at the task's last step."""
    n0, task = int(row.get("n") or 0), row.get("task")
    later = [r for r in index_rows if r.get("task") == task and int(r.get("n") or 0) > n0]
    return min(later, key=lambda r: int(r["n"])) if later else None


def new_record(ep: str, first: dict, body: str, reset: dict, ep_dir: str) -> dict:
    reset = reset or {}
    return {"ep": ep, "task": first.get("task"), "body": body, "dir": str(ep_dir), "first_step": first.get("id"),
            "speed": reset.get("speed"), "reset_wall_s": reset.get("wall_s"), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "t0": time.time(), "steps": [], "cur": None, "stopped": None}


def begin_step(wt: dict, row: dict, sess, between=None, advance_wall_s=None) -> None:
    wt["cur"] = {"n": row.get("n"), "id": row.get("id"), "task": row.get("task"), "verb_class": row.get("verb_class"), "instruction": row.get("instruction"),
                 "dir": getattr(sess, "dir", None), "t0": time.time(), "started": time.strftime("%H:%M:%S"),
                 "between_calls": list(between or []), "advance_wall_s": advance_wall_s}


def end_step(wt: dict, sess, out: dict, how: str) -> dict:
    """The open step's entry, finished from its session's log and its close output; appended to wt['steps']."""
    cur = wt.get("cur") or {}
    ro = (out or {}).get("readout") or {}
    acts = []
    for x in list(getattr(sess, "log", []) or []):
        o = x.get("outcome") or {}
        acts.append({"i": x.get("i"), "action": x.get("action"), **{k: o.get(k) for k in ACTION_KEEP if k in o}})
    e = dict(cur, actions=acts, verdict={"success": bool(ro.get("success")), "code": ro.get("code"), "progress": ro.get("progress")},
             readout=ro, end=ro.get("end") or getattr(sess, "over", None), ended_by=how, primitives=len(acts),
             primitive_counts=(out or {}).get("primitive_counts"), sim_s=(out or {}).get("sim_s"), prim_wall_s=(out or {}).get("wall_s"),
             wall_s=round(time.time() - float(cur.get("t0") or time.time()), 2))
    e.pop("t0", None)
    wt["steps"].append(e)
    wt["cur"] = None
    return e


def summary(wt: dict) -> list:
    return [{"n": e.get("n"), "id": e.get("id"), "verb_class": e.get("verb_class"), "success": (e.get("verdict") or {}).get("success"),
             "code": (e.get("verdict") or {}).get("code"), "primitives": e.get("primitives"), "sim_s": e.get("sim_s"),
             "wall_s": e.get("wall_s")} for e in wt.get("steps") or []]


def episode_row(wt: dict) -> dict:
    return {"ep": wt["ep"], "kind": "task", "task": wt.get("task"), "body": wt.get("body"), "first_step": wt.get("first_step"),
            "steps": summary(wt), "stopped": wt.get("stopped"), "speed": wt.get("speed"),
            "wall_s": round(time.time() - float(wt.get("t0") or time.time()), 1), "t": time.strftime("%Y-%m-%d %H:%M:%S")}


def write(wt: dict) -> None:
    d = Path(wt["dir"])
    d.mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in wt.items() if k != "t0"}
    rec["wall_s"] = round(time.time() - float(wt.get("t0") or time.time()), 1)
    (d / "episode.json").write_text(json.dumps(rec, indent=1, default=str))
