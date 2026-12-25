"""Round report from the result rows (rua/CONTRACT.md section 6) -> summary.md + summary.json (+ one static viewer per episode).

    python -m rua.report [--results rua/results/1205_1525] [--out <results>/report] [--no-viewers]

Single-step success by verb class x model x evolution round x perception mode x frame mode (+ backend, exec mode, split), RUA
results and plumbing numbers in separate sections (a row is plumbing when rua.rows.is_plumbing says so; it is recomputed here, a
row cannot claim otherwise); infra_error rows are out of every denominator and counted apart.  Whole-task rows with the share of
verbs done by programs vs scripted fallback vs refused; model calls (rua/results/<round>/model_calls.jsonl) and wall time.

Model of a step row: programs/<program_id>.json 'model' (B3's program metadata) if present, else the model of the row's
model_call_ids in model_calls.jsonl, else 'unknown'.  Stdlib only.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rua.rows import is_plumbing

STEP_KEYS = ("verb_class", "model", "evolution_round", "perception_mode", "frame_mode", "backend", "exec_mode", "split")
TEAM_BUDGET = 80


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append({"_bad_line": ln[:200]})
    return out


def n_prims(p):
    """Step rows carry `primitives` as a count (B2 benchmark, B3 evolve rows) or as the host's list (B1 /rua/close)."""
    if isinstance(p, (int, float)):
        return int(p)
    return len(p or [])


# ---------------------------------------------------------------- model calls
def model_calls(lines):
    """The call log has a 'reserved' line then a 'done' / 'error' line per call_id: the last line of each id wins."""
    last = {}
    for x in lines:
        if "call_id" in x:
            last[x["call_id"]] = {**last.get(x["call_id"], {}), **x}
    calls = list(last.values())
    real = [c for c in calls if not c.get("cached")]
    by = lambda k, xs: dict(Counter(str(c.get(k)) for c in xs))  # noqa: E731
    lat = [float(c["latency_s"]) for c in real if isinstance(c.get("latency_s"), (int, float))]
    return {"calls_logged": len(calls), "non_cached": len(real), "cached": len(calls) - len(real), "budget": TEAM_BUDGET,
            "budget_left": TEAM_BUDGET - len(real), "by_status": by("status", calls), "by_purpose": by("purpose", real),
            "by_caller": by("caller", real), "by_model": by("model", real), "by_effort": by("effort", real),
            "latency_s_total": round(sum(lat), 1), "latency_s_median": round(statistics.median(lat), 1) if lat else None,
            "input_tokens": sum(int(c.get("input_tokens") or 0) for c in real),
            "output_tokens": sum(int(c.get("output_tokens") or 0) for c in real),
            "cost_usd": round(sum(float(c.get("cost_usd") or 0.0) for c in real), 4), "_by_id": last}


def model_of(row, programs_dir, calls_by_id, cache):
    pid = row.get("program_id")
    if pid:
        if pid not in cache:
            m = None
            meta = Path(programs_dir) / (pid + ".json")
            man = Path(programs_dir) / pid.split("/")[0] / "FROZEN.json"      # X-Harness manifest: entry 'author'
            try:
                if not meta.is_file() and "/frozen_" in pid:     # B3 evaluate: <class>/frozen_<sha8> -> r<k>_<sha8>.json
                    cls, sha8 = pid.split("/", 1)[0], pid.rsplit("_", 1)[1]
                    meta = next(iter(sorted((Path(programs_dir) / cls).glob("r*_%s.json" % sha8))), meta)
                if meta.is_file():
                    m = json.loads(meta.read_text()).get("model")
                if not m and man.is_file():
                    progs = json.loads(man.read_text()).get("programs") or {}
                    e = progs.get(pid.split("/", 1)[1] + ".py") or {}
                    m = e.get("model") or e.get("author")
            except ValueError:
                m = None
            cache[pid] = m
        if cache[pid]:
            return cache[pid]
    ms = {calls_by_id[c].get("model") for c in (row.get("model_call_ids") or []) if c in calls_by_id}
    ms.discard(None)
    return "+".join(sorted(ms)) if ms else "unknown"


# ---------------------------------------------------------------- step rows
def _rate(s, n):
    return round(s / n, 4) if n else None


def step_groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in STEP_KEYS)].append(r)
    out = []
    for key, rs in sorted(g.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        scored = [r for r in rs if r.get("end") != "infra_error" and r.get("success") is not None]
        succ = sum(1 for r in scored if r.get("success"))
        prims = [n_prims(r.get("primitives")) for r in scored]
        codes = Counter(str((r.get("readout") or {}).get("code")) for r in scored if not r.get("success"))
        back = sum(1 for r in scored if "backfill" in str((r.get("readout") or {}).get("readout_source") or ""))
        out.append({**dict(zip(STEP_KEYS, key)), "episodes": len(rs), "scored": len(scored), "success": succ,
                    "rate": _rate(succ, len(scored)), "infra_errors": len(rs) - len(scored),
                    "ends": dict(Counter(str(r.get("end")) for r in rs)), "failure_codes": dict(codes), "backfilled_readouts": back,
                    "harness": sorted({str((r.get("harness") or {}).get("files_sha256")) for r in rs}),
                    "progress_mean": round(statistics.mean([float((r.get("readout") or {}).get("progress") or 0.0) for r in scored]), 4) if scored else None,
                    "primitives_median": statistics.median(prims) if prims else None,
                    "model_calls": sum(int(r.get("model_calls") or 0) for r in rs),
                    "wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in rs), 1),
                    "reset_wall_s": round(sum(float(r.get("reset_wall_s") or 0.0) for r in rs), 1),
                    "step_tasks": sorted({r.get("step_task") for r in rs})[:50]})
    return out


def task_table(rows):
    out = []
    for r in rows:
        p = r.get("programs") or {}
        n = int(r.get("verb_calls") or 0)
        pc, fb, rf = int(p.get("program_calls") or 0), int(r.get("fallback_calls") or 0), int(p.get("refused_no_program") or 0)
        out.append({"task": r.get("task"), "split": r.get("split"), "backend": r.get("backend"), "agent": r.get("agent"),
                    "exec_mode": r.get("exec_mode"), "perception_mode": r.get("perception_mode"), "frame_mode": r.get("frame_mode"),
                    "passed": r.get("passed"), "infra": task_infra(r), "score": r.get("score"), "verb_calls": n, "verb_ok": r.get("verb_ok"),
                    "program_calls": pc, "program_ok": p.get("program_ok"), "fallback_calls": fb, "refused_no_program": rf,
                    "program_share": _rate(pc, n), "fallback_share": _rate(fb, n), "fallback_rule": p.get("fallback"),
                    "model_calls": r.get("model_calls"), "lab_time_s": r.get("lab_time_s"), "wall_s": r.get("wall_s"),
                    "error": r.get("error"), "ts": r.get("ts")})
    return out


def task_infra(r):
    """A whole-task row lost to infrastructure (a verb program's infra_error, the episode's session error, passed None): out of
    the pass rate, like infra step rows."""
    p = r.get("programs") or {}
    return r.get("passed") is None or int(p.get("program_infra_errors") or 0) > 0 or bool(p.get("infra"))


def task_totals(t):
    scored = [r for r in t if not r["infra"]]
    n = len(scored)
    passed = sum(1 for r in scored if r["passed"])
    vc = sum(r["verb_calls"] for r in t)
    return {"episodes": len(t), "scored": n, "infra_errors": len(t) - n, "passed": passed, "pass_rate": _rate(passed, n),
            "verb_calls": vc,
            "program_calls": sum(r["program_calls"] for r in t), "fallback_calls": sum(r["fallback_calls"] for r in t),
            "refused_no_program": sum(r["refused_no_program"] for r in t),
            "program_share": _rate(sum(r["program_calls"] for r in t), vc),
            "wall_s": round(sum(float(r["wall_s"] or 0.0) for r in t), 1)}


# ---------------------------------------------------------------- markdown
def _f(x):
    return "-" if x is None else ("%.3f" % x if isinstance(x, float) else str(x))


def _step_md(groups):
    if not groups:
        return "_none_\n"
    lines = ["| class | model | round | perception | frames | backend | exec | split | success | rate | infra | ends | failure codes | "
             "progress | prims med | model calls | wall s | harness |", "|" + "---|" * 18]
    for g in groups:
        lines.append("| %s |" % " | ".join(_f(x) for x in (
            g["verb_class"], g["model"], g["evolution_round"], g["perception_mode"], g["frame_mode"], g["backend"], g["exec_mode"],
            g["split"], "%d/%d" % (g["success"], g["scored"]), g["rate"], g["infra_errors"],
            ", ".join("%s %d" % kv for kv in sorted(g["ends"].items())),
            (", ".join("%s %d" % kv for kv in sorted(g["failure_codes"].items())) or "-")
            + (" (%d read-outs backfilled from the host log)" % g["backfilled_readouts"] if g["backfilled_readouts"] else ""),
            g["progress_mean"], g["primitives_median"],
            g["model_calls"], g["wall_s"], ", ".join(g["harness"]) if g["harness"] != ["None"] else "not recorded")))
    return "\n".join(lines) + "\n"


def _task_md(t):
    if not t:
        return "_none_\n"
    tot = task_totals(t)
    lines = ["| task | split | backend | agent | perception | frames | passed | score | verbs | by program (ok) | scripted fallback | "
             "refused | program share | fallback rule | model calls | wall s |", "|" + "---|" * 16]
    for r in t:
        lines.append("| %s |" % " | ".join(_f(x) for x in (
            r["task"], r["split"], r["backend"], r["agent"], r["perception_mode"], r["frame_mode"], r["passed"], r["score"],
            r["verb_calls"], "%s (%s)" % (r["program_calls"], _f(r["program_ok"])), r["fallback_calls"], r["refused_no_program"],
            r["program_share"], r["fallback_rule"], r["model_calls"], r["wall_s"])))
    lines.append("\nTotal: %d episodes (%d infra, not scored), passed %d of %d (%s); %d verbs: %d by programs (share %s), %d scripted fallback, %d refused; "
                 "wall %s s." % (tot["episodes"], tot["infra_errors"], tot["passed"], tot["scored"], _f(tot["pass_rate"]), tot["verb_calls"], tot["program_calls"],
                                 _f(tot["program_share"]), tot["fallback_calls"], tot["refused_no_program"], tot["wall_s"]))
    return "\n".join(lines) + "\n"


def build(results_dir, out_dir=None, viewers=True):
    from rua import ROUND
    results_dir = Path(results_dir)
    out_dir = Path(out_dir or results_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    programs_dir = results_dir / "programs"
    steps = [r for r in read_jsonl(results_dir / "steps.jsonl") if "_bad_line" not in r]
    tasks = [r for r in read_jsonl(results_dir / "tasks.jsonl") if "_bad_line" not in r]
    mc = model_calls(read_jsonl(results_dir / "model_calls.jsonl"))
    by_id, cache = mc.pop("_by_id"), {}
    for r in steps + tasks:                   # never trust a stored flag: recompute (make_row does the same)
        r["plumbing"] = is_plumbing(r.get("backend"), r.get("perception_mode"), r.get("frame_mode"))
    for r in steps:
        r["model"] = model_of(r, programs_dir, by_id, cache)
    leak = [r.get("step_task") for r in steps if r.get("split") == "test" and r.get("exec_mode") not in ("offline", "semi_online")]
    rua_steps, plumb_steps = [r for r in steps if not r["plumbing"]], [r for r in steps if r["plumbing"]]
    rua_tasks, plumb_tasks = task_table([r for r in tasks if not r["plumbing"]]), task_table([r for r in tasks if r["plumbing"]])
    summary = {
        "round": ROUND, "results_dir": str(results_dir),
        "rua": {"steps": step_groups(rua_steps), "tasks": rua_tasks, "task_totals": task_totals(rua_tasks)},
        "plumbing": {"steps": step_groups(plumb_steps), "tasks": plumb_tasks, "task_totals": task_totals(plumb_tasks)},
        "counts": {"step_rows": len(steps), "task_rows": len(tasks), "rua_step_rows": len(rua_steps), "plumbing_step_rows": len(plumb_steps),
                   "infra_error_step_rows": sum(1 for r in steps if r.get("end") == "infra_error"),
                   "test_rows_with_unknown_exec_mode": leak},
        "model_calls": mc,
        "wall_s": {"steps": round(sum(float(r.get("wall_s") or 0.0) for r in steps), 1),
                   "steps_reset": round(sum(float(r.get("reset_wall_s") or 0.0) for r in steps), 1),
                   "tasks": round(sum(float(r.get("wall_s") or 0.0) for r in tasks), 1),
                   "model_latency": mc["latency_s_total"]},
    }
    viewer_links = []
    if viewers:
        from .viewer import write_step_viewer
        for i, r in enumerate(steps):
            name = "%04d_%s.html" % (i, "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(r.get("step_task"))))
            ep = (r.get("readout") or {}).get("ep")
            fdir = results_dir / "episodes" / str(ep) if ep else None
            write_step_viewer(r, out_dir / "viewers" / name, programs_dir=programs_dir, frames_dir=fdir)
            viewer_links.append((r, "viewers/" + name))
    summary["viewers"] = [v for _r, v in viewer_links]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
    md = ["# RUA round %s report" % ROUND, "",
          "Rows: %d step, %d whole-task. A row is a **plumbing number** when backend != isaac, perception != detector or frames not "
          "in (isaac, ue5_5090); plumbing numbers are never RUA results. infra_error rows are left out of every denominator." % (
              len(steps), len(tasks)), "",
          "## RUA results (real frames + detector perception + Isaac)", "", "### Single-step control success", "", _step_md(summary["rua"]["steps"]),
          "### Whole tasks", "", _task_md(rua_tasks),
          "## Plumbing numbers (NOT RUA results: truth perception, placeholder frames or mock host)", "",
          "### Single-step (plumbing)", "", _step_md(summary["plumbing"]["steps"]), "### Whole tasks (plumbing)", "", _task_md(plumb_tasks),
          "## Model calls", "",
          "Non-cached %d of the team budget %d (left %d); cached %d; by purpose %s; by caller %s; models %s, effort %s; latency %s s "
          "(median %s); tokens %d in / %d out; cost $%s." % (
              mc["non_cached"], mc["budget"], mc["budget_left"], mc["cached"], mc["by_purpose"], mc["by_caller"], mc["by_model"],
              mc["by_effort"], mc["latency_s_total"], _f(mc["latency_s_median"]), mc["input_tokens"], mc["output_tokens"], mc["cost_usd"]), "",
          "## Wall time", "", "Step episodes %s s (+ resets %s s), whole tasks %s s, model latency %s s." % (
              summary["wall_s"]["steps"], summary["wall_s"]["steps_reset"], summary["wall_s"]["tasks"], summary["wall_s"]["model_latency"]), ""]
    if leak:
        md += ["**Warning:** test rows with an unknown exec mode: %s" % ", ".join(map(str, leak[:20])), ""]
    if viewer_links:
        md += ["## Episode viewers", ""] + ["- [%s](%s)%s %s" % (r.get("step_task"), v, " (plumbing)" if r["plumbing"] else "",
                                                                  "ok" if r.get("success") else r.get("end")) for r, v in viewer_links[:500]] + [""]
    (out_dir / "summary.md").write_text("\n".join(md))
    return summary
