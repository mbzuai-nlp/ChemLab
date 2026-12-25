"""collect.py - one round of RL rollouts and its scoring.

    collect.py run   --out ROUND --hosts HOSTS.json --task T [--wall-s 1800] [--hard-s 3000]
    collect.py score --out ROUND [--gamma 0.8]

run: one whole lab task per simulator at the same time (rua.host2.wholetask labtask, model rl:ROUND/ep_<port>): the gold command
list is typed at the terminal, the model carries out every robot verb with its camera pictures, each verb is judged by the lab.
HOSTS.json: [{"port", "policy": "http://127.0.0.1:18980/v1", "vision": "http://127.0.0.1:18771"}, ...].  An episode ends by
itself (task finished or its wall budget, checked between commands); --hard-s is the stop for a driver that does not come back
(stopped by its PID; that episode is not used).

score: every model call becomes one training row with an advantage (ROUND/samples.jsonl) and ROUND/stats.json.
  reward of a verb    = 1 if the lab judged it done, else 0.5 x the judge's own progress value (0..1)
  return of a verb    = its reward + gamma x the return of the episode's next verb (what the hands did decides what comes next)
  baseline of a call  = the mean return, over this round's episodes, of the same verb (same command, same instruction) among those
                        that reached the call's turn (turn 1: all of them)
  return of a call    = the return of its verb x 0.9 per further turn the verb still took (--turn-gamma)
  advantage of a call = (return of the call - baseline) / the round's standard deviation.
  Verbs fewer than 3 episodes reached and infrastructure endings are left out.  A reply cut by the length cap stays (its row says
  meta.finish = "length"; the trainer then puts no end-of-turn token on it)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PY = WH.SIM_PY


def run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    hosts = json.loads(Path(a.hosts).read_text())
    procs = []
    for h in hosts:
        ep = out / f"ep_{h['port']}"
        ep.mkdir(exist_ok=True)
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", RUA_LOCAL_URL=h["policy"], RUA_VISION_URL=h["vision"],
                   RUA_LOCAL_VERB_CALLS=str(a.verb_calls), RUA_LOCAL_VERB_WALL_S=str(a.verb_wall_s), RUA_LOCAL_REPLY_TOKENS=str(a.reply_tokens))
        cmd = [PY, "-B", "-m", "rua.host2.wholetask", "labtask", "--port", str(h["port"]), "--task", a.task, "--model", f"rl:{ep}",
               "--out", str(ep), "--wall-s", str(a.wall_s)] + (["--max-commands", str(a.max_commands)] if a.max_commands else [])
        log = open(ep / "driver.log", "w")
        procs.append((h, subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)))
        time.sleep(0.2)
    (out / "run.json").write_text(json.dumps({"task": a.task, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "hosts": hosts,
                                              "pids": [p.pid for _, p in procs], "args": vars(a)}, indent=1))
    t0 = time.time()
    while any(p.poll() is None for _, p in procs) and time.time() - t0 < a.hard_s:
        time.sleep(5)
    killed = []
    for h, p in procs:
        if p.poll() is None:                    # only the drivers this call started, by PID
            p.send_signal(signal.SIGTERM)
            killed.append(h["port"])
    time.sleep(5 if killed else 0)
    for _, p in procs:
        if p.poll() is None:
            p.kill()
    meta = json.loads((out / "run.json").read_text())
    meta.update(wall_s=round(time.time() - t0, 1), stopped_at_hard_limit=killed, exit={str(h["port"]): p.poll() for h, p in procs})
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"round": str(out), "episodes": len(procs), "wall_s": meta["wall_s"], "stopped": killed}))


def verb_reward(v):
    vd = v.get("verdict") or {}
    if vd.get("success"):
        return 1.0
    try:
        return 0.5 * max(0.0, min(1.0, float(vd.get("progress") or 0.0)))
    except (TypeError, ValueError):
        return 0.0


def score(a):
    out = Path(a.out).resolve()
    eps, groups = [], defaultdict(list)
    for ep in sorted(out.glob("ep_*")):
        f = ep / "labtask.json"
        if not f.is_file():
            eps.append({"ep": ep.name, "used": False, "why": "no record (driver stopped)"})
            continue
        rec = json.loads(f.read_text())
        if rec.get("end") is None:
            eps.append({"ep": ep.name, "used": False, "why": "not ended when the round was scored"})
            continue
        verbs = [v for v in rec.get("verbs") or [] if not (v.get("verdict") or {}).get("infra")]
        infra = rec.get("end") in ("infra_error", "driver_error")
        rs = [verb_reward(v) for v in verbs]
        g, ret = 0.0, [0.0] * len(verbs)
        for i in range(len(verbs) - 1, -1, -1):
            g = rs[i] + a.gamma * g
            ret[i] = g
        row = {"ep": ep.name, "used": True, "end": rec.get("end"), "infra": infra, "wall_s": rec.get("wall_s"), "commands": len(rec.get("commands") or []),
               "verbs": len(verbs), "verbs_ok": sum(1 for v in verbs if (v.get("verdict") or {}).get("success")), "reward_sum": round(sum(rs), 3),
               "score": (rec.get("score") or {}).get("score"), "chemlab_reward": (rec.get("chemlab") or {}).get("reward"),
               "by_verb": [{"k": v.get("k"), "key": f"{v.get('step')}|{v.get('instruction')}", "verb_class": v.get("verb_class"),
                            "code": (v.get("verdict") or {}).get("code"), "ep_step": (v.get("verdict") or {}).get("ep_step"),
                            "reward": rs[i], "return": round(ret[i], 4), "wall_s": v.get("wall_s")} for i, v in enumerate(verbs)]}
        eps.append(row)
        for bv in row["by_verb"]:
            groups[bv["key"]].append(bv["return"])
    # The baseline of a call depends on WHERE in its verb the call is: the mean return of the verbs (same key) that reached that turn.
    # (A single per-verb baseline punishes every late turn - those exist only in verbs that are already failing - and so teaches
    # the model to stop looking at the state; seen in round 2 of the 12-21 pilot.)
    cand, left, reached, n_turns = [], defaultdict(int), defaultdict(list), {}
    for e in eps:
        if not e.get("used"):
            continue
        by_step = {bv["ep_step"]: bv for bv in e["by_verb"] if bv.get("ep_step")}
        sf = out / e["ep"] / "samples.jsonl"
        for line in (sf.read_text().splitlines() if sf.is_file() else []):
            s = json.loads(line)
            m = s.get("meta") or {}
            bv = by_step.get(m.get("step_task"))
            if bv is None:
                left["verb not judged"] += 1
                continue
            t = int(m.get("turn") or 1)
            vid = (e["ep"], m.get("step_task"))
            n_turns[vid] = (max(t, n_turns.get(vid, (0, bv))[0]), bv)
            cand.append((e, bv, t, vid, s))
    # the return of a call = the return of its verb, discounted once per further turn the verb still took (a verb finished in
    # fewer turns is worth more to the calls that got it there: the episode's time is capped)
    call_ret = lambda bv, t, T: bv["return"] * a.turn_gamma ** (T - t)
    for (ep_name, _), (T, bv) in n_turns.items():
        for t in range(1, T + 1):
            reached[(bv["key"], t)].append(call_ret(bv, t, T))
    base = {k: sum(v) / len(v) for k, v in reached.items() if len(v) >= a.min_group}
    rows = []
    for e, bv, t, vid, s in cand:
        if (bv["key"], t) not in base:
            left["turn reached by too few episodes"] += 1
        elif not (s.get("reply") or "").strip():
            left["empty reply"] += 1
        else:
            b0, g = base[(bv["key"], t)], call_ret(bv, t, n_turns[vid][0])
            s["raw_adv"] = g - b0
            s["meta"].update(ep=e["ep"], key=bv["key"], verb_return=bv["return"], call_return=round(g, 4), baseline=round(b0, 4), code=bv["code"])
            rows.append(s)
    n = len(rows)
    sd = (sum(r["raw_adv"] ** 2 for r in rows) / n) ** 0.5 if n else 0.0
    with open(out / "samples.jsonl", "w") as f:
        for r in rows:
            r["adv"] = round(r.pop("raw_adv") / sd, 5) if sd > 1e-9 else 0.0
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cls = defaultdict(lambda: [0, 0])
    codes = defaultdict(lambda: defaultdict(int))
    for e in eps:
        for bv in e.get("by_verb") or []:
            cls[bv["verb_class"]][0] += 1
            cls[bv["verb_class"]][1] += int(bv["reward"] >= 1.0)
            codes[bv["verb_class"]][bv["code"]] += 1
    used = [e for e in eps if e.get("used")]
    stats = {"round": str(out), "episodes": len(eps), "episodes_used": len(used),
             "mean_reward_sum": round(sum(e["reward_sum"] for e in used) / max(1, len(used)), 4),
             "mean_verbs": round(sum(e["verbs"] for e in used) / max(1, len(used)), 2),
             "mean_verbs_ok": round(sum(e["verbs_ok"] for e in used) / max(1, len(used)), 3),
             "mean_commands": round(sum(e["commands"] for e in used) / max(1, len(used)), 1),
             "by_class": {k: {"attempts": v[0], "ok": v[1], "rate": round(v[1] / v[0], 3), "codes": dict(codes[k])} for k, v in sorted(cls.items())},
             "groups": len(groups), "groups_with_baseline": len(base), "baseline": "mean return of the verbs (same key) that reached the call's turn",
             "groups_with_spread": sum(1 for k in base if max(reached[k]) - min(reached[k]) > 1e-9),
             "samples": n, "samples_nonzero_adv": sum(1 for r in rows if abs(r["adv"]) > 1e-6), "adv_std_raw": round(sd, 5),
             "left_out": dict(left), "gamma": a.gamma, "turn_gamma": a.turn_gamma, "ends": dict((k, sum(1 for e in used if e.get("end") == k)) for k in {e.get("end") for e in used}),
             "episodes_detail": eps}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "episodes_detail"}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "score"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hosts")
    ap.add_argument("--task", default="l6_lab1_gc_monitored_ester")
    ap.add_argument("--wall-s", type=float, default=1800.0)
    ap.add_argument("--hard-s", type=float, default=3000.0)
    ap.add_argument("--max-commands", type=int)
    ap.add_argument("--verb-calls", type=int, default=6)
    ap.add_argument("--verb-wall-s", type=float, default=420.0)
    ap.add_argument("--reply-tokens", type=int, default=1500)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--turn-gamma", type=float, default=0.9)
    ap.add_argument("--min-group", type=int, default=3)
    a = ap.parse_args(argv)
    (run if a.mode == "run" else score)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
