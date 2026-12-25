"""evaluate.py - how good is a policy: two numbers on a fixed protocol (CONTRACT.md section 8).

    evaluate.py run    --run EVAL --name it_0007 --slots 1-40 --cards 4,5,6,7 --policy URL[,URL] --vision 4=URL,...
                       [--strict 2] [--tries 1] [--model rl | nothing | random] [--task T[,T2,...]] [--verbs-each M] [--hand-over on | off]
                       [--alone N [--then rescue | stop] [--alone-verbs M]]
    evaluate.py report --run EVAL                       every policy evaluated in this folder, side by side

skill   the whole list of the task's hand verbs, each verb asked, a failed one finished by the helper (on_fail assist): which verbs can
        it do.  The list is cut into as many stretches as there are simulators (cut only where nothing is in a hand) and done --tries
        times.  S = sum(w R) / sum(w) over the fixed list, mean over the tries.  The item of a failed pick is set into the robot's hand by
        the helper (the pick stays 0), so its place, pour ... is asked as well; --hand-over off, and every number made before 12-22 16:00:
        it is not asked: 0.  Compare only numbers made the same way (result.json "hand_over").
strict  the task from its first command, nobody helps (on_fail refuse): how far does it get alone.  --strict simulators, one task each:
        S over the same list, the verbs done, where it first failed, the task's own final score.
alone   (--alone N, default 0: nothing of it) how many hand verbs in a row the policy does ITSELF, from what its own verbs left behind, before the first one it does not finish within its
        turns.  N simulators of every task play it, the first from the task's first verb, the others from starts spread evenly over the task (cut where nothing is in a hand).
        --then stop: the task ends at that first verb.  --then rescue (default): it goes on after a counted rescue (the helper finishes the verb, on_fail assist) to the next
        simulator's start, so that the N together play the whole task once, or with --alone-verbs M so many hand verbs.  The number up to the first break is the same in both.
        A verb the body is known not to do is a break: with rescue it is not asked (the helper does it), with stop it is asked.  Judges, turns, walks and waiting: as in the other two;
        no near starts, no rests.  result.json "alone" (alone.py: summary), "alone_simulators"; alone.py EVAL/NAME reads the same from any exam.
        The whole of the five tasks once, 60 simulators: --strict 0 --alone 12.
Several tasks (--task A,B,..): the simulators are shared out among them; result.json has every task on its own ("tasks") and all of them together.
--verbs-each M: a shorter exam: every skill simulator does one stretch of about M hand verbs, the stretches spread evenly over the task; the fixed
list is then the verbs of those stretches (result.json "stretches": compare only exams with the same ones, i.e. the same --slots, --task, --strict, M).
--bodies A=1,B=1 (bodybook.py; default: all simulators are RL_BODY): the simulators of a task are shared out among these robots, each does its own exam; result.json is the run's
own body's, "bodies" has every other's own result: never one number of two robots.
Walks are the driver's (section 2a): not asked, not scored.  The same task, lab seed (101), verb list, budgets (replies a verb: the training's) and judge
for every policy; replies are sampled as in training (temperature 1), so --tries / --strict say how much luck is in a number.
Baselines on the same protocol: --model nothing (done() at once: what the scene gives for free; since walks are the driver's this is also
the walk-only baseline) and --model random (random controls).

The simulators must be free (no other driver's episode is open on them): fleet.py down --drivers-only on the training run's folder first.
--of RUN: these are RUN's simulators; one that hangs may be ended and started again.  Without it an exam on simulators that another folder started is refused.
Who answers: not --name says it but the servers of --policy: their newest policy.  So load ONE policy (serving.py load), hold its exam, then load the next.  Asked before anything is
written, and again at the end: a name with it_<number> in it is refused (exit 2) when another policy answers, with --of RUN and exactly that name also when it is not RUN's own it_<number>;
servers that differ are refused.  An exam in which the policy changed gets no result (exit 3).  Any other name is only a label: who answers is printed.  result.json "answered_by".
EVAL/<name>/: fleet.json, gate/, drivers/ (as in training: verbs.jsonl ...), result.json."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from rua.rl_lab import alone as AL, bodybook as BB, fleet as FL  # noqa: E402

TASK, verb_list, stretches = FL.TASK, FL.verb_list, FL.stretches
OVER = ("done", "failed", "stopped")


def alone_jobs(verbs, slots, then="rescue", most=0, tries=1) -> dict:
    """{slot: its driver's options} of the simulators that play the task alone (module doc).  then rescue: each to the next one's start (most: so many hand verbs at most); stop: to its first verb that is not done."""
    slots, out = list(slots), {}
    if not slots:
        return out
    tries = max(1, min(int(tries), len(slots)))
    cut, hand = stretches(verbs, len(slots) // tries), [v["n"] for v in verbs if v["verb_class"] != "base"]
    for i, s in enumerate(slots[:len(cut) * tries]):
        a, b = cut[i % len(cut)]
        out[s] = {"on_fail": "stop" if then == "stop" else "assist", "alone": then, "episodes": 1, "start_verb": a, "try": i // len(cut)}
        if then != "stop":
            mine = [n for n in hand if a <= n < b]
            out[s]["stop_verb"] = mine[int(most)] if most and len(mine) > int(most) else b
    return out


def jobs(verbs, slots, strict, tries, each=0, alone=0, then="rescue", alone_verbs=0) -> dict:
    """{slot: its driver's options}."""
    slots = list(slots)
    strict = min(int(strict), len(slots))
    out = {s: {"on_fail": "refuse", "episodes": 1} for s in slots[:strict]}
    if alone:
        out.update(alone_jobs(verbs, slots[strict:strict + int(alone)], then, alone_verbs, tries))
        strict = min(strict + int(alone), len(slots))
    rest, per = slots[strict:], 0
    if rest:
        tries = max(1, min(int(tries), len(rest)))
        per = len(rest) // tries
        cut = stretches(verbs, per)
        if each:                                       # a shorter exam: `per` stretches of about `each` hand verbs, evenly over the task
            small = stretches(verbs, -(-sum(v["verb_class"] != "base" for v in verbs) // int(each)))
            cut = small if len(small) <= per else [small[round(i * (len(small) - 1) / max(1, per - 1))] for i in range(per)]
        for i, s in enumerate(rest[:len(cut) * tries]):
            a, b = cut[i % len(cut)]
            out[s] = {"on_fail": "assist", "episodes": 1, "start_verb": a, "stop_verb": b, "try": i // len(cut)}
    return out


def rows_of(d) -> tuple:
    rows = [json.loads(x) for x in (d / "verbs.jsonl").read_text().splitlines() if x.strip()] if (d / "verbs.jsonl").is_file() else []
    return [r for r in rows if r.get("kind") != "episode"], [r for r in rows if r.get("kind") == "episode"]


def shared_out(slots, tasks) -> dict:
    """{task: its simulators}, in equal blocks, as the training's plan does it."""
    slots = list(slots)
    return {t: slots[len(slots) * k // len(tasks):len(slots) * (k + 1) // len(tasks)] for k, t in enumerate(tasks)}


def asked_list(verbs, drivers) -> list:
    """The verbs an exam asks: the whole list, or the stretches its simulators got (--verbs-each)."""
    cut = {(d["start_verb"], d["stop_verb"]) for d in drivers if d.get("stop_verb") and not d.get("alone")}
    return [v for v in verbs if any(a <= v["n"] < b for a, b in cut)] if cut else list(verbs)


def full(R, plan, lists) -> dict:
    """result.json: one task as before; several: every task on its own and all of them together (each verb of the lists with its weight).  Several robots: the run's own, and the others' own under "bodies"."""
    from rua.rl_lab import reward as RW

    if BB.others(plan):
        of_body = lambda b: dict(plan, slots={s: {k: x for k, x in v.items() if k != "body"} for s, v in plan["slots"].items() if BB.other(plan, s) == b})      # noqa: E731
        return {**full(R, of_body(""), lists), "body": plan["body"], "bodies": {b: full(R, of_body(b), lists) for b in BB.others(plan)}}

    each = (plan.get("driver") or {}).get("verbs_each")
    of = lambda t: {s: v for s, v in plan["slots"].items() if ((v.get("driver") or {}).get("task") or (plan.get("driver") or {}).get("task") or TASK) == t}
    fixed = {t: asked_list(vs, [v.get("driver") or {} for v in of(t).values()]) if each else vs for t, vs in lists.items()}
    cuts = {t: sorted({(d["start_verb"], d["stop_verb"]) for d in ((v.get("driver") or {}) for v in of(t).values()) if d.get("stop_verb") and not d.get("alone")}) for t in lists}
    if len(lists) == 1:
        t, vs = next(iter(fixed.items()))
        return {**summary(R, plan, vs), **({"stretches": cuts[t]} if each else {})}
    per = {t: {**summary(R, dict(plan, slots=of(t), driver=dict(plan.get("driver") or {}, task=t)), vs), **({"stretches": cuts[t]} if each else {})} for t, vs in fixed.items()}
    w = {t: sum(RW.weight(v["verb_class"]) for v in vs) for t, vs in fixed.items()}
    mean = lambda f, x: round(sum(w[t] * f(per[t]) for t in x) / sum(w[t] for t in x), 4) if x else None
    sk, st, by = [t for t in per if per[t]["skill"]], [t for t in per if per[t]["strict"]], {}
    for t in sk:
        for c, b in per[t]["skill"]["by_class"].items():
            by.setdefault(c, []).append(b)
    avg = lambda bs, k: round(sum(b[k] * b["asked"] for b in bs if b[k] is not None) / sum(b["asked"] for b in bs if b[k] is not None), 4) if any(b[k] is not None for b in bs) else None
    return {"name": R.name, "model": (plan.get("driver") or {}).get("model") or "rl", "task": list(per), "hand_verbs": sum(r["hand_verbs"] for r in per.values()),
            "skill": {"S": mean(lambda r: r["skill"]["S"], sk), "tries": per[sk[0]]["skill"]["tries"], "asked": sum(per[t]["skill"]["asked"] for t in sk),
                      "done": sum(per[t]["skill"]["done"] for t in sk),
                      "by_class": {c: {"list": sum(b["list"] for b in bs), "asked": sum(b["asked"] for b in bs), "done": sum(b["done"] for b in bs),
                                       "share_done": avg(bs, "share_done"), "R": avg(bs, "R"), "replies": avg(bs, "replies")} for c, bs in sorted(by.items())}} if sk else None,
            "strict": {"S": mean(lambda r: r["strict"]["S"], st), "done": round(sum(per[t]["strict"]["done"] for t in st) / len(st), 2), "score": None} if st else None,
            **({"alone": AL.summary([p for r in per.values() for p in r.get("alone_simulators") or []])} if any(r.get("alone") for r in per.values()) else {}),
            "hand_over": (plan.get("driver") or {}).get("hand_over") or "on", "tasks": per, "not_finished": [x for r in per.values() for x in r["not_finished"]],
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}


def summary(R, plan, fixed) -> dict:
    """EVAL/<name> -> result.json's content for one task."""
    from rua.rl_lab import reward as RW

    hand = [v for v in fixed if RW.weight(v["verb_class"]) > 0]
    tries, strict, alone, open_, env = {}, [], [], [], {"walk_failed": 0, "item_dropped": 0, "simulator_broke": 0, "hand_verbs_lost": 0}
    for s, v in sorted(plan["slots"].items(), key=lambda kv: int(kv[0])):
        d, c = R / "drivers" / f"slot{s}", v.get("driver") or {}
        state = FL.read(d / "progress.json").get("state")
        if state != "done":
            open_.append({"slot": int(s), "state": state})
        rows, ends = rows_of(d)
        bad_walk = {(r.get("ep"), r.get("k")) for r in rows if r.get("event")}
        for r in rows:                                 # the environment's own doing: said, never the policy's (CONTRACT.md 2a)
            if r.get("event"):
                env[r["event"]] = env.get(r["event"], 0) + 1
            env["simulator_broke"] += bool((r.get("verdict") or {}).get("infra"))
            env["hand_verbs_lost"] += bool(r.get("assisted") and (r.get("ep"), r.get("because")) in bad_walk)
        if c.get("alone"):
            alone.append({"slot": int(s), "then": c["alone"], "start_verb": c.get("start_verb"), **AL.walk_through(rows)})
        elif c.get("on_fail") == "refuse":
            vs = [RW.verb_of(r) for r in rows]
            e = ends[-1] if ends else {}
            bad = next((r for r in rows if r.get("by") != "auto" and not r.get("assisted") and not r["verdict"].get("success")
                        and not r["verdict"].get("infra")), None)
            strict.append({"slot": int(s), **RW.episode_return([dict(x, ep="0") for x in vs], fixed=hand, score=e.get("score")), "done": sum(x["ok"] and x["w"] > 0 for x in vs),
                           "asked": sum(x["asked"] and x["w"] > 0 for x in vs), "first_failed": None if bad is None else {k: bad.get(k) for k in ("n", "key")} | {"code": bad["verdict"].get("code")}})
        else:
            tries.setdefault(int(c.get("try") or 0), []).extend(dict(RW.verb_of(r), ep="0") for r in rows)
    mean = lambda x: round(sum(x) / len(x), 4) if x else None
    by, got = {}, [v for vs in tries.values() for v in vs if v["asked"] and v["cls"] != "base" and not v["infra"]]
    for c in sorted({v["verb_class"] for v in hand}):
        n = sum(v["verb_class"] == c for v in hand) * max(1, len(tries))
        g = [v for v in got if v["cls"] == c]
        by[c] = {"list": n, "asked": len(g), "done": sum(v["ok"] and not v["given"] for v in g), "share_done": mean([float(v["ok"] and not v["given"]) for v in g]),
                 "R": mean([v["R"] for v in g]), "replies": mean([v["turns"] for v in g])}
    return {"name": R.name, "model": (plan.get("driver") or {}).get("model") or "rl", "task": (plan.get("driver") or {}).get("task") or TASK, "hand_verbs": len(hand),
            "skill": {"S": mean([RW.episode_return(vs, fixed=hand)["S"] for vs in tries.values()]), "S_tries": [RW.episode_return(vs, fixed=hand)["S"] for vs in tries.values()],
                      "tries": len(tries), "asked": len(got), "done": sum(v["ok"] and not v["given"] for v in got), "by_class": by} if tries else None,
            "strict": {"S": mean([x["S"] for x in strict]), "done": mean([x["done"] for x in strict]), "score": mean([x["score"] for x in strict if x.get("score") is not None]),
                       "episodes": strict} if strict else None,
            **({"alone": AL.summary(alone, first_n=hand[0].get("n") if hand else None), "alone_simulators": alone} if alone else {}),
            "hand_over": (plan.get("driver") or {}).get("hand_over") or "on", "environment": env, "not_finished": open_, "made": time.strftime("%Y-%m-%d %H:%M:%S")}


def served(url) -> tuple:
    """(policy, its folder) that answers there now, by the drivers' own rule (policy.py: the newest adapter); without one the model itself, by its name."""
    from rua.rl_lab import policy as PO, serving as SV
    have = SV.folders(url)
    if n := PO.newest_adapter(have):
        return n, os.path.realpath(have[n]) if have[n] else ""
    return next((m["id"] for m in SV.call(url, "/v1/models", timeout=10)["data"] if not m.get("parent")), "nothing"), ""


def numbers(name) -> set:
    """the policies a name speaks of: run4_it_0043 -> {43}"""
    return {int(x) for x in re.findall(r"(?<![A-Za-z0-9])it_(\d+)", name or "")}


def answered(R) -> dict:
    """{policy: replies}: who did answer, by the rows the drivers keep of every reply."""
    n = Counter()
    for f in sorted((R / "drivers").glob("slot*/samples_r*.jsonl")):
        with open(f) as h:
            for x in h:
                try:
                    n[str(json.loads(x)["meta"].get("policy"))] += 1
                except (ValueError, KeyError):             # a line cut off by a stop
                    pass
    return dict(n)


def who_answers(a, R, began=None, over=False) -> tuple:
    """-> ({"policy", "folder", "replies"}, why this is no exam of a.name; "" when it is).  began: what the exam began with; over: at its end (a server that is gone by then is no fault, the replies tell)."""
    urls, asked, got = [u for u in (a.policy or os.environ.get("RUA_LOCAL_URL") or "").split(",") if u], numbers(a.name), {}
    if a.model != "rl":
        return {}, ""
    if asked and not urls:
        return {}, f"which server answers for {a.name}? --policy URL"
    for u in urls:
        try:
            got[u] = served(u)
        except (OSError, ValueError, RuntimeError) as exc:
            if not over:
                return {}, f"{u} does not say which policy it serves ({type(exc).__name__}: {exc})"
    who, replies = set(got.values()), answered(R)
    if len(who) > 1:
        return {}, "the servers do not serve the same policy: " + ", ".join(f"{u} {n} ({f})" for u, (n, f) in got.items())
    name, folder = who.pop() if who else ((began or {}).get("policy"), (began or {}).get("folder"))
    out = {"policy": name, "folder": folder, "replies": replies}
    if began and (name, folder) != (began["policy"], began["folder"]):
        return out, f"it began with {began['policy']} ({began['folder']}), now {name} ({folder}) answers"
    if name and asked and not asked & numbers(name):
        return out, f"{name} ({folder}) answers there, not {a.name}: load it first (serving.py load URL RUN/it_{min(asked):04d}), one policy, its exam, then the next"
    own = Path(a.of, a.name) if getattr(a, "of", None) and re.fullmatch(r"it_\d+", a.name) else None
    if own and own.is_dir() and folder and folder != os.path.realpath(own):
        return out, f"the {name} that answers there is {folder}, not {own}"
    if len(replies) > 1 or replies and name not in replies and numbers(name):
        return out, "replies of another policy are in this exam: " + ", ".join(f"{n} of {p}" for p, n in sorted(replies.items()))
    return out, ""


def run(a) -> int:
    R, slots, cards = (Path(a.run) / a.name).resolve(), FL.slots_of(a.slots), [int(c) for c in a.cards.split(",")]
    env = FL.with_settings(dict(kv.split("=", 1) for kv in a.host_env or []))
    tasks = [t.strip() for t in a.task.split(",") if t.strip()]
    lists = {t: verb_list(t, a.verbs_file or FL.verbs_file(t, env)) for t in tasks}
    busy = [s for s in slots if (FL.health(FL.PORT0 + s) or {}).get("ep")]
    if busy and not (R / "fleet.json").is_file():
        print(json.dumps({"refused": f"slots {busy} have an open episode (another driver's): stop those drivers first (fleet.py down --drivers-only)"}))
        return 2
    if whose := FL.others(R, slots, getattr(a, "of", None)):
        print(json.dumps({"refused": "; ".join(f"slots {','.join(map(str, ss))} are simulators of {w}" for w, ss in whose.items()) + ": an exam on them says so (--of RUN)"}))
        return 2
    who, wrong = who_answers(a, R, (FL.read(R / "fleet.json") or {}).get("answers"))
    if wrong:
        print(json.dumps({"refused": wrong}))
        return 2
    if who:
        print(f"{a.name}: {who['policy']} answers ({who['folder'] or 'no folder said'})", flush=True)
    if not (R / "fleet.json").is_file():               # else: goes on where it was
        for d in ("gate", "drivers", "hosts", "logs", "vision"):
            (R / d).mkdir(parents=True, exist_ok=True)
        job = {}
        robots, of = BB.asked(getattr(a, "bodies", None) or os.environ.get("RL_BODIES")), {}
        for t, mine in shared_out(slots, tasks).items():
            for body, ours in BB.shared(mine, robots):     # (no bodies asked for: once, all of them)
                job.update({s: {**d, **({"task": t} if len(tasks) > 1 else {})} for s, d in jobs(lists[t], ours, a.strict, a.tries, a.verbs_each, getattr(a, "alone", 0), getattr(a, "then", "rescue"), getattr(a, "alone_verbs", 0)).items()})
                of.update({s: {"body": body} for s in ours if body})
        FL.write(R / "fleet.json", {
            **({"answers": {k: who[k] for k in ("policy", "folder")}} if who.get("policy") else {}), **({"host_env": env} if env else {}), **({"bodies": robots, "body": BB.own(robots)} if robots else {}),
            "slots": {str(s): {"card": cards[i % len(cards)], "port": FL.PORT0 + s, "driver": job[s], **of.get(s, {})} for i, s in enumerate(job)},
            "driver": {"task": tasks[0], "model": a.model, "hand_over": a.hand_over, **({"verbs_each": a.verbs_each} if a.verbs_each else {}), **({"verb_calls": a.verb_calls, "turns": a.verb_calls} if a.verb_calls else {}),
                       "env": {"RUA_OLD_TURNS": os.environ.get("RUA_OLD_TURNS", "whole"), **{k: os.environ[k] for k in ("RUA_TURNS", "RUA_THOUGHT") if os.environ.get(k)}}},
            "policy": a.policy.split(",") if a.policy else [], "vision": dict(kv.split("=", 1) for kv in a.vision.split(",")) if a.vision else {}})
        FL.write(R / "gate" / "gate.json", {"round": 0, "quota_verbs": 10 ** 9, "state": "run"})
    plan, t0, last = FL.read(R / "fleet.json"), time.time(), 0.0
    while True:
        if time.time() - last > a.ensure_s:
            FL.main(["ensure", "--run", str(R), "--per-card", str(a.per_card), "--owner", str(os.getpid()), *(["--of", a.of] if getattr(a, "of", None) else [])])
            last = time.time()
        st = {s: FL.read(R / "drivers" / f"slot{s}" / "progress.json").get("state") for s in plan["slots"]}
        if all(x in OVER for x in st.values()):
            break
        if a.hard_s and time.time() - t0 > a.hard_s:
            FL.write(R / "gate" / "gate.json", {"round": 0, "quota_verbs": 0, "state": "stop"})
            time.sleep(60.0)
            break
        time.sleep(a.poll_s)
    who, wrong = who_answers(a, R, plan.get("answers"), over=True)
    if wrong:
        print(json.dumps({"refused": wrong + ": no result.json is written", "answered_by": who}))
        return 3
    res = {**full(R, plan, lists), **({"answered_by": who} if who.get("policy") or who.get("replies") else {})}
    FL.write(R / "result.json", res)
    print(table([res]))
    return 0


def table(res) -> str:
    pc = lambda x: "  -  " if x is None else f"{100 * x:5.1f}"
    out = [f"{'policy':<18} {'skill S %':>9} {'done / asked / list':>21} {'strict S %':>10} {'verbs done':>10} {'task score':>10}"]
    res = [x for r in res for x in [r, *[dict(b, name=f"{r['name'][:17 - len(n[-8:])]} {n[-8:]}") for n, b in (r.get("bodies") or {}).items()]]]      # several robots: a line each
    for r in res:
        k, s = r.get("skill") or {}, r.get("strict") or {}
        out.append(f"{r['name'][:18]:<18} {pc(k.get('S')):>9} {str(k.get('done', '-')) + ' / ' + str(k.get('asked', '-')) + ' / ' + str(r['hand_verbs'] * (k.get('tries') or 1)):>21} "
                   f"{pc(s.get('S')):>10} {str(s.get('done', '-')):>10} {str(s.get('score', '-')):>10}")
    if any(r.get("alone") for r in res):
        out += ["", AL.HEAD]
        for r in (r for r in res if r.get("alone")):
            out += [AL.line(r["name"], r["alone"]), *[AL.line(f"  {t}", x["alone"]) for t, x in (r.get("tasks") or {}).items() if x.get("alone")]]
    cls = sorted({c for r in res for c in ((r.get("skill") or {}).get("by_class") or {})})
    if cls:
        out += ["", "done / asked per kind of verb (skill)", f"{'policy':<18} " + " ".join(f"{c:>9}" for c in cls)]
        for r in res:
            b = (r.get("skill") or {}).get("by_class") or {}
            out.append(f"{r['name'][:18]:<18} " + " ".join(f"{str(b[c]['done']) + '/' + str(b[c]['asked']) if c in b else '-':>9}" for c in cls))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "report"))
    ap.add_argument("--run", required=True, help="the evaluation folder")
    ap.add_argument("--name", help="this policy's name (a folder in it); it_<number>: refused when the servers' newest policy is another one")
    ap.add_argument("--slots")
    ap.add_argument("--cards", default="4,5,6,7")
    ap.add_argument("--policy", default="")
    ap.add_argument("--vision", default="")
    ap.add_argument("--model", default="rl", help="rl (the served policy) | nothing | random")
    ap.add_argument("--task", default=TASK, help="one of the whole-lab tasks, or several with commas")
    ap.add_argument("--verbs-each", type=int, default=0, help="skill: hand verbs per simulator, spread over the task (0: the whole list)")
    ap.add_argument("--hand-over", choices=("on", "off"), default="on", help="after a failed pick the helper puts the item into the robot's hand (off: as before 12-22 16:00)")
    ap.add_argument("--verbs-file", help="the task's verb list (compile.py), when it is not a known one")
    ap.add_argument("--strict", type=int, default=2, help="so many of a task's simulators do the strict task (0: none)")
    ap.add_argument("--alone", type=int, default=0, help="so many of a task's simulators play it alone: hand verbs in a row without help, module doc (0: none; the whole task once: all of them, with --strict 0)")
    ap.add_argument("--then", choices=("rescue", "stop"), default="rescue", help="alone: after the first verb the policy does not finish the helper does it, counted, and the task goes on | the task ends")
    ap.add_argument("--alone-verbs", type=int, default=0, help="alone with rescue: at most so many hand verbs a simulator (0: to the next one's start)")
    ap.add_argument("--tries", type=int, default=1, help="skill: the list is done so many times")
    ap.add_argument("--verb-calls", type=int, help="model replies per verb (default: the training's)")
    ap.add_argument("--bodies", default="", help="the robots and their shares of every task's simulators, e.g. unitree_g1d_dex3=1,unitree_h2plus=1 (default: env RL_BODIES; not set: all are RL_BODY)")
    ap.add_argument("--host-env", action="append", help="VAR=VALUE for the simulators and their drivers, as in the training run's plan (repeat)")
    ap.add_argument("--per-card", type=int, default=2)
    ap.add_argument("--of", help="the run whose simulators these are: a hung one may be ended and started again (default: one that another folder started is left alone)")
    ap.add_argument("--ensure-s", type=float, default=30.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--hard-s", type=float, default=0.0, help="a stop on the clock (0: none; the budgets are verbs and replies)")
    a = ap.parse_args(argv)
    if a.mode == "run":
        if not (a.name and a.slots):
            ap.error("run needs --name and --slots")
        return run(a)
    print(table([json.loads(f.read_text()) for f in sorted(Path(a.run).glob("*/result.json"))]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
