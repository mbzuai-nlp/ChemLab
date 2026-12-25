"""curriculum.py - which verbs of a task the model is asked for in the coming rounds, and which ones the helper does meanwhile ("resting").

    curriculum.py plan --run RUN --round K [--share 0.5] [--explore 0.2] [--from OTHER_RUN,..]      -> RUN/gate/rest.json
    curriculum.py show --run RUN
    curriculum.py tasks [--body unitree_g1d_dex3] [--sims 36] [--pick 5]      which whole-lab tasks to train on: what the body is known to do in each

The task stays whole, in its room, from its first command to its last: a resting verb is done by the helper (1.4 s instead of about 2 min), so
the same simulator time brings the other verbs around twice as often.  A policy gradient learns only from verbs whose tries come out
differently - all the same (never anywhere, or always done) teach nothing.  So a verb's worth is the spread of what its tries earned
(R: 1 done, else half its progress; a verb done in one of eight tries has the largest), over the last LAST rounds, drawn toward its class's
spread while it has few tries (N0); a verb never tried counts as its class and a bit more (NEW).  Of every task's hand verbs the `share` with the largest
worth is asked, at least FLOOR of every class (NEAR_FLOOR of a class whose tries begin near the goal in that round: gate/near.json, nearstart.py; its
far tries still all fail alike, so by their spread it would hardly be asked and the near starts would go unused), and of the rest each one with probability `explore` anew in every round, so that a verb comes back when
the policy has learned what it needs.  Verbs the body cannot do (doable/<body>.json) are not asked in any case.

RUN/gate/rest.json: {"rounds": {"K": {task: [n, ..]}}, "asked": {"K": {task: {class: [asked, all]}}}, "best": {task: [..]}}, n = the verb's place
in the task's list (fleet.verb_list).  Kept per round, because a driver may be a round ahead of the others and all tries of a round must be of
the same verbs.  The drivers read it before every verb (rua/host2/labtask/gate.py); no file = every verb is asked.
With --chains S the share S of the same number of model calls goes to verbs that belong together, asked one after the other (chains.py): then also "chains" and "chain_fail".
With --chain-plan P that share and the chains' length grow with the run (chainplan.py): then also "chain_plan".
With --step-worth P how often a step is asked follows what it gives the whole task (stepworth.py): then also "step_worth", and RUN/gate/stepworth.json.
A run with several robots (bodybook.py): the other robot's verbs have their own worth and their own rests, under "<task>@<body>"."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

BODY = os.environ.get("RL_BODY") or "unitree_g1d_dex3"                    # as host_up.sh
LAST, N0, NEW, FLOOR, KEEP, UNSEEN = 12, 4.0, 1.25, 0.15, 4, 0.3
NEAR_FLOOR = 0.4
SPREAD0 = {"press": 0.06}                                               # before anything is known (the 27B does every press from the start); every other class 0.1
LEFT = {"press": 0.05}                                                  # for the choice of tasks: presses are learned within a few rounds (run1: 0.65 -> 0.87)


def worth(tries, verbs) -> dict:
    """{n: spread}.  tries: [{n, cls, R}] of one task (last rounds); verbs: [{n, verb_class}] its hand verbs."""
    by, cl = defaultdict(list), defaultdict(list)
    for t in tries:
        by[t["n"]].append(t["R"])
    for v in verbs:
        xs = by.get(v["n"]) or []
        if len(xs) > 1:
            m = sum(xs) / len(xs)
            cl[v["verb_class"]].append((sum((x - m) ** 2 for x in xs), len(xs) - 1))
    s2 = {}
    for c in {v["verb_class"] for v in verbs}:
        a, b = sum(x for x, _ in cl[c]), sum(n for _, n in cl[c])
        s2[c] = (a + 8 * SPREAD0.get(c, 0.1) ** 2) / (b + 8)
    out = {}
    for v in verbs:
        xs, c = by.get(v["n"]) or [], v["verb_class"]
        m = sum(xs) / len(xs) if xs else 0.0
        out[v["n"]] = math.sqrt((sum((x - m) ** 2 for x in xs) + N0 * s2[c]) / (max(0, len(xs) - 1) + N0)) * (1.0 if xs else NEW)
    return out


def near_floors(run, k, body="") -> dict:
    """{class: NEAR_FLOOR} of the classes with near starts in round k; {} when there are none (no file, no entry, shares 0).  body: another robot than the run's own (bodybook.py)."""
    try:
        d = json.loads((Path(run) / "gate" / "near.json").read_text())
        now = ((d["bodies"][body] if body else d).get("rounds") or {}).get(str(k)) or {}
        return {c: NEAR_FLOOR for c, x in now.items() if sum(float(q or 0.0) for w, q in x.items() if w not in ("aside", "mishap")) > 0.0}      # aside, mishap: few begin so, no reason to ask more of all
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def choose(verbs, u, share, explore, seed, floors=None) -> set:
    """The verbs that rest in this round (floors: {class: the share of it that is asked in any case}, else FLOOR; 0 = none in any case, below 0 = the whole class rests).  Among verbs of the same worth (at first all that were never tried) the draw is by chance, not by their
    place in the task: else the first rounds would hold only its beginning."""
    draw = random.Random(f"{seed} order")
    chance = {v["n"]: draw.random() for v in sorted(verbs, key=lambda v: v["n"])}
    of = lambda v: v.get("floor_key") or v["verb_class"]                   # a floor said for some verbs of a class only (floor_keys)
    never = {v["n"] for v in verbs if (floors or {}).get(of(v), FLOOR) < 0}
    order = [v for v in sorted(verbs, key=lambda v: (-round(u[v["n"]], 6), chance[v["n"]])) if v["n"] not in never]
    ask = {v["n"] for v in order[:max(1, round(share * len(order)))]}
    by = defaultdict(list)
    for v in order:
        by[of(v)].append(v["n"])
    for c, ns in by.items():
        least = (floors or {}).get(c, FLOOR)
        ask |= set(ns[:max(1, math.ceil(least * len(ns)))] if least > 0 else ())
    rng = random.Random(seed)
    return {v["n"] for v in sorted(verbs, key=lambda v: v["n"]) if rng.random() >= explore and v["n"] not in ask or v["n"] in never}


def floor_keys(hand, raw, task, floors) -> list:
    """The verbs with the floor said for them alone: a key of floors with a "|" in it is written as in the doable table (labtask/doable.py: "scrape|crucible_*|*|l6_lab3_*") and
    counts as a class of its own; the first that fits is taken; without such keys every verb goes by its class, as before.  raw: the same verbs as the list has them."""
    from rua.host2.labtask import doable as DO
    keys = [c for c in floors or {} if "|" in c]
    return [dict(v, floor_key=next((c for c in keys if DO.match(c, r, task)), None)) for v, r in zip(hand, raw)] if keys else hand


def plan(run, k, share=0.5, explore=0.2, others=(), said=None, chains=0.0, chain_len=None, chain_fail=None, chain_plan=None, step_worth=None) -> dict:
    from rua.host2.labtask import doable as DO
    from rua.rl_lab import bodybook as BB, fleet as F, progress as P
    run = Path(run)
    book = json.loads((run / "fleet.json").read_text())
    linked, all_starts = bool(chains or chain_plan) and share < 1, {"near": True} if (chains or chain_plan) and share < 1 else {}      # (chains.py); off: nothing below differs
    ts = [t for t in P.tries(run, **all_starts) if t["round"] > k - 1 - LAST]
    for r in others:                                                    # an earlier run's last round counts as the round before this run's first: its tries leave the window one round after the other.
        old = P.tries(r, **all_starts)                                                # Its verb numbers have to be this run's (another version's lists: a program of the project translates a copy)
        end = max((t["round"] for t in old), default=0)
        ts += [t for t in old if t["round"] - end > k - 1 - LAST]
    if linked:                                                          # what a verb is worth: from the tries that began as every verb begins, as always; how many calls one takes: from all
        from rua.rl_lab import chains as CH
        every, ts = ts, [t for t in ts if t["start"] == "far"]
    f = run / "gate" / "rest.json"
    out = json.loads(f.read_text()) if f.is_file() else {}
    out = {x: {r: v for r, v in (out.get(x) or {}).items() if int(r) > k - KEEP} for x in ("rounds", "asked") + (("chains",) if linked or out.get("chains") else ()) + (("chain_plan",) if linked and chain_plan or out.get("chain_plan") else ())}
    out.update(share=share, explore=explore, best={})
    rests, asked = out["rounds"][str(k)], out["asked"][str(k)] = {}, {}
    if linked:
        out["chains"][str(k)], out["chain_fail"] = {}, chain_plan["fail"] if chain_plan else chain_fail or CH.FAIL
    grown = {}
    if linked and chain_plan:                                            # (chainplan.py); none: nothing below differs
        from rua.rl_lab import chainplan as CP
        grown = out["chain_plan"][str(k)] = CP.now(run, k, chain_plan, [name for name, task, _b in BB.books(book) if task in F.VERBS], out["chain_plan"])
    worths = None
    if step_worth and share < 1:                                         # (stepworth.py); none: nothing below differs
        from rua.rl_lab import stepworth as SW
    for name, task, body in BB.books(book):                             # name: the task, or "<task>@<body>" for another robot than the run's own
        if task not in F.VERBS:                                         # its list is not written down: every verb is asked
            continue
        file = F.verbs_file(task, book.get("host_env"))
        cannot, raw = DO.impossible(body or BODY, task), [v for c in json.loads(Path(file).read_text())["commands"] for v in c.get("verbs") or []]
        pairs = [(v, r) for v, r in zip(F.verb_list(task, file), raw) if v["verb_class"] != "base" and not cannot(r)]         # what the body cannot do is the driver's to leave out
        floors = {**near_floors(run, k, BB.body_in(name)), **(said or {})}
        hand = floor_keys([v for v, _ in pairs], [r for _, r in pairs], task, floors)
        u = worth([t for t in ts if t["task"] == name], hand)
        rest = choose(hand, u, share, explore, f"{name} {k}", floors) if share < 1 else set()
        whole, by, mine = {v["n"] for v in hand}, u, [t for t in ts if t["task"] == name]
        if step_worth and share < 1:
            worths = worths or SW.Worth(run, k, step_worth, body or BODY)
        if linked:
            calls, done = CH.calls_of([t for t in every if t["task"] == name], hand)
            much, long = (grown[name]["share"], grown[name]["len"]) if grown else (float(chains), int(chain_len or CH.LENGTH))
            link = {"link": chain_plan["link"], "front": chain_plan["front"]} if grown else {}
            if worths:
                by = worths.due(name, task, hand, raw, mine, calls, floors, FLOOR, explore,
                                lambda lot: CH.choose(raw, hand, u, whole - choose(hand, u, share, explore, lot, floors), much, long, out["chain_fail"], explore, floors, FLOOR, lot, calls, done, **link)[0]) or u
            ask, out["chains"][str(k)][name] = CH.choose(raw, hand, by, whole - rest, much, long, out["chain_fail"], explore, floors, FLOOR, f"{name} {k}", calls, done, **link)
            rest = whole - ask
        elif worths:
            from rua.rl_lab import chains as CH
            by = worths.due(name, task, hand, raw, mine, CH.calls_of(mine, hand)[0], floors, FLOOR, explore, lambda lot: whole - choose(hand, u, share, explore, lot, floors)) or u
            rest = choose(hand, by, share, explore, f"{name} {k}", floors)
        if worths:
            worths.took(name, whole - rest)
        rests[name] = sorted(rest)
        cl = defaultdict(lambda: [0, 0])
        for v in hand:
            cl[v["verb_class"]][1] += 1
            cl[v["verb_class"]][0] += v["n"] not in rest
        asked[name] = {c: x for c, x in sorted(cl.items())}
        out["best"][name] = [[v["n"], v["key"][:60], round(u[v["n"]], 3)] for v in sorted(hand, key=lambda v: -u[v["n"]])[:8]]
    f.parent.mkdir(parents=True, exist_ok=True)
    if worths:
        worths.save()
        out["step_worth"] = {str(k): SW.say(worths.d, k)}
    tmp = f.with_name(f".rest.{os.getpid()}")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, f)
    return out


def tasks_for(body, pick=5, must=()) -> dict:
    """What the doable table (doable/<body>.json) says about every whole-lab task, and `pick` tasks that together hold the most to learn: greedy on
    sum over the classes of spread x sqrt(verbs the body has been shown to do; one not looked at yet counts UNSEEN), so a class that three tasks hold
    already adds little, and a task of key presses alone does not win."""
    from rua.host2.labtask import doable as DO
    from rua.rl_lab import fleet as F
    table = {k: v.get("state") for k, v in json.loads((DO.FOLDER / f"{body}.json").read_text()).items() if isinstance(v, dict)}
    out, weight = {}, {"shown": 1.0, "impossible": 0.0, "not_shown": 0.15, None: UNSEEN}
    for task in F.VERBS:
        d = json.loads(Path(F.verbs_file(task)).read_text())
        n = defaultdict(lambda: {"shown": 0, "not_shown": 0, "impossible": 0, "unseen": 0, "w": 0.0})
        for v in (v for c in d["commands"] for v in c.get("verbs") or [] if v["verb_class"] != "base"):
            st = {s for k, s in table.items() if DO.match(k, v, task)}
            s = next((x for x in ("impossible", "shown", "not_shown") if x in st), None)
            n[v["verb_class"]][s or "unseen"] += 1
            n[v["verb_class"]]["w"] += weight[s]
        out[task] = dict(sorted(n.items()))
    pay = lambda ts: sum(LEFT.get(c, SPREAD0.get(c, 0.1)) * math.sqrt(sum(out[t][c]["w"] for t in ts if c in out[t])) for c in {c for t in ts for c in out[t]})
    chosen = [t for t in must if t in out]
    while len(chosen) < min(pick, len(out)):
        chosen.append(max((t for t in out if t not in chosen), key=lambda t: (pay(chosen + [t]), t)))
    return {"tasks": out, "pick": chosen, "worth": {t: round(pay([t]), 2) for t in out}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "show", "tasks"))
    ap.add_argument("--run")
    ap.add_argument("--body", default=BODY)
    ap.add_argument("--pick", type=int, default=5)
    ap.add_argument("--must", default="", help="tasks: these in any case")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--explore", type=float, default=0.2)
    ap.add_argument("--from", dest="others", default="", help="earlier runs whose tries count too")
    ap.add_argument("--floors", default="", help="by class, the share that is asked in any case: recap=0.4,scrape=0; below 0: the class is left to the helper; a key as in the doable table for some verbs only: scrape|*|*|l6_lab5_*=-1 (default: FLOOR, NEAR_FLOOR)")
    ap.add_argument("--chains", type=float, default=0.0, help="this share of the round's calls goes to hand verbs that belong together, asked one after the other (chains.py); 0 = none")
    ap.add_argument("--chain-len", type=int, help="about so many verbs a chain (chains.LENGTH)")
    ap.add_argument("--chain-fail", choices=("go", "end"), help="after a verb the model did not do itself the chain goes on from what the helper put right, or the rest of it is the helper's (default)")
    ap.add_argument("--chain-plan", help="chains that grow with the run, in place of the three above (chainplan.py); one that is not understood is said and left out")
    ap.add_argument("--step-worth", help="how often a step is asked follows what it gives the whole task (stepworth.py): top=4,every=10,first=.5; one that is not understood is said and left out")
    a = ap.parse_args(argv)
    if a.mode == "tasks":
        d = tasks_for(a.body, a.pick, [t for t in a.must.split(",") if t])
        for t, cl in sorted(d["tasks"].items(), key=lambda x: -d["worth"][x[0]]):
            print(f"{'*' if t in d['pick'] else ' '} {t:36s} worth {d['worth'][t]:4.2f}  shown/all  " + "  ".join(f"{c} {x['shown']}/{x['shown'] + x['not_shown'] + x['impossible'] + x['unseen']}" + (f" (impossible {x['impossible']})" if x["impossible"] else "") for c, x in cl.items()))
        n = {k: sum(x[k] for cl in d["tasks"].values() for x in cl.values()) for k in ("shown", "not_shown", "impossible", "unseen")}
        print(f"  all {sum(n.values())} hand verbs: {n['shown']} of a kind this body did at least once, {n['not_shown']} not yet, {n['impossible']} impossible, {n['unseen']} without a row")
        print("TASK=" + ",".join(d["pick"]))
        return
    if not a.run:
        ap.error("--run")
    grow = None
    if a.chain_plan:
        from rua.rl_lab import chainplan as CP
        try:
            grow = CP.plan_of(a.chain_plan)
        except ValueError as exc:                                         # a slip in control.json does not cost the round its choice of verbs
            print(f"NOT TAKEN, --chains as they stand: {exc}", flush=True)
    worth_plan = None
    if a.step_worth:
        from rua.rl_lab import stepworth as SW
        try:
            worth_plan = SW.plan_of(a.step_worth)
        except ValueError as exc:
            print(f"NOT TAKEN, the steps by their own worth: {exc}", flush=True)
    d = plan(a.run, a.round, a.share, a.explore, [Path(x) for x in a.others.split(",") if x], {c: float(x) for c, x in (w.split("=", 1) for w in a.floors.split(",") if "=" in w)}, a.chains, a.chain_len, a.chain_fail, grow, worth_plan) if a.mode == "plan" else json.loads((Path(a.run) / "gate" / "rest.json").read_text())
    for k, tasks in d["asked"].items():
        if a.mode == "show" or k == str(a.round):
            print(json.dumps({"round": int(k), "asked": {t: {"all": [sum(x) for x in zip(*c.values())], **c} for t, c in tasks.items()}}))
    if a.mode == "show":
        for t, b in d["best"].items():
            print(t, b)


if __name__ == "__main__":
    main()
