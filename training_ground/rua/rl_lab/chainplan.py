"""chainplan.py - chains (chains.py) that grow with the run (for run6; off unless "chain_plan" stands in RUN/control.json or --chain-plan is given: then "chains", "chain_len" and "chain_fail" hold as before).

    chainplan.py show RUN [PLAN] [--round K]        what PLAN would ask for in RUN's coming round (default: RUN's own plan), task by task; nothing is written

Why.  In a whole task every step begins from what the model itself left; in a round with "chains" .4, "chain_len" 5 about a quarter of the calls go to such steps.  Records of 12-24: a step on the
model's own last step is done less often than the same step on the helper's, by 3 to 10 of 100 in run4, places by 10; how MANY own steps lie beneath makes no difference.  So what counts is how much is asked on top of an
own step, that is the share, and a chain's length only so far as it allows that share; and chains of things that belong together are 4 to 6 steps long whatever length is asked for.  Hence "link": "list".

PLAN (a dict in control.json, on the command line the same in one word: "share=.4-.8,len=5-20,link=list,fail=go,front=1,by=own,at=.65-.85,step=.1"):
  share, len   [from, to]: the share of a round's calls that goes to chains, and about how many steps a chain has.  One number: it stays there
  by           "round": from the first to the last round of `at` ([1, 15]) both go from `from` to `to`, evenly
               "own":   by each task's own success: d = how often the trained policy did a step it began on its own last step (chains.py began(), key presses left out), over the last `last` rounds, drawn toward all tasks'
                        share as if FEW tries of it were there; `from` at d = at[0], `to` at d = at[1] ([.65, .85]; run5, rounds 6 to 10: .74 to .88), in between evenly; it begins at `from` and moves at most `step` of the way a round, up or down
  link         "things" (as before): a chain holds steps that share a thing; "list": the steps of the list one after the other, over that edge too.  It ends before a hand step the helper does in any case (not possible for
               the body, a class with a floor of 0 or less), a key press is stepped over
  front        true: the task's first steps, as many as a chain of that round is long, are always asked: a whole task begins there, and where most runs end near its beginning those steps are met only once on the way through
  fail         "end": after a miss the rest of the chain is the helper's; "go": it goes on from what the helper put right, and what the model then does counts as its own step again
RUN/gate/rest.json then also has "chain_plan": {round: {task: {x, share, len, done, tries}}}: how far the way is gone (x), what was asked for, and from what."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]

PLAN = {"share": [0.4, 0.8], "len": [5, 20], "by": "round", "at": None, "link": "list", "fail": "go", "front": True, "last": 5, "step": 0.1}      # what a plan does not say
AT = {"round": [1, 15], "own": [0.65, 0.85]}
FEW = 20.0                                  # so many tries all tasks' share counts as beside a task's own


def plan_of(said) -> dict | None:
    """A plan written out, checked; None: none (nothing said, or {}).  ValueError: what is wrong with it."""
    if not said:
        return None
    if isinstance(said, str) and not said.lstrip().startswith("{"):
        d = {}
        for w in said.split(","):
            k, _, x = w.partition("=")
            if not x:
                raise ValueError(f"chain_plan: {w!r} is not key=value")
            try:
                d[k.strip()] = [float(q) for q in x.split("-")]
            except ValueError:
                d[k.strip()] = x.strip()
        said = d
    elif isinstance(said, str):
        said = json.loads(said)
    if not isinstance(said, dict) or set(said) - set(PLAN):
        raise ValueError(f"chain_plan: knows {', '.join(PLAN)}, not {sorted(set(said) - set(PLAN)) if isinstance(said, dict) else said!r}")
    p = {**PLAN, **said}
    for k in ("by", "link", "fail"):
        if p[k] not in {"by": tuple(AT), "link": ("things", "list"), "fail": ("end", "go")}[k]:
            raise ValueError(f"chain_plan: {k} {p[k]!r}")
    if p["front"] not in (True, False, [1.0], [0.0]):
        raise ValueError(f"chain_plan: front {p['front']!r} (true or false; in a word 1 or 0)")
    p["front"] = p["front"] in (True, [1.0])
    p["at"] = p["at"] or AT[p["by"]]
    try:
        for k in ("share", "len", "at"):
            x = p[k] if isinstance(p[k], (list, tuple)) else [p[k]]
            p[k] = [float(q) for q in (x if len(x) > 1 else [x[0], x[0]])]
            if len(p[k]) != 2:
                raise ValueError(f"chain_plan: {k} is [from, to]")
        for k in ("last", "step"):
            p[k] = float(p[k][0] if isinstance(p[k], (list, tuple)) else p[k])
    except (TypeError, IndexError):
        raise ValueError(f"chain_plan: not numbers in {said}") from None
    if not (all(0.0 < s <= 1.0 for s in p["share"]) and all(n >= 2 for n in p["len"]) and p["at"][0] <= p["at"][1] and p["last"] >= 1 and 0.0 < p["step"] <= 1.0):
        raise ValueError(f"chain_plan: out of bounds: {p}")
    return p


def way(x, at) -> float:
    """How far x is from at[0] to at[1], 0 to 1."""
    return 1.0 if x >= at[1] else 0.0 if x <= at[0] else (x - at[0]) / (at[1] - at[0])


def own(run, last) -> dict:
    """{task: [done, tries]} of the steps the trained policy began on its own last step, in the run's last rounds."""
    from rua.rl_lab import carry as CA, chains as CH
    out = {}
    for t in CA.own(CH.began(run, int(last))):
        x = out.setdefault(t["task"], [0.0, 0])
        x[0] += t["ok"]
        x[1] += 1
    return out


def now(run, k, plan, tasks, before=None, seen=None) -> dict:
    """{task: {x, share, len, done, tries}} for round k.  plan: plan_of(..); before: rest.json's "chain_plan" (the rounds planned so far); seen: own(..) if it is known already."""
    done = {}
    if plan["by"] == "own":
        seen = own(run, plan["last"]) if seen is None else seen
        a, n = sum(x[0] for x in seen.values()), sum(x[1] for x in seen.values())
        done = {t: ((seen.get(t, [0, 0])[0] + FEW * a / n) / (seen.get(t, [0, 0])[1] + FEW), seen.get(t, [0, 0])[1]) if n else (None, 0) for t in tasks}
    past = {int(r): v for r, v in (before or {}).items() if int(r) < k}
    was, out = past[max(past)] if past else {}, {}
    for t in tasks:
        if plan["by"] == "round":
            x, d, n = way(k, plan["at"]), None, None
        else:
            (d, n), x0 = done[t], float((was.get(t) or {}).get("x") or 0.0)
            x = x0 if d is None else min(x0 + plan["step"], max(x0 - plan["step"], way(d, plan["at"])))
        lie = lambda q: q[0] + x * (q[1] - q[0])      # noqa: E731
        out[t] = {"x": round(x, 3), "share": round(lie(plan["share"]), 3), "len": round(lie(plan["len"])), **({} if d is None else {"done": round(d, 3), "tries": n})}
    return out


def say(d) -> str:
    """One round's entry, for the log."""
    return "; ".join(f"{'_'.join(t.removeprefix('l6_').split('_')[:2])}: {v['share']:.2f} in chains of {v['len']}" + (f" (own steps done {v['done']:.2f}, {v['tries']} tries)" if "done" in v else "") for t, v in d.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("show",))
    ap.add_argument("run")
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--round", type=int)
    a = ap.parse_args(argv)
    from rua.rl_lab import bodybook as BB
    run = Path(a.run)
    rest = json.loads((run / "gate" / "rest.json").read_text()) if (run / "gate" / "rest.json").is_file() else {}
    p = plan_of(a.plan or json.loads((run / "control.json").read_text()).get("chain_plan"))
    if p is None:
        raise SystemExit("no plan")
    k = a.round or max((int(r) for r in rest.get("rounds") or {}), default=0) + 1
    print(json.dumps(p) + "\n" + f"round {k}: " + say(now(run, k, p, [n for n, _t, _b in BB.books(json.loads((run / 'fleet.json').read_text()))], rest.get("chain_plan"))))


if __name__ == "__main__":
    main()
