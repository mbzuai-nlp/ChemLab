"""stepworth.py - how often a round asks a hand step follows what that step gives the whole task (for run6; off unless "step_worth" stands in RUN/control.json or --step-worth is given).

    stepworth.py show RUN        the shares in force (RUN/gate/stepworth.json): the steps asked most above and below the planner's own choice, task by task; nothing is written

Why.  curriculum.py asks the steps whose tries come out most differently, whatever hangs on them.  In a whole task some steps carry more: a row of own steps ends at the first one that is not done.

The number.  p = how often a step is done now (its tries of the last rounds, drawn toward its class).  One point more at step n lengthens the row of own steps
  begun at the task's first step by       A = (chance that the row comes as far as n) x (1 + the row to be expected after n)
  begun at any step of the task by        B = (starts from which a row comes as far as n) x (1 + the row to be expected after n) / (steps of the task)
A lies on the first ten or so steps, B on all benches of the lab.  Each is multiplied by p(1-p), what tries can still move there, and scaled to a mean of 1 within the task; the weight is `first` x A + (1 - `first`) x B.
Steps the helper does in any case neither count nor end a row.  No task gives tries to another: every task keeps its calls.

The share.  s = how often the planner alone would ask the step (its own choice under DRAWS other lots).  The step is then asked t = L x s x weight of the rounds, but
  at most `top` x s (and never more than every time); no more than s if nobody has done the step yet: neither the policy in these rounds nor a hand by script (doable/<body>.json "shown"): that is the lab's to mend, not the tries';
  at least s or its class's floor, whichever is smaller (a class whose floor is 0: at least `least` x s);
L is set so that the model calls stay what they were.  The planner then takes first the steps that are furthest behind their share (rounds since the shares were set x t, less the rounds they were asked in), so floors, chains, rests and
the lot for the others stay curriculum.py's and chains.py's.  The shares are set anew every `every` rounds, from the policy's own success; a task with fewer than `min` tries in the last rounds keeps the planner's choice.

PLAN (a dict in control.json, or a word: "top=4,every=10,first=.5"): SAID below says what is not said."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]

SAID = {"top": 4.0, "every": 10.0, "first": 0.5, "least": 0.25, "min": 60.0}
DRAWS = 24


def plan_of(said) -> dict | None:
    """The plan written out, checked; None: none.  ValueError: what is wrong with it."""
    if not said:
        return None
    if isinstance(said, str):
        said = json.loads(said) if said.lstrip().startswith("{") else dict(w.split("=", 1) if "=" in w else (w, None) for w in said.split(","))
    if not isinstance(said, dict) or set(said) - set(SAID):
        raise ValueError(f"step_worth: knows {', '.join(SAID)}, not {sorted(set(said) - set(SAID)) if isinstance(said, dict) else said!r}")
    try:
        p = {**SAID, **{k: float(v) for k, v in said.items()}}
    except (TypeError, ValueError):
        raise ValueError(f"step_worth: not numbers in {said}") from None
    if not (p["top"] >= 1 and p["every"] >= 1 and 0 <= p["first"] <= 1 and 0 <= p["least"] <= 1 and p["min"] >= 0):
        raise ValueError(f"step_worth: out of bounds: {p}")
    return p


def gains(ps) -> tuple:
    """(A, B) of a task's hand steps in order.  ps: how often each is done; None: the helper's in any case."""
    n = len(ps)
    after = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        after[i] = after[i + 1] if ps[i] is None else ps[i] * (1 + after[i + 1])
    a, b, first, every, count = 1.0, 0.0, [0.0] * n, [0.0] * n, sum(p is not None for p in ps)
    for i, p in enumerate(ps):
        if p is not None:
            b += 1
            first[i], every[i] = a * (1 + after[i + 1]), b * (1 + after[i + 1]) / count
            a, b = a * p, b * p
    return first, every


def weights(ps, first=0.5) -> list:
    """The weight of every step, mean 1 over those that are the model's."""
    out, n = [0.0] * len(ps), sum(p is not None for p in ps)
    for share, xs in zip((first, 1 - first), gains(ps)):
        xs = [0.0 if p is None else x * p * (1 - p) for x, p in zip(xs, ps)]
        s = sum(xs)
        out = [o + share * (x * n / s if s > 0 else p is not None) for o, x, p in zip(out, xs, ps)]
    return out


def shares(s, w, calls, most, least) -> dict:
    """{n: t} = L x s x w between least and most, L such that the calls are those of s.  All by n."""
    total, lo, hi = sum(s[n] * calls[n] for n in s), 0.0, 1.0
    at = lambda q: {n: min(most[n], max(least[n], q * s[n] * w[n])) for n in s}      # noqa: E731
    cost = lambda t: sum(t[n] * calls[n] for n in t)                                    # noqa: E731
    while cost(at(hi)) < total and hi < 1e9:
        hi *= 2
    for _ in range(60):
        q = (lo + hi) / 2
        lo, hi = (q, hi) if cost(at(q)) < total else (lo, q)
    return at(hi)


class Worth:
    """One round's use by curriculum.plan: due() for every task, then save()."""

    def __init__(self, run, k, plan, body):
        self.f, self.k, self.plan, self.body = Path(run) / "gate" / "stepworth.json", int(k), plan, body
        try:
            self.d = json.loads(self.f.read_text())
        except (OSError, ValueError):
            self.d = {}
        self.new = []

    def due(self, name, task, hand, raw, far, calls, floors, floor, rare, pick) -> dict | None:
        """{n: how far the step is behind its share}, what the planner is to go by in place of its own worth; None: the planner's own choice.
        hand: the steps the body can do; raw: the task's whole list; far: the task's tries of the last rounds that began as every step begins; calls: {n: calls a try}; rare: the chance by which any step is asked; pick(lot): the steps the planner itself would ask."""
        from rua.host2.labtask import doable as DO
        from rua.rl_lab import chains as CH
        if len(far) < self.plan["min"]:
            self.d.pop(name, None)
            return None
        ns, x = [v["n"] for v in hand], self.d.get(name)
        if not x or x["plan"] != self.plan or self.k - x["round"] >= self.plan["every"] or self.k <= x["round"] or set(x["share"]) != {str(n) for n in ns}:
            done = CH.calls_of(far, hand)[1]
            ours = {t["n"] for t in far if t["done"]}
            table = json.loads(file.read_text()) if (file := DO.FOLDER / f"{self.body}.json").is_file() else {}
            known = [key for key, v in table.items() if isinstance(v, dict) and v.get("state") == "shown"]
            can = {n: n in ours or any(DO.match(key, raw[n - 1], task) for key in known) for n in ns}
            fl = {v["n"]: floors.get(v.get("floor_key") or v["verb_class"], floor) for v in hand}
            in_list = [n for n, v in enumerate(raw, 1) if v["verb_class"] != "base"]
            w = dict(zip(in_list, weights([done[n] if n in done and fl[n] >= 0 else None for n in in_list], self.plan["first"])))
            s = dict.fromkeys(ns, 0.0)
            for i in range(DRAWS):
                for n in pick(f"{name} {self.k} draw {i}"):
                    s[n] += 1 / DRAWS
            s = {n: max(q, rare) for n, q in s.items()}
            most = {n: min(1.0, self.plan["top"] * s[n]) if can[n] else s[n] for n in ns}
            least = {n: min(s[n], fl[n]) if fl[n] > 0 else self.plan["least"] * s[n] for n in ns}
            t = shares(s, w, calls, most, least)
            x = self.d[name] = {"round": self.k, "plan": self.plan, "share": {str(n): round(t[n], 4) for n in ns}, "own": {str(n): round(s[n], 4) for n in ns}, "weight": {str(n): round(w[n], 3) for n in ns},
                                "done": {str(n): round(done[n], 3) for n in ns}, "nobody": [n for n in ns if not can[n]], "asked": {}}
            self.new.append(name)
        before = [set(q) for r, q in x["asked"].items() if int(r) < self.k]
        return {n: x["share"][str(n)] * (len(before) + 1) - sum(n in q for q in before) for n in ns}

    def took(self, name, ask):
        if name in self.d:
            self.d[name]["asked"] = {**{r: q for r, q in self.d[name]["asked"].items() if int(r) < self.k}, str(self.k): sorted(ask)}

    def save(self):
        tmp = self.f.with_name(f".stepworth.{os.getpid()}")
        tmp.write_text(json.dumps(self.d))
        os.replace(tmp, self.f)


def say(d, k) -> str:
    """For the log: the tasks whose shares were set for round k, with the steps raised most."""
    out = []
    for name, x in d.items():
        if x["round"] == int(k):
            up = sorted((n for n in x["share"] if x["share"][n] > x["own"][n] + 0.02), key=lambda n: x["own"][n] - x["share"][n])
            out.append(f"{'_'.join(name.removeprefix('l6_').split('_')[:2])}: {len(up)} steps up, most " + ", ".join(f"{n} ({x['own'][n]:.2f} to {x['share'][n]:.2f})" for n in up[:4]) + (f"; {len(x['nobody'])} nobody has done" if x["nobody"] else ""))
    return "; ".join(out)


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2 or a[0] != "show":
        raise SystemExit(__doc__)
    from rua.rl_lab import fleet as F
    run = Path(a[1])
    d, env = json.loads((run / "gate" / "stepworth.json").read_text()), json.loads((run / "fleet.json").read_text()).get("host_env")
    for name, x in d.items():
        words = {str(v["n"]): v["key"].split("|", 1)[-1] for v in F.verb_list(name.split("@")[0], F.verbs_file(name.split("@")[0], env))}
        print(f"{name}: set for round {x['round']}, {len(x['asked'])} rounds planned with it; {len(x['nobody'])} steps nobody has done yet")
        for what, order in (("up", 1), ("down", -1)):
            for n in sorted(x["share"], key=lambda n: order * (x["own"][n] - x["share"][n]))[:8]:
                print(f"  {what:4s} {n:>4s} {words.get(n, '')[:70]:70s} done {x['done'][n]:.2f}  weight {x['weight'][n]:5.2f}  asked {x['own'][n]:.2f} -> {x['share'][n]:.2f}")


if __name__ == "__main__":
    main()
