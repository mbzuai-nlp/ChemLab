"""stopplan.py - the table by which a training try is ended when it is as good as lost (rua/host2/labtask/hopeless.py), made anew for every round from the rounds scored so far.  Off unless "stop_hopeless" in RUN/control.json (or
loop.py --stop-hopeless) says "shadow" (every try is played to its end, its row says where it would have ended) or "on".  Standard library only.

    stopplan.py plan RUN --round K --mode shadow [--from RUN,..] [--under 0.05] [--first 4] [--go-on 0.2]      writes RUN/gate/stop.json (loop.py does it itself)
    stopplan.py count RUN [--round K]          what the stops of a round did, or would have done, by class: the line of loop.log
    stopplan.py replay RUN [--from RUN,..] [--rounds 3-8] [--closed]     the tables of the past on the tries that came after them; --closed: as if the ended ones had never been seen to their end

What the table learns from: turns.json of every scored round (reward.py; tries of the frozen policy are not in it), DECAY a round; not the tries that began from a mishap, not those that were ended (nobody knows how they would
have gone on); one that went on by the lot while the mode was "on" counts for 1 / GO_ON tries: itself and those that were ended in its place.  A step's record holds the rounds before the row's own."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]
from rua.host2.labtask import hopeless as HL  # noqa: E402

DECAY, ROUNDS = 0.93, 40
TRUE, TRUE0 = 2.0, 5.0            # run4's rounds 3 to 10: 41 done where 21 were foretold (`replay`)


def from_rows(run) -> list:
    """The same tries out of drivers/*/verbs.jsonl, for a run of which only these are at hand (next/focus_from.sh copies nothing else of an older run and gives its rows the new version's numbers)."""
    from rua.rl_lab import bodybook as BB, reward as RW             # (reads the files of a whole run: once in a process)
    f, by = Path(run) / "fleet.json", {}
    plan = json.loads(f.read_text()) if f.is_file() else {}
    for d in sorted((Path(run) / "drivers").glob("*")):
        task = (((plan.get("slots") or {}).get(d.name.removeprefix("slot")) or {}).get("driver") or {}).get("task") or (plan.get("driver") or {}).get("task")
        for r in RW.read_jsonl(d / "verbs.jsonl"):
            if not r.get("verb_class") or r.get("round") is None or r.get("frozen"):
                continue
            v = RW.verb_of(r)
            if v["asked"] and not v["given"] and not v["infra"] and v["turns"] and v["w"] > 0:
                x = {"cls": v["cls"], "verb": f"{BB.book(task, r.get('body'))}|{v['key']}" + ("" if v["start"] == "far" else f"|{v['start']}"), "phi": v["phi"], "r": [0.0] * v["turns"], "done": v["ok"], **({"stop": v["stop"]} if v.get("stop") else {})}
                by.setdefault(int(r["round"]), []).append(x)
    return [by[k] for k in sorted(by)]


OLD = {}


def rounds(runs, before=None) -> list:
    """[tries of a round], oldest first: those of earlier runs, then this run's (the last of `runs`) before round `before`."""
    out = []
    for i, run in enumerate(runs):
        if i < len(runs) - 1 and not any(Path(run).glob("round_*/turns.json")):
            if str(run) not in OLD:
                OLD[str(run)] = from_rows(run)
            out += OLD[str(run)]
            continue
        fs = {int(m[1]): f for f in Path(run).glob("round_*/turns.json") if (m := re.fullmatch(r"round_(\d+)", f.parent.name))}
        for k in sorted(fs):
            if i < len(runs) - 1 or before is None or k < before:
                try:
                    out.append(json.loads(fs[k].read_text()))
                except (OSError, ValueError):                       # (a round that could not be scored)
                    continue
    return out[-ROUNDS:]


def weight(v, go_on=HL.GO_ON) -> float:
    """How many tries this one stands for: 0 = it says nothing about how such tries end."""
    s = v.get("stop") or {}
    if v["verb"].endswith("|mishap") or s and not s.get("goes_on"):
        return 0.0
    return 1.0 / float(s.get("go_on") or go_on) if s.get("mode") == "on" else 1.0


def true(past) -> float:
    """How many times as many tries under the limit were done as the table foretold, among those that were played to their end; TRUE counts as TRUE0 foretold ones."""
    s = [(v["stop"], bool(v["done"])) for vs in past for v in vs if (v.get("stop") or {}).get("goes_on")]
    return round((TRUE * TRUE0 + sum(d for _s, d in s)) / (TRUE0 + sum(float(x["p"]) for x, _d in s)), 3)


def fit(past, **keys) -> dict:
    """past: rounds() -> the table (without its mode)."""
    cls, cell, verbs, tried = defaultdict(lambda: [0.0, 0.0]), defaultdict(lambda: [0.0, 0.0]), {}, defaultdict(float)
    for age, vs in zip(range(len(past), 0, -1), past):
        new = defaultdict(lambda: [0.0, 0.0])
        for v in vs:
            u = weight(v)
            if u <= 0.0:
                continue
            rec, w, d = HL.record(verbs.get(v["verb"])), u * DECAY ** age, float(bool(v["done"]))
            for t in range(1, len(v["r"]) + 1):
                c, k = HL.cells(v["cls"], v["phi"][:t], rec)
                for x in (cls[c], cell[k]):
                    x[0] += w * d
                    x[1] += w
            tried[v["cls"]] += u
            new[v["verb"]][0] += u * d
            new[v["verb"]][1] += u
        for name, (a, n) in new.items():
            b = verbs.setdefault(name, [0.0, 0.0])
            b[0] += a
            b[1] += n
    r = lambda d: {k: [round(x, 3) for x in v] for k, v in d.items()}      # noqa: E731
    return {**{k: v for k, v in keys.items() if v is not None}, "tries": sum(len(vs) for vs in past), "true": true(past), "tried": {c: round(x, 1) for c, x in tried.items()}, "classes": r(cls), "cells": r(cell), "verbs": r(verbs)}


def plan(run, k, mode, earlier=(), under=None, first=None, go_on=None, frozen=False) -> dict:
    """RUN/gate/stop.json for round k; mode "off" takes the file away.  -> the table, or {}."""
    f = Path(run) / "gate" / "stop.json"
    if mode not in HL.MODES:
        raise ValueError(f"stop_hopeless {mode!r}: one of {', '.join(HL.MODES)}")
    if under is not None and not 0.0 < float(under) <= 0.2:         # .5 for .05 would end most tries
        raise ValueError(f"stop_under {under!r}: more than 0, at most 0.2")
    if mode == "off":
        f.unlink(missing_ok=True)
        return {}
    past = rounds([*earlier, run], k)
    if not past:                                                    # nothing scored yet: nobody is ended by a table of nothing
        f.unlink(missing_ok=True)
        return {}
    o = {"mode": mode, "round": int(k), "t": round(time.time(), 1), "frozen": bool(frozen), **fit(past, under=HL.UNDER if under is None else float(under), first=HL.FIRST if first is None else int(first), go_on=HL.GO_ON if go_on is None else float(go_on))}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(".stop.json.part")
    tmp.write_text(json.dumps(o))
    tmp.replace(f)
    return o


def count(vs) -> dict:
    """One round's tries (turns.json) -> {"all" | class: {tries, calls, done, hit: tries under the limit, ended, on: those that went on, on_done, after: calls played after the limit}}"""
    out = {}
    for v in vs:
        s = v.get("stop") or {}
        for c in ("all", v["cls"]):
            x = out.setdefault(c, dict.fromkeys(("tries", "calls", "done", "hit", "ended", "on", "on_done", "after"), 0))
            x["tries"] += 1
            x["calls"] += len(v["r"])
            x["done"] += bool(v["done"])
            if s:
                x["hit"] += 1
                x["on" if s.get("goes_on") else "ended"] += 1
                if s.get("goes_on"):
                    x["on_done"] += bool(v["done"])
                    x["after"] += len(v["r"]) - int(s["turn"]) + 1
    return out


def beside(vs) -> str:
    """What other limits would have done, from the tries that were played to their end: 'under .08: 40 tries, 3 done, 210 calls'."""
    out, vs = {}, [v for v in vs if not v.get("stop") or v["stop"].get("goes_on")]
    for v in vs:
        for u, t in (v.get("stop_at") or {}).items():
            x = out.setdefault(float(u), [0, 0, 0])
            out[float(u)] = [x[0] + 1, x[1] + bool(v["done"]), x[2] + len(v["r"]) - int(t) + 1]
    return "; ".join(f"under {u:g}: {n} tries, {d} done, {c} calls" for u, (n, d, c) in sorted(out.items()))


def line(vs, mode) -> str:
    """The round's line for loop.log."""
    o = count(vs)
    a = o.get("all")
    if not a:
        return ""
    by = ", ".join(f"{c} {x['hit']}/{x['tries']} ({x['on_done']} done of {x['on']} that went on)" for c, x in sorted(o.items(), key=lambda z: -z[1]["hit"]) if c != "all" and x["hit"])
    if mode == "shadow":
        return (f"stop of hopeless tries (shadow, nothing was ended): {a['hit']} of {a['tries']} tries would have ended, {a['on_done']} of them were done ({a['on_done'] / max(1, a['done']):.1%} of all done), "
                f"{a['after']} of {a['calls']} calls came after it ({a['after'] / max(1, a['calls']):.1%}); {by} | {beside(vs)}")
    return (f"stop of hopeless tries: {a['hit']} of {a['tries']} under the limit, {a['ended']} ended, {a['on']} went on by the lot and {a['on_done']} of these were done "
            f"(about {a['on_done'] / max(1, a['on']) * a['ended']:.0f} done tries lost, {a['on_done'] / max(1, a['on']) * a['ended'] / max(1, a['done']):.1%} of the done); {by}")


def replay(run, earlier=(), lo=3, hi=999, closed=False, **keys) -> dict:
    """The table of every round, made from the rounds before it, on that round's tries.  closed: the four in five it would have ended are gone for the tables that follow."""
    past, tot, by = rounds([*earlier, run], lo), {"tries": 0, "calls": 0, "done": 0, "hit": 0, "hit_done": 0, "after": 0, "p": 0.0, "worth": 0.0, "got": 0.0}, defaultdict(lambda: [0, 0, 0])
    for k in range(lo, hi + 1):
        f = Path(run) / f"round_{k:04d}" / "turns.json"
        if not f.is_file():
            break
        table, vs = dict(fit(past), **{"under": HL.UNDER, "first": HL.FIRST, **{a: b for a, b in keys.items() if b is not None}}), json.loads(f.read_text())
        for n, v in enumerate(vs):
            tot["tries"] += 1
            tot["calls"] += len(v["r"])
            tot["done"] += bool(v["done"])
            t, p = HL.hit(table, v["cls"], v["verb"], v["phi"][:len(v["r"])]) if not v["verb"].endswith("|mishap") else (None, None)
            if t is None:
                continue
            tot["hit"] += 1
            tot["hit_done"] += bool(v["done"])
            tot["after"] += len(v["r"]) - t + 1
            tot["p"] += p
            tot["worth"] += HL.worth(min(1.0, p * table["true"]), v["phi"][0], v["phi"][t - 1])
            tot["got"] += sum(v["r"][t - 1:])
            x = by[v["cls"]]
            x[0] += 1
            x[1] += bool(v["done"])
            x[2] += len(v["r"]) - t + 1
            go = not closed or HL.lot(k, n, v["verb"]) < HL.GO_ON
            v["stop"] = {"turn": t, "p": p, "mode": "on" if closed else "shadow", **({"goes_on": True} if go else {})}
        past = (past + [vs])[-ROUNDS:]
    return dict(tot, by_class=dict(by))


def main(argv=None):
    ap = argparse.ArgumentParser(description="the table by which a try that is as good as lost is ended")
    ap.add_argument("cmd", choices=("plan", "count", "replay"))
    ap.add_argument("run")
    ap.add_argument("--round", type=int)
    ap.add_argument("--rounds", default="3-999", help="replay: from-to")
    ap.add_argument("--from", dest="earlier", default="", help="earlier runs (folders, comma), oldest first: their rounds stand before this run's")
    ap.add_argument("--mode", choices=HL.MODES, default="shadow")
    ap.add_argument("--under", type=float)
    ap.add_argument("--first", type=int)
    ap.add_argument("--go-on", type=float)
    ap.add_argument("--closed", action="store_true")
    a = ap.parse_args(argv)
    early = [x for x in a.earlier.split(",") if x]
    if a.cmd == "plan":
        o = plan(a.run, a.round, a.mode, early, a.under, a.first, a.go_on)
        print({k: v if not isinstance(v, dict) else len(v) for k, v in o.items()})
    elif a.cmd == "count":
        fs = sorted(Path(a.run).glob("round_*/turns.json")) if a.round is None else [Path(a.run) / f"round_{a.round:04d}" / "turns.json"]
        for f in fs:
            vs = json.loads(f.read_text())
            mode = next((v["stop"]["mode"] for v in vs if v.get("stop")), "shadow")
            print(f.parent.name, line(vs, mode))
    else:
        lo, _, hi = a.rounds.partition("-")
        o = replay(a.run, early, int(lo), int(hi or 999), a.closed, under=a.under, first=a.first)
        n = max(1, o["hit"])
        print(f"{o['hit']} of {o['tries']} tries under the limit, {o['hit_done']} of them done ({o['hit_done'] / max(1, o['done']):.1%} of all done; foretold {o['p']:.1f}); {o['after']} of {o['calls']} calls after it ({o['after'] / max(1, o['calls']):.1%}); "
              f"what they still earned {o['got'] / n:+.3f} a try, worth() says {o['worth'] / n:+.3f}")
        print("  " + "; ".join(f"{c} {x[0]} ended, {x[1]} done, {x[2]} calls" for c, x in sorted(o["by_class"].items(), key=lambda z: -z[1][2])))


if __name__ == "__main__":
    main()
