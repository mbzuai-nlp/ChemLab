"""lead.py RUN --round K [--back 5] [--json F] : does the training teach?  Read only; loop.py calls it after every round when --frozen-share is on.

A lot gives a share of the tries to the policy the run began with (rua/host2/labtask/gate.py "frozen"): the same verbs, rooms, rounds and code version, and nothing is learned from
them.  Lead = how much more often the tries of the trained policies are done than those: every try against what the other tries of the same verb (task, place in the list, start)
say, drawn toward the class where there are few, then the mean of the one kind minus the mean of the other.  Error: the tries' own spread.
Beside it: the updates' gain on rows they had not been trained on yet (train_log.json "learned"), first replies in which a hand, turn or knob acts after a move that missed, uncaps
ended by done() with the cap still in the hand, and whether the loss pulls back (train_log.json "pull_back": the shuffled one should be about 0)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua.rl_lab import bodybook as BB, reward as RW  # noqa: E402

PRIOR = 3.0                          # tries the class's mean counts as beside a verb's own
ACTS = ("hand", "turn", "actuate")


def missed_and_acted(row) -> bool:
    c = (row.get("controls") or [])[:((row.get("timing") or [{}])[0].get("n_prims") or 0)]
    return any(a.startswith("move") and a.split(":")[1:2] in (["stopped"], ["refused"]) and b.split(":")[0] in ACTS for a, b in zip(c, c[1:]))


def tries(run, upto) -> list:
    """ok: 1 or 0; of a try that was ended because it was as good as lost (labtask/hopeless.py; never the frozen policy's) its chance of being done, else the comparison would be the rule's."""
    out, f = [], Path(run) / "fleet.json"
    plan = json.loads(f.read_text()) if f.is_file() else {}
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") for s, v in (plan.get("slots") or {}).items() if isinstance(v, dict)}      # a run on several tasks
    for f in sorted(Path(run).glob("drivers/*/verbs.jsonl")):
        for r in RW.read_jsonl(f):
            if not r.get("verb_class") or r.get("round") is None or int(r["round"]) > upto:
                continue
            v, body = RW.verb_of(r), r.get("body")                      # body: another robot than the run's own (bodybook.py): compared among its own
            if v["asked"] and not v["given"] and not v["infra"] and v["turns"] and RW.weight(v["cls"]) > 0:
                out.append({"round": int(r["round"]), "cls": v["cls"], **({"body": body} if body else {}), "verb": (BB.book(of.get(f.parent.name), body), str(r["key"]), v["start"]), "ok": v["counts"], "frozen": bool(v.get("frozen")), "far": v["start"] == "far",
                            "habit": missed_and_acted(r), "in_hand": v["cls"] == "uncap" and v["code"] == "CAP_IN_HAND" and v["end"] == "done"})
    return out


def rest(T) -> None:
    """t["e"]: the try's outcome minus what the other tries of its verb, and of its class, say."""
    n, s = defaultdict(float), defaultdict(float)
    kind = lambda t: (t["cls"], t.get("body"))
    for t in T:
        for k in (t["verb"], kind(t)):
            n[k] += 1
            s[k] += t["ok"]
    for t in T:
        c = (s[kind(t)] - t["ok"] + 0.5) / (n[kind(t)] - 1 + 1.0)
        t["e"] = t["ok"] - (s[t["verb"]] - t["ok"] + PRIOR * c) / (n[t["verb"]] - 1 + PRIOR)


def lead(T) -> tuple:
    """-> (lead | None, its error, tries of the trained policies, tries of the frozen one)."""
    a, b = [t["e"] for t in T if not t["frozen"]], [t["e"] for t in T if t["frozen"]]
    if len(a) < 5 or len(b) < 5:
        return None, None, len(a), len(b)
    m, w = sum(a) / len(a), sum(b) / len(b)
    var = (sum((x - m) ** 2 for x in a) + sum((x - w) ** 2 for x in b)) / (len(a) + len(b) - 2)      # one spread for both: five equal tries of the smaller kind would claim an error of 0
    return m - w, math.sqrt(var * (1 / len(a) + 1 / len(b))), len(a), len(b)


def learned(run, k, back) -> tuple:
    """The gain of the updates up to it_<k> on rows not trained on yet, mean of the last `back` -> (gain, error, number)."""
    g = []
    for d in Path(run).glob("it_*"):
        if re.fullmatch(r"it_\d+", d.name) and k - back < int(d.name[3:]) <= k and (d / "train_log.json").is_file():
            x = (json.loads((d / "train_log.json").read_text()).get("learned") or {}).get("all") or {}
            v, z = (x["clean"], x.get("z_clean")) if x.get("clean") is not None else (x.get("gain"), x.get("z"))      # (12-23: freed of what an update does to any long reply; older runs have the raw one)
            if z:
                g.append((v, abs(v / z)))
    return (sum(x for x, _ in g) / len(g), math.sqrt(sum(e * e for _, e in g)) / len(g), len(g)) if g else (None, None, 0)


def report(run, k, back=5) -> dict:
    T = tries(run, k)
    rest(T)
    first = min((t["round"] for t in T), default=k)
    L = [t for t in T if t["round"] > k - back]
    say = lambda x: "too few tries of the frozen policy" if x[0] is None else f"{x[0]:+.3f} +- {x[1]:.3f} ({x[2]} tries against {x[3]})"      # noqa: E731
    now, whole, g = lead(L), lead(T), learned(run, k, back)
    share = lambda xs, key: f"{sum(t[key] for t in xs)}/{len(xs)}"      # noqa: E731
    kind = lambda f, c=None: [t for t in L if t["frozen"] == f and (t["far"] if c is None else t["cls"] == c)]      # noqa: E731
    by = {c: lead([t for t in T if t["cls"] == c]) for c in sorted({t["cls"] for t in T})}
    line = (f"round {k}, lead of the trained policies over the one the run began with: last {back} rounds {say(now)}, whole run {say(whole)}"
            + "".join(f"; {c} {x[0]:+.2f} +- {x[1]:.2f}" for c, x in by.items() if x[0] is not None)
            + (f" | gain on rows not trained on yet, last {g[2]} updates {g[0]:+.3f} +- {g[1]:.3f}" if g[2] else "")
            + f" | first replies that act after a missed move {share(kind(False), 'habit')} (frozen {share(kind(True), 'habit')})"
            + f" | uncaps ended by done() with the cap in the hand {share(kind(False, 'uncap'), 'in_hand')} (frozen {share(kind(True, 'uncap'), 'in_hand')})")
    log = Path(run) / f"it_{k:04d}" / "train_log.json"
    pull = (json.loads(log.read_text()).get("pull_back") or {}) if log.is_file() else {}
    if pull:
        line += " | pull back z, shuffled advantages: " + ", ".join(f"{h} {x['shuffled'][1]:+.1f}" for h, x in pull.items())
    n = k - first + 1
    loud = whole[0] is None and n >= 25 or whole[0] is not None and (n >= 25 and whole[0] < whole[1] or n >= 10 and whole[0] < -whole[1])
    return {"round": k, "rounds": n, "loud": loud, "lead": now[0], "err": now[1], "tries": now[2:], "whole": whole, "by_class": by, "learned": g, "line": line}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--back", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    r = report(a.run, a.round, a.back)
    print(r["line"])
    if a.json:
        p = Path(a.json)
        p.with_suffix(".part").write_text(json.dumps(r))
        p.with_suffix(".part").replace(p)


if __name__ == "__main__":
    main()
