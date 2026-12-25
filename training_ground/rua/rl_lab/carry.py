"""carry.py - how far do the model's OWN steps carry?  (a report only, nothing is paid, asked or chosen by it)

    carry.py show RUN [--last N] [--against BASE.json]      the curve, by lab, by kind of chain, by rounds; with BASE the same verbs then and now
    carry.py base RUN --out BASE.json [--last N]            what a later run is held against (loop.py --carry-base BASE.json, "carry_base" in control.json; progress.py --carry-base)

A training asks the model for some verbs and lets the helper do the others, so rows of own steps are cut off by the helper far more often than by a miss: the mean length of a row says how the verbs
were dealt out, not how far the model gets.  Here a verb the helper does ends the watching, not the row (a survival curve, Kaplan-Meier):
  beneath    of an asked verb: how many own steps in a row lie under it, each done and each built on the one before (chains.began: the thing in the hand, the vessel uncapped, the cupboard opened).
  a miss     an asked verb with something beneath it that the model did not do.  h(d) = misses / asked, of the verbs with d beneath
  the curve  going(d) = (1 - h(1)) .. (1 - h(d)): of 100 own steps that were done, how many are followed by d more in a row, if the model is asked each time
Verbs that began near their goal count with the others when the start left what the model had left (a pour with the vessel over the mouth, chains.py); `far` leaves them out.  The frozen policy's tries are
left out, key presses count neither way (nearly always done, and the helper's since run4).  Against BASE: every such verb of this run beside the share the same verb (task, instruction, start) got done
there, own steps beneath it both times (drawn toward its class's share there where it was seen seldom), so that the verbs a round happens to hold do not count.  Beside it the same for the verbs that begin
from the HELPER's step: what a new version or more training does to every verb is in both, what asking in chains does is in the first alone.  What it cannot say: which verbs are asked is the curriculum's choice, so the curve is of the verbs asked, not of a whole task
(evaluate.py --alone is)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]

STEPS, MOST, N0, FEW = (1, 2, 3, 5), 8, 4.0, 8      # what the line says; the curve's end; so many tries the class's share counts as beside a verb's own; no step of the curve rests on fewer


def own(ts) -> list:
    """The asked verbs that build on an own step."""
    return [t for t in ts if t["src"] == "own" and t["beneath"] and not t["frozen"] and t["cls"] != "press"]


def helped(ts) -> list:
    """Those that build on the helper's."""
    return [t for t in ts if t["src"] == "helper" and not t["frozen"] and t["cls"] != "press"]


def curve(ts, most=MOST) -> list:
    """[{d, asked, missed, going, err}] of own(ts), d = 1 .. most (deeper ones count at most)."""
    asked, missed, out, s, v = Counter(), Counter(), [], 1.0, 0.0
    for t in ts:
        d = min(t["beneath"], most)
        asked[d] += 1
        missed[d] += not t["ok"]
    for d in range(1, most + 1):
        if not asked[d]:
            break
        h = missed[d] / asked[d]
        s *= 1.0 - h
        v += h / (asked[d] * (1.0 - h)) if h < 1 else 0.0
        out.append({"d": d, "asked": asked[d], "missed": missed[d], "going": round(s, 4), "err": round(s * math.sqrt(v), 4)})
    return out


def going(c, d):
    return next((x for x in c if x["d"] == d and all(y["asked"] >= FEW for y in c if y["d"] <= d)), None)


def say(c) -> str:
    return ", ".join(f"{d}: {100 * x['going']:.0f} +- {100 * x['err']:.0f}" for d in STEPS if (x := going(c, d))) or "nothing"


# ------------------------------------------------------------------------------------------------ whole chains of one kind
def kinds(raw) -> dict:
    """{kind: [[(n, role), ..], ..]} of a task's list: every chain of that kind in it, in the list's order (presses are left out, they are the helper's).
    pick - place: a thing from the hand's closing to its setting down, with what is done with it in the hand.  uncap - recap: everything done with a vessel while it is open.
    open - shut: a cupboard, fridge or instrument from its first door opened to its last one shut, with what goes in or comes out."""
    from rua.rl_lab import chains as CH
    units, out, hand, caps, doors = CH.changed(raw), {"pick - place": [], "uncap - recap": [], "open - shut": []}, None, {}, {}
    for n, v in enumerate(raw, 1):
        c, it = v.get("verb_class"), v.get("item")
        if c in ("base", "press", None):
            continue
        its = CH.things(v, units)
        for x in its & set(caps):
            caps[x].append((n, "recap" if c == "recap" else "in between"))
        for x in its & set(doors):
            if c != "door":
                doors[x][1].append((n, "in or out" if c in ("pick", "place") else "at it"))
        if hand:
            hand[1].append((n, "place" if c == "place" else "in the hand"))
        if c == "pick":
            hand = (it, [(n, "pick")])
        elif c == "place" and hand:
            out["pick - place"].append(hand[1])
            hand = None
        elif c == "uncap":
            caps[CH.unit(it)] = [(n, "uncap")]
        elif c == "recap" and CH.unit(it) in caps:
            out["uncap - recap"].append(caps.pop(CH.unit(it)))
        elif c == "door":
            u, shut = CH.unit(v.get("instrument") or it), str(v.get("instruction")).startswith("Close") or v.get("target") in ("shut", 0.0)
            if not shut:
                doors.setdefault(u, (set(), []))[0].add(it)
                doors[u][1].append((n, "open"))
            elif u in doors:
                doors[u][0].discard(it)
                doors[u][1].append((n, "shut"))
                if not doors[u][0]:
                    out["open - shut"].append(doors.pop(u)[1])
    return {k: [c for c in cs if len(c) > 1] for k, cs in out.items()}


def whole(ts, lists) -> dict:
    """{kind: {begun, roles: {role: [asked, done]}, whole, all}}: chains whose first verb the model was asked for, followed to the first miss or to the first verb that was not its own.  A thing lost on the
    walk ends the watching: the next verb begins in the helper's grip."""
    by, out = defaultdict(dict), {}
    for t in ts:
        by[(t["task"].split("@")[0], t["driver"], t["ep"])][t["n"]] = t
    for (task, _d, _e), had in by.items():
        for kind, cs in lists.get(task, {}).items():
            o = out.setdefault(kind, {"begun": 0, "roles": {}, "whole": 0, "cut": 0, "all": []})
            for c in cs:
                last = None
                for i, (n, role) in enumerate(c):
                    t = had.get(n)
                    if t is None or t["frozen"] or i and (t["src"] == "start" or (t["on"] or (0, ""))[1] == "walk"):
                        o["cut"] += last is not None
                        break
                    r = o["roles"].setdefault(role, [0, 0])
                    r[0] += 1
                    r[1] += bool(t["ok"])
                    if not i:
                        o["begun"] += 1
                        o["all"].append([x for _n, x in c])
                    last = t
                    if not t["ok"]:
                        break
                    if i == len(c) - 1:
                        o["whole"] += 1
    for o in out.values():      # what share of them would be whole if every verb of them were asked of the model
        rate = {x: d / a for x, (a, d) in o["roles"].items()}
        full = [math.prod(rate[x] for x in c) for c in o.pop("all") if all(x in rate for x in c)]
        o["if_asked"] = round(sum(full) / len(full), 3) if full else None
    return out


# ------------------------------------------------------------------------------------------------ then and now
def name(t) -> str:
    return "|".join((t["task"], str(t.get("instruction")), "" if t["start"] == "far" else str(t["start"])))


def share(rows) -> dict:
    out = defaultdict(lambda: [0, 0])
    for k, ok in rows:
        out[k][0] += int(ok)
        out[k][1] += 1
    return dict(out)


def base(run, last=None) -> dict:
    from rua.rl_lab import chains as CH
    every = CH.began(run, last)
    ts, hs = own(every), helped(every)
    ks = sorted({t["round"] for t in ts})
    return {"run": str(run), "rounds": [ks[0], ks[-1], len(ks)] if ks else [], "tries": len(ts), "done": int(sum(t["ok"] for t in ts)), "curve": curve(ts),
            "labs": {x: curve([t for t in ts if t["task"] == x]) for x in sorted({t["task"] for t in ts})}, **{who: {"verbs": share((name(t), t["ok"]) for t in xs), "classes": share((f"{t['cls']}|{t['start']}", t["ok"]) for t in xs)} for who, xs in (("own", ts), ("helper", hs))}}


def against(ts, b):
    """own(ts) beside BASE["own"], helped(ts) beside BASE["helper"]: (done now minus done there, its error, tries that have a like there, of how many) | None."""
    d, var, n, seen = 0.0, 0.0, 0, Counter()
    for t in ts:
        c = (b.get("classes") or {}).get(f"{t['cls']}|{t['start']}")
        if not c or c[1] < 5:
            continue
        mean, (k, m) = c[0] / c[1], (b.get("verbs") or {}).get(name(t)) or (0, 0)
        p = (k + N0 * mean) / (m + N0)
        d, var, n = d + t["ok"] - p, var + max(p * (1 - p), 0.02), n + 1
        seen[(name(t), p, m)] += 1
    if n < 10:
        return None
    var += sum(x * x * max(p * (1 - p), 0.02) / (m + N0) for (_v, p, m), x in seen.items())      # the share there is itself known only from so many tries
    return d / n, math.sqrt(var) / n, n, len(ts)


def line(ts, b=None, rounds=3) -> str:
    """One line for the log: the last ROUNDS rounds, and BASE beside them."""
    k = max((t["round"] for t in ts), default=None)
    if k is None:
        return "own steps: none yet"
    now = [t for t in ts if t["round"] > k - rounds]
    o, c = own(now), curve(own(now))
    got = f"own steps, rounds {max(k - rounds + 1, min(t['round'] for t in ts))}-{k}: {len(o)} verbs asked on top of one ({len(o) / max(1, sum(not t['frozen'] for t in now)):.0%} of the asked), {sum(t['ok'] for t in o):.0f} done; of 100 so many go on by {say(c)}"
    if b:
        a, h = against(o, b["own"]), against(helped(now), b["helper"])
        got += f" | {Path(b['run']).name}, {b['rounds'][2] if b.get('rounds') else 0} rounds: {say(b['curve'])}" + (f" | the same verbs, done now minus then: on top of an own step {a[0]:+.3f} +- {a[1]:.3f} ({a[2]})" if a else "") + (f", of the helper's {h[0]:+.3f} +- {h[1]:.3f} ({h[2]})" if a and h else "")
    return got


def said(run, base_file) -> str:
    """line() for progress.py and the loop: never an exception."""
    from rua.rl_lab import chains as CH
    try:
        b = json.loads(Path(base_file).read_text())
    except (OSError, ValueError) as exc:
        b, why = None, f" | no base: {type(exc).__name__} {base_file}"
    else:
        why = ""
    try:
        return line(CH.began(run), b) + why
    except Exception as exc:  # noqa: BLE001 - a report only: nothing hangs on it
        return f"own steps: not read, {type(exc).__name__}: {exc}"[:300]


def report(run, last=None, b=None, block=5) -> list:
    from rua.rl_lab import chains as CH
    ts = CH.began(run, last)
    o = own(ts)
    row = lambda what, xs: f"{what[:34]:34s} on top of an own step {len(xs):5d}, done {sum(t['ok'] for t in xs):5.0f} ({sum(t['ok'] for t in xs) / max(1, len(xs)):.0%}); of 100 so many go on by {say(curve(xs))}"      # noqa: E731
    out = [row("all", o), row("  begun far only", [t for t in o if t["start"] == "far"])]
    out += ["   " + "  ".join(f"{x['d']}: {x['asked'] - x['missed']}/{x['asked']}" for x in curve(o)) + "   (done / asked with so many beneath)"]
    out += [row(x, [t for t in o if t["task"] == x]) for x in sorted({t["task"] for t in o})]
    for c, _ in Counter(t["cls"] for t in o).most_common():
        out.append(row(f"class {c}", [t for t in o if t["cls"] == c]))
    ks = sorted({t["round"] for t in ts})
    for i in range(0, len(ks), block):
        out.append(row(f"rounds {ks[i]}-{ks[min(i + block, len(ks)) - 1]}", [t for t in o if t["round"] in ks[i:i + block]]))
    book = json.loads((Path(run) / "fleet.json").read_text())
    lists = {t: kinds(raw) for t, raw in CH.lists_of(run, {t["task"].split("@")[0] for t in ts}, book.get("host_env")).items()}
    for lab in [None] + sorted(lists):
        for kind, w in whole([t for t in ts if lab in (None, t["task"].split("@")[0])], lists).items():
            out.append(f"{(lab or 'all')[:22]:22s} {kind:14s} begun by the model {w['begun']:4d}, whole {w['whole']:3d}, cut off by the helper {w['cut']:4d}, whole if all of it were asked about {'-' if w['if_asked'] is None else format(w['if_asked'], '.0%')}; done / asked while all before was its own: "
                       + ", ".join(f"{r} {d}/{a}" for r, (a, d) in w["roles"].items()))
    if b:
        out.append(line(ts, b, rounds=10 ** 6))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("show", "base"))
    ap.add_argument("run")
    ap.add_argument("--last", type=int, help="only the last so many rounds")
    ap.add_argument("--block", type=int, default=5, help="so many rounds to a line")
    ap.add_argument("--out")
    ap.add_argument("--against", help="a file of `base`")
    a = ap.parse_args(argv)
    if a.mode == "base":
        d = base(a.run, a.last)
        f = Path(a.out or "carry_base.json")
        tmp = f.with_name(f.name + ".part")
        tmp.write_text(json.dumps(d, indent=0))
        tmp.replace(f)
        return print(f"{f}: {d['tries']} tries of {d['rounds']}; of 100 so many go on by {say(d['curve'])}")
    print("\n".join(report(a.run, a.last, json.loads(Path(a.against).read_text()) if a.against else None, max(1, a.block))))


if __name__ == "__main__":
    main()
