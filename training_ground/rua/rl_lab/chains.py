"""chains.py - hand verbs that belong together are asked of the model together (off unless --chains S > 0 of curriculum.py / loop.py, "chains" in RUN/control.json).

    chains.py show RUN [--last N]        what the verbs of a run began from (the model's own step before, or the helper's), its chains, the trained policies beside the frozen one; nothing is written

curriculum.choose picks verbs one by one, so a verb the model is asked for mostly begins from what the HELPER left: of run3's asked verbs that touch a thing an earlier verb had touched nearly three quarters.
309 of the 547 things the model took and that were set down next were set down by the helper: nobody saw whether that grip was any good there.  Places from its own grips are done less often than the
same places from the helper's (run2 -.157 +- .029, run3 -.049 +- .052: `show`; an earlier check with other pairs: odds x .58), and its own grips lose the thing on the walk in 4 to 6 %, the helper's in under 1 %.
Here the share S of a round's calls goes to chains instead:

  what belongs together   from the task's verb list alone.  A verb touches its thing, what it is poured, taken or put into, and its instrument; a place counts by its unit (fridge_4c:S2-01 -> fridge_4c) where
                          some verb of the list changes that unit (its door, a key, a valve), else as the one place it is (hood_pad:P3).  Hand verbs one after the other (walks do not count) that
                          share something make a run: open the cupboard, take the bottle, set it down, uncap, pipette, recap, take, put back, close the cupboard.
                          What the helper does in any case (a class with a floor of 0 or less, presses today; what the body cannot do) is stepped over: a key press leaves the model's grip as it was
  a chain                 a run cut into pieces of about LENGTH verbs, never while something is in the hand; where the first cut falls is drawn anew every round, so no verb is always the first one
  which are asked         the calls that today's rule would ask for on one way through the task (choose(): share, floors, explore) are counted (calls a verb: its own tries, drawn toward its
                          class's); S of them go to chains: first every chain by lot with explore x S, then those with the largest mean worth, as long as a class is below its floor only those
                          that hold one of it; the rest goes to single verbs: by lot (explore x (1 - S)), what is still below a floor, then by worth, until the calls are used up
  a verb that fails       the helper puts its end state into the scene as always.  "end" (default): the rest of this chain is the helper's (for this simulator, this time), so that
                          the calls go to verbs that begin from the model's own step; what a class needs by its floor is counted by how often a chain gets that far; "go": the chain goes on from there

RUN/gate/rest.json then also holds "chains": {round: {task: [[n, ..], ..]}} and "chain_fail": "go" | "end".  The driver (rua/host2/labtask/gate.py) asks a chain it has begun to its end, also when the
round turns meanwhile, draws the frozen policy once for a whole chain, and says in every row of one: "chain": {"head": n, "at": i, "of": L}.  What a verb is worth to the one before it is not
decided here (reward.py --blocked-grip).  Near starts stay as near.json has them (a held pour begins in the grip the vessel came in; a held recap takes the cap anew, that is no start from the model's
own step: src "start"); a start that moves things (mishap, aside) is not drawn for a verb that begins from the model's own step in a chain."""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]

LENGTH, FAIL, N0, FAR = 5, "end", 4.0, 2    # take, open, pour, close, put back; what a failed verb does to its chain; so many tries the class's mean counts as beside a verb's own
CALLS0 = 10.0                               # calls of a verb of a class nobody has tried
ANEW = ("recap", "swirl")                   # a held start takes the thing itself into the hand by the body's own controls: what the model had left is gone (heldstart.py)


def unit(name) -> str:
    return str(name).split(":", 1)[0]


def changed(raw) -> set:
    """The units some verb of the list changes: what a door, a key, a valve belongs to, and every thing a verb is about."""
    return {unit(v["instrument"]) for v in raw if v.get("instrument")} | {unit(v["item"]) for v in raw if v.get("item") and not v.get("instrument")}


def things(v, units) -> frozenset:
    """What a verb of the list touches."""
    if v.get("verb_class") == "base":
        return frozenset()
    if v.get("instrument"):                                          # its item is a part or a key, its target a state
        return frozenset({unit(v["instrument"])})
    out = {unit(v["item"])} if v.get("item") else set()
    for place in (v.get("target"), v.get("from_place")):
        if isinstance(place, str) and (unit(place) in units or ":" in place):      # ("open", "10bar": no thing)
            out.add(unit(place) if unit(place) in units else place)
    return frozenset(out)


def runs(raw, eligible, far=FAR, link="things") -> list:
    """[[atom, ..], ..], an atom = [n, ..]: verbs with something in the hand from one to the next.  raw: the task's whole list in its order; eligible: the places in it (from 1) that can be asked.
    Two atoms belong together when they touch the same thing and at most far - 1 others stand between them (uncap the flask, uncap the bottle, pipette from the bottle into the flask).
    link "list" (chainplan.py): any two that follow each other, unless a hand verb that cannot be asked stands between them (key presses do not count)."""
    units, held, before, after = changed(raw), None, {}, {}
    for n, v in enumerate(raw, 1):
        before[n] = held
        held = (n, v.get("item")) if v.get("verb_class") == "pick" else None if v.get("verb_class") == "place" else held
        after[n] = held
    atoms = []
    for n in sorted(eligible):
        if atoms and before[n] is not None and before[n] == after[atoms[-1][-1]]:
            atoms[-1].append(n)
        else:
            atoms.append([n])
    touch = [frozenset().union(*(things(raw[n - 1], units) for n in a)) for a in atoms]
    if link == "list":
        apart = [n for n, v in enumerate(raw, 1) if v.get("verb_class") not in ("base", "press") and n not in eligible]
        whole = {i for i in range(len(atoms) - 1) if not any(atoms[i][-1] < n < atoms[i + 1][0] for n in apart)}
    else:
        whole = {i for j in range(len(atoms)) for i0 in range(max(0, j - far), j) if touch[i0] & touch[j] for i in range(i0, j)}      # no gap between atom i and i + 1
    out = []
    for i, a in enumerate(atoms):
        if i and i - 1 in whole:
            out[-1].append(a)
        else:
            out.append([a])
    return out


def cut(run, length, rng) -> list:
    """One run -> its pieces of about `length` verbs, the first one shorter by lot."""
    out, want = [[]], rng.randint(1, max(1, int(length)))
    for atom in run:
        if out[-1] and len(out[-1]) >= want:
            out.append([])
            want = max(1, int(length))
        out[-1] += atom
    return out


def calls_of(tries, verbs) -> tuple:
    """({n: model calls a try of the verb takes}, {n: how often it is done}) from its own tries [{n, cls, turns, done}], drawn toward its class's."""
    by, cl = defaultdict(list), defaultdict(list)
    for t in tries:
        by[t["n"]].append(t)
        cl[t["cls"]].append(t)
    mean = lambda xs, k, d: sum(float(x[k]) for x in xs) / len(xs) if xs else d
    c, p = {}, {}
    for v in verbs:
        xs, ys = by.get(v["n"]) or [], cl.get(v["verb_class"]) or []
        for out, k, d in ((c, "turns", CALLS0), (p, "done", 0.5)):
            out[v["n"]] = (sum(float(x[k]) for x in xs) + N0 * mean(ys, k, d)) / (len(xs) + N0)
    return c, p


def reach(ns, done, fail) -> list:
    """How often every verb of a chain is asked, once the chain has begun: always, or (fail "end") only as far as all before it were done."""
    out, p = [], 1.0
    for n in ns:
        out.append(p)
        p *= done[n] if fail == "end" else 1.0
    return out


def choose(raw, verbs, u, today, share, length=LENGTH, fail=FAIL, explore=0.2, floors=None, floor=0.15, seed="", calls=None, done=None, link="things", front=False) -> tuple:
    """-> (the verbs that are asked, the chains among them [[n, ..]]).  raw: the task's whole list; verbs: its hand verbs the body can do [{n, verb_class, floor_key}], u: their worth,
    today: those choose() asks for; floors, floor: as in curriculum.choose; calls, done: calls_of; link: runs;
    front (chainplan.py): the task's first `length` steps are always one of the chains."""
    of = {v["n"]: v.get("floor_key") or v["verb_class"] for v in verbs}
    least = {c: (floors or {}).get(c, floor) for c in of.values()}
    calls, done = calls or {n: CALLS0 for n in of}, done or {n: 0.5 for n in of}
    chance, lot, cuts = random.Random(f"{seed} order"), random.Random(f"{seed} chains"), random.Random(f"{seed} cuts")
    tie, count = {n: chance.random() for n in sorted(of)}, Counter(of.values())
    may = [n for n in sorted(of) if least[of[n]] >= 0]                # below 0: the helper's in any case
    order = sorted(may, key=lambda n: (-round(u[n], 6), tie[n]))
    need = {c: max(1, math.ceil(x * count[c])) for c, x in least.items() if x > 0}
    whole = runs(raw, [n for n in may if least[of[n]] > 0], link=link)
    begins = {a[0] for r in whole for a in r}                         # nothing is in the hand before these
    head, left = [], int(length) if front else 0
    for r in whole:                                                   # over a step the helper does in any case the front goes on in a chain of its own
        if left > 0:
            head.append([])
        while left > 0 and r:
            head[-1] += r[0]
            left -= len(r.pop(0))
    pieces = [c for r in whole for c in cut(r, length, cuts) if len(c) > 1]
    total, chains, alone = sum(calls[n] for n in today), [], set()
    alone |= {c[0] for c in head if len(c) == 1}
    head = [c for c in head if len(c) > 1]
    pieces, chains = head + pieces, list(head)

    def tries():
        """{verb: how often it is tried, one way through the task}"""
        return {**{n: 1.0 for n in alone}, **{n: p for c in chains for n, p in zip(c, reach(c, done, fail))}}

    def cost(ns):
        return sum(p * calls[n] for n, p in ns.items())

    def lacks(ns):
        have = Counter()
        for n, p in ns.items():
            have[of[n]] += p
        return {c for c, x in need.items() if have[c] < x - 1e-9}

    its = {c[0]: dict(zip(c, reach(c, done, fail))) for c in pieces}
    chains += [c for c in pieces if lot.random() < explore * share and c not in chains]
    left = sorted((c for c in pieces if c not in chains), key=lambda c: (-round(sum(p * u[n] for n, p in its[c[0]].items()) / sum(its[c[0]].values()), 6), tie[c[0]]))
    while left and cost(tries()) < share * total:
        low = lacks(tries())
        c = next((c for c in left if low & {of[n] for n in c}), left[0])
        left.remove(c)
        if cost(tries()) + cost(its[c[0]]) / 2 <= share * total:      # the one that would go further over than it falls short is left out
            chains.append(c)
    alone |= {n for n in may if n not in tries() and lot.random() < explore * (1 - share)}
    for n in sorted(order, key=lambda n: list(need).index(of[n]) if of[n] in need else len(need)):
        if n not in tries() and of[n] in lacks(tries()):
            alone.add(n)
    for k in need:                                                    # all of a class are in chains and too few are reached: a chain begins anew where one of them, or what is in the hand for it, begins
        while k in lacks(tries()):
            deep = [(p, n, c, max(b for b in begins if b <= n)) for c in chains for n, p in zip(c, reach(c, done, fail)) if of[n] == k]
            deep = [x for x in deep if x[3] > x[2][0]]
            if not deep:
                break
            _p, _n, c, b = min(deep, key=lambda x: x[:2])
            chains.remove(c)
            for part in ([n for n in c if n < b], [n for n in c if n >= b]):
                if len(part) > 1:
                    chains.append(part)
                else:
                    alone.update(part)
    for n in order:
        if n not in tries() and cost(tries()) + calls[n] / 2 <= total:
            alone.add(n)
    return set(tries()), sorted(chains)


# ------------------------------------------------------------------------------------------------ what came of it
BLOCK = 10                                  # rounds within which the tries of a verb are compared: the policy changes


def lists_of(run, tasks, env=None) -> dict:
    """{task: its verbs as the run's own code lists them}: the lists change from version to version, a run is read by the one it was played with (RUN/code)."""
    code, tasks = Path(run) / "code", sorted(t for t in tasks if t)
    if (code / "rua" / "rl_lab" / "fleet.py").is_file() and code.resolve() != HERE.parents[1]:
        say = "import sys, json; sys.path.insert(0, sys.argv[1]); from rua.rl_lab import fleet as F; print(json.dumps({t: str(F.verbs_file(t, json.loads(sys.argv[3])) or '') for t in json.loads(sys.argv[2])}))"
        got = subprocess.run([sys.executable, "-B", "-c", say, str(code), json.dumps(tasks), json.dumps(env or {})], capture_output=True, text=True, timeout=120, cwd=code)
        files = json.loads(got.stdout.splitlines()[-1]) if got.returncode == 0 and got.stdout.strip() else {}
    else:
        from rua.rl_lab import fleet as F
        files = {t: F.verbs_file(t, env) for t in tasks}
    return {t: [v for c in json.loads(Path(f).read_text())["commands"] for v in c.get("verbs") or []] if (f := files.get(t)) else [] for t in tasks}


def began(run, last=None) -> list:
    """Every asked hand verb that counts, in the order of its simulator: {task, n, cls, round, start, ok, frozen, turns, chain, src, row, own}.  src: who left it so: the last earlier
    verb of the episode that touched its item (a pick: its item or what it is taken from), or where none did one of its other things; key presses change nothing here: "own" (the model, and it was done), "helper" (a verb not asked, or not done and put right), "start": the try's own
    start took or moved it, None: nobody yet.  beneath: how many own steps in a row lie under it, each done and built on the one before (0: src is not "own"); on: (n, class) of the one it builds on.  row: verbs asked in a row before this one;
    own: hand verbs done by the model itself in a row before this one (alone.py's way of counting; a verb of a class that is as good as always the helper's does not break a row: presses)."""
    from rua.rl_lab import bodybook as BB, reward as R
    run, out = Path(run), []
    book = json.loads((run / "fleet.json").read_text())
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") for s, v in (book.get("slots") or {}).items()}
    main = (book.get("driver") or {}).get("task")
    lists = {t: [None] + [(things(v, units), v.get("instruction")) for v in raw] for t, raw in lists_of(run, {*of.values(), main}, book.get("host_env")).items() for units in [changed(raw)]}
    for d in sorted((run / "drivers").glob("*")):
        task = of.get(d.name) or main
        touched, ep, row, own = {}, None, 0, 0
        for r in R.read_jsonl(d / "verbs.jsonl"):
            c = r.get("verb_class")
            if not c or r.get("kind") == "episode":
                continue
            if r.get("ep") != ep:
                touched, ep, row, own = {}, r.get("ep"), 0, 0
            v = R.verb_of(r)
            if c == "base":
                if r.get("event") == "item_dropped":                 # it is in the hand again, by the helper's grip
                    touched.update({unit(x): (r.get("t0") or 0.0, "helper", 0, (r.get("n"), "walk")) for x in [r.get("item")] if x})
                    own = 0
                continue
            if v["infra"] or r.get("because") == "already there":
                continue
            at = lists[task][r["n"]] if isinstance(r.get("n"), int) and 0 < r["n"] < len(lists[task]) else None
            its = at[0] if at and at[1] == r.get("instruction") else things(r, {unit(r["item"])} if r.get("item") else set())      # (a run whose lists are gone: from the row alone)
            it = unit(r["item"]) if r.get("item") and not r.get("instrument") and c != "pick" else None      # (a pick: the door opened for it may be younger than the thing's last move)
            left = touched[it] if it in touched else max((touched[x] for x in its if x in touched), default=(0.0, None, 0, None), key=lambda x: x[0])
            src, beneath, on = left[1:]
            if src and (str(v["start"]).startswith(("mishap", "aside")) or v["start"] == "held" and c in ANEW):
                src, beneath = "start", 0
            if v["asked"] and v["turns"] and not v["given"]:
                out.append({"task": BB.book(task, r.get("body")), "n": r.get("n"), "key": v["key"], "cls": c, "round": int(r["round"]), "start": v["start"], "ok": float(v["ok"]), "frozen": bool(v.get("frozen")),
                            "turns": v["turns"], "chain": r.get("chain"), "src": src, "row": row, "own": own, "driver": d.name, "ep": ep, "beneath": beneath, "on": on, "item": r.get("item"), "code": v["code"], "instruction": r.get("instruction"), "k": r.get("k")})
            if v["asked"]:
                row, own = row + 1, own + 1 if v["ok"] else 0
            elif c != "press":
                row = own = 0
            mine = bool(v["asked"] and v["ok"])
            if c != "press":
                touched.update({x: (r.get("t0") or 0.0, "own" if mine else "helper", beneath + 1 if mine else 0, (r.get("n"), c)) for x in its})
    if last and out:
        k = max(t["round"] for t in out)
        out = [t for t in out if t["round"] > k - last]
    return out


def paired(ts, block=BLOCK):
    """The same verb (task, place in the list, start, rounds close together) begun from the model's own step and from the helper's: (difference in done, its error, verbs, own tries, helper tries) | None."""
    by = defaultdict(lambda: ([], []))
    for t in ts:
        if t["src"] in ("own", "helper"):
            by[(t["task"], t["key"], t["start"], t["round"] // block)][t["src"] == "helper"].append(t["ok"])
    g = [(len(a) * len(b) / (len(a) + len(b)), sum(a) / len(a) - sum(b) / len(b), len(a), len(b)) for a, b in by.values() if a and b]
    if len(g) < 3:
        return None
    w = sum(x[0] for x in g)
    m = sum(x[0] * x[1] for x in g) / w
    return m, math.sqrt(sum((x[0] * (x[1] - m)) ** 2 for x in g)) / w, len(g), sum(x[2] for x in g), sum(x[3] for x in g)


def report(ts) -> list:
    """Lines."""
    rate = lambda xs: f"{sum(t['ok'] for t in xs):.0f}/{len(xs)}"      # noqa: E731
    out = []
    for c in [None] + [c for c, _ in Counter(t["cls"] for t in ts).most_common()]:
        T = [t for t in ts if c in (None, t["cls"])]
        a, b, p = [t for t in T if t["src"] == "own"], [t for t in T if t["src"] == "helper"], paired(T)
        out.append(f"{c or 'all':10s} asked {len(T):5d}, touches what an earlier verb left {len(a) + len(b):5d}: left by the model itself {len(a):4d} ({len(a) / max(1, len(a) + len(b)):.0%}), done {rate(a)}; by the helper {rate(b)}"
                   + (f"; the same verb: {p[0]:+.3f} +- {p[1]:.3f} ({p[2]} verbs, {p[3]} and {p[4]} tries)" if p else ""))
    n = max(1, len({t["round"] for t in ts}))
    for what, k in (("done by itself before it", "own"), ("asked before it", "row")):
        xs = [t[k] for t in ts]
        out.append(f"hand verbs in a row {what}: mean {sum(xs) / max(1, len(xs)):.2f}; with 2 and more {sum(x >= 2 for x in xs) / n:.1f} verbs a round, with 4 and more {sum(x >= 4 for x in xs) / n:.1f}, most {max(xs, default=0)}")
    for frozen in (False, True):
        by = defaultdict(list)
        for t in ts:
            if t["chain"] and t["frozen"] == frozen:
                by[(t["driver"], t["ep"], t["chain"]["head"])].append(t)
        L = [sorted(c, key=lambda t: t["chain"]["at"]) for c in by.values() if any(t["chain"]["at"] == 1 for t in c)]
        if L:
            whole = [sum(t["ok"] for t in c) == c[0]["chain"]["of"] for c in L]
            deep = [next((i for i, t in enumerate(c) if not t["ok"]), len(c)) for c in L]
            out.append(f"chains begun by the {'frozen' if frozen else 'trained'} polic{'y' if frozen else 'ies'}: {len(L)}, whole {sum(whole)}, done from the first verb on {sum(deep) / len(L):.2f} of {sum(c[0]['chain']['of'] for c in L) / len(L):.2f} verbs")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("show",))
    ap.add_argument("run")
    ap.add_argument("--last", type=int, help="only the last so many rounds")
    a = ap.parse_args(argv)
    print("\n".join(report(began(a.run, a.last))))


if __name__ == "__main__":
    main()
