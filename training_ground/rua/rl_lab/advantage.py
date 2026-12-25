"""advantage.py - how much better a model call was than what was to be expected at its place (called by reward.score; numpy only).

The return of a call (reward.call_returns) adds up everything that happened after it.  In run1 (11,000 calls) only 25-35 % of a
return's variance inside a class came from the call itself (caps, pipettes 50 %), the rest from the luck of the up to 11 later turns, and
the mean of the three other tries of the same verb, the baseline until then, made it 2-18 % LARGER than no baseline at all.  Here:

  value     V(s) = what a verb still earns from a state on: a ridge regression per class on the turn and on phi (now, best so far, at the
            start, last change), fitted on the round's own tries (never on the try it is used for: FOLDS) and on the last rounds' with weight
            DECAY per round; plus what this class earned above that in this task (a press on a furnace is not a press on a balance), plus what
            this very verb earned above both; each drawn toward 0 when it was seen seldom (N0 turns)
  credit    generalised advantage estimation (Schulman et al. 2016): A_t = d_t + g*l * A_t+1,  d_t = r_t + g V(s_t+1) - V(s_t).
            l = 1 is the full return minus V, l = 0 only the call's own step; between them a call answers for what follows it, less and less
  cost      what a turn cost (nothing ran, knocked over, ...) counts for its own call only, against the class's mean cost
  centre    the mean of a class is taken off: a constant teaches nothing and only adds noise

CREDIT=gae2 (gae = as before): two things the value of `gae` does not know.
  done      a verb whose judge says OK now (phi 1) is worth what such verbs earned in all classes together, the class's own deviation drawn toward 0 (N0_DONE turns).  Fitted per class
            alone it was .01 for a recapping and .7 for a door where 1.0 is certain: turns that went on after the OK for nothing got + (doors +.79 of 27, one recap turn +2.6 of 3)
  verb      a verb's level is one for its first turn and one for the others, over 16 rounds instead of 4: only the first turn is always there, and it is where a verb's own difficulty shows
offline, out of fold, run2 rounds 27-43 and run3 1-3: squared advantage -2 % and -4 %, of the first turns -11 % (with --next-gamma 0: -12 and -10 %, first turns -18 and -15 %)

CREDIT=gae3: gae2, and what the words of the call's texts (the facts of the start, the outcome of the turn before) say beyond it: textvalue.py.  In run2 more than half
of the first turn's noise was a start that phi and the turn do not show ("not clear at that point", a thing on the floor)

    A, V = estimate(turns, history)      turns: [{"id", "cls", "verb", "phi": [phi_0 .. phi_T], "r": [r_1 .. r_T] without costs, "cost": [..], "done": bool}]
    keep(file, turns) / past(run, k, n)  RUN/round_000k/turns.json, what later rounds' values are fitted on"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rua.rl_lab import textvalue as TV

GAMMA, LAMBDA = 0.95, 0.3
ROUNDS, DECAY = 4, 0.7               # earlier rounds the value is fitted on, and their weight (the policy they came from is an older one)
FOLDS, RIDGE, N0, MIN_ROWS = 8, 3.0, 100.0, 24
ROUNDS2, DECAY2, N0_VERB, N0_DONE = 16, 0.92, 10.0, 20.0       # credit gae2
SPAN = 6                             # turns a class has at least (its longest try in the data says how many: pipettings may take 24, a press 4)


def features(phi, t, span=12) -> list:
    """The state before turn t (1..T), from the readings phi_0 .. phi_t-1; span: the turns a verb of this class may take."""
    p, best, tau = phi[t - 1], max(phi[:t]), max(0.0, (span + 1 - t) / span)
    last = p - phi[t - 2] if t > 1 else 0.0
    return [1.0, tau, float(t == 1), p, p * tau, p * p, p * p * tau, best - p, (best - p) * tau, phi[0], last]


def ridge(F, y, w):
    A = (F * w[:, None]).T @ F
    A[np.diag_indices_from(A)] += RIDGE
    A[0, 0] -= 0.99 * RIDGE
    return np.linalg.solve(A, (F * w[:, None]).T @ y)


def above(F, rest, w, tr, names, n, first=False) -> np.ndarray:
    """What the rows of a name (a task, a verb) have above the fit so far, learned on the rows tr: a level (n = 1) and a slope over the turns left
    (n = 2), each drawn toward 0 as if N0 turns had shown none.  first (gae2): a level and what the first turn has above it, N0_VERB turns."""
    X, out, rows = np.stack([F[:, 0], F[:, 2]] if first else [F[:, 0], 2 * F[:, 1] - 1][:n], 1), np.zeros(len(F)), defaultdict(list)
    P = N0_VERB * np.eye(2) if first else N0 * np.diag([1.0, 1 / 3][:n])
    for i in tr:
        rows[names[i]].append(i)
    b = {}
    for name, ii in rows.items():
        A = (X[ii] * w[ii, None]).T @ X[ii] + P
        b[name] = np.linalg.solve(A, (X[ii] * w[ii, None]).T @ rest[ii])
    for i, name in enumerate(names):
        if name in b:
            out[i] = X[i] @ b[name]
    return out


def slowed(v, gamma=GAMMA) -> list:
    """What a turn that took u units of time pays of all that comes with and after it, gamma^(u - 1): 1 for a usual turn, and for every turn without "units" (--turn-clock, reward.units)."""
    return [gamma ** (u - 1.0) for u in v["units"]] if v.get("units") else [1.0] * len(v["r"])


def returns(v, gamma=GAMMA) -> list:
    """Return of every turn without costs."""
    g, out = 0.0, []
    for r, s in zip(reversed(v["r"]), reversed(slowed(v, gamma))):
        g = s * (r + gamma * g)
        out.append(g)
    return out[::-1]


def done_values(rows) -> dict:
    """{(id, t): V} of the turns before which the judge already said OK.  rows: [(class, return, weight, fold, (id, t))] of all classes: the mean of all, and what the class has beside it."""
    out, cls = {}, np.array([r[0] for r in rows])
    y, w, fold = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    for k in sorted(set(fold[fold >= 0])):
        tr = fold != k
        m = float(np.average(y[tr], weights=w[tr])) if tr.any() else 1.0                 # (1.0: what the judge's OK pays at the end)
        for c in set(cls[fold == k]):
            of = tr & (cls == c)
            v = m + float((w[of] * (y[of] - m)).sum()) / (float(w[of].sum()) + N0_DONE)
            for i in np.nonzero((fold == k) & (cls == c))[0]:
                out[rows[i][4]] = v
    return out


def values(turns, history=(), gae2=False, words=False) -> dict:
    """{id: [V(s_1) .. V(s_T)]}; history: [(age in rounds, turns of that round)]."""
    decay, settled = DECAY2 if gae2 else DECAY, []
    by, span = defaultdict(list), defaultdict(lambda: SPAN)      # class -> (features, return, weight, verb, fold (-1: another round), (id, t))
    for v in [v for _, vs in [(0, turns), *history] for v in vs]:
        span[v["cls"]] = max(span[v["cls"]], len(v["r"]))
    for age, vs, own in [(0, turns, True)] + [(a, h, False) for a, h in history]:
        for n, v in enumerate(vs):
            for t, g in enumerate(returns(v), 1):
                row = (features(v["phi"], t, span[v["cls"]]), g, decay ** age, v["verb"], (n * 7919) % FOLDS if own else -1, (v["id"], t) if own else None, (age, v, t))
                if gae2 and v["phi"][t - 1] >= 1.0:
                    settled.append((v["cls"], *row[1:3], *row[4:6]))
                else:
                    by[v["cls"]].append(row)
    out = {v["id"]: [0.0] * len(v["r"]) for v in turns}
    allrows = [x for xs in by.values() for x in xs]
    for xs in by.values():
        F, y, w = np.array([x[0] for x in xs]), np.array([x[1] for x in xs]), np.array([x[2] for x in xs])
        fold = np.array([x[4] for x in xs])
        said = TV.Said([x[6] for x in xs]) if words and (fold >= 0).any() else None
        for k in sorted(set(fold[fold >= 0])):
            te, tr = np.nonzero(fold == k)[0], np.nonzero(fold != k)[0]
            if len(tr) < MIN_ROWS:                                # a class hardly seen: its mean, and 0 when there is nothing
                m = float(np.average(y[tr], weights=w[tr])) if len(tr) else 0.0
                for i in te:
                    out[xs[i][5][0]][xs[i][5][1] - 1] = m
                continue
            p = F @ ridge(F[tr], y[tr], w[tr])
            p = p + above(F, y - p, w, tr, [x[3].split("|")[0] for x in xs], 2)                    # the task: a level and a slope over the turns left
            p = p + above(F, y - p, w, tr, [x[3] for x in xs], 1, first=gae2)                      # the verb: a level (gae2: and one of its first turn)
            if words:                                                                              # gae3: what the texts say beyond all that
                p[te] += said.above(y - p, w, tr, te)
            for i in te:
                out[xs[i][5][0]][xs[i][5][1] - 1] = float(p[i])
    for (i, t), v in (done_values(settled) if settled else {}).items():
        out[i][t - 1] = v
    return out if allrows or settled else {}


def estimate(turns, history=(), lam=LAMBDA, gamma=GAMMA, gae2=False, words=False) -> tuple:
    """-> ({(id, t): advantage}, {(id, t): value}), t = 1..T."""
    V, A, val, cost = values(turns, history, gae2, words), {}, {}, defaultdict(list)
    for v in turns:
        cost[v["cls"]] += v["cost"]
    mean_cost = {c: sum(x) / len(x) for c, x in cost.items() if x}
    for v in turns:
        vs, a, s = V[v["id"]] + [0.0], 0.0, slowed(v, gamma)
        for t in range(len(v["r"]), 0, -1):
            a = s[t - 1] * (v["r"][t - 1] + gamma * vs[t]) - vs[t - 1] + s[t - 1] * gamma * lam * a
            A[(v["id"], t)] = a - (v["cost"][t - 1] - mean_cost[v["cls"]])
            val[(v["id"], t)] = vs[t - 1]
    by = defaultdict(list)
    for v in turns:                                                 # (12-23 bodybook.py: another robot's verbs, "<task>@<body>|..", have their own mean: which robot it was teaches nothing)
        by[(v["cls"], v["verb"].split("|", 1)[0].partition("@")[2])] += [(v["id"], t) for t in range(1, len(v["r"]) + 1)]
    for ks in by.values():
        m = sum(A[k] for k in ks) / max(1, len(ks))
        for k in ks:
            A[k] -= m
    return A, val


# ------------------------------------------------------------------------------------------------ earlier rounds
def keep(file, turns):
    tmp = Path(file).with_suffix(".part")
    tmp.write_text(json.dumps([{k: (round(x, 5) if isinstance(x, float) else [round(y, 5) for y in x] if isinstance(x, list) else x) for k, x in v.items() if k not in ("id", "words")} for v in turns]))
    tmp.replace(file)
    if any(v.get("words") for v in turns):
        TV.keep(Path(file).with_name("words.npz"), turns)


def past(run, k, n=ROUNDS, words=False) -> list:
    """[(age, turns)] of the rounds k-1 .. k-n that were scored this way (words: with the words of the last TV.AGES of them, where they were kept)."""
    out = []
    for a in range(1, n + 1):
        try:
            out.append((a, json.loads((Path(run) / f"round_{int(k) - a:04d}" / "turns.json").read_text())))
        except (OSError, ValueError):
            continue
        if words and a <= TV.AGES:
            TV.put_back(Path(run) / f"round_{int(k) - a:04d}" / "words.npz", out[-1][1])
    return out
