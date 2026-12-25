"""textvalue.py - what the text a call saw says about how its verb will end, on top of the value of advantage.py (--credit gae3; numpy and scipy, no model, no card).

The value of advantage.py reads the progress phi and the turn.  It does not see that this bottle hangs in a grip with which it cannot be set down there ("not clear at that
point"), that the thing lies on the floor, that a cap is on crooked: the call that finds such a start is punished for it, the one after a good start is paid for it, and that is
noise to the learner.  In run2 tries that began with the same start text differed by .22 (mean square of the return), those with a different one by .45: more than half of
the first turn's noise is the start.  Four tries from one and the same start would show it as well, at the price of three other starts; the text shows it for nothing.

  words   the two texts of a call, the facts of the start and the outcome of the turn before it, as a bag of words, word pairs and triples (the verb's own item and target as ITEM and
          TARGET, numbers by their size, two steps an octave), hashed; nothing is picked out by hand, no word has a meaning here
  fit     kernel ridge (a Gaussian process) on what the value so far leaves over, per class, on the same folds: rows of the try itself are never used for its own value.
          Two texts are alike as their weighted words are (tf-idf); the facts of the start count between calls at a like turn and a like phi only
It is a baseline: it changes how noisy the advantages are, not what they pay for."""
from __future__ import annotations

import math
import re
import zlib
from pathlib import Path

import numpy as np

DIM = 1 << 16
FACTS, LAST, STATE = 0.5, 0.3, 0.02      # how much of the rest the facts / the last outcome / turn and phi alone may explain (variances; the return's own is about .3 to .6)
NOISE = 1.5                              # of one row: far above the true .2, because the calls of one try share their luck
H_TURN, H_PHI = 0.5, 0.15                # "a like turn": octaves; "a like phi"
AGES, ROWS = 4, 5000                     # rounds back; most rows of a class (the oldest go first)
WORD, NUM = re.compile(r"[a-z_]+|-?\d+\.?\d*"), re.compile(r"-?\d")


def size(w: str) -> str:
    """A number by its size: metres (below 5, with a point) as mm, two steps an octave."""
    x = max(-1e12, min(1e12, float(w)))                                                       # (a model can print a number of 400 digits: float gives inf)
    a = abs(x) * (1000.0 if abs(x) < 5 and "." in w else 1.0)
    return "0" if a < 1e-9 else ("-" if x < 0 else "+") + str(int(round(2 * math.log2(max(a, 1.0)))))


def grams(text, item=None, target=None) -> list:
    out = set()
    for name, w in ((item, "ITEM"), (target, "TARGET")):
        if name:
            text = text.replace(str(name), w)
    for line in text.split("\n"):
        ws = [size(w) if NUM.match(w) else w for w in WORD.findall(line.lower())]
        out.update(ws, map(" ".join, zip(ws, ws[1:])), map(" ".join, zip(ws, ws[1:], ws[2:])))
    return sorted({zlib.crc32(x.encode()) % DIM for x in out})


def words(messages, turn=1, item=None, target=None, facts=True) -> tuple:
    """(the grams of the facts and the start, those of the outcome of the turn before; none at turn 1) of a call; facts=False: they are known from an earlier call of the try."""
    us = [m["content"] for m in messages if m.get("role") == "user"]
    if not us:
        return [], []
    first, last = (u if isinstance(u, str) else "\n".join(c.get("text") or "" for c in u if c.get("type") == "text") for u in (us[0], us[-1]))
    a, f = first.find("== FACTS"), last.rfind("== FEEDBACK")
    a = first.find("\n", a) + 1 if a >= 0 else 0
    b = first.find("== CAMERAS ==", a)
    return (grams(first[a:b if b > 0 else len(first)], item, target) if facts else [],
            grams(last[f:].split("== CAMERAS NOW")[0], item, target) if turn > 1 and f >= 0 else [])


# ------------------------------------------------------------------------------------------------ kept with a round, in the order of its turns.json
def keep(file, turns):
    """turns: records with "words": [(facts, last) | None per turn]; the facts of a try once."""
    rows = [x for v in turns for x in [facts_of(v), *[(w or ((), ()))[1] for w in v.get("words") or [None] * len(v["r"])]]]
    tmp = Path(file).with_suffix(".part.npz")
    np.savez(tmp, at=np.cumsum([0] + [len(x) for x in rows]), of=np.fromiter((i for x in rows for i in x), np.uint16))
    tmp.replace(file)


def facts_of(v) -> list:
    return next((w[0] for w in v.get("words") or [] if w and len(w[0])), [])


def put_back(file, turns) -> list:
    """The words of a kept round, into its turns (none kept, or of another number of calls: the turns as they are, without words)."""
    try:
        with np.load(file) as d:
            at, of = d["at"], d["of"].astype(np.int64)
    except (OSError, ValueError, KeyError):
        return turns
    if len(at) - 1 != sum(1 + len(v["r"]) for v in turns):
        return turns
    n = 0
    for v in turns:
        f = of[at[n]:at[n + 1]]
        v["words"] = [(f, of[at[n + t]:at[n + t + 1]]) for t in range(1, len(v["r"]) + 1)]
        n += 1 + len(v["r"])
    return turns


# ------------------------------------------------------------------------------------------------ the fit
def alike(rows) -> np.ndarray:
    """n x n: the product of the weighted words of every two rows (1: the same, 0: nothing in common, or nothing said)."""
    from scipy.sparse import csr_matrix

    at = np.cumsum([0] + [len(r) for r in rows])
    M = csr_matrix((np.ones(at[-1], np.float32), np.concatenate([np.asarray(r, np.int64) for r in rows]) if at[-1] else np.zeros(0, np.int64), at), shape=(len(rows), DIM))
    n, df = max(1, sum(len(r) > 0 for r in rows)), np.asarray((M > 0).sum(0)).ravel()
    idf = np.where(df > 1, np.log((1.0 + n) / (1.0 + df)), 0.0).astype(np.float32)      # (a word in every text, or in one only, says nothing)
    M.data = idf[M.indices]
    norm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    M.data /= np.repeat(np.maximum(norm, 1e-6), np.diff(M.indptr))
    return (M @ M.T).toarray()


class Said:
    """The rows of one class: [(age in rounds, turn record, turn)]; how much each two may tell of each other."""

    def __init__(self, rows):
        near = [i for i, (age, v, _t) in enumerate(rows) if age == 0 or age <= AGES and v.get("words")]
        near = sorted(sorted(near, key=lambda i: rows[i][0])[:max(ROWS, sum(rows[i][0] == 0 for i in near))])
        self.at = np.full(len(rows), -1)
        self.at[near] = np.arange(len(near))
        rows = [rows[i] for i in near]
        tries = {id(v): v for _a, v, _t in rows}
        num = {k: n for n, k in enumerate(tries)}
        who, turn, phi = np.array([num[id(v)] for _a, v, _t in rows]), np.log2([t for *_, t in rows]), np.array([v["phi"][t - 1] for _a, v, t in rows], float)
        like = lambda x, h: np.exp(-((x[:, None] - x[None, :]) / h) ** 2 / 2).astype(np.float32)      # noqa: E731
        last = [((v.get("words") or [])[t - 1:t] or [None])[0] for _a, v, t in rows]
        self.K = like(turn, H_TURN) * like(phi, H_PHI)
        self.K *= STATE + FACTS * alike([facts_of(v) for v in tries.values()])[np.ix_(who, who)]
        self.K += LAST * alike([x[1] if x else () for x in last])

    def above(self, rest, w, tr, te) -> np.ndarray:
        """What the rows te have above the value so far, learned on the rows tr (rest: what it left over; w: the weight of a row's round)."""
        from scipy.linalg import solve

        tr = np.asarray(tr)[self.at[tr] >= 0]
        a, b = self.at[tr], self.at[te]
        A = self.K[np.ix_(a, a)]
        A[np.diag_indices_from(A)] += (NOISE / np.asarray(w)[tr]).astype(np.float32)
        return self.K[np.ix_(b, a)] @ solve(A, np.asarray(rest)[tr].astype(np.float32), assume_a="pos", overwrite_a=True, check_finite=False)
