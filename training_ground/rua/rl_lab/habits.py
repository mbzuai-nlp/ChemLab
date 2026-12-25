"""habits.py - what does the policy DO differently since the run began?  (a report only: nothing is paid, asked or chosen by it)

    habits.py show RUN [--json FILE] [--last N]      every policy version beside the start policy, ten behaviours read from the answers
    progress.py RUN --habits / loop.py --habits 1    one line a round in the log ("habits": 1 in control.json; what was read is kept in RUN/habits_rows.json); off by default

Success moves by a few points in a night; what the answers look like moves by 20 to 80 (run2: 4 -> 86 % and 89 -> 0 %).  So this is the finer gauge of whether a run teaches anything, and it shows when a
useful habit dies: once nobody does a thing any more, no reward can bring it back.

An answer counts for the policy that WROTE it (meta.policy), never for its round: rounds overlap, and the tenth played by the start policy (--frozen-share) goes on through all of them.
The start policy (the run's first, its frozen tries with it) is the other side of every comparison, on the same kind of verb: task, class, thing or instrument (a door: which one, open or shut), near or far start, and with
its tries of the SAME ROUNDS only: which steps are asked changes over a run, and the start policy's own habits with it (run4: digits level 42 -> 59 +- 7 % from rounds 1 and 2 to rounds 5 to 8, one and
the same policy; beside its early tries that looked like something learned).  Too few of those tries: the behaviour is not said.  Within a kind the two
shares are held side by side, kinds weighted n0 n1 / (n0 + n1), and the error is that of dealing the tries of a kind out by lot, a try as one draw however many answers it holds.
`moved`: beyond two errors after Holm's correction for the ten behaviours looked at.  The line is written anew every round: a behaviour that stands at the border will cross it now and then by luck; believe
what stays.  A change that one thing carries is said so.
Tries under another rule than the most of the run (a few simulators whose blocks end by themselves after a missed carry) stand apart, on neither side.  A new version of the texts or switches in mid-run moves behaviour too: the frozen tries of the same rounds are the check (`drift`: the start policy late beside itself early).

The ten, each read from the code of the answer (and, for two, from what the lab said of the answer before):
  lets_go_blind  place: the first answer that moves also opens the hand (an opening under an `if` on the move's outcome is not blind)
  reach_close    pick: the first answer that acts moves and then closes the hand
  hinge          hinged doors: the first answer that acts turns about a named centre
  opened_first   pick: before the last move ahead of the first closing the hand was given its shape or opening
  slow           pick: an answer that moves and closes: the last move before the closing goes at 0.05 m/s or less
  level          the same closing, a thing 4 to 62 mm wide with nip, tip or pinch: thumb and finger press at nearly one height, the line between them under 45 deg (the _apart_grip.py, from the pose asked for)
  same_goal      after a stopped or refused move: this answer sends the same hand to the same point again (within 1 mm; speed, push and turn of the hand may differ)
  asks           after a stopped or refused move: this answer calls locate(), state() or seen()
  regrip         caps: an answer that turns uses regrip=True
  actions        robot calls written in an answer that acts (a number, not a share)"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path[:0] = [str(HERE.parents[1])]

VERSION = 2
SAY = {"lets_go_blind": "lets go unread", "reach_close": "reaches and closes at once", "hinge": "names the hinge at once", "opened_first": "opens before it comes", "slow": "comes slowly",
       "level": "digits level", "same_goal": "same goal after a stop", "asks": "asks after a stop", "regrip": "regrips at caps", "actions": "actions an answer"}      # (beside these an answer may hold "after_kept", a word: kept())
ACTS = {"move", "move_both", "hand", "fingers", "turn", "press", "actuate", "posture", "base", "tuck", "hold", "circle"}      # circle: 12-24 (HOST2_CIRCLE)
ASKS = {"locate", "state", "seen"}
FEW, SLOW_M_S, LEVEL_DEG, WIDE_MM = 20, 0.05, 45.0, (4.0, 62.0)      # fewer occasions than FEW on either side: nothing is said
PART = re.compile(r"^== (YOUR TURN|FEEDBACK) (\d+) ==$", re.M)
BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
ECHO = re.compile(r"^\d+\. move\((left|right) -> \[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\][^\n]*?\): (stopped|refused|reached)", re.M)
RULE = re.compile(r"would open a hand that holds something is not run|a move that missed ends them")      # the text of a step says so when a block ends by itself after a missed move (HOST2_STOP_ON_MISS=2 | 1)
KEPT = re.compile(r"\[not run: [^\n]*?the (left|right) hand, which holds [^\n]*?, was not opened")
READS = re.compile(r"status|reason|reached|holding|stopped|at_goal|goal")


# ------------------------------------------------------------------------------------------------ one answer
def code_of(reply) -> str:
    return "\n".join(BLOCK.findall(reply or ""))


def calls_of(code) -> list | None:
    """[(name, args, under)] of a block in the order they stand; args: by name, positions as 0, 1, ..; under: an `if` that reads an outcome stands over it.  None: no python.  Names bound once to a number, a
    list or a word are read through; what is worked out while it runs is not."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    known, twice = {}, set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            twice |= {n.targets[0].id} & set(known)
            known[n.targets[0].id] = n.value

    def val(n, deep=0):
        if isinstance(n, ast.Name) and n.id in known and n.id not in twice and deep < 3:
            return val(known[n.id], deep + 1)
        if isinstance(n, (ast.List, ast.Tuple)):
            return [val(x, deep) for x in n.elts]
        try:
            return ast.literal_eval(n)
        except (ValueError, TypeError, SyntaxError, MemoryError):
            return None

    out = []

    def walk(n, under):
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            return
        if isinstance(n, ast.If):
            walk(n.test, under)
            u = under or bool(READS.search(ast.unparse(n.test)))
            for x in n.body + n.orelse:
                walk(x, u)
            return
        for x in ast.iter_child_nodes(n):
            walk(x, under)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            out.append((n.func.id, {**dict(enumerate(val(x) for x in n.args)), **{k.arg: val(k.value) for k in n.keywords if k.arg}}, under))

    walk(tree, False)
    return out


def arg(a, name, at):
    return a[name] if name in a else a.get(at)


def shape_of(a):
    s = arg(a, "shape", 1)
    return s if isinstance(s, str) else None


def opens(name, a) -> bool:
    v = arg(a, "value", 2)
    return name in ("hand", "fingers") and (shape_of(a) == "open" or isinstance(v, (int, float)) and v >= 0.5)


def closes(name, a) -> bool:
    """Without a value a hand closes when something is at its grip point."""
    v = arg(a, "value", 2)
    return name == "hand" and not opens(name, a) and (v is None or isinstance(v, (int, float)) and v < 0.5)


def goal(a):
    g = arg(a, "xyz", 1)
    g = g if g is not None else a.get("position", a.get("goal"))
    return g if isinstance(g, list) and len(g) == 3 and all(isinstance(x, (int, float)) for x in g) else None


APART = {}                                    # worked out once (some tenths of a second each) and kept with the cache


def _apart(shape, up, wide):
    k = f"{shape}|{wide:.0f}|{up[0]:.2f},{up[1]:.2f},{up[2]:.2f}"
    if k not in APART:
        try:
            from rua.bodies.unitree_g1d_dex3 import closing as C
            from rua.skills import _apart_grip as A
        except ImportError:                                                     # a copy of the code without them: this one behaviour is not said
            return None
        APART[k] = A.apart(C, shape, up, wide)
    return APART[k]


def level(shape, hand, a, wide):
    """Do thumb and finger press at nearly one height, for the pose this move asks for?  None: not known."""
    from rua.host2 import hand_words as H
    if shape not in ("nip", "tip", "pinch") or not wide or not WIDE_MM[0] <= wide <= WIDE_MM[1] or (a.get("fingers") is None) != (a.get("palm") is None):
        return None
    try:
        q = H.orientation(a, [0.0, 0.0, 0.0, 1.0])
    except (TypeError, ValueError):
        return None
    if q is None:
        return None
    up = [float(x) for x in H.rot(q)[2]]
    v = _apart(shape, tuple(round(x / 0.05) * 0.05 + 0.0 for x in (up[0], up[1] * (1 if hand == "left" else -1), up[2])), float(round(wide)))
    return None if v is None else math.degrees(math.atan2(abs(v), wide)) < LEVEL_DEG


def habits(cls, text, reply, item=None) -> dict:
    """{behaviour: True | False | number} of ONE answer; text: the talk before it.  Only what this answer had the occasion for."""
    c = calls_of(code_of(reply))
    if c is None:
        return {}
    parts, at = [], list(PART.finditer(text))
    for i, m in enumerate(at):
        parts.append((m[1], text[m.end():at[i + 1].start() if i + 1 < len(at) else len(text)]))
    acts, out = [x for x in c if x[0] in ACTS], {}
    earlier = [calls_of(code_of(p)) or [] for k, p in parts if k == "YOUR TURN"]
    first = bool(acts) and not any(x[0] in ACTS for e in earlier for x in e)
    if acts:
        out["actions"] = len(acts)
    # after a stopped or refused move
    if parts and parts[-1][0] == "FEEDBACK":
        told = ECHO.findall(parts[-1][1].split("[state after", 1)[0])
        halted = [(h, [float(x), float(y), float(z)]) for h, x, y, z, how in told if how != "reached"]
        if halted:
            out["asks"] = any(x[0] in ASKS for x in c)
            to = [(arg(a, "hand", 0), goal(a)) for n, a, _u in acts if n == "move"]
            to = [x for x in to if x[1]]
            if to:
                out["same_goal"] = any(h == g and max(abs(p - q) for p, q in zip(x, y)) <= 1.001e-3 for h, x in to for g, y in halted)
        k = KEPT.search(parts[-1][1])
        if k:                                                            # the thing is still in its hand
            out["after_kept"] = after_kept(k[1], acts, [y for g, y in halted if g == k[1]], bool(c) and any(x[0] in ASKS for x in c))
    if cls == "place" and not any(x[0] == "move" or opens(x[0], x[1]) for e in earlier for x in e):
        m = next((i for i, x in enumerate(acts) if x[0] == "move"), None)
        if m is not None:
            out["lets_go_blind"] = any(opens(n, a) and not u for n, a, u in acts[m + 1:])
    if cls == "door" and first and any(x[0] in ("move", "turn", "press") for x in acts):
        out["hinge"] = any(n == "turn" and a.get("center") is not None for n, a, _u in acts)
    if cls in ("uncap", "recap") and any(n == "turn" for n, _a, _u in acts):
        out["regrip"] = any(n == "turn" and a.get("regrip") is True for n, a, _u in acts)
    if cls == "pick":
        if first:
            m = next((i for i, x in enumerate(acts) if x[0] == "move"), None)
            out["reach_close"] = m is not None and any(closes(n, a) for n, a, _u in acts[m + 1:])
        shut = lambda xs: [i for i, x in enumerate(xs) if closes(x[0], x[1]) and any(y[0] == "move" for y in xs[:i])]      # noqa: E731
        had = [x for e in earlier for x in e if x[0] in ACTS]
        every = had + acts
        k = shut(every)
        if k and not shut(had):                                          # the first closing after a move stands in this answer; a second one behind it is the same grip pressed on
            i = k[0]
            j = max(q for q in range(i) if every[q][0] == "move")
            out["opened_first"] = any(n in ("hand", "fingers") for n, _a, _u in every[:j])
            nxt = next((q for q in k[1:]), None)
            if nxt is not None and arg(every[i][1], "value", 2) is None and any(x[0] == "move" for x in every[i + 1:nxt]):      # hand(side, shape) without a value, a move, then the closing: it set the shape
                low = lambda x: (goal(x[1]) or [0.0, 0.0, 9.0])[2]      # noqa: E731
                out["opened_first"] |= all(x[0] != "move" or low(x) <= low(every[j]) + 0.02 for x in every[i + 1:nxt])      # (a move up is the lift: that hand() was the closing)
        k = shut(acts)
        if k:                                                            # every approach that closes in the same answer, the later ones too
            j = max(q for q in range(k[-1]) if acts[q][0] == "move")
            v = acts[j][1].get("speed_m_s")
            out["slow"] = isinstance(v, (int, float)) and v <= SLOW_M_S + 1e-9
            w = re.search(r"^- " + re.escape(str(item)) + r": (\d+(?:\.\d+)?) mm across", text, re.M) if item else None
            lv = level(shape_of(acts[k[-1]][1]), arg(acts[k[-1]][1], "hand", 0), acts[j][1], float(w[1]) if w else None)
            if lv is not None:
                out["level"] = lv
    return out


def after_kept(hand, acts, halted, asked) -> str:
    """What an answer does first with a thing its hand was not opened for."""
    for n, a, _u in acts:
        if n in ("posture", "base"):
            return "moves the robot first"
        if n == "move" and arg(a, "hand", 0) == hand:
            g = goal(a)
            if g is None:
                return "moves, goal not read"
            return "same goal again" if any(max(abs(p - q) for p, q in zip(g, y)) <= 1.001e-3 for y in halted) else "another goal"
        if opens(n, a) and arg(a, "hand", 0) == hand:
            return "opens it where it is"
    return "something else" if acts else "only asks" if asked else "nothing"


# ------------------------------------------------------------------------------------------------ a run
def ruled(row) -> bool:
    """Was this answer given under the rule that ends a block after a missed move?"""
    for m in row.get("messages") or []:
        if m.get("role") in ("system", "user"):
            t = m["content"] if isinstance(m["content"], str) else "\n".join(x.get("text") or "" for x in m["content"])
            if RULE.search(re.sub(r"\s+", " ", t)):
                return True
    return False


def words(row) -> str:
    m = next((x["content"] for x in reversed(row.get("messages") or []) if x.get("role") == "user"), "")
    return m if isinstance(m, str) else "\n".join(x.get("text") or "" for x in m if x.get("type") == "text")


def answers(run, last=None, cache=None, most_s=None, left=None) -> list:
    """Every answer of a counted hand verb: {policy, round, try, kind, cls, got}.  cache: a file that keeps what was read of the samples (a file of samples is read again only when it has grown).
    most_s: after so many seconds no new file is read, the next call goes on from the cache; left: a list that takes the names of those not read."""
    from rua.rl_lab import bodybook as BB, reward as R
    run, out, old, new, t0 = Path(run), [], {}, {}, time.time()
    if cache:
        try:
            d = json.loads(Path(cache).read_text())
            old = d["files"] if d.get("version") == VERSION else {}
            if old:
                APART.update(d.get("apart") or {})
        except (OSError, ValueError, KeyError):
            old = {}
    plan = json.loads((run / "fleet.json").read_text())
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") for s, v in (plan.get("slots") or {}).items() if isinstance(v, dict)}
    for d in sorted((run / "drivers").glob("*")):
        task, verbs = of.get(d.name) or (plan.get("driver") or {}).get("task"), {}
        for r in R.read_jsonl(d / "verbs.jsonl"):
            if r.get("round") is None or not r.get("verb_class") or r["verb_class"] in ("base", "press") or r.get("kind") == "episode":
                continue
            v = R.verb_of(r)
            if v["asked"] and v["w"] > 0 and not v["infra"] and v["turns"]:
                verbs[(r.get("ep"), r.get("k"))] = (BB.book(task, r.get("body")), v["cls"], str(r.get("instruction") if v["cls"] == "door" else r.get("instrument") or r.get("item")), v["start"], int(r["round"]), str(r.get("instruction") or ""), bool(v["ok"]))
        for f in sorted(d.glob("samples_r*.jsonl")):
            name, size = f"{d.name}/{f.name}", f.stat().st_size
            if last and (m := re.search(r"_r(\d+)", f.name)) and verbs and int(m[1]) <= max(v[4] for v in verbs.values()) - last - 1:
                continue
            if (old.get(name) or [None])[0] == size:
                got = old[name][1]
            elif most_s is not None and time.time() - t0 > most_s:
                if left is not None:
                    left.append(name)
                if name not in old:
                    continue
                size, got = old[name]                                    # what was read of it before
            else:
                got = []
                for x in R.read_jsonl(f):
                    m = x.get("meta") or {}
                    if m.get("verb_class") in (None, "press", "base") or not m.get("policy") or m.get("cut"):
                        continue
                    h = habits(m["verb_class"], words(x), x.get("reply"), m.get("item"))
                    if h:
                        got.append([m.get("ep"), m.get("k"), m["policy"], {k: int(v) if isinstance(v, bool) else v for k, v in h.items()}, int(ruled(x))])
            new[name] = [size, got]
            for ep, k, policy, h, rule in got:
                v = verbs.get((ep, k))
                if v:
                    if "hinge" in h and not v[5].rstrip(".").endswith(" rad"):      # a sash or a drawer has no hinge
                        h = {a: b for a, b in h.items() if a != "hinge"}
                    if "@" in str(v[0]):                                            # another body: _apart() knows the G1-D's hand only
                        h = {a: b for a, b in h.items() if a != "level"}
                    out.append({"policy": policy, "round": v[4], "try": (d.name, ep, k), "kind": v[:4], "cls": v[1], "got": h, "rule": rule, "ok": v[6]})
    if cache:
        tmp = Path(f"{cache}.part")
        tmp.write_text(json.dumps({"version": VERSION, "files": new, "apart": APART}, separators=(",", ":")))
        tmp.replace(cache)
    if last and out:
        k = max(x["round"] for x in out)
        out = [x for x in out if x["round"] > k - last]
    return out


def thing(kind) -> str:
    """The thing or the door a kind of verb is about, opened or shut alike."""
    return re.sub(r"^(Open|Close) the | to -?[\d.]+ (rad|m)\.?$", "", kind[2])


def beside(a, b, what, split=True) -> dict | None:
    """b's behaviour `what` minus a's, on the kinds of verb both had: {a, b, diff, err, z, n: occasions of each in all, used: of them compared}.  None: too few."""
    raw, by = [[], []], defaultdict(lambda: [defaultdict(list), defaultdict(list)])
    for side, xs in enumerate((a, b)):
        for x in xs:
            if what in x["got"]:
                raw[side].append(x["got"][what])
                by[x["kind"]][side][x["try"]].append(x["got"][what])
    if min(map(len, raw)) < FEW:
        return None
    W = D = V = 0.0
    used, pa, pb, part = [0, 0], 0.0, 0.0, defaultdict(float)
    for kind, sides in by.items():
        n = [sum(map(len, s.values())) for s in sides]
        if not all(n):
            continue
        tries = len(sides[0]) + len(sides[1])
        if tries < 2:
            continue
        w, mean = n[0] * n[1] / (n[0] + n[1]), [sum(map(sum, s.values())) / m for s, m in zip(sides, n)]
        both = (mean[0] * n[0] + mean[1] * n[1]) / sum(n)
        part[thing(kind)] += w * (mean[1] - mean[0])
        W, D, pa, pb = W + w, D + w * (mean[1] - mean[0]), pa + w * mean[0], pb + w * mean[1]
        V += w * w * tries / (tries - 1) * sum((sum(y - both for y in t) / m) ** 2 for s, m in zip(sides, n) for t in s.values())
        used = [used[0] + n[0], used[1] + n[1]]
    if not W or min(used) < FEW:
        return None
    err = max(math.sqrt(V) / W, 0.0 if what == "actions" else 0.5 / min(used))      # where nobody ever differs the error is not nought: half a case of the smaller side
    out = {"a": pa / W, "b": pb / W, "diff": D / W, "err": err, "z": D / W / err if err else 0.0, "n": [len(r) for r in raw], "used": used}
    if split and part and D:                                               # does one thing carry it?
        top = max(part, key=lambda k: part[k] * D)
        rest = beside([x for x in a if thing(x["kind"]) != top], [x for x in b if thing(x["kind"]) != top], what, False)
        out["most"] = {"thing": top, "share": round(part[top] / D, 2), "without": rest and {k: rest[k] for k in ("a", "b", "err", "z")}}
    return out


def holm(zs, level=0.0455) -> set:
    """The names whose |z| stands after Holm's step-down correction for so many looks (two errors, 4.55 %, in all)."""
    p, out = sorted((math.erfc(abs(z) / math.sqrt(2)), k) for k, z in zs.items()), set()
    for i, (q, k) in enumerate(p):
        if q > level / (len(p) - i):
            break
        out.add(k)
    return out


def start_of(xs) -> str | None:
    return min((x["policy"] for x in xs), default=None)


def table(run, last=None, cache=None, newest=3, most_s=None) -> dict:
    """The start policy, every later one, the newest three together, each beside the start policy's tries of the rounds it played in itself, and the start policy late beside itself early (drift)."""
    left = []
    xs = answers(run, last, cache, most_s, left)
    under = [x for x in xs if x["rule"]]                                    # tries under another rule than the most: apart, on neither side
    few = 1 if len(under) * 2 < len(xs) else 0
    apart, xs = [x for x in xs if x["rule"] == few], [x for x in xs if x["rule"] != few]
    s = start_of(xs)
    a = [x for x in xs if x["policy"] == s]
    later = sorted({x["policy"] for x in xs} - {s})
    fresh = later[-newest:]
    k = min((x["round"] for x in xs if x["policy"] != s), default=None)
    sets = {**{p: [x for x in xs if x["policy"] == p] for p in later}, "newest": [x for x in xs if x["policy"] in fresh]}
    out = {"run": str(run), "start": s, "newest": fresh, "versions": later, "tries": {p: len({x["try"] for x in v}) for p, v in {s: a, **sets}.items()} if s else {}, "raw": {}, "against": {}, "moved": {}, "drift": {}, "control": {}, "not_read": len(left),
           "apart": len({x["try"] for x in apart}), "rule": kept(under)}
    for p, v in {s: a, **sets}.items():
        out["raw"][p] = {h: [sum(ys), len(ys)] for h in SAY if (ys := [x["got"][h] for x in v if h in x["got"]])}
    for p, v in sets.items():
        rounds = {x["round"] for x in v}
        same = [x for x in a if x["round"] in rounds]
        out["control"][p] = len({x["try"] for x in same})
        got = {h: r for h in SAY if (r := beside(same, v, h))}
        out["against"][p], out["moved"][p] = got, sorted(holm({h: r["z"] for h, r in got.items()}))
    if k is not None:
        out["drift"] = {h: r for h in SAY if (r := beside([x for x in a if x["round"] <= k], [x for x in a if x["round"] > k], h))}
    return out


def kept(xs) -> dict:
    """Under the rule: how often a hand was not opened after a missed carry, and what the policy did next."""
    had, how = [x for x in xs if "after_kept" in x["got"]], defaultdict(int)
    for x in had:
        how[x["got"]["after_kept"]] += 1
    ts = {x["try"]: x["ok"] for x in had}
    return {"answers": len(xs), "tries": len({x["try"] for x in xs}), "places": len({x["try"] for x in xs if x["cls"] == "place"}), "kept": len(had), "kept_tries": len(ts), "kept_done": sum(ts.values()), "next": dict(sorted(how.items(), key=lambda t: -t[1]))}


def pc(h, v) -> str:
    return f"{v:.2f}" if h == "actions" else f"{100 * v:.0f}"


def line(t) -> str:
    """One line for the log: the newest three versions beside the start policy."""
    if not t["start"] or not t["newest"]:
        return "habits: no second policy version yet"
    got, moved = t["against"]["newest"], t["moved"]["newest"]
    most = lambda h: got[h].get("most") or {"share": 0.0}      # noqa: E731

    def one(h):
        w, r = most(h).get("without"), got[h]                                  # the largest single thing stands beside what moved, and the number without it
        return f"{SAY[h]} {pc(h, r['a'])} -> {pc(h, r['b'])} +- {pc(h, r['err'])}" + (
            f" ({100 * most(h)['share']:.0f} % by {most(h)['thing']}, " + (f"without it {pc(h, w['a'])} -> {pc(h, w['b'])} +- {pc(h, w['err'])})" if w else "nothing to hold beside without it)") if h in moved and most(h)["share"] > 0 else "")

    dead = [h for h, r in got.items() if h != "actions" and r["a"] >= 0.10 and r["b"] < 0.02]
    still = sorted((h for h in got if h not in moved), key=lambda h: -abs(got[h]["z"]))
    none = [h for h in SAY if h not in got]
    return (f"habits, {str(t['not_read']) + ' files still to be read, ' if t.get('not_read') else ''}{t['newest'][0]}..{t['newest'][-1]} ({t['tries']['newest']} tries) beside the start policy {t['start']} in the same rounds ({t['control']['newest']}), % on the same kinds of verbs: MOVED "
            + ("; ".join(one(h) for h in sorted(moved, key=lambda h: -abs(got[h]["z"]))) or "none") + " | not sure: " + ("; ".join(one(h) for h in still) or "none")
            + (f" | DIED OUT: {', '.join(SAY[h] for h in dead)}" if dead else "") + (f" | too few to say: {', '.join(SAY[h] for h in none)}" if none else "")
            + (f" | under another rule and apart: {t['apart']} tries, hand not opened {t['rule']['kept']} times in {t['rule']['kept_tries']}, {t['rule']['kept_done']} of these done" if t["apart"] else ""))


def said(run, cache=None, most_s=150.0) -> str:
    """line() for progress.py and the loop: never an exception, never longer than about most_s (a run that turns it on late reads its rounds in several goes)."""
    try:
        return line(table(run, cache=cache, most_s=most_s if cache else None))
    except Exception as exc:  # noqa: BLE001 - a report only: nothing hangs on it
        return f"habits: not read, {type(exc).__name__}: {exc}"[:300]


def report(t) -> list:
    ps = [t["start"], *t["versions"]]
    out = [f"start policy {t['start']}; tries: " + ", ".join(f"{p} {n}" for p, n in t["tries"].items()), f"{'raw share % (occasions)':28s}" + "".join(f"{p[-7:]:>14s}" for p in ps)]
    for h in SAY:
        out.append(f"{SAY[h]:28s}" + "".join(f"{pc(h, r[0] / r[1]) + ' (' + str(r[1]) + ')' if (r := t['raw'].get(p, {}).get(h)) else '-':>14s}" for p in ps))
    for p in (*t["versions"], "newest"):
        out.append(f"-- {p}{' = ' + ', '.join(t['newest']) if p == 'newest' else ''} ({t['tries'][p]} tries) beside the start policy's {t['control'][p]} of the same rounds, same kinds of verbs (* moved, corrected for the looks)")
        out += [f"   {SAY[h]:28s} {pc(h, r['a']):>6s} -> {pc(h, r['b']):>6s}  {'+' if r['diff'] >= 0 else '-'}{pc(h, abs(r['diff'])):s} +- {pc(h, r['err'])}  z {r['z']:+.1f}  occasions {r['used'][0]}/{r['used'][1]} of {r['n'][0]}/{r['n'][1]}{'  *' if h in t['moved'][p] else ''}" + (f"  most by {r['most']['thing']} ({r['most']['share']:.0%})" + (f", without it {pc(h, w['a'])} -> {pc(h, w['b'])} +- {pc(h, w['err'])}" if (w := r["most"]["without"]) else "") if r.get("most") else "")
                for h, r in t["against"][p].items()]
    out.append("-- drift: the start policy in the later rounds beside itself in the first ones (not training: why only the same rounds are held side by side)")
    out += [f"   {SAY[h]:28s} {pc(h, r['a']):>6s} -> {pc(h, r['b']):>6s}  +- {pc(h, r['err'])}  z {r['z']:+.1f}  occasions {r['used'][0]}/{r['used'][1]}" for h, r in t["drift"].items()]
    if (k := t["rule"])["answers"]:
        out.append(f"-- where a block ends by itself after a missed move: {k['tries']} tries ({k['places']} places){', kept apart from all above' if t['apart'] else ''}; a hand that held its thing was not opened {k['kept']} times in {k['kept_tries']} tries, {k['kept_done']} of these done; the next answer: "
                   + (", ".join(f"{h} {n}" for h, n in k["next"].items()) or "-"))
    return out + [line(t)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("show",))
    ap.add_argument("run")
    ap.add_argument("--last", type=int, help="only the last so many rounds")
    ap.add_argument("--cache", help="keep what was read here (default: nothing is kept)")
    ap.add_argument("--json", help="write the table here")
    a = ap.parse_args(argv)
    t = table(a.run, a.last, a.cache)
    if a.json:
        tmp = Path(a.json).with_suffix(".part")
        tmp.write_text(json.dumps(t, indent=1))
        tmp.replace(a.json)
    print("\n".join(report(t)))


if __name__ == "__main__":
    main()
