"""(found by an earlier check): HOST2_PASS_ANEW (default 0 = every start is played): a start whose own pass by the helper ended "not done" is not played.

A run that begins in the middle of a task has everything before its first step done by the helper in one pass (executor.flush_ahead -> /rua/labtask/assist).  The helper reads the finished state back and says
done, or not done and which thing stands wrong.  Until now nobody asked: the model was given the scene as it was.  Read by the DRIVER of a training (gate.py; never in an exam: a stretch of an exam is not moved):

  1  before the first step the model is asked for: a thing that still stands wrong AND that a step to come names -> the run is ended before any model call and begun anew at the same step.
     Played all the same, and written down as such: the helper has put the thing right in the meantime (one of its own steps moved it), or no step to come names it.
  2  the same, also when no step to come names the thing.

Three failed passes of one step (all simulators of the run together, by the same code and the same HOST2_ settings) and the step is given up as a start: who would begin there begins at the nearest step whose
pass does not have to set that thing: behind the next step that moves it, or at the step that moved it last (the pass then ends before it).  None: at the task's first command, which needs no pass.

A pass that BROKE (the host timed out or fell: flush_ahead's "infra") says nothing about the step: the run ends as every run the simulator broke ("infra_error": the wait, MAX_BROKEN, "the same
step broke it twice: the next one"), it is none of the three.

OUT/passes.jsonl  one row per pass that was not done {t, task, step, ep, why, things, made, ("played": why it was played all the same), ("infra": true: the host broke)}
In stats.json     episodes_ended, "end": "pass_not_done step 149 (1 of 3): nxgen_cartridge_1: stands at elsewhere .."  (the driver's episode row carries it; reward.py is as it was)
In RUN/loop.log   one line of each simulator that goes to another start
Pure but for its own rows; no simulator."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

SWITCH, LIMIT, FILE, END = "HOST2_PASS_ANEW", 3, "passes.jsonl", "pass_not_done"
SETS = {"item": ("Place",), "cap": ("Uncap", "Recap"), "door": ("Open", "Close"), "valve": ("Open", "Close"), "regulator": ("Set",), "body": ("Move",)}      # the first word of the steps that set such a thing
CLASSES = {"item": ("pick", "place"), "cap": ("uncap", "recap"), "door": ("door",), "valve": ("valve",), "regulator": ("regulator",), "body": ("base",)}


def level() -> int:
    v = (os.environ.get(SWITCH) or "0").strip()
    return int(v) if v in ("1", "2") else 0


def made() -> str:
    """The code and the settings a pass was made by: after a change of either the step gets its chance again."""
    try:
        code = (Path(__file__).resolve().parents[3] / "CODE_ID").read_text().strip()
    except OSError:
        code = "live"
    return code + ":" + hashlib.sha256("|".join(sorted(f"{k}={v}" for k, v in os.environ.items() if k.startswith("HOST2_"))).encode()).hexdigest()[:8]


def wrong(a) -> list:
    """The helper's answer (assist.verify) -> [[kind, name, why]] of what it left wrong; [] = done.  Something it does not name (the scene was not reached, no answer): kind "all"."""
    if not a or a.get("done"):
        return []
    ok = lambda r: not isinstance(r, dict) or r.get("ok") or r.get("text_only") or r.get("where") == "in the robot's hand"
    out = [[kind, n, str(r.get("why_not") or "")[:160]] for kind, part in (("item", "items"), ("cap", "caps"), ("door", "doors")) for n, r in (a.get(part) or {}).items() if not ok(r)]
    if a.get("body") and not a["body"].get("ok"):
        out.append(["body", str(a.get("station") or ""), str(a["body"].get("why_not") or "")[:160]])
    named = {n for _k, n, _w in out}
    for line in str(a.get("why_not") or "").split("; "):                                   # valves and regulators say it only in the sentence
        if (m := re.match(r"(\S+) (valve|regulator): ", line)) and m[1] not in named:
            out.append([m[2], m[1], line[:160]])
    return out or [["all", "", str(a.get("why_not") or "no answer")[:200]]]


def names(text) -> set:
    """The things and instruments a step's sentence names ("Place a at b:P1." -> a, b)."""
    return {w.strip(".,()").split(":")[0] for w in str(text).split()}


def unit(name) -> str:
    return str(name).split(":")[0]


def put_right(thing, verbs) -> bool:
    """A step after the pass has set this thing anew, and it was done (by the helper: the model has not been asked yet)."""
    kind, name, _why = thing
    for v in verbs:
        if v.get("because") == "start_command" or v.get("verb_class") not in CLASSES.get(kind, ()):
            continue
        if not ((v.get("verdict") or {}).get("success") or (v.get("assist") or {}).get("done")):
            continue
        if kind == "body" or (kind == "door" and v.get("instrument") == unit(name) and name in (f"{unit(name)}:door", f"{unit(name)}:{(v.get('gesture') or {}).get('joint')}")) \
                or (kind != "door" and v.get("item") == name):
            return True
    return False


def to_come(thing, verbs, n) -> bool:
    """Does a step from place n on name it?  verbs: the task's list [(command, sentence)]; no list: it may."""
    kind, name, _why = thing
    return kind in ("all", "body") or not verbs or any(unit(name) in names(t) for _c, t in verbs[max(0, int(n) - 1):])


def elsewhere(step, things, verbs, given_up=()) -> int:
    """The nearest start whose pass does not have to set these things as the failed one did -> its place in the list | 0 (the task's first command)."""
    sets = lambda th, t: (w := t.split() or [""])[0] in SETS.get(th[0], ()) and (th[0] == "body" or (w[1:2] == [th[1]] if th[0] == "item" else unit(th[1]) in names(t)))
    at = {n: str(t) for n, (_c, t) in enumerate(verbs or (), 1)}
    if not things or not at or any(th[0] == "all" for th in things):
        return 0
    after = [next((n for n in range(step, len(at) + 1) if sets(th, at[n])), None) for th in things]
    before = [next((n for n in range(min(step, len(at) + 1) - 1, 0, -1) if sets(th, at[n])), None) for th in things]
    out = []
    if None not in after and max(after) < len(at):
        out.append(max(after) + 1)
    if None not in before:
        n = min(before)
        th = things[before.index(n)]
        if th[0] == "item":                                # from the step that takes it up on: not in the middle of a carry
            n = next((m for m in range(n - 1, 0, -1) if at[m].split()[:3] == ["Pick", "up", f"{th[1]}."]), n)
        out.append(n)
    out = [n for n in out if n > 1 and n not in given_up]
    return min(out, key=lambda n: (abs(n - step), n)) if out else 0


class Passes:
    """One driver's view of the run's failed passes: its own rows in OUT/passes.jsonl, the others' beside it."""

    def __init__(self, task, out_dir, run_dir=None, log=print):
        self.task, self.out, self.run, self.log, self.made = task, Path(out_dir), Path(run_dir) if run_dir else None, log, made()
        self.seen = None                                   # the run (episode) whose pass was looked at

    def rows(self) -> list:
        out = []
        for f in sorted(self.out.parent.glob(f"*/{FILE}")):
            try:
                out += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            except (OSError, ValueError):
                continue
        return [r for r in out if r.get("task") == self.task and r.get("made") == self.made and not r.get("played") and not r.get("infra")]

    def judge(self, ex, ep, step=0):
        """Before the first step the model is asked for -> {step, why, nth} (this start is thrown away) | None (it is played)."""
        if self.seen == ep:
            return None
        self.seen = ep
        a = getattr(ex, "ahead_done", None)
        things = wrong(a)
        if not a or not things:
            return None
        done = [v for t in ex.trace for v in t["verbs"]]
        first = next((v.get("n") for v in done if v.get("because") != "start_command"), None) or ex.n_verb + 1
        verbs = getattr(getattr(ex, "places", None), "verbs", None)
        left = [th for th in things if not put_right(th, done)]
        need = [th for th in left if level() > 1 or to_come(th, verbs, ex.n_verb + 1)]
        why = str(a.get("why_not") or "no answer")[:300]
        row = {"t": round(time.time(), 1), "task": self.task, "step": int(step or first), "ep": ep, "why": why, "things": need or things, "made": self.made,
               **({"infra": True} if a.get("infra") else {}), **({} if need else {"played": "put right by the helper before the model was asked" if not left else "no step to come names it"})}
        with open(self.out / FILE, "a") as f:
            f.write(json.dumps(row) + "\n")
        if not need:
            self.log(f"the pass before step {row['step']} was not done ({why[:120]}); played: {row['played']}")
            return None
        if a.get("infra"):
            return {"step": row["step"], "why": why, "infra": True}
        return {"step": row["step"], "why": "; ".join(f"{n or k}: {w}" for k, n, w in need)[:200], "nth": sum(1 for r in self.rows() if r["step"] == row["step"])}

    def start(self, start, verbs) -> dict:
        """Where a run that would begin at ``start`` begins: there, or, after LIMIT failed passes of that step, somewhere else (one line in RUN/loop.log)."""
        step = int(start.get("start_verb") or 0)
        if step < 1:
            return start
        by = {}
        for r in self.rows():
            by.setdefault(int(r["step"]), []).append(r)
        up = {n for n, rs in by.items() if len(rs) >= LIMIT}
        if step not in up:
            return start
        last = max(by[step], key=lambda r: r["t"])
        n = elsewhere(step, last["things"], verbs() if callable(verbs) else verbs, up)
        self.say(f"{self.out.name}, {self.task}: step {step} is given up as a start after {len(by[step])} failed passes of the helper ({last['why'][:200]}); this simulator begins at "
                 + (f"step {n}" if n else "the task's first command"))
        return {"start_verb": n} if n else {"start_command": 0}

    def say(self, line):
        self.log(line)
        f = self.run / "loop.log" if self.run else None
        if f is not None and f.is_file():                  # the loop's own log, open for appending there too: one line in one write
            try:
                with open(f, "a") as h:
                    h.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {line}\n")
            except OSError as exc:
                self.log(f"loop.log not written: {exc}"[:200])


def end_of(thrown) -> str:
    """What the episode's row says, and with it stats.json (episodes_ended)."""
    return f"{END} step {thrown['step']} ({thrown['nth']} of {LIMIT}): {thrown['why']}"
