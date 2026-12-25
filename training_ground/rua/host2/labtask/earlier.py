"""A training try that is told how an EARLIER try of the same step, from the same start, began, and what the robot answered (training only: off unless GATE_DIR/gate.json says "earlier").

Why: what is never tried cannot be rewarded.  Of run3's and run4's first replies to a pick none sets the hand's opening before it moves (0 of 1,100), though the hand, as wide open as it comes, stops short
in half of them (run4: 72 of 139 "goal_inside") and the 80 tries of run2 that did set it first were done .17 +- .06 more often than the others of the same verb.  A higher sampling temperature changes digits
of a pick's numbers (a wrong digit in 37 of 100 replies at 1.0, 49 to 58 at 1.4) and leaves a place's one act as it is (4 of 100 -> 9); the robot's own answer to the first act says what was in the way.

What is told, and nothing else: the earlier try's first block, word for word, and the robot's own lines on its calls (the text every model reads after its first block).  Not whether that try was done, not
the judge's word, not the signal, no advice, no word that this try should begin differently (12-23 20:58: that would be an instruction of ours).  OVER (ANEW) is the one sentence after it, a fact: without
it run4's policy took that try's end for the present state in 8 of 25 first answers (looked for the thing on the floor, called done()), with it in 0 of 29.  Only a try whose first move did not get there is told: refused, or stopped SHORT_MM or more from its goal.
When it counts as the same start: same verb (task, k, instruction), both begun "far", the same words in the facts and the state, every number in the facts within TOL (5 mm; 5 of any other unit) and the
robot's own (hands, column, lean) within BODY times that.  The section says the largest differences as they are.
"tol" in the gate, above TOL: for a room varied between the tries (HOST2_VARY: the robot stands up to 40 mm, things up to 25 mm elsewhere, so no two starts are within 5 mm and the facts' words change with
them).  Then a start counts when the thing's own point (AT: where a place wants it, the middle of a grip, a wheel or a thing) lies within tol of today's and the hands have the same shapes and hold the same;
the section says both points.
Who: a share of the tries by lot (simulator, episode, verb, round), GATE: "earlier": {"share": x | {class: x}}; never a try of the frozen policy, never an exam (its gate has no "earlier").
The row's "start" is then "again" (progress, curriculum and the lead over the frozen policy count "far" only; the value has a level of its own for it, reward.turn_record), and "earlier" says which try was told.
Where: GATE_DIR/earlier/<verb>/<simulator>.json, each simulator's last such try of each verb, written by its driver when the verb ends; of the last AGES rounds only."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

AGES = 3                   # rounds back
TOL = 5.0                  # mm, or units of anything not in metres (deg, mm, mL, robot calls)
BODY = 3.0
SHORT_MM = 10.0
BLOCK_CHARS, ANSWER_CHARS = 1200, 1500
START = "again"
NOW = "how things stand now is what the facts above say, and none of the above has been done in this try yet."
OVER = "That try is over and everything was put back to where it stood before it: " + NOW
ANEW = "That try is over and the room was set up anew: " + NOW          # the start is only nearly the same (a varied room)
AT = re.compile(r"(belongs at|centred at|middle (?:is )?at|centre of its base is at) (\[[^\]]+\])")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
CALL = re.compile(r"^\d+\. (\w+)\(.*?\): (reached|stopped|refused|contact|no_contact|done)\b(.*)$", re.M)


def share_of(gate, cls) -> float:
    x = (gate.get("earlier") or {}).get("share") or 0.0
    return float((x.get(cls) or 0.0) if isinstance(x, dict) else x)


def start_texts(start) -> list:
    """What two starts are compared by, as the first message says it: the facts; the robot's own state."""
    from rua.host2 import step_session as SS
    return [start.get("facts") or "", SS.state_line(start.get("state") or {})]


def split(text) -> list:
    """[the words, the numbers]"""
    return [hashlib.sha256(NUM.sub("#", text).encode()).hexdigest()[:16], [float(x) for x in NUM.findall(text)]]


def apart(a, b):
    """The largest difference between the numbers of two texts of the same words: millimetres for what is given in metres (below 5), else the number's own unit; None: other words."""
    if a[0] != b[0] or len(a[1]) != len(b[1]):
        return None
    return max((abs(x - y) * (1.0 if max(abs(x), abs(y)) >= 5.0 else 1000.0) for x, y in zip(a[1], b[1])), default=0.0)


def alike(a, b, tol=TOL):
    """(facts apart, body apart) when the two starts count as one, else None.  a, b: [split(facts), split(state)]"""
    f, s = apart(a[0], b[0]), apart(a[1], b[1])
    return (f, s) if f is not None and s is not None and f <= tol + 1e-6 and s <= BODY * tol + 1e-6 else None


def answer(feedback) -> str:
    """The robot's own lines on the calls of a block, out of the text the model reads after it; whole lines."""
    i = feedback.find("[robot calls]")
    if i < 0:
        return ""
    s = re.split(r"\n\[(?:state|target|not run)", feedback[i:].split("\n", 1)[1] if "\n" in feedback[i:] else "", maxsplit=1)[0].strip()
    out = ""
    for line in s.split("\n"):
        if out and len(out) + len(line) > ANSWER_CHARS:
            break
        out += ("\n" if out else "") + line[:ANSWER_CHARS]
    return out


def ran_into(lines) -> bool:
    """The block's first move did not get there."""
    for m in CALL.finditer(lines):
        if m[1] != "move":
            continue
        if m[2] == "refused":
            return True
        d = re.search(r"(\d+(?:\.\d+)?) mm from the goal", m[3])
        return m[2] == "stopped" and bool(d) and float(d[1]) >= SHORT_MM
    return False


def point(facts):
    """The thing's own point in the facts, as they write it ("[0.655, 0.117, 1.0]"): where a place wants it, else the first middle named; None: none."""
    m = AT.findall(facts or "")
    return next((x for how, x in m if how == "belongs at"), m[0][1] if m else None)


def hands(start) -> str:
    return "; ".join(f"{h} {v.get('shape')} {v.get('opening_m') and round(v['opening_m'], 2)} {v.get('holding')}" for h, v in sorted(((start.get("state") or {}).get("hands") or {}).items()) if isinstance(v, dict))


def nearly(a, b, tol):
    """a, b: {"at": point(), "hands": hands()} -> mm between the points when the starts count as nearly one, else None"""
    if not a.get("at") or not b.get("at") or a["hands"] != b["hands"]:
        return None
    p, q = ([float(x) for x in NUM.findall(e["at"])] for e in (a, b))
    d = 1000.0 * sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5
    return d if len(p) == len(q) and d <= tol + 1e-6 else None


def section(entry, d, now=None) -> str:
    """d: (facts apart, body apart), alike()'s; or, of nearly the same start, the mm between the two points (nearly()'s), now: today's point"""
    near = lambda x: f"{max(1, round(x + 0.499))}"
    how = (f"from this start (the places in the facts within {near(d[0])} mm, the robot's own within {near(d[1])} mm)" if isinstance(d, tuple) else
           f"from nearly this start: the point the facts name first for it was {entry['at']} then, it is {now} now")
    return (f"== AN EARLIER TRY OF THIS STEP ==\nThis step was begun before {how}. That try began with this block:\n"
            f"```python\n{entry['block']}\n```\nThe robot answered:\n{entry['answer']}\n{OVER if isinstance(d, tuple) else ANEW}")


class Teller:
    """What the driver asks for one task: before(..) at the start of a try, after(..) at its end.  gate: gate.py's Gate."""

    def __init__(self, gate, task):
        self.gate, self.task = gate, f"{task}@{gate.body}" if gate.body else str(task)
        self.dir, self.name = gate.file.parent / "earlier", gate.out.name

    def of(self, spec) -> Path:
        return self.dir / hashlib.sha256(f"{self.task}|{spec.get('k')}|{spec.get('instruction')}".encode()).hexdigest()[:20]

    def before(self, spec, start):
        """{"text": the section, "by": which try it tells of} when this try is to be told of one, else None.  Asked after gate.marks (which draws the frozen policy's tries)."""
        g, rnd = self.gate.gate(), self.gate.p.get("round")
        share = share_of(g, spec.get("verb_class"))
        if share <= 0.0 or rnd is None or (start.get("start") or "far") != "far" or (self.gate.drawn and self.gate.drawn[2]):
            return None
        if lot(self.name, self.gate.p.get("ep"), spec.get("k"), rnd) >= share:
            return None
        tol = float((g.get("earlier") or {}).get("tol") or TOL)
        e, d = self.find(spec, start, rnd, tol)
        return {"text": section(e, d, point(start.get("facts"))), "by": e["by"]} if e else None

    def after(self, spec, start, items, told=None) -> bool:
        """The try's first block and the answer to it are kept when its first move did not get there.  Not of a try that was told of another one: what is told is what the policy does by itself."""
        if told or not self.gate.gate().get("earlier"):
            return False
        try:
            return self.keep(spec, start, items, self.gate.p.get("round"))
        except (OSError, TypeError, ValueError) as exc:              # a try's record never ends a driver
            self.gate.log(f"  (earlier: not kept, {type(exc).__name__}: {exc})"[:200])
            return False

    def keep(self, spec, start, items, rnd) -> bool:
        from rua.host2 import sandbox as SB
        reply = next((x["text"] for x in items if x.get("kind") == "reply" and x.get("turn") == 1), None)
        back = next((x["text"] for x in items if x.get("kind") == "result" and x.get("turn") == 1), None)
        if not reply or not back or rnd is None or (start.get("start") or "far") != "far":
            return False
        try:
            block = SB.extract_code(reply).strip()
        except ValueError:
            return False
        lines = answer(back)
        if not block or len(block) > BLOCK_CHARS or not ran_into(lines):
            return False
        d = self.of(spec)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{self.name}.part"
        tmp.write_text(json.dumps({"round": rnd, "by": f"{self.name}|{start.get('step_task')}", "start": [split(t) for t in start_texts(start)], "at": point(start.get("facts")), "hands": hands(start), "block": block, "answer": lines}))
        os.replace(tmp, d / f"{self.name}.json")
        return True

    def find(self, spec, start, rnd, tol=TOL):
        """(the newest such try from this same start, how far apart the two starts are), or (None, None)."""
        try:
            files = [f for f in self.of(spec).iterdir() if f.suffix == ".json"]
        except OSError:
            return None, None
        here, best = [split(t) for t in start_texts(start)], (None, None)
        loose = {"at": point(start.get("facts")), "hands": hands(start)}
        for f in files:
            try:
                e = json.loads(f.read_text())
                if not 0 <= int(rnd) - int(e["round"]) <= AGES:
                    continue
                d = alike(here, e["start"], min(tol, TOL))
                d = nearly(e, loose, tol) if d is None and tol > TOL else d
                if d is not None and (best[0] is None or (e["round"], e["by"]) > (best[0]["round"], best[0]["by"])):
                    best = (e, d)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
        return best


def lot(name, ep, k, rnd) -> float:
    return int(hashlib.sha256(f"{name}|{ep}|{k}|{rnd}|earlier".encode()).hexdigest()[:8], 16) / 16 ** 8
