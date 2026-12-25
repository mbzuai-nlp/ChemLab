"""waypay.py - what a WAY of the hand earned in one thing, added to the credit of the answers that go that way.  Key "way_pay" / --way-pay M; None = not there.

Why: in run4 a way's share in a thing (the 20 mL vial's uncap with the hand turned) moved .9 with its share in the whole kind and by its own pay in that thing next to nothing (1 % of the
change), although the rounds before foretell that pay: 57,110 answers of rounds 10 to 61, the thing's own part of the forecast against the credit that came: slope +.73 +- .08, done +.24 +- .04.
A single credit is 9 parts chance to 1 part way; the mean over the last rounds is mostly way.

What: a way = six words read from the first move of the answer's code: hand | fingers' turn and tilt | palm | height against the step's usual | order of the calls | shape of the hand.  The code runs against
stand-ins that always work (nothing moves).  From the ROUNDS rounds before this one, credits as they were without this addition, less the mean of the same step and turn, a ridge fit over the six words:
once for the whole kind (uncap, hand empty) and once, on what that leaves, for each thing.  Only the thing's part is used, centred on what the answers of the newest CENTRE rounds and of this one did there (so it ends when the way is the usual one).
    credit = as before + M x that part (never more than CUT either way), then the cut at 3 as before.
Nothing is told to the model, no answer is copied, no text or value changes; a way nobody took has no number and gets nothing.  A thing needs TRIES tries in those rounds.

Files: OUT/ways.jsonl, one line a row (its way and its credit without the addition); for a round scored without the key it is made from its samples.jsonl once (3 s a round).
    python -m rua.rl_lab.waypay show RUN K [--m M]    what round K would have got: rows, sizes, the largest ways.  Writes nothing.
    python -m rua.rl_lab.waypay gather RUN NEW_RUN [--last K]    before a run that goes on from another: without it the first rounds know nothing yet.  RUN is only read."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROUNDS, CENTRE, TRIES, KIND_ROWS = 25, 3, 8, 100
RIDGE = 40.0                                                       # so many tries of a way count as much as "no difference"
CUT = 1.0
WORDS = ("hand", "turn", "palm", "height", "order", "shape")
STATE = re.compile(r"\[state[^\]]*\] (left|right) hand \[([^\]]+)\], (.*?)\(ypr \[([^\]]+)\]\)(?:, shape (\w+))?[^\n]*")


def text_of(row) -> str:
    c = next((m.get("content") for m in reversed(row.get("messages") or []) if m.get("role") == "user"), "") or ""
    return c if isinstance(c, str) else "\n".join(x.get("text") or "" for x in c if isinstance(x, dict))


def hands_of(text) -> dict:
    """The two hands as the newest [state] lines of the text give them."""
    out = {}
    for m in STATE.finditer(text):
        h = re.search(r"holding (\S+)", m.group(0))
        out[m.group(1)] = {"xyz": [float(x) for x in m.group(2).split(",")], "ypr": [float(x) for x in m.group(4).split(",")], "shape": m.group(5),
                           "holding": h.group(1).rstrip(",;") if h and h.group(1).rstrip(",;") != "nothing" else None}
    return out


class _Out(dict):
    def __missing__(self, _k):
        return None


def calls_of(reply, hands) -> list:
    """The robot calls of an answer's code, run against stand-ins that always work: [{"c", "hand", ..}], a move with its goal and orientation."""
    from rua.host2 import hand_words as HW, sandbox as SB
    H = {h: dict(v, q=HW.quat(HW.rot_ypr(*v["ypr"]))) for h, v in hands.items()}
    calls = []

    def ok(**k):
        return _Out(status="reached", reason=None, message="", **k)

    def state(*_a, **_k):
        return _Out({"hands": {h: _Out(xyz=list(v["xyz"]), ypr_deg=HW.angles(v["q"]), shape=v.get("shape"), opening_m=0.05, holding=v.get("holding")) for h, v in H.items()},
                     "base": _Out(station="x", u_m=0.0, v_m=0.06, yaw_deg=0.0), "posture": _Out(height_m=0.0, lean_deg=0.0, turn_deg=0.0)})

    def hand(hand, shape="open", value=None, **_k):
        shut = value is not None and value <= -0.9 or value is None and shape in ("power", "pinch", "tip", "nip")
        calls.append({"c": "hand", "hand": hand, "shape": str(shape), "opens": not shut and (shape == "open" or bool(value and value > 0))})
        H[hand]["shape"] = shape
        if not shut and calls[-1]["opens"]:
            H[hand]["holding"] = None
        return _Out(control="hand", status="stopped" if shut else "reached", reason="contact" if shut else None, measured_opening_m=0.02 if shut else 0.1,
                    fingers_stopped={"thumb": shut, "index": shut, "middle": shut}, holding="it" if shut else None, message="")

    def move(hand_, xyz=None, *a, **k):
        k = dict(zip(("fingers", "palm", "yaw_deg", "pitch_deg", "roll_deg", "quat_xyzw", "use", "speed_m_s", "push_n", "path"), a), **k)
        v = H[hand_]
        if k.get("shape") is not None or k.get("value") is not None:                    # (HOST2_MOVE_OPEN: hand() and then move())
            hand(hand_, k.get("shape") or v.get("shape") or "power", k.get("value") if k.get("value") is not None else None if k.get("shape") == "open" else 1.0)
        pose = {n: k[n] for n in ("fingers", "palm", "yaw_deg", "pitch_deg", "roll_deg", "quat_xyzw") if k.get(n) is not None}
        kept = HW.held_turn(pose, v["q"]) if v.get("holding") else None
        q = kept[0] if kept else HW.orientation(pose, v["q"])
        if xyz is not None:
            v["xyz"] = [float(c) for c in xyz]
        v["q"] = q or v["q"]
        calls.append({"c": "move", "hand": hand_, "xyz": list(v["xyz"]), "q": list(v["q"]), "kept": bool(v.get("holding") and (kept or not pose))})
        return ok(control="move")

    def move_named(hand=None, xyz=None, *a, **k):
        return move(hand, xyz, *a, **k)

    def move_both(left=None, right=None, **_k):
        for h, p in (("left", left), ("right", right)):
            if isinstance(p, dict):
                move(h, p.get("xyz"), **{a: b for a, b in p.items() if a != "xyz"})
        return ok(control="move_both")

    def other(name):
        def f(*a, **k):
            calls.append({"c": name, "hand": k.get("hand") or (a[0] if a and a[0] in ("left", "right") else None)})
            return ok(control=name, turned_deg=0.0, grips=1, arc_deg=[-60, 60], cap_count_deg=0, cap_needed_deg=1, touched={"link": "finger", "object": "panel", "at": [0, 0, 0]},
                      depth_m=0.001, peak_force_n=5.0, effect="")
        return f

    tab = {"move": move_named, "move_both": move_both, "hand": hand, "state": state, "locate": lambda name=None, *a, **k: _Out(name=name, seen=False, why="no camera sees it now"),
           "seen": lambda *a, **k: [], **{n: other(n) for n in ("turn", "press", "actuate", "circle", "fingers", "posture", "tuck", "base", "hold", "done")}}
    box = SB.Sandbox(tab, wall_s=2.0)
    box.ns["start_state"] = state()
    for n in ("power", "pinch", "tip", "nip", "point", "hook", "whole", "arm", "draw", "release", *HW.DIRS):
        box.ns.setdefault(n, n)
    try:
        box.run(SB.extract_code(reply))
    except ValueError:                                             # no code in it
        pass
    return calls


def thing_of(item) -> str:
    return re.sub(r"(_\d+)+$", "", str(item))


def way_of(row) -> dict | None:
    """The way of an answer: {"phase": "empty" | "full" (the moving hand), "z", the words but the height}; None = it moves no hand, or its text cannot be read."""
    from rua.host2 import hand_words as HW
    hands = hands_of(text_of(row))
    if not hands:
        return None
    calls = calls_of(row.get("reply") or "", hands)
    i = next((i for i, c in enumerate(calls) if c["c"] == "move"), None)
    if i is None:
        return None
    c, held = calls[i], (hands.get(calls[i]["hand"]) or {}).get("holding")
    if held and c["kept"]:                                         # it only carries on as the thing is held: no way chosen
        return None
    M = HW.rot(c["q"])
    fingers, up = [M[k][0] for k in range(3)], M[2][2]             # the hand's x axis; its palm looks along -z
    rise = math.degrees(math.asin(max(-1.0, min(1.0, fingers[2]))))
    out = math.degrees(math.atan2(fingers[1], fingers[0])) * (1 if c["hand"] == "left" else -1)
    turn = "" if abs(rise) > 70 else "straight " if abs(out) < 20 else "out " if out > 0 else "in "
    tilt = "up" if rise > 8 else "level" if rise > -8 else "a little down" if rise > -33 else "half down" if rise > -70 else "down"
    order = re.sub(r"(m)\1+", r"\1", "".join({"move": "m", "hand": "o" if k.get("opens") else "g", "turn": "t", "press": "p", "actuate": "a"}.get(k["c"], "") for k in calls))
    return {"phase": "full" if held else "empty", "z": round(c["xyz"][2], 4), "hand": c["hand"], "turn": turn + tilt, "palm": "down" if up > .6 else "up" if up < -.6 else "side",
            "order": "stops after the move" if order in ("m", "om") else "opens first" if order.startswith("o") else "goes on after" if len(order) > 2 else "one go",
            "shape": next((k["shape"] for k in calls[i:] if k["c"] == "hand"), "none")}


def line_of(row, credit) -> dict | None:
    """What is kept of a row: its way, where it stood, its credit without the addition."""
    m, w = row.get("meta") or {}, way_of(row)
    if w is None:
        return None
    t = int(m.get("turn") or 1)
    return dict(w, cls=m.get("verb_class"), thing=thing_of(m.get("item")), step=f"{str(m.get('step_task')).split('/')[0]}|{m.get('key')}|{(t > 1) + (t > 6)}", ep=m.get("ep"), k=m.get("k"), t=t, credit=round(float(credit), 5))


def lines_of(rnd) -> list:
    """The kept lines of a round that is over; made from its samples.jsonl when it was scored without the key."""
    rnd = Path(rnd)
    f = rnd / "ways.jsonl"
    try:
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError):
        pass
    out = []
    try:
        with open(rnd / "samples.jsonl", encoding="utf-8") as r:
            for x in r:
                x = json.loads(x)
                w = line_of(x, x["adv"] - ((x.get("meta") or {}).get("way_pay") or 0.0))
                if w:
                    out.append(w)
    except (OSError, ValueError, KeyError):
        return []
    return out


def keep(rnd, lines):
    f = Path(rnd) / "ways.jsonl"
    tmp = f.with_name(".ways.jsonl.part")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    tmp.replace(f)


def _fit(rows, y) -> dict:
    """{(word, value): pay} of a ridge fit; answers of one try count together as the root of their number."""
    names, tries = {}, Counter((r["ep"], r["round"], r["k"]) for r in rows)
    X = np.zeros((len(rows), len({(w, r[w]) for r in rows for w in WORDS})))
    for i, r in enumerate(rows):
        for w in WORDS:
            X[i, names.setdefault((w, r[w]), len(names))] = 1.0
    s = np.array([tries[r["ep"], r["round"], r["k"]] ** -.5 for r in rows])
    X -= np.average(X, axis=0, weights=s)
    b = np.linalg.solve((X * s[:, None]).T @ X + RIDGE * np.eye(X.shape[1]), (X * s[:, None]).T @ np.asarray(y))
    return {n: float(b[j]) for n, j in names.items()}


def _say(b, r) -> float:
    return sum(b.get((w, r[w]), 0.0) for w in WORDS)


class Ways:
    """The rounds before round k of a run: extras(lines of round k) -> what is added to their credits."""

    def __init__(self, rounds, m, cut=CUT):
        """rounds: [(round number, its lines)], oldest first."""
        self.m, self.cut, self.usual, self.kind, self.own, self.mean, self.given = float(m), float(cut), {}, {}, {}, {}, []
        rows = [dict(x, round=n) for n, ls in rounds for x in ls]
        z = defaultdict(list)
        for r in rows:
            z[r["step"].rsplit("|", 1)[0], r["phase"]].append(r["z"])
        self.usual = {s: float(np.median(v)) for s, v in z.items()}
        steps, kinds = defaultdict(list), defaultdict(list)
        for r in rows:
            r["height"] = self.height(r)
            steps[r["step"], r["phase"]].append(r["credit"])
        mean = {s: float(np.mean(v)) for s, v in steps.items()}
        for r in rows:
            r["y"] = r["credit"] - mean[r["step"], r["phase"]]
            kinds[r["cls"], r["phase"]].append(r)
        newest = sorted({n for n, _ in rounds})[-CENTRE:]
        for c, v in kinds.items():
            if len(v) < KIND_ROWS:
                continue
            self.kind[c] = b = _fit(v, [r["y"] for r in v])
            things = defaultdict(list)
            for r in v:
                things[r["thing"]].append(r)
            for th, u in things.items():
                if len({(r["ep"], r["round"], r["k"]) for r in u}) < TRIES:
                    continue
                o = self.own[(*c, th)] = _fit(u, [r["y"] - _say(b, r) for r in u])
                x = [_say(o, r) for r in u if r["round"] in newest]
                self.mean[(*c, th)] = (float(np.mean(x)), len(x)) if x else (0.0, 0)

    def height(self, r):
        d = r["z"] - self.usual.get((r["step"].rsplit("|", 1)[0], r["phase"]), r["z"])
        return "low" if d < -.015 else "high" if d > .015 else "usual"

    def extras(self, lines) -> list:
        """What is added to the credit of each line of this round (None -> 0).  Centred twice: on what the thing's answers of the newest rounds and of this one did (a way that has become the usual one
        gets nothing any more, and a thing with good ways gets no lift for every answer), then on the kind's mean over this round (the sum of a round's credits stays what it was)."""
        said, sums = {}, defaultdict(lambda: [0.0, 0])
        for i, r in enumerate(lines):
            c = r and (r["cls"], r["phase"], r["thing"])
            if c and c in self.own:
                said[i] = _say(self.own[c], dict(r, height=self.height(r)))
                sums[c][0] += said[i]
                sums[c][1] += 1
        out = [0.0] * len(lines)
        for i, x in said.items():
            c = (lines[i]["cls"], lines[i]["phase"], lines[i]["thing"])
            (a, n), (b, k) = self.mean[c], sums[c]
            out[i] = max(-self.cut, min(self.cut, self.m * (x - (a * n + b) / (n + k))))
        for kind in {r["cls"] for r in lines if r}:                     # (only answers that got something carry the kind's mean)
            ix = [i for i in said if lines[i]["cls"] == kind]
            for i in ix:
                self.given.append((out[i], (kind, lines[i]["phase"], lines[i]["thing"]), f"{lines[i]['hand']}, {lines[i]['turn']}, palm {lines[i]['palm']}"))
            m = sum(out[i] for i in ix) / max(1, len(ix))
            for i in ix:
                out[i] = round(out[i] - m, 5)
        return out

    def stats(self, rows=None) -> dict:
        x = np.array([g[0] for g in self.given] or [0.0])
        by = defaultdict(list)
        for g in self.given:
            by[" ".join(g[1]), g[2]].append(g[0])
        top = sorted(((round(float(np.sum(v)), 2), len(v), *k) for k, v in by.items()), key=lambda t: -abs(t[0]))[:5]
        return {"m": self.m, "rows": len(self.given), "of": rows, "spread": round(float(x.std()), 3), "cut": int((np.abs(x) >= self.cut).sum()), "things": len(self.own), "most": top}


OLD = "ways_before.jsonl"                                           # in the run's folder, optional: the last rounds of the run this one goes on from (gather); they age like its own


def before(run, k, m, cut=CUT) -> Ways:
    """The ways of the rounds k-ROUNDS .. k-1 of a run; a round scored without the key gets its file now."""
    k, rounds = int(k), []
    if k - ROUNDS < 1:
        old = defaultdict(list)
        try:
            for x in (Path(run) / OLD).read_text(encoding="utf-8").splitlines():
                x = json.loads(x)
                old[x.pop("round")].append(x)
        except (OSError, ValueError, KeyError):
            old = {}
        rounds = [(n, old[n]) for n in sorted(old) if k - ROUNDS <= n < 1]
    for n in range(max(1, k - ROUNDS), k):
        rnd = Path(run) / f"round_{n:04d}"
        if rnd.is_dir():
            ls = lines_of(rnd)
            if ls and not (rnd / "ways.jsonl").exists():
                try:
                    keep(rnd, ls)
                except OSError:
                    pass
            rounds.append((n, ls))
    return Ways(rounds, m, cut)


def gather(run, out, last=None) -> int:
    """The last ROUNDS scored rounds of RUN (up to round `last`) -> OUT, as the rounds 0, -1, -2 .. of the run that goes on from it.  RUN is only read."""
    nums = sorted(int(p.name[6:]) for p in Path(run).glob("round_[0-9][0-9][0-9][0-9]") if (p / "samples.jsonl").exists())
    nums = [n for n in nums if last is None or n <= last][-ROUNDS:]
    lines = [dict(x, round=n - nums[-1]) for n in nums for x in lines_of(Path(run) / f"round_{n:04d}")]
    tmp = Path(out).with_name(Path(out).name + ".part")
    tmp.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    tmp.replace(out)
    return len(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ways of the hand and what they earned (way_pay)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("show", help="what a round would have got; writes nothing")
    a.add_argument("run")
    a.add_argument("k", type=int)
    a.add_argument("--m", type=float, default=3.0)
    b = sub.add_parser("gather", help="before a run that goes on from another: the other's last rounds -> NEW_RUN/" + OLD)
    b.add_argument("run")
    b.add_argument("new_run")
    b.add_argument("--last", type=int, help="the round the policy was taken after (default: the newest scored one)")
    a = ap.parse_args(argv)
    if a.cmd == "gather":
        print(json.dumps({"lines": gather(a.run, Path(a.new_run) / OLD, a.last)}))
        return
    w = Ways([(n, lines_of(Path(a.run) / f"round_{n:04d}")) for n in range(max(1, a.k - ROUNDS), a.k)], a.m)
    ls = lines_of(Path(a.run) / f"round_{a.k:04d}")
    w.extras(ls)
    print(json.dumps(w.stats(len(ls)), indent=1))


if __name__ == "__main__":
    main()
