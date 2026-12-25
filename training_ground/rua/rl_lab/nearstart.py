"""The share of a training's tries that begin near the goal (12-22 "nearstart"; what a near start is: rua/host2/labtask/nearstart.py), and the rule that
takes it back as the policy learns.  Off unless a share is set (--near-share P of loop.py, "near_share" in RUN/control.json or in fleet.json's driver block).

    python -m rua.rl_lab.nearstart plan --run RUN --round K --share P [--stage held]      # writes round K into RUN/gate/near.json (loop.py does, before the round opens)
    python -m rua.rl_lab.nearstart show --run RUN                                         # the shares now, and what near and far tries came to, per class

RUN/gate/near.json: {"rounds": {"<k>": {class: {"held": a, "near2": b, "near1": c}}}, "state": {class: {held, near2, near1, since, done: {start: [rate, n]}}}, "said": [..]}.
Which verbs: drawn by the driver from (task, verb, round) - all simulators that do a verb in a round begin it the same way, or their tries could not be compared.

The stages, closest to the goal first: held (the first grip made: the cap gripped, over its thread, the tool over the source, a door's bar between the fingers), near2 (the open
hand round the thing), near1 (8 cm further back), far.  --near-stage says where the share begins: one stage for all ("held": the classes that have it, the others near2), or
by class ("uncap=held,recap=held,pick=near2"; classes not named: near2).  pour (the vessel over the receiver's mouth, nothing has flowed) and scrape (the spatula over the
source) have the stage held only and begin so only when they are named: "pour=held"; what is taken from them goes to far.
swirl (the vessel in the hand, up off its place), connect (a tube end in the fingertips, 80 mm before its port, on its line) and disconnect (the seated tube end in the fingertips, not drawn yet) have
all three stages, and only when they are named too: "connect=held".
A door that is to be opened has a second way back, only when it is named: "door=ajar70" (or ajar45, ajar20): the leaf stands so many degrees open when the verb begins, the hands as
always; the share then goes 70 -> 45 -> 20 -> far by the same rule.  What such a try is worth counts from that angle on (rua/host2/labtask/ajarstart.py).
A place has one stage, only when it is named: "place=aside": where the grip the thing came in fits nowhere at its place, the thing stands on a free spot, in no hand, when the verb begins
(rua/host2/labtask/asidestart.py); every other place begins as always and does not count for the rule: how often places are done from far says nothing about these.  Not more than half of them ("place=0.5"):
to set the thing down is learned from the others.
A share of its own beside all this: --mishap-share "pick=0.1,place=0.1" (mishap_share in control.json or the driver block; default none): so many of the class's tries begin where a mishap
left things that a person would put right (rua/host2/labtask/mishapstart.py): the thing lies on its side, stands off its place, the cap lies on its side, the tool lies about.  Drawn by itself, before
the stages; what cannot be made begins as it would have.  No rule moves it: the state is not nearer to the goal but farther from it, and it stays as likely as before however well the class is done.
Here the rule is kept for every door by itself (near.json: "door:fridge_4c"; "door" is the share of one not tried yet): closings and sashes, two of three done, are no such verbs and do not count.
The rule, per class of verbs, from the tries since its last change (at least MIN_N of a kind):
  a stage done >= 50 %         half of its share goes on to the next stage (near1's to far)
  far done >= 30 %             the class no longer needs it: half of every stage goes on to far
  far done < 10 %              all stages together never below 0.2 (the late stages would go untried again)
The share too may be said by class ("recap=1,pipette=0.8", in control.json also {"recap": 1}; classes not named: none).
Only some classes: --near-classes "uncap,recap,pipette" (near_classes in control.json or the driver block); the others always begin far.
Exams (evaluate.py) have their own gate folder without this file: they always begin far."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))
from rua.host2.labtask.gate import opened              # noqa: E402
from rua.rl_lab import bodybook as BB, reward as R     # noqa: E402

STAGES = ("held", "near2", "near1")                    # as rua/host2/labtask/nearstart.py STAGES
AJAR = ("ajar70", "ajar45", "ajar20")                  # doors only, only when named: as rua/host2/labtask/ajarstart.py STAGES
ASIDE = ("aside",)                                     # places only, only when named: as rua/host2/labtask/asidestart.py STAGES
HELD = ("uncap", "recap", "door", "pipette", "pour", "scrape", "swirl", "connect", "disconnect")           # the classes with a held start (rua/host2/labtask/heldstart.py)
CLASSES = ("pick", "uncap", "recap", "door", "valve", "press", "pipette", "pour", "scrape", "swirl", "connect", "disconnect", "place")      # the classes with near starts (rua/host2/labtask/nearstart.py)
NAMED = ("swirl", "connect", "disconnect")             # all three stages, but no near start at all unless they are named with one ("connect=held"): what is done goes on to near2, near1, far
ONLY_HELD = ("pour", "scrape")                         # these have no near2 / near1, and no near start at all unless they are named with their stage ("pour=held")
DONE, FAR_OK, FAR_WELL, FLOOR, MIN_N = 0.5, 0.1, 0.3, 0.2, 8
KEEP = 40                                              # rounds kept in the file


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def tries(run, since=0, doors=False, body="") -> dict:
    """{class: {start: [done 0 / 1, ..]}} of the verbs the model was asked for, from round `since` on; a try that was to begin near and could
    not (no free posture) began far.  doors: also {"door:<instrument>": ..} of the openings of hinged doors.
    body: another robot than the run's own (bodybook.py), whose rows alone count then; '' = the run's own."""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted((Path(run) / "drivers").glob("*/verbs.jsonl")):
        for row in R.read_jsonl(f):
            if row.get("round") is None or not row.get("verb_class") or row.get("kind") == "episode" or int(row["round"]) < since or (row.get("body") or "") != body:
                continue
            v = R.verb_of(row)
            if v["asked"] and v["w"] > 0 and not v["infra"] and v["turns"]:
                out[v["cls"]][v["start"]].append((int(row["round"]), v["counts"]))
                unit = opened(row.get("instruction")) if doors and v["cls"] == "door" else None
                if unit:
                    out[f"door:{unit}"][v["start"]].append((int(row["round"]), v["counts"]))
    return out


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def stage_of(stage, cls) -> str:
    """The stage a class begins at: 'held' | 'near2' | 'near1', from one word for all or "class=stage,..".  ValueError: no such stage."""
    said = str(stage or "near2")
    by = dict((x.strip().split("=", 1) + [""])[:2] for x in said.split(",") if x.strip()) if "=" in said else {c: said.strip() for c in CLASSES}
    for c, w in by.items():
        if (w in AJAR and c == "door" or w in ASIDE and c == "place") and "=" in said or c == "place" and "=" not in said:
            continue
        if w not in STAGES or c not in CLASSES or ("=" in said and (w == "held" and c not in HELD or w != "held" and c in ONLY_HELD or c == "place")):
            raise ValueError(f"near stage {c}={w}: a stage is one of {', '.join(STAGES)}; held only for {', '.join(HELD)}; door={' | '.join(AJAR)}; place={ASIDE[0]}")
    if cls == "place":
        return by.get(cls, "") if "=" in said else ""
    if cls in ONLY_HELD:
        return "held" if "=" in said and by.get(cls) == "held" else ""
    if cls in NAMED:
        return by.get(cls, "") if "=" in said else ""
    w = by.get(cls, "near2")
    return "near2" if w == "held" and cls not in HELD else w


def stages_of(stage, cls=None) -> tuple:
    """The stages a class goes back through that begins at `stage`, the closest to the goal first."""
    return ("held",) if cls in ONLY_HELD else AJAR if stage in AJAR else ASIDE if stage in ASIDE else STAGES


def stage_word(said) -> str:
    """The word of a command line, checked (argparse type): a stage nobody knows ends the start, it does not quietly begin everything far."""
    try:
        stage_of(said, CLASSES[0])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return said


def share_word(said):
    """0.8, "0.8", "recap=1,pour=1" or {"recap": 1} -> a number for every class, or {class: share}; ValueError: no such class, no share."""
    if isinstance(said, dict) or isinstance(said, str) and "=" in said:
        by = {c.strip(): float(x) for c, x in (said.items() if isinstance(said, dict) else (w.split("=", 1) for w in said.split(",") if w.strip()))}
        if [c for c in by if c not in CLASSES] or not all(0.0 <= x <= 1.0 for x in by.values()):
            raise ValueError(f"near share {said}: classes {', '.join(CLASSES)}, shares 0 to 1")
        return by
    return float(said)


MISHAPS = ("pick", "uncap", "place", "recap", "pipette", "scrape")       # = mishapstart.CLASSES (a test holds them together); said here because that file needs the simulator's libraries


def mishap_word(said) -> dict:
    """The share of tries that begin after a mishap, by class: {"pick": 0.1}, "pick=0.1,place=0.1", or one number for all classes that have such starts; ValueError: another class, no share."""
    HAVE = MISHAPS
    by = share_word(said or 0.0)
    by = by if isinstance(by, dict) else {c: by for c in HAVE}
    if [c for c in by if c not in HAVE] or not all(0.0 <= x <= 1.0 for x in by.values()):
        raise ValueError(f"mishap share {said}: classes {', '.join(HAVE)}, shares 0 to 1")
    return {c: x for c, x in by.items() if x > 0.0}


def step(state, seen, share, stage, k, stages=STAGES) -> tuple:
    """One class: (its new state, what changed in words or None).  state: {held, near2, near1, since} or None; seen: {start: [(round, done)]}; stages: those the class has."""
    said, names = None, stages_of(stage)
    if not state or state.get("share") != share or state.get("stage") != stage:            # first time, or the setting was changed
        s = {**{w: share if w == stage else 0.0 for w in names}, "since": k, "share": share, "stage": stage}
        return dict(s, done={}), f"{share:g} {stage} (set)"
    s = dict(state)
    d = {w: [x for r, x in seen.get(w, ()) if s["since"] <= r < k] for w in names + ("far",)}
    n = {w: rate(x) if len(x) >= MIN_N else None for w, x in d.items()}
    x, far = {w: float(s.get(w) or 0.0) for w in names}, n["far"] if stage not in ASIDE else None
    if sum(x.values()) > 0 and far is not None and far >= FAR_WELL:
        x = {w: 0.0 if sum(x.values()) <= 0.05 else v / 2 for w, v in x.items()}
        said = f"far done {far:.0%}: near starts to {sum(x.values()):g}"
    else:
        for w, to in zip(stages, stages[1:] + ("far",)):
            if x[w] > 0 and n[w] is not None and n[w] >= DONE:
                part = x[w] if x[w] <= 0.05 else x[w] / 2
                said = f"{w} done {n[w]:.0%}: {'all' if part == x[w] else 'half'} of it to {to}"
                x[w] -= part
                if to != "far":
                    x[to] += part
                break
    if sum(x.values()) < min(FLOOR, share) and (far is None or far < FAR_OK):
        x[stages[-1]] += min(FLOOR, share) - sum(x.values())
        said = f"{said}; far done {'?' if far is None else format(far, '.0%')}: kept at {min(FLOOR, share):g}" if said else None
    x = {w: round(v, 4) for w, v in x.items()}
    if x != {w: round(float(s.get(w) or 0.0), 4) for w in names}:
        s.update(since=k)
    else:
        said = None
    s.update(x, done={w: [round(rate(v), 3), len(v)] for w, v in d.items() if v})
    return s, said


def plan(run, k, share, stage="near2", classes=None, mishap=None) -> dict:
    """Round k's shares written into RUN/gate/near.json, once for a round.  A run with several robots (12-23 bodybook.py): each goes its own way by its own tries, the others than the run's own under "bodies"."""
    f = Path(run) / "gate" / "near.json"
    old = read(f) or {}
    if str(k) in (old.get("rounds") or {}):
        return old
    out = shares(run, old, k, share, stage, classes)
    beside = BB.others(read(Path(run) / "fleet.json") or {})
    if beside or old.get("bodies"):
        out["bodies"] = dict(old.get("bodies") or {})
        for b in beside:
            out["bodies"][b] = shares(run, out["bodies"].get(b) or {}, k, share, stage, classes, b)
            out["said"] = (out["said"] + [f"round {k} {b} {s.split(' ', 2)[2]}" for s in out["bodies"][b]["said"] if s.startswith(f"round {k} ")])[-60:]
    for c, x in mishap_word(mishap).items():               # beside the stages, the same for every robot
        for o in (out, *(out.get("bodies") or {}).values()):
            o["rounds"][str(k)].setdefault(c, {})["mishap"] = x
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".near.{os.getpid()}")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, f)
    return out


def shares(run, old, k, share, stage, classes=None, body="") -> dict:
    """One robot's {"rounds", "state", "said"} with round k in it, from what it had before (old) and its tries since."""
    state, said = dict(old.get("state") or {}), list(old.get("said") or [])
    by = share_word(share or 0.0)
    of = lambda c: max(0.0, min(1.0, by.get(c, 0.0) if isinstance(by, dict) else by))
    if not any(of(c) > 0.0 for c in CLASSES):
        state, now = {}, {}
    else:
        ajar = stage_of(stage, "door") in AJAR
        seen, now = tries(run, min([s.get("since", 0) for s in state.values()] or [0]), ajar, body), {}
        for c in [c for c in CLASSES if (not classes or c in classes) and stage_of(stage, c) and (of(c) > 0.0 or not isinstance(by, dict))]:
            each = [c] + sorted(u for u in set(seen) | set(state) if u.startswith("door:")) if c == "door" and ajar else [c]
            for u in each:
                state[u], w = step(state.get(u), (seen.get(u) or {}) if len(each) == 1 or u != c else {}, of(c), stage_of(stage, c), k, stages_of(stage_of(stage, c), c))
                now[u] = {q: state[u][q] for q in stages_of(stage_of(stage, c))}
                if w:
                    said.append(f"round {k} {u}: {w}")
    rounds = {r: v for r, v in (old.get("rounds") or {}).items() if int(r) > k - KEEP}
    return {"rounds": {**rounds, str(k): now}, "state": state, "said": said[-60:]}


def line(out, k) -> str:
    now = (out.get("rounds") or {}).get(str(k)) or {}
    late = {c: v["mishap"] for c, v in now.items() if v.get("mishap")}
    now = {c: {q: x for q, x in v.items() if q != "mishap"} for c, v in now.items() if set(v) - {"mishap"}}
    both = lambda s: "; ".join(x for x in (s, "after a mishap " + " ".join(f"{c} {x:g}" for c, x in late.items()) if late else "") if x)      # noqa: E731
    return both("; ".join(f"{c} {'/'.join(format(float(v.get(q) or 0.0), 'g') for q in STAGES + AJAR + ASIDE if q in v or q in STAGES and not set(v) & set(AJAR + ASIDE))}" for c, v in now.items())) or "none"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--run", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--share", type=share_word, required=True, help="a number, or by class: recap=1,pour=1")
    p.add_argument("--stage", type=stage_word, default="near2", help="held | near2 | near1, or by class: uncap=held,pick=near2")
    p.add_argument("--mishap", type=mishap_word, default=None, help="so many begin after a mishap a person would put right, by class: pick=0.1,place=0.1 (default none)")
    p.add_argument("--classes", default="", help="only these classes, separated by commas (default: all that have near starts)")
    q = sub.add_parser("show")
    q.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        out = plan(a.run, a.round, a.share, a.stage, [c for c in a.classes.split(",") if c], a.mishap)
        print(json.dumps({"round": a.round, "held/near2/near1": line(out, a.round), "said": [s for s in out["said"] if s.startswith(f"round {a.round} ")]}))
        return 0
    f = read(Path(a.run) / "gate" / "near.json") or {}
    for b, c, s, seen in [(b, c, (g.get("state") or {}).get(c) or {}, seen) for b, g in [("", f), *sorted((f.get("bodies") or {}).items())]
                          for seen in [tries(a.run, doors=any(u.startswith("door:") for u in g.get("state") or {}), body=b)] for c in sorted(seen)]:
        names = AJAR if set(s) & set(AJAR) else ASIDE if c == "place" else STAGES
        print((f"{b} " if b else "") + f"{c:10s} share " + " ".join(f"{q} {s.get(q, 0):g}" for q in names) + " | " + "  ".join(f"{w}: {sum(x for _r, x in seen[c][w]):.0f} of {len(seen[c][w])} done" for w in names + ("mishap", "far") if seen[c].get(w)))
    print("\n".join((f.get("said") or [])[-12:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
