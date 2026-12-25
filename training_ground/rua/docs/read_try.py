"""read_try.py - what the model read, what it answered and what came of it, for one try of a training or an exam.  Reads files only, needs no other package.

    python -I rua/docs/read_try.py FOLDER                                               who answered: the model calls of all simulators, counted by policy (an exam's must all be the one it is named after)
    python -I rua/docs/read_try.py FOLDER SLOT [--last 20] [--class pick] [--lost]      the tries of this simulator, newest last: number, round, class, turns, verdict, ep, key
    python -I rua/docs/read_try.py FOLDER SLOT NUMBER [--system]                        that try from its first message to its verdict (--system: the rules every call begins with, too)

FOLDER = a run (RUN) or an exam of one policy (EVAL/NAME): both have drivers/slotN/verbs.jsonl (a line a verb) and samples_rNNNN.jsonl (a line a model call), joined by `ep`, `key` and
the hour: the same verb can be asked again in one episode.
Every call is one system text and ONE message: the start, then the earlier replies and answers pasted in as text, the newest answer last.  Printed is what is new in each turn.  An exam may keep
no samples: then only the verdict is told."""
import argparse
import collections
import glob
import json
import time


def lines(f):
    with open(f) as h:
        for x in h:
            try:
                yield json.loads(x)
            except ValueError:                      # the line a living run is writing just now
                pass


def text(c) -> str:
    return c if isinstance(c, str) else "\n".join(p["text"] if p.get("type") == "text" else f"<{p.get('type')}>" for p in c)


def new_part(old, now) -> str:
    """What the later prompt has after the part both begin with, from the start of that line."""
    n = 0
    for a, b in zip(old, now):
        if a != b:
            break
        n += 1
    return now[now.rfind("\n", 0, n) + 1:]


def the_calls(d, v) -> list:
    """The model calls of this try: those of its verb and episode, cut at every first turn; of several the ones that began nearest to the try's own start."""
    tries = []
    for f in sorted(glob.glob(f"{d}/samples_r*.jsonl")):
        for c in lines(f):
            if c["meta"].get("ep") == v.get("ep") and c["meta"].get("key") == v.get("key"):
                if c["meta"].get("turn") == 1 or not tries:
                    tries.append([])
                tries[-1].append(c)
    if len(tries) < 2:
        return tries[0] if tries else []
    year = time.localtime(v["t0"]).tm_year
    return min(tries, key=lambda t: abs(time.mktime(time.strptime(f"{year}{t[0]['meta']['call_id'][:11]}", "%Y%m%d_%H%M%S")) - v["t0"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("slot", type=int, nargs="?"); ap.add_argument("number", type=int, nargs="?")
    ap.add_argument("--last", type=int, default=20); ap.add_argument("--class", dest="cls"); ap.add_argument("--lost", action="store_true"); ap.add_argument("--system", action="store_true")
    a = ap.parse_args()
    if a.slot is None:
        n = collections.Counter(c["meta"].get("policy") for f in glob.glob(f"{a.folder}/drivers/slot*/samples_r*.jsonl") for c in lines(f))
        print("\n".join(f"{n[p]:7d} calls answered by {p}" for p in sorted(n, key=str)) or "no model calls kept")
        return
    d = f"{a.folder}/drivers/slot{a.slot}"
    tries = [(i, v) for i, v in enumerate(lines(f"{d}/verbs.jsonl")) if v.get("turns")]
    if a.number is None:
        for i, v in [(i, v) for i, v in tries if (not a.cls or v.get("verb_class") == a.cls) and not (a.lost and (v.get("verdict") or {}).get("success"))][-a.last:]:
            print(f"{i:5d} r{v.get('round')} {v.get('verb_class'):10s} {v['turns']:3d} turns {(v.get('verdict') or {}).get('code')!s:22.22s} {v.get('ep')} {v.get('key')}")
        return
    v = dict(tries).get(a.number) or ap.error(f"{a.number} is no try of the model on slot {a.slot}: ask without a number")
    calls = the_calls(d, v)
    before = ""
    for c in calls:
        m, now = c["meta"], text(c["messages"][-1]["content"])
        if a.system and not before:
            print("===== SYSTEM\n" + text(c["messages"][0]["content"]))
        print(f"===== TURN {m.get('turn')}, new in the message ({m.get('tokens_in')} tokens in all, policy {m.get('policy')})\n{new_part(before, now) if before else now}\n----- REPLY ({m.get('tokens_out')} tokens)\n{c['reply']}")
        before = now
    if not calls:
        print("no model calls kept for this try")
    print("===== VERDICT", json.dumps(v.get("verdict"), ensure_ascii=False), "| ended by", v.get("end"), "| turns", v["turns"], "| began", v.get("start"), "| progress by turn", [r.get("phi") for r in v.get("reward") or []])


if __name__ == "__main__":
    main()
