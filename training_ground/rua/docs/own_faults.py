"""own_faults.py - our own faults first: five counts over the records of a run or an exam, before a lost step is laid on the model.  Reads files only, needs no other package.

    python -I rua/docs/own_faults.py said FOLDER "WORDS"     a sentence of ours, true or false: who read it, how they ended against the others of the same step, what the next move did, with a thing in
                                                             the hand and with empty hands (WORDS = a regular expression, held against single lines)
    python -I rua/docs/own_faults.py named FOLDER            the poses we name for a hand: how many of the moves sent there arrived, by the sentence's remark, and what stopped the others
    python -I rua/docs/own_faults.py dips FOLDER             steps that were done although the pay fell on the way: a detour that is needed and costs
    python -I rua/docs/own_faults.py starts FOLDER           how tries end by the kind of start: asked and made, asked and not come about, plain
    python -I rua/docs/own_faults.py acts FOLDER [--class C] every kind of act that is asked, with the number paid: the list to hold against the maker's manual

FOLDER = a run (RUN) or an exam of one policy (EVAL/NAME).  --rounds 11-20 takes only these; --show N names N tries for `read_try.py`.
A count shows where to look, not who is at fault: who meets a wall reads the sentence about it.  Read ten of the tries named, then ask a hand."""
import argparse
import collections
import glob
import json
import math
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from read_try import lines, text                                                                  # noqa: E402

MOVE = re.compile(r"^\d+\. move\((\w+) -> \[([^\]]+)\][^)]*\): (\w+)(?: \((\w+)\))?(.*)$")
TURNED = re.compile(r"the hand is turned to ypr \[([^\]]+)\]")
HAND = re.compile(r"^\[state\] (left|right) hand \[[^\]]+\].*?\(ypr \[([^\]]+)\]\)(.*)$")
NAMED = re.compile(r"once the (left|right) hand is at \[([^\]]+)\], (turned as now|upright|yaw_deg (-?[\d.]+), pitch_deg (-?[\d.]+), roll_deg (-?[\d.]+))?([^;]*)")


def nums(s):
    return [float(x) for x in s.split(",")]


def moves(t):
    """The moves of an answer's text: hand, goal, turn (None = not said), how it ended, the line."""
    out = []
    for x in t.split("\n"):
        m = MOVE.match(x)
        if m:
            y = TURNED.search(x)
            out.append({"hand": m[1], "goal": nums(m[2]), "ypr": nums(y[1]) if y else None, "end": m[4] or m[3], "line": x})
    return out


def near(a, b, mm=3.0, deg=6.0):
    """The same move: goals within 3 mm and turns within 6 deg (a turn nobody named counts as the same)."""
    turn = a["ypr"] is None or b["ypr"] is None or all(abs((p - q + 180) % 360 - 180) <= deg for p, q in zip(a["ypr"], b["ypr"]))
    return a["hand"] == b["hand"] and math.dist(a["goal"], b["goal"]) * 1000 <= mm and turn


def loaded(t):
    """Does a hand hold something, by the state lines of this text?  None = it has none."""
    s = [m[3] for m in map(HAND.match, t.split("\n")) if m]
    return any(re.search(r"holding (?!nothing)|fingers grip ", x) for x in s) if s else None


def tries(folder, rounds, first=True):
    """The judged tries of the model: the row of verbs.jsonl, `texts` = the first message and what came back after each answer, `done`, `step`.  first=False leaves the first message out (quicker)."""
    for d in sorted(glob.glob(f"{folder}/drivers/slot*"), key=lambda x: int(x.rsplit("slot", 1)[1])):
        rows = [(i, v) for i, v in enumerate(lines(f"{d}/verbs.jsonl")) if v.get("turns")]
        begin = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{d}/samples_r*.jsonl")) if first and rows else []:
            for c in lines(f):
                if c["meta"].get("turn") == 1:
                    begin[c["meta"].get("ep"), c["meta"].get("key")].append(text(c["messages"][-1]["content"]))
        seen = collections.Counter()
        for i, v in rows:
            who = (v.get("ep"), v.get("key")); n = seen[who]; seen[who] += 1
            if not v.get("verdict") or not rounds[0] <= (v.get("round") or 0) <= rounds[1]:
                continue
            f = pathlib.Path(d, f"ep_{v['episode']:04d}", "sessions", str(v.get("step_task")).replace("/", "__") + ".json")
            try:
                s = json.loads(f.read_text())
            except (OSError, ValueError):                                                           # not kept, or being written
                s = {}
            said = begin[who][n:n + 1] or [""]
            yield dict(v, at=(int(d.rsplit("slot", 1)[1]), i), done=bool(v["verdict"].get("success")), step=(str(v.get("step_task")).split("/")[0], v["key"]),
                       texts=said + [t["text"] for t in s.get("transcript", []) if t.get("kind") == "result"])


def share(n, m):
    return f"{n} of {m}" + (f" ({100 * n / m:.0f} %)" if m else "")


def against(those, others):
    """Done tries of `those` and what the same steps gave without it, both only over steps that have both kinds."""
    by = collections.defaultdict(list)
    for t in others:
        by[t["step"]].append(t["done"])
    pair = [(t["done"], sum(by[t["step"]]) / len(by[t["step"]])) for t in those if by.get(t["step"])]
    return f"{share(sum(a for a, _ in pair), len(pair))}, by the other tries of the same steps {sum(b for _, b in pair):.1f} expected" if pair else "no other tries of the same steps"


def show(those, n):
    if n and those:
        print("  read them: " + ", ".join(f"slot {t['at'][0]} number {t['at'][1]}{'' if t['done'] else ' (lost)'}" for t in sorted(those, key=lambda t: t["done"])[:n]))


def said(T, words, n):
    pat = re.compile(words); told, others = [], []
    for t in T:
        t["when"] = [i for i, x in enumerate(t["texts"]) if any(pat.search(y) for y in x.split("\n"))]
        (told if t["when"] else others).append(t)
    print(f"read by {len(told)} of {len(told) + len(others)} tries, {len({t['step'] for t in told})} steps\n  done {against(told, others)}")
    for name, want in (("a thing in a hand", True), ("empty hands", False)):
        some = [t for t in told if loaded(t["texts"][t["when"][0]]) is want]
        nxt = collections.Counter(m[0]["end"] for t in some for i in t["when"] if i + 1 < len(t["texts"]) for m in [moves(t["texts"][i + 1])] if m)
        print(f"  first read with {name}: {len(some)} tries, done {against(some, others)}; first move after it: " + (", ".join(f"{k} {v}" for k, v in nxt.most_common(5)) or "none"))
    again = collections.Counter()
    for t in told:                                                                                  # a move that this sentence answered with a no: what became of the very same move later?
        M = [(i, m) for i, x in enumerate(t["texts"]) for m in moves(x)]
        for j, (i, m) in enumerate(M):
            if i and m["end"] != "reached" and pat.search(m["line"]):
                later = [q for _, q in M[j + 1:] if near(m, q)]
                again["went" if later and later[0]["end"] == "reached" else "stopped again" if later else "never asked again"] += 1
    if again:
        print(f"  the sentence stands behind {sum(again.values())} stopped moves; the same move asked once more: went {again['went']}, stopped again {again['stopped again']}; never asked again {again['never asked again']}")
    show(told, n)


def named(T, n):
    C = collections.defaultdict(collections.Counter); done = collections.defaultdict(list)
    for t in T:
        for i, x in enumerate(t["texts"][:-1]):
            state = {m[1]: nums(m[2]) for m in map(HAND.match, x.split("\n")) if m}; M = moves(t["texts"][i + 1])
            for m in NAMED.finditer(x):
                goal = {"hand": m[1], "goal": nums(m[2]), "ypr": nums(",".join(m.group(4, 5, 6))) if m[4] else state.get(m[1])}
                went = [q for q in M if near(goal, q)]
                if went:
                    k = "but the text itself says the hand would be inside something" if "would be" in m[7] else "with no remark"
                    C[k][went[-1]["end"]] += 1; done[k].append(t)
    for k, c in sorted(C.items()):
        those = list({t["at"]: t for t in done[k]}.values())
        print(f"{k}: {share(c['reached'], sum(c.values()))} of the moves sent to the named pose arrived; the others: " + ", ".join(f"{a} {b}" for a, b in c.most_common(7) if a != "reached")
              + f"; tries done {share(sum(t['done'] for t in those), len(those))}")
        show([t for t in those if not t["done"]], n)
    print("goal_inside, IK_UNREACHABLE, end_of_reach = the place we name is not one for this hand; in_the_way = the place may be free, but no way to it was found; contact = look where it touched: at a handle it must")


def dips(T, n, least):
    by = collections.defaultdict(list)
    for t in T:
        phi = [r["phi"] for r in t.get("reward") or [] if r.get("phi") is not None]
        t["fell"] = max([a - b for a, b in zip(phi, phi[1:])] or [0]); by[t["verb_class"]].append(t)
    print(f"done tries in which the progress fell by {least} or more between two answers, and what the fall was in the middle")
    for c, L in sorted(by.items(), key=lambda q: -sum(t["done"] and t["fell"] >= least for t in q[1])):
        some = [t for t in L if t["fell"] >= least]; ok = [t for t in some if t["done"]]
        if ok:
            fell = sorted(t["fell"] for t in ok)[len(ok) // 2]
            print(f"  {c:10s} {share(len(ok), sum(t['done'] for t in L)):18s} of the done, fall {fell:.2f}; all that fell: done {share(len(ok), len(some))}")
            show(ok, n)
    step = collections.defaultdict(list)
    for t in T:
        if t["done"]:
            step[t["step"]].append(t["fell"] >= least)
    need = sorted(((sum(x), len(x), k) for k, x in step.items() if len(x) >= 3 and 2 * sum(x) >= len(x)), reverse=True)
    print(f"steps done three times or more in which at least half of the done tries fell, {len(need)}: there the way round is part of the work" + "".join(f"\n  {a} of {b}: {k[0]}, {k[1]}" for a, b, k in need[:12]))


def starts(T, n):
    kind = collections.defaultdict(list); plain = [t for t in T if t.get("start") == "far" and not t.get("near")]
    for t in T:
        a = t.get("near") if isinstance(t.get("near"), dict) else {}
        kind[f"{a.get('asked')} asked, made" if a.get("asked") == t.get("start") else f"{a.get('asked')} asked, not come about, begun {t.get('start')}" if a.get("asked") else f"{t.get('start')}, nothing asked"].append(t)
    for k, L in sorted(kind.items(), key=lambda q: -len(q[1])):
        codes = collections.Counter(t["verdict"].get("code") for t in L if not t["done"])
        print(f"{k}: done {share(sum(t['done'] for t in L), len(L))}" + ("" if k.startswith("far,") else f"; {against(L, plain)}") + "; lost as " + (", ".join(f"{a} {b}" for a, b in codes.most_common(4)) or "none"))
        if "not come" in k:
            show([t for t in L if not t["done"]], n)
    print("a verdict that names something nobody did in the try (let go, spilled, moved) under 'not come about' = look for what the helper left behind when it made the start")


def acts(T, cls):
    by = collections.defaultdict(list)
    for t in T:
        if not cls or t["verb_class"] == cls:
            place = str(t.get("target") or t.get("instrument") or "")
            by[t["verb_class"], re.sub(r"_?\d+$", "", str(t.get("item") or "").split(":")[0]), re.sub(r":[A-Z]*\d+$", "", place)].append(t)
    print("for each line two questions, with the maker's manual open: is the movement a true part of the real act, and would the result come from it alone?")
    for k, L in sorted(by.items(), key=lambda q: (q[0][0], -len(q[1]))):
        print(f"  {k[0]:9s} {share(sum(t['done'] for t in L), len(L)):18s} paid | {L[0]['instruction']}")
    print(f"{len(by)} kinds of act, {sum(map(len, by.values()))} tries")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["said", "named", "dips", "starts", "acts"]); ap.add_argument("folder"); ap.add_argument("words", nargs="?")
    ap.add_argument("--rounds", default="0-99999"); ap.add_argument("--show", type=int, default=0); ap.add_argument("--class", dest="cls"); ap.add_argument("--least", type=float, default=0.05)
    a = ap.parse_args(); lo, _, hi = a.rounds.partition("-"); rounds = (int(lo), int(hi or lo))
    if (a.what == "said") != bool(a.words):
        ap.error("said needs the words of the sentence, the others take none")
    T = list(tries(a.folder, rounds, first=a.what in ("said", "named")))
    if not T:
        ap.error("no judged tries of the model there")
    {"said": lambda: said(T, a.words, a.show), "named": lambda: named(T, a.show), "dips": lambda: dips(T, a.show, a.least), "starts": lambda: starts(T, a.show), "acts": lambda: acts(T, a.cls)}[a.what]()


if __name__ == "__main__":
    main()
