"""12-24: with ALL the switches of a version on together, every kind of step runs once through its texts and answers, and no error of our own code may come back.
next_h_try2 passed every test and broke every pour: each test sets its own switch, none had all of them on.  No simulator: the starts are made up from the jobs' lists of steps, the judge's readings are samples, what a simulator answers is the samples the other tests hold (every_kind_1224.json).

The switch values: SUITE_SWITCHES=<list of NAME=value lines> when set; else what this version's host_up.sh starts a simulator with; in the live repo, whose new switches are off there, the project's
newest list on top.  python rua/tests/test_every_kind_all_on_1224.py [LIST]: the same without pytest, one line a kind."""
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SUITE_ROOT") or HERE.parents[1]).resolve()                  # (SUITE_ROOT: another version of the code than the one this file lies in)
KINDS = tuple("pick place pour pipette uncap recap door press valve regulator connect disconnect swirl scrape knob part base".split())
LINE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)=(\S*)")
HOLE = re.compile(r"\bNone\b mm|\bnan\b|\{[a-z_]+\}|\bNone (?:of|deg|m|mL)\b|Traceback|undefined|  +mm")
OURS = re.compile(r"\b(?:Name|Type|Attribute|UnboundLocal|Key|Index)Error\b")                # (in an answer or in the first message; the system text names two of them itself)


def switches(path=None) -> dict:
    up = (ROOT / "rua/rl_lab/host_up.sh").read_text()
    out = dict(re.findall(r"\b((?:HOST2|RUA)_[A-Z0-9_]+)=\$\{\1:-([^${}\s]*)\}", up))
    path = path or os.environ.get("SUITE_SWITCHES")
    if not path and not (ROOT / "rua/tests/released/start_off.sh").is_file():
        lists = sorted((ROOT / "none").glob("sw_*.txt"), key=lambda p: p.stat().st_mtime)
        path = lists[-1] if lists else None
    if path:
        out.update(m.groups() for m in map(LINE.match, Path(path).read_text().splitlines()) if m)
    return {k: v for k, v in out.items() if k.startswith(("HOST2_", "RUA_"))}, str(path or "host_up.sh")


# ------------------------------------------------------------------------------------------------ the stand-ins
class Link:
    """Answers with the samples in turn; the judge's readings in turn."""

    def __init__(self, fix, judge, answers, states, manual):
        self.judge_rows, self.answers, self.states, self.man, self.k, self.n = judge, answers, states, manual, 0, 0

    def info(self):
        return {"body": "unitree_g1d_dex3"}

    def manual(self, _cls):
        return self.man

    def state(self):
        s = copy.deepcopy(self.states[self.n % len(self.states)])
        s.setdefault("base", {"station": "bench_1", "u_m": 0.0, "v_m": 0.0, "yaw_deg": 0.0})
        return s

    def observe(self):
        return {"state": self.state()}

    def act(self, action):
        if action.get("control") == "done":
            return {"outcome": {"control": "done", "status": "done"}, "state": self.state()}
        o = copy.deepcopy(self.answers[self.n % len(self.answers)]["outcome"])
        self.n += 1
        return {"outcome": o, "state": self.state()}

    def reward(self):
        r = copy.deepcopy(self.judge_rows[min(self.k, len(self.judge_rows) - 1)])
        self.k += 1
        return r


class Eyes:
    note = "== CAMERAS ==\npictures"

    def frames(self, _link):
        return [("head", b"\xff\xd8")]

    def locate(self, _link, names):
        return [{"name": n, "seen": i == 0, "xyz": [0.8, 0.1, 1.0], "size_m": [0.05, 0.05, 0.1], "top_z": 1.05, "bottom_z": 0.95, "by": {"head": 0.9}} for i, n in enumerate(names)]


class Model:
    provider, model, max_tokens = "standin", "no-model", 4000

    def __init__(self, blocks):
        self.blocks, self.seen = list(blocks), []

    def generate(self, contents, system=None, purpose=None):
        self.seen.append(("\n".join(x for x in contents if isinstance(x, str)), system))
        code = self.blocks.pop(0) if self.blocks else "done()"
        return type("R", (), {"text": f"Go.\n```python\n{code}\n```", "input_tokens": 1, "output_tokens": 20})()


def lost(kind, rows):
    from rua.host2 import step_session as SS
    return [r for r in rows if r.get("events") or r.get("stage") in ("not_available", "spills", "too_high") or SS.begins_lost(kind, r) or SS.lost_what(kind, r)]


def block(a) -> str:
    kw = {k: v for k, v in a.items() if k != "control"}
    return f"r = {a['control']}(**{kw!r})\nprint(r['status'], r['reason'], r['message'], r)"


def play(kind, fix, man, eyes):
    """[(what, the session, the model, the record)]: every answer once and every reading once; each loss in a step of its own; a step that ends done."""
    from rua.host2 import step_session as SS

    k = fix["kinds"][kind]
    rows = k["judge"] or [{"phi": 0.2, "stage": "reach", "terms": {}, "success": False, "code": "X", "events": [], "now": n} for n in fix["now"]
                          if n.get("kind") in {"base": ("base",), "part": ("joint",), "knob": ("joint", "turn")}[kind]]
    bad = lost(kind, rows)
    fine = [r for r in rows if r not in bad and not float(r.get("phi") or 0.0) >= 1.0] or [{"phi": 0.1, "stage": "reach", "terms": {}, "success": False, "code": "X", "events": []}]
    won = [dict(r) for r in rows if r.get("success")] or [dict(fine[-1], phi=1.0, success=True, code=None)]
    answers, ready = fix["answers"], [a for a in fix["answers"] if a["outcome"].get("status") == "reached"]
    text = (k["start"] or [f"== THE STEP ({kind}) ==\nInstruction: Do the {kind}.", "== FACTS (measured) ==\n- a_1 stands at bench_1:P1: the centre of its base is at [0.8, 0.1, 0.9]."])
    begin = {"step_task": f"t/v1/{kind}", "verb_class": kind, "instruction": text[0].split("Instruction: ", 1)[-1], "facts": text[1].split("==\n", 1)[-1]}
    todo = [("every answer", [fine[0], *(fine * (len(answers) // len(fine) + 1))], answers, [block(a["action"]) for a in answers])]
    todo += [(f"a loss: {r.get('stage')}", [fine[0], fine[-1], r], answers, ["move(left, [0.8, 0.1, 1.0])", "state()\nlocate('a_1')", "hand(left, power, -1)\nmove(right, [0.8, -0.1, 1.0])"] * 3) for r in bad]
    todo += [("a good move, then done", [fine[0], won[-1]], ready, ["move(left, [0.8, 0.1, 1.0], fingers='forward', palm='down')", "done()", "done()"])]
    for what, judge, ans, blocks in todo:
        link, m = Link(fix, judge, ans, fix["states"], man), Model(blocks)
        s = SS.StepSession(link, dict(begin, state=link.state()), m, turns=len(blocks), info=link.info(), eyes=eyes, log=lambda *_a: None)
        if len(blocks) > 20:
            s.turns = len(blocks)                                  # (the budget of a kind of step is shorter than the list of answers)
        yield what, s, m, s.run()


def run_kind(kind, fix) -> list:
    """What is wrong with this kind of step, in words; [] = nothing."""
    from rua.bodies.unitree_g1d_dex3 import manual as MN
    from rua.host2 import step_session as SS
    sys.path.insert(0, str(HERE))
    from _own_faults import Watch

    out, turns = [], 0
    with Watch() as w:
        man = MN.short(kind)
        man = dict(man if isinstance(man, dict) else {"text": man}, points=MN.points(kind))
        for what, s, m, rec in play(kind, fix, man, Eyes()):
            turns += rec["turns"]
            said = [(f"answer {it['turn']}", it["text"]) for it in s.items if it["kind"] == "result"] + [("the first message", m.seen[0][0])] * bool(m.seen) + [("the system text", s.system())]
            if rec["error"] or not m.seen:
                out.append(f"{what}: the step ended by {rec['error'] or rec['end']}")
            for where, t in said:
                out += [f"{what}, {where}: {l[:300]}" for l in t.splitlines() if l.startswith("[error]")]
                out += [f"{what}, {where}: a hole in a sentence: ..{t[max(0, h.start() - 80):h.end() + 40]!r}" for h in [HOLE.search(t) or where != "the system text" and OURS.search(t)] if h]
    out += [f"an error of our own, caught or not: {x['file']} line {x['line']} in {x['fn']}: {x['error']}: {x['text']}" for x in w.met]
    out += [f"the judge's reading was not worded: {x}" for x in sorted(SS._NOT_WORDED)]
    SS._NOT_WORDED.clear()
    return list(dict.fromkeys(out)), turns


def main(path=None) -> int:
    on, name = switches(path)
    if os.environ.get("EVERY_KIND_CHILD") != "1":                    # many files read their switch as they are loaded: a program of its own
        env = dict({k: v for k, v in os.environ.items() if not k.startswith(("HOST2_", "RUA_")) or k.startswith("RUA_GUARD")}, **on, EVERY_KIND_CHILD="1", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", SUITE_ROOT=str(ROOT))
        return subprocess.run([sys.executable, "-P", __file__, name if Path(name).is_file() else ""], env=env, cwd=ROOT, timeout=600).returncode
    fix, wrong = json.loads((HERE / "every_kind_1224.json").read_text()), 0
    print(f"{len(on)} switches ({sum(v not in ('', '0') for v in on.values())} on), from {name}", flush=True)
    for kind in KINDS:
        bad, turns = run_kind(kind, fix)
        wrong += bool(bad)
        print(f"{kind}: {turns} turns, " + ("nothing wrong" if not bad else f"{len(bad)} WRONG:\n   " + "\n   ".join(bad[:8])), flush=True)
    return min(wrong, 1)


def test_an_error_that_is_caught_on_the_way_is_seen():
    """12-23, 23:48: a name used before it was set, in every call, with the switch at 0 too."""
    sys.path.insert(0, str(HERE))
    from _own_faults import ROOT as R, Watch
    code = "def f(on):\n    if on:\n        thing = 1\n    return thing\n\ndef g():\n    try:\n        f(0)\n    except Exception:\n        pass\n    try:\n        f()\n    except Exception:\n        pass\ng()\n"
    with Watch() as w:
        exec(compile(code, R + "rua/made_up.py", "exec"), {})
    assert [(x["error"], x["line"]) for x in w.met] == [("UnboundLocalError", 4), ("TypeError", 12)]


def test_every_kind_of_step_with_all_switches_on(capfd):
    code = main()
    said = capfd.readouterr()
    assert code == 0, said.out[-6000:] + said.err[-3000:]
    assert all(f"\n{k}: " in said.out for k in KINDS)


if __name__ == "__main__":
    sys.exit(main((sys.argv[1:] or [None])[0] or None))
