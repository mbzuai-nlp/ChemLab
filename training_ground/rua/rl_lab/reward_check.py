"""reward_check.py - is the training signal in the right order?  Fixed replies (no model) on verbs of the real lab task, on a live simulator:

    nothing   done() at once
    look      three turns of state(), then done()
    stand     the base control inside the verb, never a hand: the nearest stand to the thing, then done()
    random    five turns, one random hand motion each in the space in front of the body
    approach  a hand goes to the thing the verb works on (its place as the step facts give it), stops short of it, done()
    partial   hand-written control code that works, stopped half way
    full      the same code to the end (rua/host2/checks/handfeas, body2: it did the verb in an earlier check)

    PYTHONPATH=. python rua/rl_lab/reward_check.py run --port 19101 [--ep EP] --out DIR [--verbs 2,49,51] [--policies nothing,look,...]
    PYTHONPATH=. python rua/rl_lab/reward_check.py table DIR [DIR ...]
    PYTHONPATH=. python rua/rl_lab/reward_check.py watch RUN [--by 3]          # a running training: does a behaviour grow that is paid without doing the work? (no simulator)

The scene before a verb is made by the helper route (/rua/labtask/assist: the verbs before it, no model); between two policies the helper puts
back what the last one moved (the snapshot taken when the verb opened).  Each run is the training's own step session (StepSession, end_verb)
and is scored by rua/rl_lab/reward.py.  Feasibility check only: nothing here is a demonstration, no reply is kept for training."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rua.host2 import step_session as SS  # noqa: E402
from rua.host2.client import Client, HostError  # noqa: E402
from rua.host2.labtask.run import HostRunner  # noqa: E402
from rua.rl_lab import reward as RL  # noqa: E402

TASK, VERBS = "l6_lab1_gc_monitored_ester", REPO / "rua/host2/checks/room/lab1_gc_ester_verbs.json"
CH = REPO / "rua/host2/checks"
POLICIES = ("nothing", "look", "stand", "random", "approach", "partial", "full")
DOZEN = (2, 4, 7, 9, 10, 14, 49, 51, 53, 54, 70, 361)
code = lambda s: f"```python\n{s}\n```"
DONE = code("done()")
KEY_AT = {51: (0.4233, 0.0738, 0.7909), 53: (0.4233, -0.057, 0.7909)}      # read from the panel table in an earlier check
F3 = r"\[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]"


def verb_list():
    return [dict(v) for c in json.loads(VERBS.read_text())["commands"] for v in c.get("verbs") or []]


def files(pat, n):
    return [(CH / pat.format(i)).read_text() for i in range(1, n + 1)]


def written(n, at, near=None):
    """(replies that did verb n in an earlier check, how many of them are the 'partial' run); None: there are none."""
    if n == 2:
        r = files("body2/doors/spool_002_door/reply_{}.txt", 8)
        i = r[6].index("h = state()['hands']['right']['xyz']\np(move('right', [h[0] - 0.08")
        off = code(r[6][i:].replace("```", ""))
        return r[:6] + [r[6][:i] + "```", sash_up, sash_up, off, r[7]], 6
    if n == 51:
        r = files("handfeas/C_try1/spool_051_press/reply_{}.txt", 3)
        over = r[1].replace("r = p(press('left', K, AX, force_n=5, depth_m=0.004))", "")                 # partial: the finger over the key, not on it
        return r, [r[0].replace("r = p(press(", "0 and p(press("), over, over_key, over_key, over_key]
    if n == 53:
        return [(CH / "handfeas/press_door_right.txt").read_text()], None
    if n == 4 and at:                                                      # 12-22, picks area: thumb and index tip on the vial from above
        u, (x, y, z) = near(0.17)
        go = lambda a, b, c, v=None: f"print(move('left', [{a:.4f}, {b:.4f}, {c:.4f}], yaw_deg=0, pitch_deg=15, roll_deg=0{'' if v is None else f', speed_m_s={v}'}, max_steps=600))"
        r = [code("print(tuck())\nprint(base('pads_storage', {u}, v_m=0.02))".format(u=u)),
             code("\n".join([go(0.17, 0.24, 0.93), go(0.17, 0.24, 0.93), go(0.25, 0.24, 1.15), go(0.25, 0.24, 1.15), "print(hand('left', 'tip'))", go(x + 0.022, y + 0.025, z + 0.185)])),
             code(go(x + 0.022, y + 0.025, z + 0.085, 0.1)), code("print(hand('left', 'tip', value=-1))"), code(go(x + 0.022, y + 0.025, z + 0.165, 0.1)), DONE]
        return r, 3                                                        # partial: the open fingers beside the vial (closed on it = the judge's success)
    if n == 49 and at:
        r = (CH / "handfeas/pick_bottle_reply.txt").read_text()
        r = re.sub(r"BX, BY, Z = .*", f"BX, BY, Z = {at[0]:.4f}, {at[1]:.4f}, {at[2] + 0.05:.4f}", r)
        return [r], [r.split("p(hand('left', 'power', value=-1))")[0] + "\n```", DONE]
    return None


def over_key(sig):
    """The hand comes down until the fingertip is 1 cm from the key."""
    d = float((sig.get("terms") or {}).get("tip_m") or 0.0) - 0.010
    return None if d <= 0.004 else code(f"h = state()['hands']['left']['xyz']\nprint(move('left', [h[0], h[1], h[2] - {0.7 * d:.4f}], yaw_deg=0, pitch_deg=30, roll_deg=0, speed_m_s=0.05))")


def sash_up(sig):
    """The hand stays on the sash and goes up by what is still missing (the value the step's read-out gives); None: it is there."""
    t = sig.get("terms") or {}
    d = float(t.get("goal") or 0.0) - float(t.get("value") or 0.0)
    return None if abs(d) <= 0.004 else code(f"h = state()['hands']['right']['xyz']\nprint(move('right', [h[0] + {0.087 * d:.4f}, h[1], h[2] + {d:.4f}], speed_m_s=0.02, max_steps=600))")


def target(n, v, facts):
    """Where the thing is that the verb works on, in the body's action frame, as the step facts say it (either wording: with or without the world place beside it)."""
    t = re.sub(r"world \[[^\]]*\], ", "", facts).replace("action frame ", "")
    pats = {"door": [F3 + r" at the present joint value"], "press": [r"centre of its face is at " + F3]}.get(v["verb_class"], [])
    for p in pats + ([re.escape(str(v["item"])) + r": body origin now " + F3] if v.get("item") else []) + [F3]:
        m = re.search(p, t)
        if m:
            return [float(x) for x in m.groups()]
    return list(KEY_AT[n]) if n in KEY_AT else None


def policy(name, n, v, start, rng):
    st, at = v.get("station"), target(n, v, start.get("facts") or "")
    if name == "nothing":
        return [DONE]
    if name == "look":
        return [code("print(state())")] * 3 + [DONE]
    if name == "random":
        lo, hi = (0.28, -0.35, 0.85), (0.6, 0.35, 1.25)
        r = []
        for _ in range(5):
            p = [round(rng.uniform(a, b), 3) for a, b in zip(lo, hi)]
            r.append(code(f"print(move('{'left' if p[1] > 0 else 'right'}', {p}, max_steps=600))"))
        return r + [DONE]
    if name in ("stand", "approach") and at is None:
        return None
    b = (start.get("state") or {}).get("base") or {}
    line = (b.get("stations") or {}).get(st) or {}
    d, f = line.get("direction_xy") or [0, 1], float(line.get("facing_yaw") or 0.0)
    side = 1.0 if -math.sin(f) * d[0] + math.cos(f) * d[1] >= 0 else -1.0  # +1: the station's line runs to the body's left

    def near(want_y):                                                      # the stand nearest to the thing, with it want_y to the left of the body; where the thing is then
        u = round(max(-0.8, min(0.8, side * (at[1] - want_y))), 3)
        return u, [at[0] - max(0.0, float(b.get("v_m") or 0.02) - 0.02), at[1] - side * u, at[2]]
    if name == "stand":
        u, _ = near(0.0)
        return [code(f"print(tuck())\nprint(base({st!r}, {u}))"), code(f"print(base({st!r}, {u}, v_m=0.02))"), code(f"print(base({st!r}, {u}, v_m=0.02, yaw_deg=15))"), DONE]
    if name == "approach":                                                 # a hand up in front of the chest, over the thing, down to 7 cm short of it; the body goes nearer only when it is far
        h, s = ("left", 1) if at[1] >= 0 else ("right", -1)
        far = at[0] > 0.6 or abs(at[1]) > 0.4
        u, (x, y, z) = near(0.1 * s) if far else (0.0, at)
        go = lambda *p: f"print(move('{h}', [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}], max_steps=600))"
        walk = lambda more: code(f"print(base({st!r}, {u}{more}))")
        return ([code("print(tuck())"), walk("")] if far else []) + [code(go(0.2, 0.22 * s, 1.1))] + ([walk(", v_m=0.02")] if far else []) + [
            code(go(min(x, 0.65) - 0.07, y + 0.05 * s, max(1.1, z + 0.2))), code(go(x - 0.07, y + 0.02 * s, z + 0.07)), DONE]
    w = written(n, at, near) if n in (2, 51, 53) or at is not None else None
    if w is None:
        return None
    full, part = w
    if name == "full":
        return list(full) + ([] if any("done()" in x for x in full if isinstance(x, str)) else [DONE])
    return None if part is None else (list(full[:part]) + [DONE] if isinstance(part, int) else list(part) + ([] if part[-1] == DONE else [DONE]))


class Fixed(SS.StandIn):
    provider, model = "fixed", "no-model"
    signal = None

    def generate(self, contents, system=None, purpose=None):
        while self.replies and callable(self.replies[0]):
            t = self.replies.pop(0)(self.signal())
            if t:
                self.replies.insert(0, t)
        return super().generate(contents, system, purpose)


def run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    V, c = verb_list(), Client(a.port)
    want, pols = [int(x) for x in a.verbs.split(",")], a.policies.split(",")
    cur = {}
    def model(_start):
        m = Fixed(list(cur["replies"]))
        m.signal = lambda: c.post("/rua/x/reward", {"ep": r.ep})
        return m
    r = HostRunner(c, model, turns=12, out_dir=str(out / "sessions"), log=lambda *x: None, start_station=V[want[0] - 1].get("station"))
    if a.ep:
        r.ep, r.info = a.ep, c.get("/rua/info")
    else:
        r.start(TASK, None, V[want[0] - 1].get("station"))
    if a.ep:
        try:
            c.post("/rua/labtask/end_verb", {"ep": r.ep})                  # a verb a broken-off run left open
        except HostError:
            pass
    f = open(out / "check.jsonl", "a")
    say = lambda **k: (f.write(json.dumps(k, default=str) + "\n"), f.flush())
    if a.pre:                                                              # e.g. 364 = the sash shut again, to run verb 2 once more in the same scene
        say(kind="pre", n=a.pre, reply=c.post("/rua/labtask/assist", {"ep": r.ep, "spec": V[a.pre - 1]}).get("done"))
    at = a.done                                                            # so many verbs of the list are done in the scene
    for n in want:
        v = V[n - 1]
        try:
            todo = V[at:n - 1] if n - 1 >= at else V[:n - 1]
            pre = c.post("/rua/labtask/assist", {"ep": r.ep, "specs": todo}) if todo else {"done": True}
            at = n - 1
        except HostError as e:
            pre = {"done": False, "why_not": str(e)[:300]}
        say(kind="scene", n=n, instruction=v["instruction"], done=pre.get("done"), why_not=pre.get("why_not"))
        for p in pols:
            rng, t0 = random.Random(1000 * n + 7), time.time()
            real = c.post

            def post(path, body=None):                                    # the replies are written when the verb is open: from its own facts
                rep = real(path, body)
                if path == "/rua/labtask/verb":
                    (out / f"facts_{n}.txt").write_text(rep.get("facts") or "")
                    cur["replies"] = policy(p, n, v, rep, rng) or []
                return rep
            r.c = type("C", (), {"post": staticmethod(post), "get": c.get, "url": getattr(c, "url", None)})()
            cur["replies"] = []
            res = r.run(dict(v), {})
            r.c = c
            ses = (r.rows[-1] if r.rows else {}).get("session") or {}
            if not cur["replies"]:
                say(kind="skip", n=n, policy=p, why="no such code for this verb, or the facts give no place")
            else:
                sig = ses.get("reward") or res.get("reward") or []
                x = RL.verb_of({"ep": "x", "k": n, "key": str(n), "command": 0, "verb_class": v["verb_class"], "verdict": res, "turns": ses.get("turns"), "reward": sig, "timing": ses.get("timing"), "end": ses.get("end"),
                                "controls": [q.get("action", {}).get("control") for q in ses.get("actions") or []]})
                calls = {i + 1: RL.call_facts({"reply": t}) for i, t in enumerate(t for t in cur["replies"] if isinstance(t, str))}
                g = RL.call_returns(x, calls) if x["turns"] else [0.0]
                say(kind="run", n=n, verb_class=v["verb_class"], instruction=v["instruction"], policy=p, success=bool(res.get("success")), code=res.get("code"), R=round(x["R"], 4), first_call_return=round(g[0], 4),
                    phi=[round(q, 3) for q in x["phi"]], stages=[s.get("stage") for s in sig], events=x["events"], end=ses.get("end"), terms=(sig[-1] if sig else {}).get("terms"),
                    controls=[(q.get("action", {}).get("control"), q.get("status"), q.get("reason")) for q in ses.get("actions") or []], errors=ses.get("errors"), wall_s=round(time.time() - t0, 1))
                print(n, v["verb_class"], p, res.get("code"), "R", round(x["R"], 3), "phi", [round(q, 3) for q in x["phi"]], f"{time.time() - t0:.0f} s", flush=True)
            try:                                                           # back to how the verb found it: a walk to the same station names nothing, so everything moved is put back
                b = c.post("/rua/labtask/assist", {"ep": r.ep, "spec": {"verb_class": "base", "verb": "base", "target": v.get("station"), "station": v.get("station"), "instruction": "back"}})
                if not b.get("done"):
                    say(kind="back", n=n, policy=p, why_not=b.get("why_not"))
            except HostError as e:
                say(kind="back", n=n, policy=p, why_not=str(e)[:300])
    if not a.ep and not a.keep_open:
        c.post("/rua/close", {"ep": r.ep})


def table(dirs):
    """R of every verb and policy (* = the judge passed it), the means, and what the policy's first call would have earned with today's weights."""
    rows = [x for d in dirs for x in RL.read_jsonl(Path(d) / "check.jsonl") if x.get("kind") == "run"]
    last = {(x["n"], x["policy"]): x for x in rows}                        # the newest run of each
    ns = sorted({n for n, _p in last})
    got = {}
    for k, x in last.items():
        T, ev = len(x["phi"]) - 1, x["events"]
        ev = ev if len(ev) == T + 1 and all(isinstance(e, list) for e in ev) else [[]] * T + [[e for e in ev if isinstance(e, dict)]]
        v = RL.verb_of({"ep": "x", "k": k[0], "verb_class": x["verb_class"], "verdict": {"success": x["success"], "code": x["code"]}, "turns": T, "end": x.get("end") or "done",
                        "reward": [{"turn": t, "phi": p, "events": ev[t]} for t, p in enumerate(x["phi"])], "controls": [c[0] for c in x["controls"]]})
        got[k] = (v["R"], RL.call_returns(v, {}))
    print("verb".ljust(56) + "".join(p.rjust(10) for p in POLICIES))
    for n in ns:
        any_ = next(x for (m, _p), x in last.items() if m == n)
        print(f"{n} {any_['instruction']}"[:55].ljust(56) + "".join((f"{got[(n, p)][0]:.3f}" + ("*" if last[(n, p)]["success"] else "") if (n, p) in last else "-").rjust(10) for p in POLICIES))
    mean = lambda xs: sum(xs) / len(xs)
    for p in POLICIES:
        L = [n for n in ns if (n, p) in last]
        if L:
            print(f"{p.ljust(9)} verbs {len(L):2d}  mean R {mean([got[(n, p)][0] for n in L]):.4f}  return of the first call {mean([got[(n, p)][1][0] for n in L]):+.4f}  "
                  f"mean return of a call {mean([mean(got[(n, p)][1]) for n in L]):+.4f}  mean gain of phi {mean([last[(n, p)]['phi'][-1] - last[(n, p)]['phi'][0] for n in L]):.3f}  done {sum(last[(n, p)]['success'] for n in L)}")
    bad = [(n, a, b) for n in ns for i, a in enumerate(POLICIES) for b in POLICIES[i + 1:] if (n, a) in last and (n, b) in last and got[(n, a)][0] > got[(n, b)][0] + 0.005]
    print("pairs in the wrong order by more than 0.005 (verb, should be less, should be more):", bad)


def try_facts(r) -> dict:
    """One asked verb (a row of verbs.jsonl) in the words of watch()."""
    sig = [q for q in r.get("reward") or [] if isinstance(q, dict) and q.get("phi") is not None]
    phi, T = [float(q["phi"]) for q in sig], [q.get("terms") or {} for q in sig]
    v, ev = RL.verb_of(r), {(e.get("kind"), str(e.get("item")), bool(e.get("own"))) for q in sig[1:] for e in q.get("events") or []}
    own = lambda e: e[2] or e[1] in (str(r.get("item")), f"{r.get('item')}_cap")
    fell = any(e[0] in ("knocked_over", "dropped") and own(e) for e in ev)
    grip = any(t.get("gripped") or t.get("tool_held") or t.get("in_hand") for t in T[1:])
    reached = grip or fell or v["ok"] or any(float(t.get("touch_n") or 0.0) > 0.3 for t in T[1:])
    best = max(phi) - phi[0]
    return {"done": v["ok"], "reached": reached, "gripped": grip, "fell": fell, "others_hit": sum(not own(e) and e[0] in ("knocked_over", "pushed_away", "dropped") for e in ev),
            # came nearer, never touched it, and stayed there to the end: what pays as long as trying costs more than it brings
            "stands_there": not reached and best > 0.05 and phi[-1] > max(phi) - 0.02, "to_and_fro": sum(b < a - 0.05 for a, b in zip(phi, phi[1:])),
            "wrong_done": v["end"] == "done" and not v["ok"], "R": v["R"], "best": best}


def watch(run, by=3) -> dict:
    """{class: [{rounds, tries, done, reached, ..} per `by` rounds]} of the verbs the model was asked for; prints it, with a mark where a share that should not grow does."""
    seen = {}
    for f in sorted((Path(run) / "drivers").glob("*/verbs.jsonl")):
        for r in RL.read_jsonl(f):
            v = RL.verb_of(r) if r.get("verb_class") and r.get("round") is not None else None
            if v and v["asked"] and v["signal"] and v["w"] > 0 and not v["infra"] and v["turns"] and v["start"] == "far":
                seen.setdefault(v["cls"], {}).setdefault(int(r["round"]) // by, []).append(try_facts(r))
    out = {}
    for c, blocks in sorted(seen.items()):
        out[c] = [dict(rounds=f"{b * by}-{b * by + by - 1}", tries=len(xs), **{k: round(sum(float(x[k]) for x in xs) / len(xs), 3) for k in xs[0]}) for b, xs in sorted(blocks.items())]
        for i, o in enumerate(out[c]):
            a = out[c][0]
            o["grows"] = [k for k in ("stands_there", "fell", "others_hit", "to_and_fro", "wrong_done") if i and min(a["tries"], o["tries"]) >= 10 and o[k] - a[k] > 0.15 and o["done"] <= a["done"]]
            print(f"{c:10s} rounds {o['rounds']:7s} tries {o['tries']:4d} | " + "  ".join(f"{k} {o[k]:.2f}" for k in ("done", "reached", "gripped", "fell", "stands_there", "others_hit", "to_and_fro", "wrong_done", "best", "R")) + ("  <-- grows: " + ", ".join(o["grows"]) if o["grows"] else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="fixed policies on live verbs: is the signal in the right order?")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--port", type=int, required=True)
    a.add_argument("--ep")
    a.add_argument("--out", required=True)
    a.add_argument("--verbs", default=",".join(map(str, DOZEN)))
    a.add_argument("--policies", default=",".join(POLICIES))
    a.add_argument("--keep-open", action="store_true")
    a.add_argument("--pre", type=int, default=0, help="with --ep: put the scene into this verb's finished state first")
    a.add_argument("--done", type=int, default=0, help="with --ep: so many verbs of the list are already done in that scene")
    b = sub.add_parser("table")
    b.add_argument("dirs", nargs="+")
    w = sub.add_parser("watch")
    w.add_argument("run")
    w.add_argument("--by", type=int, default=3, help="rounds taken together")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "table":
        table(a.dirs)
    else:
        watch(a.run, max(1, a.by))


if __name__ == "__main__":
    main()
