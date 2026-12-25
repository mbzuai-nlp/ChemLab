"""loop_dry.py - the whole training loop without a simulator: real prompts, the real gate, client, reward tool, trainer and server.

    python loop_dry.py run --run RUN --policy URL --train-cards 5 [--slots 24] [--rounds 4] [--lr 1e-4] [--src OLD/samples.jsonl] [loop.py options]
    python loop_dry.py driver --run RUN --slot 3 | ensure --run RUN        (started by it)

Each stand-in driver is a process that does what an env driver does (rua/host2/labtask/gate.py): it waits for the round, asks the served
policy with prompts of hand verbs from an earlier round (their pictures included), and appends verbs.jsonl.  Only the judge is a toy:
a reply with a code block brings the verb forward, a short one more than a long one (phi of CONTRACT section 1), so the right direction
is known: shorter replies that still hold code.  `ensure` stands in for fleet.py ensure: it starts again what has died."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
PY_SIM = WH.SIM_PY
SRC = os.environ.get("RL_DRY_SAMPLES") or ""             # samples.jsonl of a round that was played
HAND = ("door", "press", "pick", "place", "uncap", "recap", "pour", "valve", "pipette")          # walks are not trained (CONTRACT section 2a)


def toy_gain(reply, tokens, full=600):
    """how far one reply brings the verb: nothing without code, 0.1 .. 0.6 with it, more the shorter it is."""
    return 0.0 if "```python" not in reply else 0.1 + 0.5 * (1 - min(tokens, full) / full)


def prompts(src, out, n_verbs, turns, seed=0):
    """n_verbs hand verbs of an earlier round with their first turns, one line per verb."""
    by = {}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        m = r["meta"]
        if m.get("verb_class") in HAND and int(m.get("turn") or 1) <= turns:
            by.setdefault((m.get("ep"), m.get("step_task")), {})[int(m.get("turn") or 1)] = r
    whole = [v for v in by.values() if 1 in v and len(v) == max(v)]
    random.Random(seed).shuffle(whole)
    with open(out, "w", encoding="utf-8") as f:
        for k, v in enumerate(whole[:n_verbs]):
            f.write(json.dumps({"k": k, "cls": v[1]["meta"]["verb_class"], "turns": [v[t]["messages"] for t in sorted(v)]}, ensure_ascii=False) + "\n")
    return min(n_verbs, len(whole))


def contents(messages):
    out = []
    for m in messages:
        for b in m["content"] if isinstance(m["content"], list) else []:
            out.append(b["text"] if b["type"] == "text" else {("png" if b["path"].endswith("png") else "jpeg"): Path(b["path"]).read_bytes()})
    return out


def driver(run, slot, plan):
    from rua.host2.labtask.gate import Gate
    from rua.rl_lab.policy import RLPolicy
    out = Path(run) / "drivers" / f"slot{slot}"
    g, model = Gate(run / "gate", out, port=0), RLPolicy(out, base_url=plan["policy"], max_tokens=plan["max_tokens"])
    verbs = [json.loads(x) for x in open(run / "prompts.jsonl", encoding="utf-8")]
    rng, ex = random.Random(slot), SimpleNamespace(n_verb=0, paused_since=None, paused_s=0.0, stopping=None)
    i = int(g.p.get("n") or slot * 3)
    g.save(episode=g.p["episode"] + 1, ep=f"dry_{slot}_{g.p['episode'] + 1}", state="running")
    while True:
        v = verbs[i % len(verbs)]
        spec, ctx = {"instruction": f"{v['cls']} verb {v['k']}", "k": f"{ex.n_verb}"}, SimpleNamespace(step=v["k"])
        ex.n_verb = i
        if rng.random() < 0.3:                                   # an automatic walk: no model call, not part of the quota
            g.verb({"step": v["k"], "instruction": "Move the robot to X", "verb_class": "base", "by": "auto", "n": i, "k": f"w{i}", "verdict": {"success": True}, "turns": 0})
        if not g(ex, spec, ctx):
            break
        model.context(**g.marks(spec, ctx, None))
        phi, rew, t0 = 0.0, [{"turn": 0, "phi": 0.0, "events": []}], time.time()
        for t, msgs in enumerate(v["turns"], 1):
            model.tag(step_task=f"dry_{slot}_{i}", verb_class=v["cls"], turn=t)
            r = model.generate(contents(msgs), system=msgs[0]["content"] if isinstance(msgs[0]["content"], str) else None, max_tokens=plan["max_tokens"])
            time.sleep(rng.uniform(0.5, 1.0) * plan["sim_s"])    # the robot moves
            phi = min(1.0, phi + toy_gain(r.text, r.output_tokens))
            rew.append({"turn": t, "phi": 1.0 if phi >= 0.8 else round(phi, 4), "events": []})
            if phi >= 0.8:
                break
        ok = phi >= 0.8
        g.verb({"step": v["k"], "instruction": spec["instruction"], "verb_class": v["cls"], "n": i, "k": spec["k"], "turns": len(rew) - 1, "reward": rew, "t0": t0,
                "wall_s": round(time.time() - t0, 1), "verdict": {"success": ok, "code": "DONE" if ok else "NOT_YET", "ep_step": f"dry_{slot}_{i}"}, "model_waited_s": model.waited_s})
        i += 1
    g.save(state="stopped")


def ensure(run):
    plan = json.loads((run / "fleet.json").read_text())
    for s in plan["slots"]:
        d = run / "drivers" / f"slot{s}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.kill(int((d / "driver.pid").read_text()), 0)
            continue
        except (OSError, ValueError):
            pass
        p = subprocess.Popen([PY_SIM, "-B", str(HERE / "loop_dry.py"), "driver", "--run", str(run), "--slot", str(s)], cwd=str(REPO), stdout=open(d / "driver.log", "a"),
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO)))
        (d / "driver.pid").write_text(str(p.pid))
        print(f"{time.strftime('%H:%M:%S')} slot {s}: driver {p.pid} started", flush=True)


def stop_drivers(run):
    for f in sorted((run / "drivers").glob("slot*/driver.pid")):
        pid = int(f.read_text())
        try:
            if "loop_dry.py" in Path(f"/proc/{pid}/cmdline").read_text():
                os.kill(pid, 15)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "driver", "ensure", "stop"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--slot", type=int)
    ap.add_argument("--slots", type=int, default=24)
    ap.add_argument("--policy", default="http://127.0.0.1:18990/v1")
    ap.add_argument("--train-cards", default="5")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--verbs", type=int, default=24)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--sim-s", type=float, default=4.0)
    a, rest = ap.parse_known_args()
    run = Path(a.run).resolve()
    if a.mode == "driver":
        return driver(run, a.slot, json.loads((run / "fleet.json").read_text())["dry"])
    if a.mode == "ensure":
        return ensure(run)
    if a.mode == "stop":
        return stop_drivers(run)
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "prompts.jsonl").is_file():
        print("verbs", prompts(a.src, run / "prompts.jsonl", a.verbs, a.turns))
        (run / "fleet.json").write_text(json.dumps({"slots": {str(i): {} for i in range(a.slots)}, "dry": {"policy": a.policy, "max_tokens": a.max_tokens, "sim_s": a.sim_s}}))
    cmd = [sys.executable, "-B", str(HERE / "loop.py"), "--run", str(run), "--policy", a.policy, "--train-cards", a.train_cards, "--ensure-s", "15",
           "--ensure", f"{PY_SIM} -B rua/rl_lab/loop_dry.py ensure --run {run}", *rest]
    try:
        return subprocess.run(cmd, cwd=str(REPO)).returncode
    finally:
        stop_drivers(run)


if __name__ == "__main__":
    sys.exit(main())
