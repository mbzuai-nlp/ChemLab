"""One whole task on a host2 host, step after step through the step session (12-19; the body-neutral successor of the parked
rua/wholetask run / verb_session in the parking folder _parked/): /rua/reset at the task's first step -> the model works the step
(rua/host2/step_session.py StepSession) -> /rua/next (the step judged by its own pack; the next step opens on the scene as it
is) -> ... -> TASK_FINISHED or a cap -> /rua/close.  The record (<out>/wholetask.json) carries each step's session record and
the host's step verdicts.

    python -m rua.host2.wholetask task  --port P --step FIRST_STEP_ID --model MODEL --out DIR [--max-steps N] [--turns T]
    python -m rua.host2.wholetask verb  --port P --meta META.json --row-out ROW.json --model MODEL [--turns T]
        (an episode the chemlab executor already attached on the live scene: no reset, no next; robot_harness/executors/rua.py)
    python -m rua.host2.wholetask labtask --port P --task L6_TASK --model MODEL --out DIR [--terminal gold | planner:MODULE:FACTORY]
                                      [--turns T] [--max-commands N] [--max-verbs N] [--on-fail refuse | stop | assist]
                                      [--start-command C | --start-verb N] [--doable BODY | FILE.json | off] [--gate GATE_DIR]
                                      [--walk auto | model] [--hand-over on | off]
        (12-20 lab-level task, no step index: the chemlab terminal runs the task; each robot verb is one step on the room scene;
        rua/host2/labtask/run.py)

MODEL: claude_code | local_qwen (rua.vlm.backends: a paid / served model - only when the project runs one) | standin:REPLIES.json
(a list of replies) | spool:DIR (no model: each prompt is written to DIR/prompt_<k>.txt and the reply is read from DIR/reply_<k>.txt
- a person or a test writes it; for no-model smokes only)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from rua.host2 import step_session as SS
from rua.host2.client import Client, HostError


class Spool:
    """No-model stand-in: prompt k goes to DIR/prompt_k.txt, the reply is waited for in DIR/reply_k.txt."""
    provider, model = "spool", "no-model"

    def __init__(self, d, timeout_s=6 * 3600.0, poll_s=2.0):
        self.d, self.timeout_s, self.poll_s, self.k = Path(d), float(timeout_s), float(poll_s), 0
        self.d.mkdir(parents=True, exist_ok=True)
        while (self.d / f"prompt_{self.k + 1}.txt").exists():      # a new driver on the same spool goes on after the last prompt
            self.k += 1

    def generate(self, contents, system=None, purpose=None):
        self.k += 1
        parts = []
        for c in contents:
            if isinstance(c, dict) and isinstance(c.get("jpeg"), bytes):
                f = self.d / f"picture_{self.k}_{sum(p.startswith('(picture') for p in parts) + 1}.jpg"
                f.write_bytes(c["jpeg"])
                parts.append(f"(picture: {f.name})")
            else:
                parts.append(str(c))
        (self.d / f"prompt_{self.k}.txt").write_text("\n\n".join(parts))
        if self.k == 1 and system:
            (self.d / "system.txt").write_text(system)
        if system and system != getattr(self, "_last_system", None):
            # 12-21 (labtask3): the system text changes with the verb's class (the body's manual + the class's success rule); each new
            # one is kept next to the prompt that first used it, so a saved prompt can be shown with what the model read with it
            (self.d / f"system_{self.k}.txt").write_text(system)
            self._last_system = system
        rp = self.d / f"reply_{self.k}.txt"
        t0, told = time.time(), 0.0
        while not rp.exists():
            if time.time() >= told:          # said at once and then every minute: nobody waits without knowing for what
                print(f"waiting for {rp} since {(time.time() - t0) / 60:.0f} min; without it this step is given up after {self.timeout_s / 3600:.0f} h (Ctrl-C ends the program)", file=sys.stderr, flush=True); told = time.time() + 60
            if time.time() - t0 > self.timeout_s:
                return type("Reply", (), {"text": "```python\ndone()\n```"})()
            time.sleep(self.poll_s)
        time.sleep(0.2)
        return type("Reply", (), {"text": rp.read_text()})()


def make_model(spec: str):
    if spec.startswith("standin:"):
        return SS.StandIn(json.loads(Path(spec.split(":", 1)[1]).read_text()))
    if spec.startswith("spool:"):
        return Spool(spec.split(":", 1)[1])
    if spec in ("nothing", "random"):                  # 12-22: the no-model baselines of rua/rl_lab/evaluate.py
        from rua.rl_lab.example_random import Baseline
        return local_budgets(Baseline(spec))
    if spec.startswith("rl:"):                         # 12-21 an RL rollout: the local served model, every call kept as a sample
        from rua.rl_lab.policy import RLPolicy         # (rl:OUT_DIR; rua/rl_lab)
        return local_budgets(RLPolicy(os.path.abspath(spec.split(":", 1)[1])))
    from rua.vlm import backends as VB                 # a real model: only when the project runs one
    vlm = VB.make_vlm(VB.backend_name(spec), caller="INT", purpose="react")
    if VB.backend_name(spec) == "local_qwen":
        local_budgets(vlm)
    return vlm


# driver-side budgets of a local-model run (not lab rules): model calls and wall s (model + robot) per step / verb.
# Env RUA_LOCAL_VERB_CALLS, RUA_LOCAL_VERB_WALL_S (0 = no wall cap).  Read by step_session.StepSession.run.  Reply length cap
# RUA_LOCAL_REPLY_TOKENS (12-20 runs: 400-1,500 tokens a reply is usual; 1 of 201 ran to 8,192 in 47 s, a runaway).
LOCAL_VERB_CALLS, LOCAL_VERB_WALL_S, LOCAL_REPLY_TOKENS = SS.TURNS, 1800.0, 4096


def local_budgets(vlm):
    vlm.verb_calls = int(os.environ.get("RUA_LOCAL_VERB_CALLS") or LOCAL_VERB_CALLS)
    vlm.verb_wall_s = float(os.environ.get("RUA_LOCAL_VERB_WALL_S") or LOCAL_VERB_WALL_S) or None
    vlm.max_tokens = int(os.environ.get("RUA_LOCAL_REPLY_TOKENS") or LOCAL_REPLY_TOKENS)
    return vlm


def run_task(client, first_step: str, model_for, *, out_dir, max_steps=None, turns=SS.TURNS, log=print) -> dict:
    """reset -> (session, next)* -> close.  model_for(start_reply) -> the model of that step.  -> the whole-task record."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"first_step": first_step, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": [], "end": None}
    t0 = time.time()

    def save():
        rec["wall_s"] = round(time.time() - t0, 1)
        (out / "wholetask.json").write_text(json.dumps(rec, indent=1, default=str))

    try:
        start = client.post("/rua/reset", {"step_task": first_step})
    except HostError as e:
        rec["end"], rec["error"] = "reset_refused", e.body
        save()
        return rec
    ep = rec["ep"] = start["ep"]
    rec["body"], rec["speed"] = start.get("body"), (start.get("reset") or {}).get("speed")
    link = SS.HostLink(client, ep)
    info = client.get("/rua/info")
    while True:
        ses = SS.StepSession(link, start, model_for(start), turns=turns, out_dir=str(out / "sessions"), log=log, info=info)
        r = ses.run()
        rec["steps"].append({"step_task": start["step_task"], "n": start.get("n"), "verb_class": start.get("verb_class"),
                             "instruction": start.get("instruction"), "session": {k: v for k, v in r.items() if k != "timing"}})
        save()
        if r.get("error"):
            rec["end"] = "infra_error"
            break
        if max_steps is not None and len(rec["steps"]) >= int(max_steps):
            rec["end"] = "max_steps"
            break
        try:
            start = client.post("/rua/next", {"ep": ep})
        except HostError as e:
            code = (e.body or {}).get("error") if isinstance(e.body, dict) else None
            rec["end"] = "task_finished" if code == "TASK_FINISHED" else "next_refused"
            rec["next_error"] = e.body
            break
    try:
        closed = client.post("/rua/close", {"ep": ep})
        rec["host_steps"] = closed.get("steps")
        rec["task_finished"] = closed.get("task_finished")
        rec["last_readout"] = closed.get("readout")
    except HostError as e:
        rec["close_error"] = e.body
    save()
    return rec


def run_verb(client, meta: dict, model, *, turns=SS.TURNS, out_dir=None, log=print) -> dict:
    """One robot verb of a chemlab whole-task run, on the episode the executor attached (no reset, no next): the step session on it;
    the executor detaches (closes) and commits by the read-out."""
    link = SS.HostLink(client, meta["ep"])
    st = link.observe().get("state") or {}
    start = {"ep": meta["ep"], "step_task": meta["id"], "verb_class": meta["verb_class"], "instruction": meta["instruction"],
             "facts": meta.get("facts"), "state": st}
    r = SS.StepSession(link, start, model, turns=turns, out_dir=out_dir, log=log).run()
    return dict(r, end=("infra_error" if r.get("error") else ("done" if r.get("done_called") else r.get("end"))))


def body_of_host(client):
    """The body name the host serves (its /rua/info or /rua/health), for its doable file."""
    for path in ("/rua/info", "/rua/health"):
        try:
            b = client.get(path).get("body")
        except Exception:  # noqa: BLE001 - a host that is not up yet: asked again at the next verb
            b = None
        if isinstance(b, str) and b:
            return b
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("task", "verb", "labtask"))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--step")
    ap.add_argument("--out")
    ap.add_argument("--meta")
    ap.add_argument("--row-out")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--turns", type=int, default=SS.TURNS)
    ap.add_argument("--task", help="labtask: the lab-level task id (instead of a first step id)")
    ap.add_argument("--terminal", default="gold", help="labtask: gold (the recorded command list) | planner:MODULE:FACTORY")
    ap.add_argument("--stop-on-fail", action="store_true", help="labtask: stop at the first robot verb judged failed")
    ap.add_argument("--max-commands", type=int)
    ap.add_argument("--timing-aid-commit-failed", action="store_true",
                    help="labtask, TIMING AID ONLY (not a training mode): a verb judged failed is recorded, the command's other verbs still run "
                         "and the text world commits the command anyway, so one rollout times every verb of the task")
    ap.add_argument("--cmd-timeout-s", type=int,
                    help="labtask: a command's wall time OUTSIDE robot verbs (default 600 s); the shell's fixed limit is lifted, the "
                         "driver derives each command's limit from its robot verbs (labtask/shellkeep.py) and a stopped command never "
                         "loses the shell's functions / variables")
    ap.add_argument("--verb-cap-s", type=int, help="labtask: wall cap of one robot verb inside a command (default 3600 s)")
    ap.add_argument("--wall-s", type=float, help="labtask: the episode's wall budget; checked between commands, the task is then judged "
                                                 "as it stands (an RL rollout's length; default none)")
    ap.add_argument("--on-fail", choices=("refuse", "stop", "assist"),
                    help="labtask: what follows a verb judged failed: refuse (default: the command is refused, as in the lab), stop (the "
                         "episode ends), assist (the scene is put into the verb's finished state and the task goes on; the verb stays "
                         "failed) - rua/rl_lab/CONTRACT.md section 4")
    ap.add_argument("--start-command", type=int, default=0, help="labtask: the commands before this one are done by assistance, not by the model")
    ap.add_argument("--start-verb", type=int, default=0, help="labtask: the same, by the verb's place in the task's verb list (1 = the first)")
    ap.add_argument("--doable", default="auto", help="labtask, on-fail assist: verbs the body cannot do are not asked of the model "
                                                     "(rua/rl_lab/doable/<body>.json; auto = the host's body, off = ask every verb)")
    ap.add_argument("--stop-verb", type=int, default=0, help="labtask: the episode ends before the N-th robot verb (evaluation: one stretch per simulator)")
    ap.add_argument("--start-seed", type=int, help="labtask: the task's own glassware dealt anew among its start places (room/starts.py); default: as written")
    ap.add_argument("--episodes", type=int, help="labtask --gate: the driver ends after so many whole episodes (default: it starts the task again)")
    ap.add_argument("--max-verbs", type=int, help="labtask: the episode ends after so many verbs asked of the model")
    ap.add_argument("--walk", choices=("auto", "model"), default="auto",
                    help="labtask: who does the verbs of class base: the driver itself (default: walks are placed, there is nothing to learn; "
                         "rua/rl_lab/CONTRACT.md section 2a) or the model")
    ap.add_argument("--hand-over", choices=("on", "off"), default="on",
                    help="labtask: an item the robot did not get into its hand (a failed pick, one lost on a walk) is set into the hand by the "
                         "helper, held by the fingers alone, so the verbs with it in the hand are asked (default); off: it stays with the helper "
                         "and those verbs are not asked - rua/host2/labtask/assist.py")
    ap.add_argument("--gate", help="labtask: rounds of a training loop in one long-lived process (rua/host2/labtask/gate.py)")
    a = ap.parse_args(argv)
    if a.out:
        os.environ.setdefault("RUA_RESULTS", os.path.abspath(a.out))
    c = Client(a.port)
    if a.mode == "labtask":
        from rua.host2.labtask import run as LR
        if not a.task or not a.out:
            ap.error("labtask needs --task and --out")
        if not a.gate:                                 # by hand: said at once and plainly; a training's driver (--gate) goes on as it does
            try:
                c.get("/rua/health")
            except OSError as e:
                room = a.task[3:7] if a.task.startswith("l6_lab") else "lab1"
                print(f"No simulator answers at {c.url} ({getattr(e, 'reason', e)}). Start one first (README.md, step 2; the numbers are slot, card, port):  "
                      f"RL_LAB=room:{room} rua/rl_lab/host_up.sh 1 0 {a.port}", file=sys.stderr)
                return 4
            except Exception:  # noqa: BLE001 - something answers there; what is wrong with it shows as before
                pass
        spec = a.model
        if spec.split(":", 1)[0] in ("standin", "spool", "rl"):          # the driver works from chemlab's root: paths made absolute first
            spec = spec.split(":", 1)[0] + ":" + os.path.abspath(spec.split(":", 1)[1])
        model = make_model(spec)
        on_fail = a.on_fail or ("stop" if a.stop_on_fail else "assist" if a.gate else "refuse")
        from rua.host2.labtask import doable as DO
        doable = None if a.doable == "off" or on_fail != "assist" else DO.impossible((lambda: body_of_host(c)) if a.doable == "auto" else a.doable, a.task)
        common = dict(terminal=a.terminal, turns=a.turns, max_commands=a.max_commands, timing_aid_commit_failed=a.timing_aid_commit_failed,
                      cmd_timeout_s=a.cmd_timeout_s, verb_cap_s=a.verb_cap_s, budgets={"wall_s": a.wall_s} if a.wall_s else None,
                      start_command=a.start_command, start_verb=a.start_verb, stop_verb=a.stop_verb, walk=a.walk, start_seed=a.start_seed,
                      hand_over=a.hand_over != "off")
        if a.gate:
            from rua.host2.labtask import gate as GT
            out = GT.drive(c, a.task, lambda _s: model, out_dir=os.path.abspath(a.out), gate_dir=os.path.abspath(a.gate), on_fail=on_fail,
                           impossible=doable, port=a.port, max_verbs=a.max_verbs, episodes=a.episodes, **common)
            print(json.dumps(out, default=str))
            return 0 if out.get("state") in ("stopped", "done") else 3
        rec = LR.run_labtask(c, a.task, lambda _s: model, out_dir=os.path.abspath(a.out), on_fail=on_fail, impossible=doable,
                             max_verbs=a.max_verbs, **common)
        print(json.dumps({k: rec.get(k) for k in ("ep", "end", "task_finished", "failed_at", "wall_s")}
                         | {"score": (rec.get("score") or {}).get("score"), "score_text": (rec.get("score") or {}).get("score_text")},
                         default=str))
        return 0
    if a.mode == "task":
        model = make_model(a.model)
        rec = run_task(c, a.step, lambda _s: model, out_dir=a.out, max_steps=a.max_steps, turns=a.turns)
        print(json.dumps({k: rec.get(k) for k in ("ep", "end", "task_finished", "host_steps", "wall_s")}, default=str))
        return 0
    meta = json.loads(Path(a.meta).read_text())
    row = run_verb(c, meta, make_model(a.model), turns=a.turns, out_dir=str(Path(a.row_out).parent))
    Path(a.row_out).write_text(json.dumps(row, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
