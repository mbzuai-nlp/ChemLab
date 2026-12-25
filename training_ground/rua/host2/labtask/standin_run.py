"""A whole lab task with NO simulator and NO model: the lab-task driver (run.py) against the in-process stand-in host
(standin_host.py) on the stand-in scene port.  Every verb's step session gets the stand-in reply done(); the verb's verdict comes
from --fail rules (default: every verb succeeds); the end read-out mirrors the text world unless --override says otherwise.
For the offline tests (rua/tests/test_labtask_1220.py) and no-robot smokes.  Its own process: the L6 lab inventory switch is per
process (robot_harness/envs/text/env.py).

    python -m rua.host2.labtask.standin_run --task l6_lab1_gc_monitored_ester --out DIR [--fail CLASS[:ITEM][@NTH]] ...
        [--override NAME=JSON] [--rescore NAME=JSON]
        [--on-fail refuse|stop|assist] [--assist-fail RULE] ... [--start-command C] [--doable FILE.json] [--max-commands N] [--max-verbs N]
        [--grips PATTERN[,PATTERN]] [--hand-over on|off]     (12-22: the items the stand-in body has a recorded grip for; default none)
        [--gate DIR --rounds q1,q2,...]    (12-22: rounds; the stand-in plays the training loop: each round's quota in turn, then stop)

--fail valve            every verb of class valve is judged failed (code <CLASS>_FAILED)
--fail recap:vial_2ml_3 only recaps of that item;  @2 = only its 2nd match;  @2=CARRY_LOST = with this code (a walk: what the hand held fell; =LOST_LATE: fell when the arms went to their waiting posture)
--override NAME=JSON    the scene's end read-out of NAME (e.g. a bottle not at home) - fed into the score
--rescore NAME=JSON     the record also gets the score with this read-out changed (same run; record key 'rescored')"""
from __future__ import annotations

import argparse
import json
import sys
from fnmatch import fnmatchcase
from pathlib import Path


class _Names:
    def __init__(self, spec):
        self.pats = [p for p in str(spec or "").split(",") if p]

    def __contains__(self, name):
        return any(fnmatchcase(str(name), p) for p in self.pats)


def _rules(fails):
    out = []
    for f in fails or []:
        nth = None
        f, _, code = f.partition("=")
        if "@" in f:
            f, nth = f.rsplit("@", 1)
            nth = int(nth)
        cls, _, item = f.partition(":")
        out.append({"cls": cls, "item": item or None, "nth": nth, "seen": 0, "code": code or f"{cls.upper()}_FAILED"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fail", action="append", default=[])
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--rescore", action="append", default=[])
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--on-fail")
    ap.add_argument("--assist-fail", action="append", default=[])
    ap.add_argument("--start-command", type=int, default=0)
    ap.add_argument("--start-verb", type=int, default=0)
    ap.add_argument("--stop-verb", type=int, default=0)
    ap.add_argument("--walk", default="auto")
    ap.add_argument("--doable")
    ap.add_argument("--max-commands", type=int)
    ap.add_argument("--max-verbs", type=int)
    ap.add_argument("--drops", action="store_true", help="the helper finds nothing in the hand after a failed verb")
    ap.add_argument("--grips", default="", help="items the helper can set into the hand (names / shell patterns)")
    ap.add_argument("--hand-over", choices=("on", "off"), default="on")
    ap.add_argument("--gate")
    ap.add_argument("--rounds")
    a = ap.parse_args(argv)
    out = str(Path(a.out).resolve())
    from rua.host2 import step_session as SS

    from . import milestones as MS
    from . import run as LR
    from . import scene_port as SP
    from . import standin_host as SH
    rules, helps = _rules(a.fail), _rules(a.assist_fail)

    def hit(rules, row):
        for r in rules:
            if row.get("verb_class") == r["cls"] and (r["item"] is None or row.get("item") == r["item"]):
                r["seen"] += 1
                if r["nth"] is None or r["seen"] == r["nth"]:
                    return r
        return None

    def verdict(row):
        r = hit(rules, row)
        return True if r is None else {"code": r["code"], "message": f"(stand-in) the {r['cls']} step was judged failed"}

    over = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.override)}
    port = SP.StandInPort(verdict=verdict, overrides=over)
    port.assist_fails = lambda s: "(stand-in) the helper could not do it" if hit(helps, s) else None
    port.keeps = not a.drops
    port.grips = _Names(a.grips)
    host = SH.StandInHost(port, out + "/host")
    keep = {}

    def on_start(s):
        port.world = lambda: s.world
        keep["s"] = s
    from . import doable as DO
    opts = dict(on_fail=a.on_fail, start_command=a.start_command, start_verb=a.start_verb, stop_verb=a.stop_verb, walk=a.walk, impossible=DO.impossible(a.doable, a.task) if a.doable else None,
                max_commands=a.max_commands, max_verbs=a.max_verbs, hand_over=a.hand_over != "off")
    if a.gate:
        import threading
        import time

        from . import gate as GT
        gd, got = Path(a.gate), []
        gd.mkdir(parents=True, exist_ok=True)

        def loop():                                    # the training loop's side of the rounds
            for k, q in enumerate([int(x) for x in a.rounds.split(",")], 1):
                GT.write_json(gd / "gate.json", {"round": k, "quota_verbs": q, "state": "run"})
                while True:
                    p = GT.read_json(Path(out) / "progress.json") or {}
                    if p.get("round") == k and p.get("state") == "waiting":
                        break
                    time.sleep(0.01)
                got.append({k_: p.get(k_) for k_ in ("round", "verbs_in_round", "assisted_in_round", "verbs_total", "episode", "command")})
            GT.write_json(gd / "gate.json", {"round": k, "quota_verbs": 0, "state": "stop"})
        th = threading.Thread(target=loop, daemon=True)
        th.start()
        end = GT.drive(host, a.task, lambda _st: SS.StandIn(["```python\ndone()\n```"]), out_dir=out, gate_dir=str(gd), on_start=on_start,
                       log=lambda m: None, **dict(opts, on_fail=a.on_fail or "assist"))
        th.join(timeout=10)
        host.others_said()
        print(json.dumps({"rounds": got, "end": end}, default=str))
        return 0
    rec = LR.run_labtask(host, a.task, lambda _st: SS.StandIn(["```python\ndone()\n```"]), out_dir=out, on_start=on_start,
                         stop_on_fail=a.stop_on_fail, log=lambda m: None, **opts)
    rec["port_assists"] = [{"specs": [s.get("k") for s in x["specs"]], "holding": x["holding"], "mirror": len(x["mirror"]), "hand_over": x["hand_over"]} for x in port.assists]
    rec["host_rows"] = host.rows
    rec["port_rows"] = len(port.rows)
    if a.rescore:
        s = keep["s"]
        ro = dict(rec.get("end_readout") or {})
        ro.update({k: json.loads(v) for k, v in (x.split("=", 1) for x in a.rescore)})
        check = json.loads((Path(out) / "chemlab" / "run" / "check.json").read_text())
        rec["rescored"] = MS.score(s.task, check, s.world, ro)
    (Path(out) / "labtask.json").write_text(json.dumps(rec, indent=1, default=str))
    host.others_said()
    print(json.dumps({"end": rec.get("end"), "task_finished": rec.get("task_finished"), "score": (rec.get("score") or {}).get("score"),
                      "failed_at": rec.get("failed_at")}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
