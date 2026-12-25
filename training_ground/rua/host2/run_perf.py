"""where the wall time of a host2 action goes.  Drives a host one call at a time (no model, no stored program: the
actions are given on the command line) and appends every call, its outcome and - on a host started with
RH_ENV=rua/host2/diag/env_perf.sh - the time split of the action to rua/host2/checks/<body>_perf1_<tag>.jsonl.

    python -m rua.host2.run_perf PORT BODY TAG reset STEP_ID          open an episode; the reset's own wall-time split is logged
    python -m rua.host2.run_perf PORT BODY TAG act '<action json>'     one action + its time split (ms per physics step, by part)
    python -m rua.host2.run_perf PORT BODY TAG steps N                 N physics steps at rest + their time split (timed hosts only)
    python -m rua.host2.run_perf PORT BODY TAG mode timers|off
    python -m rua.host2.run_perf PORT BODY TAG check | close | state | note '<text>'
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from rua.host2.client import Client, HostError

CHECKS = Path(__file__).resolve().parent / "checks"
KEEP = ("control", "status", "reason", "message", "steps", "sim_s", "wall_s", "env_step", "station", "u_m", "v_m", "pos_err_mm", "rot_err_deg",
        "contact_by", "contact_on", "contact_with", "contact_value", "contact_force_n", "contact_limit", "touch_force_n", "hold_force_n",
        "hold_peak_n", "hold_end_n", "end_past_face_mm", "lateral_mm", "pressed", "base_err_mm", "contact_peak_n", "contact_peak_body_n", "phases",
        "base_yaw_err_deg")
GROUPS = (                                                   # the report's columns: timer names -> part of a physics step
    ("physx_step", ("physx.step",)),
    ("scene_write_update", ("scene.write", "scene.update", "proxy.step", "asset.object_write", "asset.object_update", "proxy.supports")),
    ("body_controller", ("body._step", "body._tick", "body.carry_write", "body.read_state", "body.ik_jacobian", "body.ik_solve", "body.hand_pose",
                         "body.balance", "body.ik_model_plan", "body.plan", "body.plan_timing", "body.apply_targets", "body.ik", "body.com",
                         "body.hand_meas", "body.refs", "body.check_goal", "asset.articulation_write_data_to_sim", "asset.articulation_update",
                         "body.observe", "act")),
    ("contact_reading", ("contact_views.net", "contact_views.matrix", "contact_report.pairs", "body.contact_rule", "body.contact_rule_body",
                         "body.ext_force", "body.gripped", "body.holding", "body.held_loads", "body.arm_partner", "body.watch0", "body.grip_load",
                         "ses.hits")),
    ("host2_per_env_step", ("proxy.post", "post.semantics", "post.step_hook", "post.dclamps", "post.diverged_test", "post.cap_filter",
                            "ses.on_env_step", "ses.readout")),
)


def split(perf: dict, dt: float) -> dict:
    """The timers of one action as ms per physics step by part, the steps per simulated second and the real-time factor."""
    n, rows = perf.get("physics_steps") or 0, perf.get("rows") or {}
    if not n:
        return {"physics_steps": 0}
    used, out = set(), {}
    for g, names in GROUPS:
        out[g] = round(sum(rows[k]["self_s"] for k in names if k in rows) * 1000.0 / n, 3)
        used |= set(names)
    out["other"] = round(sum(v["self_s"] for k, v in rows.items() if k not in used) * 1000.0 / n, 3)
    tot = sum(v["self_s"] for v in rows.values())
    out["total_ms_per_physics_step"] = round(tot * 1000.0 / n, 3)
    out["physics_steps"] = n
    out["physics_steps_per_sim_s"] = round(1.0 / dt, 1)
    out["wall_per_sim_s"] = round(tot / (n * dt), 2)        # > 1: slower than real time
    out["top"] = {k: v["self_ms_per_physics_step"] for k, v in list(rows.items())[:9]}
    return out


class Log:
    def __init__(self, port, body, tag):
        self.c, self.body, self.tag = Client(int(port)), body, tag
        self.path = CHECKS / f"{body}_{os.environ.get('RUN_PERF_PREFIX', 'perf1')}_{tag}.jsonl"   # (an earlier check runs: RUN_PERF_PREFIX=an earlier check)
        self.ep, self.dt = None, None
        if self.path.exists():
            for ln in self.path.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("ep"):
                    self.ep = r["ep"]
                if r.get("physics_dt_s"):
                    self.dt = r["physics_dt_s"]
                if r.get("what") in ("close", "reset_refused"):
                    self.ep = None

    def put(self, what, **kw):
        rec = {"t": time.strftime("%H:%M:%S"), "what": what, **kw}
        CHECKS.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str)[:2600], flush=True)
        return rec

    def perf(self, clear=True, mode=None):
        try:
            return self.c.post("/rua/x/perf", {"clear": clear, **({"mode": mode} if mode else {})})
        except HostError:
            return None

    def reset(self, sid):
        self.perf()
        t = time.time()
        try:
            r = self.c.post("/rua/reset", {"step_task": sid})
        except HostError as e:
            self.put("reset_refused", step=sid, error=e.body, wall_s=round(time.time() - t, 1))
            return None
        self.ep = r["ep"]
        st = r.get("state") or {}
        self.dt = st.get("physics_dt_s")
        rs = r.get("reset") or {}
        sw = rs.get("swap") or {}
        p = self.perf()
        self.put("reset", step=sid, ep=self.ep, wall_s=round(time.time() - t, 1), physics_dt_s=self.dt,
                 reset={k: v for k, v in rs.items() if k != "swap" and len(json.dumps(v, default=str)) < 300}, speed=rs.get("speed"),
                 swap={k: v for k, v in sw.items() if k not in ("spawn", "handover")}, held_at_start=r.get("held_at_start"),
                 split=split(p, self.dt) if p and self.dt else None, walls=(p or {}).get("walls"))
        return r

    def act(self, a):
        self.perf()
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.put("act", action=a, error=e.body, wall_s=round(time.time() - t, 1))
            return None
        o, st = r["outcome"], r.get("state") or {}
        p = self.perf()
        rec = {"action": a, "outcome": {k: o.get(k) for k in KEEP if k in o}, "over": st.get("over")}
        if p and p.get("physics_steps") and self.dt:
            rec["split"] = split(p, self.dt)
        if p and p.get("walls"):
            rec["walls"] = p["walls"]
        if p and isinstance(p.get("fastpaths"), dict) and p["fastpaths"].get("calls"):
            rec["fastpaths"] = p["fastpaths"]
        if p and p.get("gc"):
            rec["gc"] = p["gc"]
        self.put("act", **rec)
        return r

    def steps(self, n):
        self.perf()
        r = self.c.post("/rua/x/perf_steps", {"ep": self.ep, "n": int(n)})
        p = self.perf()
        self.put("steps", n=int(n), wall_s=r.get("wall_s"), split=split(p, self.dt) if p and self.dt else None)


def main(argv):
    port, body, tag, cmd = argv[0], argv[1], argv[2], argv[3]
    L = Log(port, body, tag)
    if cmd == "reset":
        L.reset(argv[4])
    elif cmd == "act":
        L.act(json.loads(argv[4]))
    elif cmd == "steps":
        L.steps(argv[4])
    elif cmd == "mode":
        L.put("mode", mode=argv[4], was=(L.perf(mode=argv[4]) or {}).get("mode"))
    elif cmd == "py":
        L.put("py", result=L.c.post("/rua/x/py", {"ep": L.ep, "code": open(argv[4]).read()}))
    elif cmd == "sampler":
        L.put("sampler", on=L.c.post("/rua/x/perf", {"sampler": argv[4] == "on"}).get("sampler"))
    elif cmd == "ubench":
        L.put("ubench", result=L.c.post("/rua/x/ubench", {"ep": L.ep, "gc_test": len(argv) > 4 and argv[4] == "gc"}))
    elif cmd == "note":
        L.put("note", text=argv[4])
    elif cmd in ("check", "close", "state"):
        path = {"check": "/rua/check", "close": "/rua/close", "state": "/rua/observe"}[cmd]
        t = time.time()
        try:
            r = L.c.post(path, {"ep": L.ep})
        except HostError as e:
            L.put(cmd, error=e.body)
            return
        keep = {k: r.get(k) for k in ("readout", "sim_s", "wall_s")} if cmd != "state" else \
            {"hands": {h: {k: v.get(k) for k in ("xyz", "holding")} for h, v in (r.get("state") or {}).get("hands", {}).items()},
             "base": (r.get("state") or {}).get("base")}
        L.put(cmd, result=keep, wall_s=round(time.time() - t, 1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
