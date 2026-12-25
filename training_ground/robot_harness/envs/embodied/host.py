"""Embodied env host: one Isaac process that serves chemlab episodes whose robot verbs run physically.

Run it from a freeze snapshot of the embodied training ground, through the shared GPU launcher (see launch.sh):

    run_frozen.py SNAP robot_harness/envs/embodied/host.py --port 18960 --out RUN_DIR [--executor scripted|vla|lowlevel]
        [--gestures] [--frames placeholder|none] [--vla_url http://127.0.0.1:30160] [--host_h7]

What it reuses, unchanged: the freeze's batch runner ``scripts/chemlab_embodied_batch.py`` is loaded as a module (exactly as the
acceptance sweeps' ``sweep_compat/sweep_batch.py`` loads it: same argument set, same AppLauncher, same scene / executor classes, same
embodied-gold shim and plug-in chain, same import placeholders), so a scene built here is the scene the recorded sweep rows ran.
Per episode:

  1. ``reset(task_id, gold_shim=...)``: the shim on (gold runs: the embodied-gold plug-ins inject their set-down / clamp / door moves
     at chemlab's core, as in every sweep) or off (agents: they must find the method themselves; physics refuses); the pre-pass;
     then ``ChemLabEnv.reset`` (the same text env, persistent shell, budgets and reward as the text harness).
  2. ``on_prefix_done``: on the main thread the task's Isaac scene is built (WorldSpec from the world + the gold's world trace for the
     spawn set, IntegratedScene, env cfg, gym env, IntegratedExecutor, settle, attach_world) and the harness executor
     (scripted / vla / lowlevel) is bound to it and installed on ``LabWorld.executor`` through ``executors.base.install``.
  3. ``step``: the agent's shell command runs; every robot verb reaches Isaac through chemlab's hook (socket thread -> WorldHook ->
     executor -> main-thread queue).  ``info['physical']`` lists each executor call of the turn (verb, code, sim s).
  4. done (submit / budget): ChemLabEnv's checker on the ledger the physics wrote.

HTTP API (JSON, same shape as text_rl/env_server.py, one episode at a time):
    GET  /health, /tools
    POST /reset   {task_id, gold_shim?: bool, start_frac?, world_seed?}  -> {ep, obs, info}
    POST /step    {ep, action}                      -> {obs, done, reward, info}   (info: exit, lab_time_s, physical, result ...)
    POST /finish  {ep}                              -> {reward, result, physical_rows, summary}   (forced submit if still open)
    POST /look    {ep, target?}                     -> {frames: [...]}   (frames written under the episode dir)
    POST /lowlevel {ep, tool, args}                 -> lowlevel profile tools (move_robot / gripper / get_image / robot_state)
    POST /shutdown
The main thread only pumps Isaac jobs; HTTP handlers run the chemlab side.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                      # chemlab-rl-infra
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from rua import where as WH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=18960)
ap.add_argument("--out", required=True, help="run dir: episodes/, rows.jsonl, host.log")
ap.add_argument("--executor", default="scripted", choices=["scripted", "vla", "lowlevel"])
ap.add_argument("--executor_cfg", default="{}", help="JSON keyword config for the executor")
ap.add_argument("--gestures", action="store_true", help="config B (instrument operations as physical gestures); the counted config since 11-12")
ap.add_argument("--trace_dir", required=True, help="world traces of the golds under this freeze (spawn set, run-time containers)")
ap.add_argument("--frames", default="placeholder", choices=["placeholder", "none", "warp"],
                help="camera frames: 'placeholder' (marked stand-in images; the H200 has no RT cores, Isaac RTX cannot render here), 'warp' "
                     "(ray-cast stand-in from the scene's collision meshes, if built), 'none'")
ap.add_argument("--frame_px", type=int, default=224)
ap.add_argument("--host_h7", action="store_true", help="also host the prep and characterization stations (tasks that visit them)")
ap.add_argument("--sandbox", default="auto", choices=["auto", "on", "off"])
ap.add_argument("--max_turns", type=int, default=0)
ap.add_argument("--cmd_timeout_s", type=float, default=7200.0, help="one agent command (a gold line can run many physical verbs)")
ap.add_argument("--task_timeout", type=float, default=28800.0)
ap.add_argument("--keep_runs", action="store_true")
ap.add_argument("--ckpt_resume", default="", help="a recorded sweep run dir (holding ckpt/B/<task>/step_N.ckpt): /reset {resume_step: N} starts the "
                "episode from that checkpoint with the sweeps' own resume code (sweep_compat/eb_checkpoint.py): the agent's first N executor "
                "calls are answered from the recording (checked against it call by call, world digest included), the Isaac state is restored "
                "before call N+1, everything after runs live")
my, rest = ap.parse_known_args()

SNAP = os.environ["EB_SNAPSHOT"]           # set by run_frozen.py
OUT = Path(my.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
for _m in ("offline_boot", "p_env", "st_offline_env"):    # sweep_batch.py placeholder 1 (gold plug-ins' offline imports)
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.path.append(os.path.join(SNAP, "sweep_compat", "st_prep"))

# ---- the freeze's batch runner as a module (its argparse + AppLauncher run at import)
argv = ["chemlab_embodied_batch.py", "--headless", "--out", str(OUT / "batch"), "--tasks", "none", "--deps", SNAP, "--scene", "all",
        "--shim", "all", "--trace_dir", my.trace_dir, "--lazy_sensors", "--fingers", "long", "--enclosure", "strict",
        "--task_timeout", str(my.task_timeout)] + (["--gestures"] if my.gestures else []) + rest
sys.argv = argv
_spec = importlib.util.spec_from_file_location("chemlab_embodied_batch_module", os.path.join(SNAP, "scripts", "chemlab_embodied_batch.py"))
B = importlib.util.module_from_spec(_spec)
sys.modules["chemlab_embodied_batch_module"] = B
_spec.loader.exec_module(B)
if my.host_h7 or os.environ.get("SWEEP_HOST") == "h7":          # sweep_batch.py item 2
    from matterix_tasks.chemlab_embodied import integrated as INT  # noqa: E402
    from matterix_tasks.chemlab_embodied import stations_prep as SP  # noqa: E402

    SP.register()
    INT.HOSTED_INT = tuple(dict.fromkeys(tuple(INT.HOSTED_INT) + SP.hosted_stations()))
    B.args_cli.stations = ",".join(INT.HOSTED_INT)

CK = None
_CKBOX = {"ctl": None, "last": None, "cls": {}}
if my.ckpt_resume:                                             # sweep_batch.py item 4 (resume only; no checkpoints written)
    os.environ["EB_CKPT_RESUME"] = os.path.abspath(my.ckpt_resume)
    os.environ["EB_CKPT"] = "0"
    sys.path.insert(0, os.path.join(SNAP, "sweep_compat"))
    import eb_checkpoint as CK  # noqa: E402

    _sae0 = B.scene_and_executor

    def _sae():
        sc, ex = _sae0()
        if ex not in _CKBOX["cls"]:
            _CKBOX["cls"][ex] = CK.wrap_executor_class(ex, _CKBOX)
        return sc, _CKBOX["cls"][ex]

    B.scene_and_executor = _sae

import gymnasium as gym  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402
from matterix_tasks.chemlab_embodied import env_cfg as ECFG  # noqa: E402
from matterix_tasks.chemlab_embodied.mainthread import MainThreadQueue  # noqa: E402
from matterix_tasks.chemlab_embodied.scene_builder import WorldSpec  # noqa: E402

from chemlab.rl.env import ChemLabEnv  # noqa: E402  (the freeze's chemlab: --deps put it first)
from chemlab.rl import tools as RT  # noqa: E402

# ---- compat for the harness's own runner on a freeze older than its chemlab (the freezes predate L6, 11-23+): the harness reads
# rl/l6_eval's budget constants and GoldAgent (L4/L5 path: split_gold, no door rewrite).  Loaded from the live file read-only, into
# this process only; nothing in Chemistry-Sim or the freeze is edited.
try:
    import chemlab.rl.l6_eval  # noqa: E402,F401
except ImportError:
    _p = str(WH.CHEMLAB / "chemlab/rl/l6_eval.py")
    _sp = importlib.util.spec_from_file_location("chemlab.rl.l6_eval", _p)
    _m = importlib.util.module_from_spec(_sp)
    sys.modules["chemlab.rl.l6_eval"] = _m
    _sp.loader.exec_module(_m)
    import chemlab.rl as _clrl  # noqa: E402

    _clrl.l6_eval = _m
try:
    import chemlab.labtasks.doors  # noqa: E402,F401
except ImportError:
    _d = types.ModuleType("chemlab.labtasks.doors")
    _d.lab_gold = lambda script, world: script        # L6 door rewrite: not used by L4/L5 golds
    sys.modules["chemlab.labtasks.doors"] = _d

from robot_harness import executors as EXS  # noqa: E402
from robot_harness.envs.embodied import frames as FR  # noqa: E402

LOG = open(OUT / "host.log", "a", buffering=1)


def log(msg):
    line = "[host %s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    LOG.write(line + "\n")


Q = MainThreadQueue()


class Host:
    """The Isaac side: one scene at a time (the current task's), built on the main thread."""

    def __init__(self):
        self.env = None
        self.scene = None
        self.ex = None
        self.task = None
        self.shim = B.Shim()
        self.frames = FR.make(my.frames, my.frame_px)
        self.timing = {}

    def close_scene(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception as exc:  # noqa: BLE001
                log(f"env close: {type(exc).__name__}: {exc}")
        self.env = self.scene = self.ex = None
        import gc

        gc.collect()

    def build(self, task, world):
        """batch.live_run's scene lines, unchanged in substance (spec, scene, env cfg, gym env, executor, settle, attach_world)."""
        t0 = time.monotonic()
        self.close_scene()
        tid = task["id"]
        tp = Path(my.trace_dir) / f"world_trace_{tid}.json"
        trace = json.loads(tp.read_text()) if tp.exists() else {}
        spawn = set(trace.get("containers_touched") or {}) or None
        spec = WorldSpec.from_world(world, spawn=spawn, task=tid)
        if trace:
            spec = spec.add_trace(trace)
        try:
            from matterix_tasks.chemlab_embodied import scene_more as SMO

            if hasattr(SMO, "LIVE_WORLD"):
                SMO.LIVE_WORLD = world
        except ImportError:
            pass
        scene_cls, ex_cls = B.scene_and_executor()
        if getattr(CUR.get("exec") or getattr(CUR.get("env"), "executor", None), "wants_skill_policy", False):
            from matterix_tasks.chemlab_embodied.agent_backend import policy_executor_class

            ex_cls = policy_executor_class(ex_cls)      # the container verbs' arm motion driven by the executor's skill_policy
        scene = scene_cls(spec, stations=B.hosted_stations(), fingers=B.args_cli.fingers, asset_fixes=[f for f in B.args_cli.asset_fixes.split(",") if f])
        not_hosted = [x.strip() for x in scene.table() if "NOT HOSTED" in x]
        ECFG.make_env_cfg_class(scene)
        gid = ECFG.register()
        sim_utils.create_new_stage()
        cfg = parse_env_cfg(gid, device=B.args_cli.device, num_envs=1)
        cfg.recorders = None
        cfg.seed = B.args_cli.seed
        env = gym.make(gid, cfg=cfg).unwrapped
        ex = ex_cls(env, scene, queue=Q, swirl_scale=B.args_cli.swirl_scale, max_steps_per_action=B.args_cli.max_steps_per_action,
                    enclosure=B.args_cli.enclosure)
        if B.args_cli.lazy_sensors:
            env.scene.cfg.lazy_sensor_update = True
        ex.reset(B.args_cli.settle_s)
        ex.attach_world(world)
        self.env, self.scene, self.ex, self.task = env, scene, ex, tid
        self.timing = {"scene_build_s": round(time.monotonic() - t0, 1), "containers": len(scene.containers),
                       "instruments": sorted(scene.instruments), "not_hosted": not_hosted, "spawn_from_trace": bool(trace),
                       "physics_device": B.args_cli.device}
        log(f"scene of {tid} up in {self.timing['scene_build_s']} s: {len(scene.containers)} containers, {len(scene.instruments)} instruments"
            + (f"; NOT HOSTED {not_hosted}" if not_hosted else ""))
        return self.timing


HOST = Host()


def make_executor():
    cfg = json.loads(my.executor_cfg or "{}")
    return EXS.make(my.executor, **cfg)


class EmbodiedEnv(ChemLabEnv):
    """ChemLabEnv (the text harness's env, unchanged) whose world has the embodied executor under its robot verbs."""

    def __init__(self, executor, **kw):
        super().__init__(**kw)
        self.executor = executor
        self.hook = None
        self.turn_no = 0
        self.build_info = {}

    def on_prefix_done(self, lab, prefix_turns):
        world = lab.backend.world
        if world is None:
            raise RuntimeError(f"task {self.ep.task['id']} has no material world: nothing for the robot")
        self.build_info = Q.submit(HOST.build, self.ep.task, world, timeout=3600.0)
        if prefix_turns:
            self.build_info["synced"] = Q.submit(HOST.ex.sync_to_world, world, timeout=3600.0)
        if hasattr(self.executor, "bind"):
            self.executor.bind(HOST.ex, frame_source=HOST.frames)
        ep_dir = str(OUT / "episodes" / CUR["ep"])
        self.hook = EXS.install(world, self.executor, task_id=self.ep.task["id"], episode_dir=ep_dir, step_ref=lambda: self.turn_no)
        self.executor.start_episode(self.ep.task["id"], world, ep_dir, dict(self.build_info))

    def step(self, action):
        self.turn_no += 1
        robot = self.ep.lab.backend.world.robot
        n0 = len(getattr(robot, "physical_log", []) or [])
        t0 = time.time()
        obs, r, done, info = super().step(action)
        log_ = list(getattr(robot, "physical_log", []) or [])[n0:]
        info["physical"] = [physical_row(x) for x in log_]
        info["executor_calls"] = self.hook.drain() if self.hook is not None else []
        info["wall_s_embodied"] = round(time.time() - t0, 2)
        return obs, r, done, info


def physical_row(x):
    o = x["outcome"]
    d = o.get("details") or {}
    return {"n": x["n"], "verb": x["verb"], "args": [str(a) for a in x.get("args") or []], "code": o["code"], "ok": bool(o["ok"]),
            "physical": bool(d.get("physical")), "kinematic": bool(d.get("kinematic")), "sim_s": x.get("sim_s"),
            "message": "" if o["ok"] else str(o.get("message") or "")[:300], "instrument": x.get("instrument"), "phase": x.get("phase")}


CUR = {"ep": None, "env": None, "done": True, "task": None, "t0": None, "turns": 0, "result": None, "reward": 0.0, "physical": [],
       "gold_shim": False}
LOCK = threading.Lock()


def _sandbox():
    return None if my.sandbox == "auto" else (my.sandbox == "on")


def do_reset(req):
    from chemlab.rl.tasks import resolve

    tid = req["task_id"]
    task = resolve(tid)
    if CUR["env"] is not None and not CUR["done"]:
        do_finish({"ep": CUR["ep"]})
    gold_shim = bool(req.get("gold_shim", False))
    ep = uuid.uuid4().hex[:12]
    CUR.update(ep=ep, done=False, task=tid, t0=time.time(), turns=0, result=None, reward=0.0, physical=[], gold_shim=gold_shim)
    (OUT / "episodes" / ep).mkdir(parents=True, exist_ok=True)
    HOST.shim.switch(gold_shim)
    if gold_shim:                                       # sweep_batch.py item 3: the plug-ins that plan from a text pre-pass
        m = sys.modules.get("embodied_gold")
        if m is not None and hasattr(m, "prepass"):
            ran = m.prepass(tid, OUT / "prepass" / ep)
            log(f"pre-pass {tid}: {'ran' if ran else 'not needed'}")
        HOST.shim.switch(True)                          # fresh world_trace state for the run
    CUR["resume"] = None
    if CK is not None:
        if _CKBOX.get("ctl") is not None:
            _CKBOX["ctl"].close()
            _CKBOX["ctl"] = None
        n = int(req.get("resume_step") or 0)
        if n:
            CK.RESUME_STEP = n
            ctl = CK.Control(task, OUT / "batch", B.args_cli.shim, B.CODE_AT_START, Path(my.ckpt_resume).name, "B")
            ctl.choose()
            if ctl.src is None:
                ctl.close()
                raise RuntimeError(f"no usable checkpoint at or before step {n} in {my.ckpt_resume}: {'; '.join(ctl.refused)[:800]}")
            _CKBOX["ctl"] = _CKBOX["last"] = ctl
            CUR["resume"] = {"step": ctl.src.get("step"), "run": ctl.src.get("run"), "file": ctl.src.get("file")}
            log(f"resume {tid} from checkpoint {CUR['resume']}")
    env = CUR["env"]
    CUR["exec"] = None
    if env is None:
        env = EmbodiedEnv(make_executor(), sandbox=_sandbox(), max_turns=my.max_turns or None, cmd_timeout_s=my.cmd_timeout_s,
                          run_root=str(OUT / "labs"), keep_runs=my.keep_runs)
        CUR["env"] = env
    t0 = time.time()
    obs = env.reset(task, world_seed=req.get("world_seed"), start_frac=req.get("start_frac"))
    info = dict(env.reset_info)
    info.pop("prefix", None)
    info["embodied"] = dict(env.build_info, resume=CUR["resume"], executor=my.executor, gestures=my.gestures, gold_shim=gold_shim, snapshot=SNAP,
                            reset_wall_s=round(time.time() - t0, 1))
    log(f"reset {tid} ep={ep} shim={gold_shim} in {info['embodied']['reset_wall_s']} s")
    return {"ep": ep, "obs": obs, "info": info}


def do_step(req):
    if req.get("ep") != CUR["ep"]:
        return {"error": "unknown episode"}
    if CUR["done"]:
        return {"obs": "[the episode is over]", "done": True, "reward": CUR["reward"], "info": {}}
    env = CUR["env"]
    obs, r, done, info = env.step(req["action"])
    CUR["turns"] += 1
    CUR["physical"] += info.get("physical") or []
    if done:
        CUR.update(done=True, result=info.get("result"), reward=float(r))
        _record_end(info)
    keep = ("turn", "exit", "invalid", "lab_time_s", "dt_lab_s", "wall_s", "done_reason", "truncated", "physical", "executor_calls",
            "wall_s_embodied", "reward_parts", "result")
    return {"obs": obs, "done": bool(done), "reward": float(r), "info": {k: info.get(k) for k in keep if k in info}}


def _record_end(info, forced=False):
    env = CUR["env"]
    res = info.get("result") or {}
    phys = CUR["physical"]
    summary = {"ep": CUR["ep"], "task": CUR["task"], "executor": my.executor, "gestures": my.gestures, "gold_shim": CUR["gold_shim"],
               "forced": forced, "passed": res.get("passed"), "score": res.get("score"), "progress": res.get("progress"),
               "failed_checks": [c.get("check") for c in res.get("checks", []) if not c.get("ok")], "turns": CUR["turns"],
               "lab_time_s": res.get("sim_time_s") or info.get("lab_time_s"), "wall_s": round(time.time() - CUR["t0"], 1),
               "reward": info.get("episode_reward", CUR["reward"]), "done_reason": info.get("done_reason"),
               "executor_calls": len(phys), "physical_ok": sum(1 for x in phys if x["ok"] and x["physical"]),
               "failed": sum(1 for x in phys if not x["ok"]), "codes": _count(x["code"] for x in phys),
               "failed_by_code": _count(x["code"] for x in phys if not x["ok"]),
               "all_ok": all(x["ok"] for x in phys), "build": env.build_info if env else None, "resume": CUR.get("resume")}
    c = _CKBOX.get("ctl")
    if c is not None:
        carried = [x for x in (c.calls or []) if x.get("carried")]
        summary["carried_calls"] = len(carried)
        summary["live_calls"] = len(c.calls or []) - len(carried)
        summary["ckpt_abort"] = c.abort
        live = phys[len(carried):]
        summary["live_failed_by_code"] = _count(x["code"] for x in live if not x["ok"])
    try:
        summary.update(env.executor.end_episode(summary) or {})
    except Exception as exc:  # noqa: BLE001
        summary["end_episode_error"] = repr(exc)
    CUR["summary"] = summary
    with open(OUT / "rows.jsonl", "a") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    (OUT / "episodes" / CUR["ep"] / "physical.json").write_text(json.dumps(phys, default=str))
    log(f"episode {CUR['ep']} {CUR['task']}: passed={summary['passed']} score={summary['score']} calls={len(phys)} failed={summary['failed']} "
        f"codes={summary['failed_by_code']} wall={summary['wall_s']} s")
    HOST.shim.switch(False)


def _count(it):
    out = {}
    for k in it:
        out[k] = out.get(k, 0) + 1
    return out


def do_finish(req):
    if req.get("ep") != CUR["ep"] or CUR["env"] is None:
        return {"error": "unknown episode"}
    if not CUR["done"]:
        obs, r, done, info = CUR["env"].step({"tool": "submit"})
        CUR["physical"] += info.get("physical") or []
        CUR.update(done=True, result=info.get("result"), reward=float(r))
        _record_end(info, forced=True)
    return {"reward": CUR["reward"], "result": CUR["result"], "summary": CUR.get("summary")}


def _ctx():
    from robot_harness.executors.base import Ctx

    world = CUR["env"].ep.lab.backend.world
    ep_dir = str(OUT / "episodes" / CUR["ep"])
    fd = os.path.join(ep_dir, "frames")
    os.makedirs(fd, exist_ok=True)
    return Ctx(world=world, plan={}, kwargs={}, station=world.robot.station, holding=world.robot.holding, t_lab_s=world.backend.now(),
               task_id=CUR["task"], episode_dir=ep_dir, frames_dir=fd, step=CUR["turns"])


def do_gold(req):
    """The gold's shell turns (rl.experts.split_gold) of the freeze's task: what a gold-replay agent sends one per turn."""
    from chemlab.labtasks import find
    from chemlab.rl.experts import split_gold

    return {"task_id": req["task_id"], "turns": split_gold(find(req["task_id"])["gold"])}


def _episode_setup(tid, task, gold_shim, resume_step):
    """Shim + pre-pass + checkpoint control before a lab starts (shared by /reset and /run_episode)."""
    HOST.shim.switch(gold_shim)
    if gold_shim:
        m = sys.modules.get("embodied_gold")
        if m is not None and hasattr(m, "prepass"):
            ran = m.prepass(tid, OUT / "prepass" / uuid.uuid4().hex[:8])
            log(f"pre-pass {tid}: {'ran' if ran else 'not needed'}")
        HOST.shim.switch(True)
    resume = None
    if CK is not None:
        if _CKBOX.get("ctl") is not None:
            _CKBOX["ctl"].close()
            _CKBOX["ctl"] = None
        if resume_step:
            CK.RESUME_STEP = int(resume_step)
            ctl = CK.Control(task, OUT / "batch", B.args_cli.shim, B.CODE_AT_START, Path(my.ckpt_resume).name, "B")
            ctl.choose()
            if ctl.src is None:
                ctl.close()
                raise RuntimeError(f"no usable checkpoint at or before step {resume_step} in {my.ckpt_resume}: {'; '.join(ctl.refused)[:800]}")
            _CKBOX["ctl"] = _CKBOX["last"] = ctl
            resume = {"step": ctl.src.get("step"), "run": ctl.src.get("run"), "file": ctl.src.get("file")}
            log(f"resume {tid} from checkpoint {resume}")
    return resume


def do_run_episode(req):
    """The harness's own episode runner (core/runner.run_episode: Session, agent, profile, budgets, steps.jsonl, episode.json, viewer)
    in this process, with the embodied executor: its start_episode builds the task's Isaac scene (main thread).
    req: {spec (the run YAML dict: agent, agent_cfg, profile, budgets, cmd_timeout_s ...), task_id, out_dir, gold_shim?, resume_step?}"""
    from chemlab.rl.tasks import resolve

    from robot_harness.core.runner import run_episode

    spec = dict(req["spec"])
    spec["executor"] = my.executor
    tid = req["task_id"]
    gold_shim = bool(req.get("gold_shim", spec.get("agent") == "gold"))
    resume = _episode_setup(tid, resolve(tid), gold_shim, req.get("resume_step"))
    ex = make_executor()

    def builder(task_id, world):
        from chemlab.rl.tasks import resolve as _res

        info = Q.submit(HOST.build, _res(task_id), world, timeout=3600.0)
        builder.info = info
        return HOST.ex, HOST.frames

    builder.info = {}
    ex.scene_builder = builder
    CUR["env"] = None
    CUR["exec"] = ex
    t0 = time.time()
    try:
        ep = run_episode(spec, tid, req["out_dir"], executor=ex, split=req.get("split"))
    finally:
        HOST.shim.switch(False)
    c = _CKBOX.get("ctl")
    extra = {"embodied": dict(builder.info, gestures=my.gestures, gold_shim=gold_shim, snapshot=SNAP, resume=resume,
                              host_wall_s=round(time.time() - t0, 1))}
    if c is not None:
        carried = sum(1 for x in (c.calls or []) if x.get("carried"))
        extra["embodied"].update(carried_calls=carried, live_calls=len(c.calls or []) - carried, ckpt_abort=c.abort)
    ep.update(extra)
    p = Path(req["out_dir"]) / "episode.json"
    p.write_text(json.dumps(ep, indent=1, ensure_ascii=False, default=str))
    log(f"run_episode {tid} ({spec.get('agent')}/{spec.get('profile', 'shell')}): passed={ep.get('passed')} score={ep.get('score')} "
        f"codes={ep.get('failure_codes')} wall={ep.get('wall_s')}")
    with open(OUT / "rows.jsonl", "a") as f:
        f.write(json.dumps({k: ep.get(k) for k in ("task", "executor", "agent", "profile", "passed", "score", "commands", "lab_time_s",
                                                    "wall_s", "failure_codes", "executor_calls", "executor_failures", "ended", "embodied")},
                           default=str) + "\n")
    return {"episode": ep}


def do_run_probe(req):
    """A scripted tool-call sequence through the harness's own Session + profile (no LLM): the plumbing probe of a profile on the
    embodied backend.  req: {task_id, out_dir, profile, calls: [{name, arguments}, ...]} -> steps (what the model would read, images)."""
    from chemlab.rl.tasks import resolve

    from robot_harness.core.budgets import budgets_for
    from robot_harness.core.session import Session
    from robot_harness.profiles import make as make_profile

    tid = req["task_id"]
    task = resolve(tid)
    _episode_setup(tid, task, False, None)
    ex = make_executor()

    def builder(task_id, world):
        Q.submit(HOST.build, resolve(task_id), world, timeout=3600.0)
        return HOST.ex, HOST.frames

    ex.scene_builder = builder
    CUR["env"], CUR["exec"] = None, ex
    prof = make_profile(req.get("profile", "shell_vision"))
    s = Session(tid, req["out_dir"], ex, budgets=budgets_for(task, str(Path(req["out_dir"]).parent / "_refs")), cmd_timeout_s=7200)
    s.start()
    out = []
    for call in req["calls"]:
        so = prof.handle(call, s)
        s.record({"call": call, "probe": True, "images": [f.path for f in so.images]}, reply=so.text)
        out.append({"call": call, "reply": so.text[-1500:], "images": [f.to_json() for f in so.images]})
    res = s.finish("probe")
    doc = {"task": tid, "executor": my.executor, "agent": "probe", "profile": prof.name, "steps": out,
           "passed": res.get("passed"), "score": res.get("score"), "failure_codes": res.get("failure_codes")}
    (Path(req["out_dir"]) / "probe.json").write_text(json.dumps(doc, indent=1, default=str))
    return doc


def do_look(req):
    if req.get("ep") != CUR["ep"] or CUR["env"] is None:
        return {"error": "unknown episode"}
    ex = CUR["env"].executor
    frames = Q.submit(lambda: ex.look_frames(req.get("target"), _ctx())) if getattr(ex, "has_camera", False) else []
    return {"frames": [f.to_json() if hasattr(f, "to_json") else f for f in frames], "episode_dir": str(OUT / "episodes" / CUR["ep"])}


def do_lowlevel(req):
    if req.get("ep") != CUR["ep"] or CUR["env"] is None:
        return {"error": "unknown episode"}
    ex = CUR["env"].executor
    fn = getattr(ex, "tool_call", None)
    if fn is None:
        return {"error": f"executor {my.executor} has no low-level tools (start the host with --executor lowlevel)"}
    out = fn(req.get("tool"), dict(req.get("args") or {}), _ctx())
    CUR["turns"] += 1
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "executor": my.executor, "gestures": my.gestures, "snapshot": SNAP, "task": CUR["task"],
                                    "ep": CUR["ep"], "done": CUR["done"], "frames": my.frames, "physics_device": B.args_cli.device})
        if self.path == "/tools":
            return self._send(200, {"tools": RT.tool_schema(RT.DEFAULT_MODE, "openai")})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            fn = {"/reset": do_reset, "/step": do_step, "/finish": do_finish, "/look": do_look, "/lowlevel": do_lowlevel, "/gold": do_gold, "/run_episode": do_run_episode, "/run_probe": do_run_probe}.get(self.path)
            if self.path == "/shutdown":
                STOP.set()
                return self._send(200, {"ok": True})
            if fn is None:
                return self._send(404, {"error": "not found"})
            with LOCK:
                out = fn(req)
            self._send(400 if "error" in out else 200, out)
        except Exception as exc:  # noqa: BLE001
            log(f"{self.path} ERROR {type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}")
            self._send(500, {"error": repr(exc)[:2000], "trace": traceback.format_exc()[-3000:]})


STOP = threading.Event()


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", my.port), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    (OUT / "host.json").write_text(json.dumps({"pid": os.getpid(), "port": my.port, "executor": my.executor, "gestures": my.gestures,
                                               "snapshot": SNAP, "frames": my.frames, "argv": argv}, indent=1))
    log(f"serving on 127.0.0.1:{my.port} (pid {os.getpid()}, executor {my.executor}, gestures {my.gestures}, snapshot {SNAP}, "
        f"physics {B.args_cli.device}, frames {my.frames})")
    while not STOP.is_set():
        Q.pump(0.05)
    srv.shutdown()
    try:
        if CUR["env"] is not None:
            CUR["env"].close()
        HOST.close_scene()
    finally:
        log("host stopped")


try:
    main()
except BaseException:  # noqa: BLE001
    log("FATAL\n" + traceback.format_exc())
    raise
finally:
    B.simulation_app.close()
