"""The RUA embodied host core (body-neutral since 12-19: the Franka's routes and session are parked in _parked/franka_panda_2f/rua/isaac/
host.py).  Started by rua/isaac/launch.sh (same env as robot_harness/envs/embodied/launch.sh, run_frozen.py) and ONLY through
rua/isaac_guard.sh.  Serves the body-neutral /rua/* routes of CONTRACT.md section 2 (observe, check, close, truth, diagnostics,
state_dump on the open episode) and keeps the robot_harness host routes (/health /reset /step /finish /gold /run_episode) with
--executor accepting every robot_harness.executors registry name (incl. 'rua').  A body's host adds /rua/reset, /rua/act and
/rua/info (rua/host2/host.py executes this file up to its final RH.main() block, as host_phys.py / host_export.py do); this file run
alone has no body and refuses them.

How: robot_harness/envs/embodied/host.py (unchanged, read-only) is executed as a module in this process up to its final
``main()`` call - so its freeze loading, AppLauncher, scene build, gold shim, checkpoint resume, chemlab env and HTTP handler are the
same objects - then rua.isaac.step_reset puts the step gate under the checkpoint wrapper and this file adds the /rua/* routes to its
handler class.  One Isaac process, CPU PhysX, the frozen snapshot of the launcher.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import types
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
RH_HOST = REPO / "robot_harness" / "envs" / "embodied" / "host.py"
RH_EXECUTORS = ("scripted", "vla", "lowlevel")       # the choices robot_harness/envs/embodied/host.py's argparse knows

# --executor: every registry name (CONTRACT.md section 2); the inner host's argparse knows three, so it gets 'scripted' and the real
# name is put back after its argparse ran.
_real_exec = None
_argv = list(sys.argv)
for _i, _a in enumerate(_argv):
    if _a == "--executor" and _i + 1 < len(_argv) and _argv[_i + 1] not in RH_EXECUTORS:
        _real_exec = _argv[_i + 1]
        _argv[_i + 1] = "scripted"
    elif _a.startswith("--executor=") and _a.split("=", 1)[1] not in RH_EXECUTORS:
        _real_exec = _a.split("=", 1)[1]
        _argv[_i] = "--executor=scripted"
sys.argv = _argv

_src = RH_HOST.read_text()
_cut = _src.rindex("\ntry:\n    main()")
RH = types.ModuleType("rua_rh_host")
RH.__file__ = str(RH_HOST)
sys.modules["rua_rh_host"] = RH
exec(compile(_src[:_cut], str(RH_HOST), "exec"), RH.__dict__)       # noqa: S102 - our own repo file, read-only
if _real_exec:
    RH.my.executor = _real_exec

from rua import CONTRACT_VERSION, RESULTS  # noqa: E402
from rua import api as A  # noqa: E402
from rua import splits as SPL  # noqa: E402
from rua.isaac import index as IDX  # noqa: E402
from rua.isaac import observe as OB  # noqa: E402
from rua.isaac import step_reset as SR  # noqa: E402

SR.install(RH)
OUT = Path(RH.OUT)
IDLE_S = 20 * 60
EP = {"id": None, "sess": None, "gold": None, "step": None, "split": None, "t_last": None, "reset": None, "t0": None, "kind": None}
RUA_LOCK = threading.RLock()
VERB_CLOSED = {}          # 12-09 whole-task verb episodes (rua/isaac/verb_attach.py): ep -> the /rua/close output


def log(msg):
    RH.log("[rua] " + msg)


class HostErr(Exception):
    def __init__(self, code, message=""):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def _need_ep(req):
    if EP["id"] is None:
        raise HostErr("NO_EPISODE", "no open step episode")
    if req.get("ep") != EP["id"]:
        raise HostErr("NO_EPISODE", f"episode {req.get('ep')!r} is not the open one")
    EP["t_last"] = time.time()
    return EP["sess"]


def r_health(_req=None):
    return {"ok": True, "backend": "isaac", "contract": CONTRACT_VERSION, "ep": EP["id"], "busy": EP["id"] is not None, "snapshot": RH.SNAP,
            "physics_device": RH.B.args_cli.device, "frames_in_host": False, "executor": RH.my.executor, "gestures": RH.my.gestures,
            "step": (EP["step"] or {}).get("id")}


def r_info(_req=None):
    """The body-neutral part of the host's info (a body's host serves its own /rua/info)."""
    # 12-17 (manual an earlier check): whether the 'sync' part's collateral rules (only what the robot touched counts; the item held at the start
    # is judged by what happened to it) are on in THIS build: facts.collateral_text states them only then
    try:
        from rua.isaac import checks as CH

        on = CH.sync_part() is not None
        if not on:       # before the first scene the part's modules are not loaded yet: ask the build's dispatcher
            try:
                from matterix_tasks.chemlab_embodied import phys1214 as _D

                on = any(p == "sync" for p, _m in _D.enabled())
            except Exception:  # noqa: BLE001 - pt1213 / plain freeze: no dispatcher, the part is off
                on = False
        cl = {"sync": bool(on), "touch_margin_m": CH.TOUCH_MARGIN_M}
    except Exception as exc:  # noqa: BLE001
        log(f"info: collateral rule not read ({type(exc).__name__}: {exc}): reported as off")
        cl = {"sync": False}
    ex = RH.HOST.ex
    return {"contract": CONTRACT_VERSION, "body": None, "collateral_rule": cl,
            "caps": {"max_primitives": A.MAX_PRIMITIVES, "step_wall_s": A.STEP_WALL_S},
            "physics_dt_s": None if ex is None else float(ex.dt), "frames_in_host": False}


NO_BODY = ("this host runs no body: step episodes are served by a body's host (rua/host2: RH_ENV=rua/host2/env_host2.sh, "
           "RUA_BODY=<body>); the Franka's routes are parked (_parked/franka_panda_2f)")


def _record(row):
    with open(OUT / "rua_episodes.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def r_reset(_req):
    raise HostErr("CONTRACT", "/rua/reset: " + NO_BODY)


def r_observe(req):
    return _need_ep(req).observe()


def r_act(_req):
    raise HostErr("CONTRACT", "/rua/act: " + NO_BODY)


def r_check(req):
    s = _need_ep(req)
    out = s.check()
    if EP["split"] == "test" and not out["readout"].get("final"):
        pass                           # (the host answers; B2's episode keeps test read-outs away from programs and models)
    return out


def r_truth(req):
    s = _need_ep(req)
    # camera null: no frustum filter.  'oracle': simulator state fields for debugging tools; rua.api.HostClient.truth
    # (the perception providers' only way in) never sends it, so programs never get them
    return s.truth(list(req.get("queries") or []), req.get("camera", "scene"), oracle=bool(req.get("oracle")))


def _not_verb(route):
    if EP.get("kind") == "verb":
        raise HostErr("CONTRACT", f"{route} is not served for a whole-task verb episode")


def r_diagnostics(req):
    s = _need_ep(req)
    _not_verb("/rua/diagnostics")
    try:
        return s.diagnostics()
    except SPL.SplitViolation as exc:
        raise HostErr("SPLIT_VIOLATION", str(exc)) from None


def r_gold_call(_req):
    """The scripted gold call inside an open episode (the Franka's equality checks) is parked with the Franka."""
    raise HostErr("CONTRACT", "/rua/gold_call is not served: the gold program is the scene's Franka's (parked, _parked/franka_panda_2f)")


def r_state_dump(req):
    """12-07 (snapshot equality checks; train steps only): physical + text state of the open episode (step_reset.state_dump)."""
    s = _need_ep(req)
    _not_verb("/rua/state_dump")
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "state dumps are for train steps only")
    return s._main(lambda: SR.state_dump(s.inner, graph_diffs=bool(req.get("graph", True))))


def _close(reason="closed"):
    s, gold, step = EP["sess"], EP["gold"], EP["step"]
    if EP.get("kind") == "verb":                 # 12-09 whole-task verb: no gold held; the executor reads the output (detach)
        try:
            out = s.close() if reason == "closed" else dict(s.close(), closed_by=reason)
        except Exception:                        # 12-12 HS-1: a close that raises must not leave the dead episode as the current one
            EP.update(id=None, sess=None, gold=None, step=None, split=None, t_last=None, reset=None, t0=None, kind=None)
            raise
        VERB_CLOSED[EP["id"]] = out
        _record({"ep": EP["id"], "kind": "verb", "step_task": step.get("id"), "split": EP["split"], "verb_class": step.get("verb_class"),
                 "readout": out["readout"], "primitives": out["primitives"], "primitive_counts": out["primitive_counts"],
                 "sim_s": out["sim_s"], "wall_s": out["wall_s"], "closed_by": reason, "t": time.strftime("%Y-%m-%d %H:%M:%S")})
        log(f"close verb {step.get('id')} ep={EP['id']}: {out['readout'].get('code')} success={out['readout'].get('success')} "
            f"prims={out['primitives']} ({reason})")
        EP.update(id=None, sess=None, gold=None, step=None, split=None, t_last=None, reset=None, t0=None, kind=None)
        return out
    out = s.close() if reason == "closed" else dict(s.close(), closed_by=reason)
    rel = SR.release(out["readout"], gold)
    out["gold_finished"] = rel["gold_finished"]
    out["reset"] = EP["reset"]
    _record({"ep": EP["id"], "step_task": step["id"], "split": EP["split"], "verb_class": step["verb_class"], "readout": out["readout"],
             "primitives": out["primitives"], "primitive_counts": out["primitive_counts"], "sim_s": out["sim_s"], "wall_s": out["wall_s"],
             "wall_per_primitive_s": out.get("wall_per_primitive_s"), "reset": EP["reset"], "closed_by": reason,
             "gold_finished": rel["gold_finished"], "t": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"close {step['id']} ep={EP['id']}: {out['readout'].get('code')} success={out['readout'].get('success')} "
        f"prims={out['primitives']} wall={out['wall_s']} s ({reason})")
    EP.update(id=None, sess=None, gold=None, step=None, split=None, t_last=None, reset=None, t0=None)
    return out


def r_close(req):
    with RUA_LOCK:
        _need_ep(req)
        return _close()


def attach_verb(sess, meta):
    """12-09 (rua/isaac/verb_attach.py): an episode session the `rua` executor built on the live scene of a whole-task run becomes the open
    episode of the /rua/* routes (kind 'verb').  -> episode id."""
    # 12-09: never wait for the lock.  A /rua/reset holds it while its gold replays the calls before the step; on a host whose executor
    # is `rua` those calls come back here - waiting would deadlock the host (seen 12-09 18:38).  Refused instead (the gold call fails).
    if not RUA_LOCK.acquire(timeout=5.0):
        raise HostErr("BUSY", "the /rua routes are busy (a step reset is running); a whole-task verb cannot attach")
    try:
        if EP["id"] is not None:
            raise HostErr("BUSY", f"episode {EP['id']} is open; a whole-task verb cannot attach")
        ep = "v" + uuid.uuid4().hex[:11]
        EP.update(id=ep, sess=sess, gold=None, step=dict(meta), split=meta.get("split") or "train", t_last=time.time(), reset=None,
                  t0=time.time(), kind="verb")
        log(f"attach verb {meta.get('id')} ep={ep} ({meta.get('verb_class')}: {meta.get('instruction')})")
        return ep
    finally:
        RUA_LOCK.release()


def detach_verb(ep):
    """The /rua/close output of verb episode `ep` (closed now if it is still open)."""
    with RUA_LOCK:
        if EP["id"] == ep and EP.get("kind") == "verb":
            _close("detached")
        return VERB_CLOSED.pop(ep, None)


def _idle_watch():
    while not RH.STOP.is_set():
        time.sleep(30)
        try:
            with RUA_LOCK:
                if EP["id"] is not None and EP["t_last"] is not None and time.time() - EP["t_last"] > IDLE_S:
                    log(f"episode {EP['id']} idle > {IDLE_S} s: closed by the host")
                    _close("idle")
        except Exception:  # noqa: BLE001
            log("idle watch: " + traceback.format_exc()[-800:])


ROUTES_GET = {"/rua/health": r_health, "/rua/info": r_info}
ROUTES_POST = {"/rua/reset": r_reset, "/rua/observe": r_observe, "/rua/act": r_act, "/rua/check": r_check, "/rua/truth": r_truth,
               "/rua/diagnostics": r_diagnostics, "/rua/close": r_close, "/rua/gold_call": r_gold_call, "/rua/state_dump": r_state_dump}
OLD_POST = ("/reset", "/step", "/finish", "/look", "/lowlevel", "/run_episode", "/run_probe")


class RuaH(RH.H):
    def _rua(self, fn, req):
        try:
            return self._send(200, fn(req))
        except HostErr as exc:
            st = A.HOST_ERRORS.get(exc.code, (500, True))[0]
            return self._send(st, {"error": exc.code, "message": str(exc.message)[:2000]})
        except Exception as exc:  # noqa: BLE001
            log(f"{self.path} ERROR {type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}")
            return self._send(500, {"error": "HOST_ERROR", "message": f"{type(exc).__name__}: {exc}"[:2000],
                                    "trace": traceback.format_exc()[-2000:]})

    def do_GET(self):
        fn = ROUTES_GET.get(self.path)
        if fn is not None:
            return self._rua(fn, {})
        return super().do_GET()

    def do_POST(self):
        fn = ROUTES_POST.get(self.path)
        if fn is not None:
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError as exc:
                return self._send(400, {"error": "CONTRACT", "message": f"bad JSON: {exc}"})
            return self._rua(fn, req)
        if self.path == "/shutdown" and EP["id"] is not None:
            SR.GATE.after = True                 # the held gold call returns at once (no physics) so the process can end
            SR.GATE.released.set()
            SR.GATE.closed.set()
        if self.path in OLD_POST and EP["id"] is not None:
            return self._send(409, {"error": "BUSY", "message": f"a RUA step episode ({EP['id']}) holds the scene"})
        return super().do_POST()


RH.H = RuaH
from rua.isaac import verb_attach as _VA  # noqa: E402

_VA.HOOK = {"attach": attach_verb, "detach": detach_verb, "url": f"http://127.0.0.1:{RH.my.port}"}
(OUT / "rua_host.json").write_text(json.dumps({"pid": os.getpid(), "port": RH.my.port, "contract": CONTRACT_VERSION, "executor": RH.my.executor,
                                               "snapshot": RH.SNAP, "ckpt_resume": RH.my.ckpt_resume, "results": str(RESULTS),
                                               "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
threading.Thread(target=_idle_watch, daemon=True, name="rua-idle").start()
log(f"RUA routes on (contract {CONTRACT_VERSION}, executor {RH.my.executor}, ckpt_resume {RH.my.ckpt_resume or '-'})")

try:
    RH.main()
except BaseException:  # noqa: BLE001
    RH.log("FATAL\n" + traceback.format_exc())
    raise
finally:
    RH.B.simulation_app.close()
