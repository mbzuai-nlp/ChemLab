"""B1: reset to a step task = gold shim on, checkpoint resume to s <= n-1, live gold calls s+1..n-1, intercept call n
(CONTRACT.md section 1).  Failures raise with the HOST_ERRORS codes RESET_GOLD_FAILED / CKPT_REFUSED / CKPT_RUN_MISMATCH /
SCENE_BUILD_FAILED.

How (inside the embodied host process, robot_harness/envs/embodied/host.py loaded as a module by rua/isaac/host.py):
  * the scene's executor class gets one more layer UNDER the sweeps' checkpoint wrapper (eb_checkpoint.wrap_executor_class): the
    Intercept class counts the protocol calls that reach physics (the checkpoint's carried calls never do: their count is the Control's
    own call counter) and, while a step task is armed, holds call n: the calling thread (chemlab's hook thread of the gold turn) waits
    on the gate; nothing of call n runs.  The checkpoint restore of a resume happens in the wrapper before the first live call, so it
    is done before call n is held, also when n is that first live call.
  * the gold runs in a background thread through the host's own /reset + /step functions (do_reset with gold_shim and resume_step,
    the gold's shell turns from /gold, as run_gold.py does), exactly the path the robot_harness acceptance used.
  * release(outcome) lets call n return that outcome; every later call is answered RUA_STEP_OVER at once (no physics); the gold thread
    stops stepping and force-finishes the chemlab episode (do_finish).

Step-start snapshots (12-07, opt-in: reset_to_step(..., snapshot=None) is exactly the old path):
  * 'make': while call n is held, the sweeps' own checkpoint writer (eb_checkpoint Control._save, called from here, not edited) writes
    the state after call n-1 = the step's start as step_<n-1>.ckpt, plus the before-call record of call n (.next.json: lab time + text
    world digest + the call); the file goes to the snapshot store laid out like a sweep run (<store>/ckpt/B/<task>/).  A run with no
    checkpoint control (reset from call 1) gets a baseline-only Control at the scene build (it counts calls, saves nothing else).
  * 'use': the store is one more checkpoint dir of the resume (RESUME = the store, RESUME_MORE = the step's sweep runs): the sweeps'
    resume picks the newest valid file <= n-1, carries calls 1..n-1 through the text world (checked call by call), restores Isaac
    before call n (its .next.json check: the text world before call n must equal the recorded one), and call n is held as before.
  * 'auto' = 'use', then 'make' when the start did not come from the store's step_<n-1>.
  A snapshot refused at the start (CKPT_ABORT / CKPT_REFUSED) is moved aside (<file>.refused.<time>) and the reset runs again
  without it.  The store: RUA_SNAPSHOT_DIR, else SNAPSHOT_ROOT/<freeze>__<trace dir>_<sha8>.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import traceback
from pathlib import Path

from rua import where as WH


class ResetError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
        self.sub, self.fail_n, self.carried, self.start_file = None, None, 0, None   # set by _reset_once (retry_branch reads them)


class Gate:
    def __init__(self):
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        self.target = None              # {n, call, verb, args, instrument, phase}
        self.hit = threading.Event()    # call n held (or an error before it)
        self.released = threading.Event()
        self.outcome = None
        self.captured = None
        self.error = None               # (code, message)
        self.sub = None                 # 12-16: sub-code set where the error is made (NEVER_SEEN, GATE_MISMATCH, LIVE_FAIL, RESTORE_REFUSED, RESTORE_CODE, ...)
        self.fail_n = None              # the call number of a failing live call
        self.after = False              # call n released: every later call is refused at once
        self.own_n = 0
        self.live = []                  # live calls before n: (n, kind, verb, ok, code)
        self.task_id = None
        self.snap_mode = None           # None | use | make | auto (reset_to_step's snapshot)
        self.snap_exact = False         # the start came from the store's own step_<n-1> (nothing to save)
        self.snap_saved = None          # what the snapshot writer did at the hold
        self.run_real = False           # /rua/gold_call: call n runs for real (the gold's own motion) when released
        self.real_out = None
        self.real_done = threading.Event()
        self.closed = threading.Event() # /rua/close (release) or /shutdown: the held thread may return
        self.cont = None                # 12-19 WT (advance): the outcome the held call returns when the whole task goes on to its next step
        self.whole_task = False         # 12-19 WT: past the first held step (calls before the next target are not replayed robot work)


GATE = Gate()
NS = {"host": None}                     # the robot_harness host module (set by install)


def _outcome(ok, code, message="", details=None, sim_s=0.0):
    try:
        from chemlab.world.executor import Outcome

        return Outcome(ok=bool(ok), code=code, message=message, details=details or {}, sim_s=round(float(sim_s), 2), effect=None)
    except Exception:  # noqa: BLE001
        return {"ok": bool(ok), "code": code, "message": message, "details": details or {}, "sim_s": sim_s, "effect": None}


def _ok_of(out) -> tuple:
    if isinstance(out, dict):
        return bool(out.get("ok", True)), str(out.get("code") or "")
    return bool(getattr(out, "ok", True)), str(getattr(out, "code", "") or "")


def make_intercept_class(base):
    """The scene executor class with the step gate (one layer below the checkpoint wrapper)."""

    class _RuaIntercept(base):
        def _rua_gate(self, kind, real, world, a):
            g = GATE
            if g.after or (g.target is not None and g.error is not None):
                return _outcome(False, "RUA_STEP_OVER", "the step episode owns the scene: no gold call runs after the intercepted one")
            if g.target is None:
                return real()
            box = getattr(NS["host"], "_CKBOX", {}) if NS["host"] is not None else {}
            ctl = box.get("ctl")
            if ctl is not None:
                n = int(ctl.n)
            else:
                g.own_n += 1
                n = g.own_n
            t = g.target
            if n < t["n"]:
                if g.whole_task and kind in ("execute", "goto"):
                    # 12-19 WT: between two index steps of a whole task, a robot verb of the gold that has no step in the index would be
                    # the parked Franka's motion: never run; the task cannot go on past it
                    g.live.append({"n": n, "kind": kind, "verb": a[0] if kind == "execute" else kind, "ok": False, "code": "UNINDEXED_ROBOT_CALL"})
                    g.sub, g.fail_n = "UNINDEXED_ROBOT_CALL", n
                    g.error = ("UNINDEXED_ROBOT_CALL", f"gold call {n} ({kind} {a[0] if a else ''}) is robot work with no step in the index: "
                               "no body episode covers it, so the whole task cannot go on past it")
                    g.hit.set()
                    return _outcome(False, "RUA_STEP_OVER", "a robot call with no index step (whole task)")
                out = real()
                ok, code = _ok_of(out)
                g.live.append({"n": n, "kind": kind, "verb": a[0] if kind == "execute" else kind, "ok": ok, "code": code})
                if not ok:
                    g.sub, g.fail_n = "LIVE_FAIL", n
                    g.error = ("RESET_GOLD_FAILED", f"live gold call {n} ({kind} {a[0] if a else ''}) failed before the step: {code}: "
                               f"{str(getattr(out, 'message', None) or (out.get('message') if isinstance(out, dict) else ''))[:300]}")
                    g.hit.set()
                return out
            if n > t["n"]:
                g.sub = "NEVER_SEEN"
                g.error = ("CKPT_RUN_MISMATCH", f"call {n} arrived but call {t['n']} was never seen")
                g.hit.set()
                return _outcome(False, "RUA_STEP_OVER", "step gate passed")
            # n == target: check it is the recorded verb
            if kind == "execute":
                verb, args, kwargs, plan = a[0], list(a[1] or []), dict(a[2] or {}), dict(a[3] or {})
                same = t["call"] == "execute" and verb == t["verb"] and [str(x) for x in args] == [str(x) for x in t.get("args") or []]
                cap = {"kind": kind, "verb": verb, "args": [str(x) for x in args], "kwargs": kwargs, "plan": plan}
            elif kind == "goto":
                same = t["call"] == "goto" and [str(a[0])] == [str(x) for x in t.get("args") or []]
                cap = {"kind": kind, "verb": "goto", "args": [str(a[0])], "plan": {"to": a[0]}}
            else:
                iid, phase, req = a[0], a[1], dict(a[2] or {})
                same = t["call"] == "instrument" and iid == t.get("instrument") and phase == t.get("phase")
                cap = {"kind": kind, "verb": "instrument", "instrument": iid, "phase": phase,
                       "request": {k: v for k, v in req.items() if k in ("capability", "arguments", "command", "caller", "station")}}
            if not same:
                g.sub = "GATE_MISMATCH"
                g.error = ("CKPT_RUN_MISMATCH", f"call {n} of the live gold is {cap.get('verb')} {cap.get('args') or cap.get('instrument')}, "
                                                f"the index has {t['call']} {t.get('verb')} {t.get('args') or t.get('instrument')}")
                g.hit.set()
                return _outcome(False, "RUA_STEP_OVER", "step gate: the gold's call differs from the index")
            g.captured = dict(cap, n=n, world=world, t_lab=float(world.backend.now()) if world is not None else None)
            CKm = getattr(NS["host"], "CK", None) if NS["host"] is not None else None
            if KEEP_CKPTS and PREHOLD and CKm is not None:
                CKm.ON = False          # 12-16: nothing after the hold is kept (probes, a model's actions, the gold call n itself)
            if g.snap_mode in ("make", "auto"):
                try:
                    g.snap_saved = save_snapshot(self, world, kind, a, n)
                except Exception as exc:  # noqa: BLE001 - a snapshot that cannot be written never fails the reset
                    g.snap_saved = {"saved": False, "why": f"{type(exc).__name__}: {exc}"[:400], "trace": traceback.format_exc()[-1200:]}
            g.hit.set()
            g.released.wait()           # the step episode runs now (main thread); /rua/close releases
            if g.cont is not None and not g.after:      # 12-19 WT (advance): the whole task goes on; the gate already targets the next step
                out, g.cont = g.cont, None
                return out
            if g.run_real and not g.after:
                try:                    # /rua/gold_call: the gold's own call n, for the equality checks and the scripted policy
                    out = real()
                except Exception as exc:  # noqa: BLE001
                    out = _outcome(False, "RUA_GOLD_ERROR", f"{type(exc).__name__}: {exc}"[:300])
                g.real_out = out
                g.real_done.set()
                g.closed.wait(3600)
                g.after = True
                return out
            g.after = True
            return g.outcome if g.outcome is not None else _outcome(False, "RUA_STEP_OVER", "released without an outcome")

        def execute(self, world, verb, args, kwargs, plan=None):
            return self._rua_gate("execute", lambda: super(_RuaIntercept, self).execute(world, verb, args, kwargs, plan), world,
                                  (verb, args, kwargs, plan))

        def goto(self, world, station):
            return self._rua_gate("goto", lambda: super(_RuaIntercept, self).goto(world, station), world, (station,))

        def instrument(self, world, iid, phase, request):
            return self._rua_gate("instrument", lambda: super(_RuaIntercept, self).instrument(world, iid, phase, request), world,
                                  (iid, phase, request))

        def attach_world(self, world):
            r = super(_RuaIntercept, self).attach_world(world)
            if GATE.target is not None and (GATE.snap_mode in ("make", "auto") or KEEP_CKPTS):     # KEEP: a replay from call 1 saves too
                try:
                    _ensure_baseline_control(self, world)
                except Exception:  # noqa: BLE001 - no baseline = no snapshot of this start (said at the hold), nothing else changes
                    GATE.snap_saved = {"saved": False, "why": "baseline control failed: " + traceback.format_exc()[-600:]}
            return r

    _RuaIntercept.__name__, _RuaIntercept.__qualname__, _RuaIntercept.__module__ = base.__name__, base.__qualname__, base.__module__
    if not callable(getattr(base, "instrument", None)):
        del _RuaIntercept.instrument
    return _RuaIntercept


# 12-15: RUA_CKPT_KEEP=1 (set only by rua/isaac/launch.sh with a checked EB_CKPT_DIR) = this host keeps the
# sweeps' checkpoints of its gold calls, one every EB_CKPT_KEEP_EVERY (10) + the last EB_CKPT_KEEP (2), in EB_CKPT_DIR.  The embodied
# host imports eb_checkpoint with EB_CKPT=0 (resume only), so the writer is switched on here (CK.ON) and a replay from call 1 gets the
# counting Control as the step snapshots do.  Off (default) = unchanged: nothing is written.
KEEP_CKPTS = os.environ.get("RUA_CKPT_KEEP") == "1" and bool(os.environ.get("EB_CKPT_DIR"))


def install(host_mod) -> None:
    """Put the intercept layer under the checkpoint wrapper of the host's scene/executor factory."""
    NS["host"] = host_mod
    B = host_mod.B
    base_sae = getattr(host_mod, "_sae0", None) or B.scene_and_executor
    CK = getattr(host_mod, "CK", None)
    print(f"[rua] step_reset checkpoint switches: RESUME_1216={_R1216} STRIP_JOBSTACK={int(STRIP_JOBSTACK)} USE_KEPT={int(USE_KEPT)} "
          f"PREHOLD={int(PREHOLD)} LIST_FIX={int(LIST_FIX)} STACK_FIX={int(STACK_FIX)} (overlay {os.environ.get('RUA_OVERLAY')}, owner {_OWN})", flush=True)
    if CK is not None:
        _wrap_read_ckpt(CK)
        _wrap_stack_restore(CK)
    if KEEP_CKPTS and PREHOLD and CK is not None:
        _wrap_write_ckpt(CK)
        CK.ON = True
        print(f"[rua] RUA_CKPT_KEEP: checkpoints kept in {os.environ['EB_CKPT_DIR']} (every {CK.KEEP_EVERY} + last {CK.KEEP})", flush=True)
    cache = {}

    def _sae_rua():
        sc, ex = base_sae()
        if ex not in cache:
            cls = make_intercept_class(ex)
            if CK is not None:
                cls = CK.wrap_executor_class(cls, host_mod._CKBOX)
            cache[ex] = cls
        return sc, cache[ex]

    B.scene_and_executor = _sae_rua
    os.environ.setdefault("EB_CKPT_DIR", str(Path(host_mod.OUT) / "ckpt_marks"))     # Control's refusal markers stay in the run dir


# ------------------------------------------------------------------------------------------------ the gold driver
def _fallback_reason(ctl, res, carried: int, want: int, rinfo: dict) -> str | None:
    """12-16: why a reset that could resume replayed calls live, or None when it carried what it chose.
    The checkpoint module falls back to step 1 in the same scene without an error (its refusals go to ctl.refused / ctl.walk only)."""
    offered = bool(rinfo.get("snapshot_candidates") or rinfo.get("kept_candidates") or rinfo.get("missing_cand_dirs") or res
                   or (rinfo.get("kept_scan") or {}).get("refused")) \
        or bool(getattr(ctl, "refused", None))
    if want < 1 or not offered:
        return None
    walk = [w for w in (getattr(ctl, "walk", None) or []) if isinstance(w, dict)]
    why = [str(x)[:300] for x in (getattr(ctl, "refused", None) or [])]
    kref = (rinfo.get("kept_scan") or {}).get("refused") or []
    if kref and carried == 0:
        why = why + [f"kept start(s) not offered: {'; '.join(kref[:3])}"]
    if LIST_FIX and LISTFIXED["not_rebuilt"] and carried == 0:
        why = why + [f"list fix could not rebuild: {'; '.join(LISTFIXED['not_rebuilt'][-3:])}"]
    gone =rinfo.get("missing_cand_dirs") or []
    if gone and not why:
        why = [f"{len(gone)} candidate run dir(s) of the step index hold no files of the task (e.g. {gone[0]})"]
    if carried == 0:
        if walk:
            w = walk[-1]
            return (f"FALLBACK to call 1: checkpoint {w.get('step')} of {w.get('run')} refused after it was chosen ({w.get('why')})"
                    + (f"; {len(walk)} refused in all" if len(walk) > 1 else ""))[:600]
        if why:
            return ("FALLBACK to call 1: " + " | ".join(why[-3:]))[:600]
        return "FALLBACK to call 1: candidates were offered but none was taken (no reason recorded by the checkpoint module)"
    if isinstance(res, dict) and int(res.get("step") or 0) > carried:
        return f"PARTIAL: chose checkpoint {res.get('step')} but carried {carried} calls" + (f" ({why[-1]})" if why else "")
    return None


def _ckpt_runs() -> dict:
    """{task: run_dir} from the JSON file named by RUA_CKPT_RUNS (written by index.ckpt_run_traces next to the trace dir):
    that task's checkpoints are tried from this run first, the run its trace came from (another run's checkpoints are
    refused: object set differs).  No env -> {} (unchanged behaviour)."""
    path = os.environ.get("RUA_CKPT_RUNS")
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def pinned_only(runs: dict) -> bool:
    """Round 3 (rua.isaac.extend_traces): a ckpt_runs.json with {"_options": {"pinned_only": true}} -> a pinned task resumes
    ONLY from its pinned run's checkpoints (the run its world trace came from), whether or not the index's few candidates name that
    run; other runs' files would be refused ('object set differs'), each try in a new scene.  Absent (traces_r2) = unchanged."""
    return bool(((runs or {}).get("_options") or {}).get("pinned_only"))


def pinned_candidates(run_dir, task: str) -> list:
    """[{run_dir, run, step}] for the pinned run when it holds checkpoints of the task, else [] (the reset replays from call 1)."""
    d = Path(run_dir) / "ckpt" / "B" / task
    if not d.is_dir() or not any(d.glob("step_*.ckpt")):
        return []
    return [{"run_dir": str(run_dir), "run": Path(run_dir).name, "step": 1, "pinned": True}]


def _host_reset(h, req, stale=False):
    """h.do_reset, safe after a reset that failed half way (12-06 fix).  do_reset marks the new episode open (done=False) BEFORE it
    chooses the checkpoint; when the checkpoint is refused it raises with the lab still holding the PREVIOUS, ended episode.  The
    next do_reset then tried to finish that 'open' episode with a submit, the lab answered 'the episode is over: call reset()', and
    every later reset of the host failed the same way (seen 12-06 23:40: 15 resets in a row).  `stale`: the caller knows the last
    do_reset failed before the lab was reset -> mark the old episode closed first.  The same mark + one retry when the stuck state
    is met without warning."""
    cur = getattr(h, "CUR", None)
    if stale and isinstance(cur, dict):
        cur["done"] = True
    try:
        return h.do_reset(req)
    except RuntimeError as exc:
        if isinstance(cur, dict) and "the episode is over: call reset()" in str(exc):
            cur["done"] = True
            return h.do_reset(req)
        raise


class GoldRun:
    def __init__(self, step_row, out_dir):
        self.step = step_row
        self.out_dir = out_dir
        self.thread = None
        self.ep = None
        self.info = {}
        self.exc = None
        self.done = threading.Event()
        self.turns_run = 0
        self.physical = []
        self.finish = None

    def _choose_ckpt(self):
        """Point the checkpoint module at this step's candidates: RESUME = the first candidate's run, RESUME_MORE = the others."""
        h = NS["host"]
        CK = getattr(h, "CK", None)
        if RETRY.get("active"):                             # 12-16: the one retry after a live failure right after a restore
            self.info["retry"] = dict(RETRY, active=None)
            if CK is None or not RETRY.get("max_step"):
                return 0                                    # from call 1
            CK.RESUME, CK.RESUME_MORE = RETRY["root"], []   # the next older kept file of the SAME run (choose(): newest <= max_step)
            return int(RETRY["max_step"])
        cands = [c for c in self.step.get("ckpt") or [] if int(c.get("step") or 0) >= 1]
        runs = _ckpt_runs()
        prefer = runs.get(self.step["task"])                # round 2: the run whose world trace the host's trace dir holds
        if prefer and pinned_only(runs):
            cands = pinned_candidates(prefer, self.step["task"])
            self.info["pinned_run"] = str(prefer)
        elif prefer:
            cands = sorted(cands, key=lambda c: Path(c["run_dir"]).resolve() != Path(prefer).resolve())
        store_steps = []
        if CK is not None and GATE.snap_mode in ("use", "auto"):
            store_steps = snapshot_steps(self.step["task"], max_step=int(self.step["n"]) - 1)
        kept = kept_dirs(self.step["task"], int(self.step["n"]) - 1) if CK is not None else []   # pinned or not: same build + switches
        if prefer and pinned_only(runs) and not (Path(prefer) / "ckpt" / "B" / self.step["task"]).is_dir():
            self.info["missing_cand_dirs"] = [str(prefer)]                                      # the pinned run (cleared scratchpad 12-14)
        self.info["kept_candidates"] = [{"step": k, "dir": d} for k, d in kept[:4]]
        self.info["kept_scan"] = dict(KEPT_SCAN)
        gone = sorted({c["run_dir"] for c in cands if not (Path(c["run_dir"]) / "ckpt" / "B" / self.step["task"]).is_dir()})
        if gone:                                            # 12-16: the index's sweep runs lived in a scratchpad cleared 12-14
            self.info["missing_cand_dirs"] = gone[:6]
        if CK is None or (not cands and not store_steps and not kept):
            return 0
        if store_steps:
            # the store is the resume run; the step's sweep runs follow (choose() takes the newest valid file <= n-1 over all dirs)
            CK.RESUME = str(snapshot_store())
            more = [d for _k, d in kept] + [str(Path(c["run_dir"]) / "ckpt" / "B") for c in cands]
            CK.RESUME_MORE = list(dict.fromkeys(more))
            self.info["snapshot_candidates"] = store_steps[:4]
        elif cands:
            CK.RESUME = cands[0]["run_dir"]
            more = [d for _k, d in kept]
            for c in cands[1:]:
                d = str(Path(c["run_dir"]) / "ckpt" / "B")
                if d not in more and c["run_dir"] != cands[0]["run_dir"]:
                    more.append(d)
            CK.RESUME_MORE = more
        else:
            # only kept files: the newest kept dir is the resume dir (its <owner>_s<slot> folder holds ckpt/B), the others follow
            CK.RESUME = str(Path(kept[0][1]).parent.parent)
            CK.RESUME_MORE = [d for _k, d in kept[1:]]
        if not getattr(CK, "WALK", True) and kept:
            self.info["kept_note"] = "EB_CKPT_WALK=0: the checkpoint module reads only its resume dir; kept dirs other than that are not seen"
        marks = Path(os.environ.get("EB_CKPT_DIR", "")) / self.step["task"] / "RESUME_REFUSED.json"
        try:
            marks.unlink()
        except OSError:
            pass
        return int(self.step["n"]) - 1

    def _run(self):
        h = NS["host"]
        tid = self.step["task"]
        try:
            _install_prepass_cache()
            rs = self._choose_ckpt()
            try:
                r = _host_reset(h, {"task_id": tid, "gold_shim": True, "resume_step": rs or None})
            except RuntimeError as exc:
                if rs and "no usable checkpoint" in str(exc):
                    self.info["ckpt_refused"] = str(exc)[:600]
                    r = _host_reset(h, {"task_id": tid, "gold_shim": True, "resume_step": None}, stale=True)
                else:
                    raise
            self.ep = r["ep"]
            self.info["reset"] = (r.get("info") or {}).get("embodied")
            turns = h.do_gold({"task_id": tid})["turns"]
            for c in turns:
                if GATE.hit.is_set():
                    break
                out = h.do_step({"ep": self.ep, "action": {"name": "bash", "arguments": {"command": c}}})
                self.turns_run += 1
                info = out.get("info") or {}
                for p in info.get("physical") or []:
                    self.physical.append(p)
                    if not p.get("ok") and p.get("code") not in ("RUA_STEP_OVER",) and not GATE.hit.is_set():
                        code = "CKPT_REFUSED" if p.get("code") in ("CKPT_ABORT", "CKPT_STOP") else "RESET_GOLD_FAILED"
                        GATE.sub = ("RESTORE_REFUSED" if code == "CKPT_REFUSED" else "RESTORE_CODE" if p.get("code") in RESTORE_CODES
                                    else "LIVE_FAIL")
                        GATE.fail_n = p.get("n")
                        GATE.error = (code, f"gold call {p.get('n')} {p.get('verb')} -> {p.get('code')}: {p.get('message')}"[:600])
                        GATE.hit.set()
                if out.get("done") or "[the shell ended" in str(out.get("obs") or ""):
                    break
                if GATE.after or GATE.error is not None:
                    break
            if not GATE.hit.is_set():
                GATE.error = ("RESET_GOLD_FAILED", f"the gold ended ({self.turns_run} turns) before call {self.step['n']} came")
                GATE.hit.set()
        except Exception as exc:  # noqa: BLE001
            self.exc = traceback.format_exc()[-3000:]
            if not GATE.hit.is_set():
                GATE.error = ("SCENE_BUILD_FAILED" if "build" in self.exc else "RESET_GOLD_FAILED", f"{type(exc).__name__}: {exc}"[:600])
                GATE.hit.set()
        finally:
            try:
                if self.ep is not None:
                    self.finish = h.do_finish({"ep": self.ep})
            except Exception:  # noqa: BLE001
                self.finish = {"error": traceback.format_exc()[-1500:]}
            self.done.set()

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="rua-gold")
        self.thread.start()


def target_of(step_row) -> dict:
    return {"n": int(step_row["n"]), "call": step_row["call"], "verb": step_row.get("verb"), "args": step_row.get("args") or [],
            "instrument": step_row.get("instrument"), "phase": step_row.get("phase")}


SNAP_MODES = (None, "use", "make", "auto")


def reset_to_step(step_row: dict, *, out_dir: str, timeout_s: float = 14400.0, snapshot: str | None = None) -> dict:
    """-> {ep, inner, gold, captured, reset: {wall_s, ckpt, carried_calls, live_calls, ...}}.  Blocks until call n is held.
    snapshot: None (default: the recorded checkpoints + live replay, unchanged) | 'use' | 'make' | 'auto' (module doc)."""
    if snapshot not in SNAP_MODES:
        raise ResetError("CONTRACT", f"snapshot must be one of {SNAP_MODES}, got {snapshot!r}")
    t0 = time.time()
    try:
        return _reset_once(step_row, out_dir=out_dir, timeout_s=timeout_s, snapshot=snapshot, t0=t0)
    except ResetError as exc:
        used = LAST.get("store_file")
        branch = retry_branch(exc)
        print(f"[rua] reset_to_step {step_row.get('task')}/{step_row.get('n')}: {exc.code} ({exc.sub}, failing call {exc.fail_n}, "
              f"carried {exc.carried}) -> {branch}{' (start file ' + str(exc.start_file or used) + ')' if (exc.start_file or used) else ''}: "
              f"{exc.message[:200]}", flush=True)
        if branch == "RETRY_FROM_CALL_1" and snapshot in ("use", "auto") and used:
            bad = Path(used)
            aside = quarantine_snapshot(bad, f"{exc.code}: {exc.message}"[:600])
            r = _reset_once(step_row, out_dir=out_dir, timeout_s=timeout_s, snapshot="make" if snapshot == "auto" else None, t0=t0)
            r["reset"]["snapshot"] = dict(r["reset"].get("snapshot") or {}, refused_file=str(bad), moved_to=aside, refused_why=exc.message[:300])
            return r
        if branch == "RETRY_OLDER_ONCE":
            older = older_kept(exc.start_file)
            RETRY.clear()
            RETRY.update(active=True, root=older[1] if older else None, max_step=older[0] if older else 0, after=f"{exc.code}: {exc.message}"[:300],
                         failed_start=str(exc.start_file))
            print(f"[rua] reset_to_step {step_row.get('task')}/{step_row.get('n')}: one retry "
                  f"{'from kept step ' + str(older[0]) + ' of ' + str(older[1]) if older else 'from call 1 (no older kept file in that run)'}; "
                  f"nothing set aside", flush=True)
            try:
                r = _reset_once(step_row, out_dir=out_dir, timeout_s=timeout_s, snapshot=snapshot, t0=t0)
            except ResetError as exc2:
                print(f"[rua] reset_to_step {step_row.get('task')}/{step_row.get('n')}: the retry failed too: {exc2.code}: "
                      f"{exc2.message[:200]} -> ANSWER_NOW", flush=True)
                raise
            finally:
                RETRY.clear()
            r["reset"]["retry"] = {"after": exc.message[:300], "failed_start": str(exc.start_file), "from_step": older[0] if older else 0}
            return r
        raise


RETRY = {}
RESTORE_CODES = ("SIM_DIVERGED", "EXECUTOR_ERROR")   # executor harness codes (god_assist.HARNESS) that line 396 maps to RESET_GOLD_FAILED;
                                                      # CKPT_ABORT / CKPT_STOP (the restore's own refusals) are CKPT_REFUSED


def older_kept(start_file) -> tuple | None:
    """(step, run root) of the next older kept file in the same run dir as `start_file` (.../<root>/ckpt/B/<task>/step_NNNN.ckpt)."""
    if not start_file:
        return None
    f = Path(str(start_file))
    try:
        k0 = int(f.stem.split("_")[1])
    except (ValueError, IndexError):
        return None
    ks = []
    for p in f.parent.glob("step_*.ckpt"):
        try:
            k = int(p.stem.split("_")[1])
        except (ValueError, IndexError):
            continue
        if 1 <= k < k0:
            ks.append(k)
    return (max(ks), str(f.parents[3])) if ks else None


def retry_branch(exc) -> str:
    """12-16 (the l4_mw_solvent_limit_2/44 case, cert2's read): which way a failed reset goes.
    RETRY_FROM_CALL_1 (start file set aside, as before): the error points at the START FILE: CKPT_REFUSED (the restore refused it) or
      the sub-code NEVER_SEEN ('call k arrived but call n was never seen': its call count does not fit the index).
    RETRY_OLDER_ONCE (nothing set aside): RESET_GOLD_FAILED with calls carried from a start file AND either the failing call is the
      first live call after the restore (LIVE_FAIL at carried + 1) or the code is a restore-like harness code (RESTORE_CODE): the
      start file may be at fault, so one retry from the next older kept file of the same run, else from call 1.
    ANSWER_NOW (nothing set aside): everything else, e.g. GATE_MISMATCH at the target call (the gold vs the step index, the same from
      any start), a live failure later in the replay, the gold ending early, a closed shell, a timeout."""
    if exc.code == "CKPT_REFUSED" or exc.sub == "NEVER_SEEN":
        return "RETRY_FROM_CALL_1"
    if exc.code == "RESET_GOLD_FAILED" and (exc.carried or 0) > 0 and not RETRY.get("active") and (
            exc.sub == "RESTORE_CODE" or (exc.sub == "LIVE_FAIL" and exc.fail_n is not None and int(exc.fail_n) == int(exc.carried) + 1)):
        return "RETRY_OLDER_ONCE"
    return "ANSWER_NOW"


LAST = {}


def _reset_once(step_row, *, out_dir, timeout_s, snapshot, t0):
    h = NS["host"]
    if h is None:
        raise ResetError("HOST_ERROR", "step_reset.install(host) was not called")
    LAST.clear()
    GATE.clear()
    if KEEP_CKPTS and PREHOLD and getattr(h, "CK", None) is not None:
        h.CK.ON = True                  # the keep writer is on for the replay up to the hold (switched off at the hold)
    GATE.target = target_of(step_row)
    GATE.task_id = step_row["task"]
    GATE.snap_mode = snapshot
    run = GoldRun(step_row, out_dir)
    run.start()
    if not GATE.hit.wait(timeout_s):
        GATE.error = ("RESET_GOLD_FAILED", f"call {step_row['n']} did not come within {timeout_s:.0f} s")
    res = (run.info.get("reset") or {}).get("resume")
    store = str(snapshot_store()) if snapshot else None
    if store and isinstance(res, dict) and str(res.get("file") or "").startswith(store + os.sep):
        LAST["store_file"] = res["file"]
    if GATE.error is not None:
        code, msg = GATE.error
        sub, fail_n = GATE.sub, GATE.fail_n
        ctl0 = getattr(h, "_CKBOX", {}).get("ctl")
        carried0 = sum(1 for x in (getattr(ctl0, "calls", None) or []) if x.get("carried")) if ctl0 is not None else 0
        GATE.after = True
        GATE.released.set()
        GATE.closed.set()
        run.done.wait(1800)
        if run.done.is_set():
            GATE.clear()
        err = ResetError(code, msg + (f" | {run.exc[-600:]}" if run.exc else ""))
        err.sub, err.fail_n, err.carried = sub, fail_n, carried0
        err.start_file = (res or {}).get("file") if isinstance(res, dict) else None
        raise err
    ctl = getattr(h, "_CKBOX", {}).get("ctl")
    carried = sum(1 for x in (getattr(ctl, "calls", None) or []) if x.get("carried")) if ctl is not None else 0
    refused = run.info.get("ckpt_refused") or (_fallback_reason(ctl, res, carried, int(step_row["n"]) - 1, run.info) if REPORT_FALLBACK else None)
    info = {"wall_s": round(time.time() - t0, 1), "ckpt": res, "carried_calls": carried, "live_calls": int(step_row["n"]) - 1 - carried,
            "ckpt_refused": refused, "scene_build_s": (run.info.get("reset") or {}).get("scene_build_s"),
            "turns_run": run.turns_run, "ckpt_used": bool(res) and carried > 0,
            "kept_candidates": run.info.get("kept_candidates"), "jobstack_stripped": dict(STRIPPED), "list_fix": dict(LISTFIXED) if LIST_FIX else None, "stack_fix": dict(STACKFIXED) if STACK_FIX else None,
            "missing_cand_dirs": run.info.get("missing_cand_dirs"), "kept_scan": run.info.get("kept_scan"),
            "ckpt_passed_over": [str(x)[:300] for x in (getattr(ctl, "refused", None) or [])][:8]}
    if snapshot:
        rst = _restore_info(ctl) or {}
        used = rst.get("file") if str(rst.get("file") or "").startswith(str(store) + os.sep) else None
        info["snapshot"] = {"mode": snapshot, "store": store, "used": used, "chosen": LAST.get("store_file"), "exact": GATE.snap_exact,
                            "walk": [str(x)[:300] for x in (getattr(ctl, "walk", None) or [])][:6],
                            "saved": GATE.snap_saved, "candidates": run.info.get("snapshot_candidates"),
                            "restore": _restore_info(ctl), "prepass_cache": {"hits": PREPASS["hits"], "misses": PREPASS["misses"]}}
    return {"ep": run.ep, "inner": h.HOST.ex, "gold": run, "captured": {k: v for k, v in (GATE.captured or {}).items() if k != "world"},
            "reset": info}


def advance(next_row: dict, *, timeout_s: float = 1800.0) -> dict:
    """12-19 (whole task on host2): go on from the held call n to the task's next index step n' (> n) on the scene as it is.

    Call n returns OK to the gold's chemlab text world (the step's verdict is the host's record, never enforced here: a step that
    failed physically leaves the scene as it is, and the next step is judged on that scene by its own rule); the gate's target becomes
    call n'; the gold's text world plans and issues its next calls.  Calls between n and n' that are instrument calls run as the gold's
    own (they were never robot steps of the index); a robot verb between them (execute / goto with no index step) is refused and
    stops the task (UNINDEXED_ROBOT_CALL).  Call n' is held exactly as a reset holds its call; nothing is restored, replayed or saved
    (no snapshot).  -> {captured, between: [live calls between], wall_s}.  Raises ResetError when call n' does not come."""
    t0 = time.time()
    if GATE.after or GATE.error is not None or not GATE.hit.is_set() or GATE.target is None:
        raise ResetError("NO_HELD_CALL", "no gold call is held: the whole task cannot go on")
    if int(next_row["n"]) <= int(GATE.target["n"]) or next_row.get("task") != GATE.task_id:
        raise ResetError("CONTRACT", f"{next_row.get('id')} is not a later step of task {GATE.task_id} (held call {GATE.target['n']})")
    old = GATE.released
    with GATE.lock:
        n_live = len(GATE.live)
        GATE.hit, GATE.released = threading.Event(), threading.Event()
        GATE.captured, GATE.snap_mode, GATE.snap_saved, GATE.snap_exact = None, None, None, False
        GATE.sub, GATE.fail_n = None, None
        GATE.target = target_of(next_row)
        GATE.whole_task = True
        GATE.cont = _outcome(True, "OK", "", {"physical": True, "rua_step": True, "whole_task": True})
    old.set()
    if not GATE.hit.wait(timeout_s):
        GATE.error = ("RESET_GOLD_FAILED", f"call {next_row['n']} did not come within {timeout_s:.0f} s")
    between = list(GATE.live[n_live:])
    if GATE.error is not None:
        code, msg = GATE.error
        err = ResetError(code, msg)
        err.sub, err.fail_n = GATE.sub, GATE.fail_n
        raise err
    return {"captured": {k: v for k, v in (GATE.captured or {}).items() if k != "world"}, "between": between,
            "wall_s": round(time.time() - t0, 2)}


def release(outcome_readout: dict | None, gold: GoldRun, wait_s: float = 1800.0) -> dict:
    """Let call n return the step's outcome (OK when the class check passed, else its code) and wait for the chemlab episode's end."""
    r = outcome_readout or {}
    if r.get("success"):
        GATE.outcome = _outcome(True, "OK", "", {"physical": True, "rua_step": True})
    else:
        GATE.outcome = _outcome(False, str(r.get("code") or "RUA_STEP_FAILED"), "the robot-use step did not achieve the verb",
                                {"physical": True, "rua_step": True})
    GATE.released.set()
    GATE.closed.set()
    gold.done.wait(wait_s)
    if gold.done.is_set():
        GATE.clear()            # the chemlab episode is over: the host's other routes run gold calls normally again
    return {"gold_finished": gold.done.is_set(), "gold_summary": (gold.finish or {}).get("summary") if isinstance(gold.finish, dict) else None}


# ------------------------------------------------------------------------------------------------ step-start snapshots
SNAPSHOT_ROOT = WH.STATES       # outside git; RUA_SNAPSHOT_DIR overrides the store


def snapshot_store() -> Path:
    d = os.environ.get("RUA_SNAPSHOT_DIR")
    if d:
        return Path(d).resolve()
    h = NS["host"]
    snap = Path(str(getattr(h, "SNAP", "") or "nosnap")).name
    tr = Path(str(getattr(getattr(h, "my", None), "trace_dir", "") or "notraces")).resolve()
    return SNAPSHOT_ROOT / f"{snap}__{tr.name}_{hashlib.sha1(str(tr).encode()).hexdigest()[:8]}"


def snapshot_dir(task: str) -> Path:
    return snapshot_store() / "ckpt" / "B" / task


def snapshot_steps(task: str, max_step: int | None = None) -> list:
    """Steps of the store's snapshots of `task` (newest first), <= max_step."""
    out = []
    for p in snapshot_dir(task).glob("step_*.ckpt"):
        try:
            k = int(p.stem.split("_")[1])
        except (ValueError, IndexError):
            continue
        if k >= 1 and (max_step is None or k <= max_step):
            out.append(k)
    return sorted(out, reverse=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp%d" % os.getpid())
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _ensure_baseline_control(ex, world) -> None:
    """A run with no checkpoint control (reset from call 1): a Control that only counts calls and holds the start baseline, so the
    state at the hold can be written as a checkpoint.  The checkpoint module's own Control + baseline (ON only for the baseline call)."""
    h = NS["host"]
    CK = getattr(h, "CK", None)
    box = getattr(h, "_CKBOX", None)
    if CK is None or box is None or box.get("ctl") is not None:
        return
    from chemlab.rl.tasks import resolve

    ctl = CK.Control(resolve(GATE.task_id), Path(h.OUT) / "batch", h.B.args_cli.shim, h.B.CODE_AT_START, Path(h.my.ckpt_resume).name, "B")
    on0 = CK.ON
    CK.ON = True                    # baseline() returns at once unless ON or a carry; nothing else reads ON during this call
    try:
        ctl.baseline(ex, world)
    finally:
        CK.ON = on0
    ctl.rua_baseline_only = True
    box["ctl"] = ctl


def save_snapshot(ex, world, kind, a, n) -> dict:
    """At the hold of call n (calling thread; the save runs on the main thread): checkpoint n-1 into the store."""
    h = NS["host"]
    CK = getattr(h, "CK", None)
    ctl = (getattr(h, "_CKBOX", None) or {}).get("ctl")
    t0 = time.time()
    if n < 2:
        return {"saved": False, "why": "call 1: the start of the task is the scene build itself"}
    if CK is None or ctl is None or getattr(ctl, "graph", None) is None:
        return {"saved": False, "why": "no checkpoint control with a baseline in this run"}
    src = getattr(ctl, "src", None) or {}
    store = snapshot_store()
    if str(src.get("file") or "").startswith(str(store) + os.sep) and int(src.get("step") or 0) == n - 1:
        GATE.snap_exact = True
        return {"saved": False, "why": "the start came from this snapshot", "file": src.get("file")}
    if ctl.abort or ctl.first_failed is not None or ctl.forced or getattr(ctl, "incomplete", None):
        return {"saved": False, "why": f"checkpoint control not clean (abort {ctl.abort!r}, first_failed {ctl.first_failed}, "
                                       f"forced {bool(ctl.forced)}, incomplete {bool(getattr(ctl, 'incomplete', None))})"}
    if len(ctl.calls) != n - 1 or int(ctl.n) != n:
        return {"saved": False, "why": f"call count {len(ctl.calls)} / {ctl.n} does not match the hold at call {n}"}
    sig = CK.call_sig(kind, world, a)         # the before-call record of call n (what a resume checks before restoring)
    ex.queue.submit(ctl._save, ex, world, n - 1, timeout=3600.0)
    f = CK.ckpt_path(ctl.base, GATE.task_id, n - 1)
    dropped = _drop_job_stack(CK, f)
    blobs = set(CK.LAST_BLOBS)
    d = snapshot_dir(GATE.task_id)
    (d / "blobs").mkdir(parents=True, exist_ok=True)
    nb = 0
    for hb in blobs:
        b_src, b_dst = f.parent / "blobs" / f"{hb}.npy", d / "blobs" / f"{hb}.npy"
        if not b_dst.exists():
            _atomic_copy(b_src, b_dst)
            nb += b_dst.stat().st_size
    dst = d / f.name
    nxt = dst.with_name(f"step_{n - 1:04d}.next.json")
    tmp = nxt.with_name(nxt.name + ".tmp%d" % os.getpid())
    tmp.write_text(json.dumps(sig))
    os.replace(tmp, nxt)
    meta = {"step_task": f"{GATE.task_id}/{n}", "task": GATE.task_id, "n": n, "ckpt_step": n - 1, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pid": os.getpid(), "host_out": str(h.OUT), "resumed_from": src.get("file"), "carried": sum(1 for c in ctl.calls if c.get("carried")),
            "baseline_only_control": bool(getattr(ctl, "rua_baseline_only", False)), "next_sig": sig, "dropped_job_stack": dropped}
    (dst.with_name(f"step_{n - 1:04d}.rua.json")).write_text(json.dumps(meta, indent=1, default=str))
    _atomic_copy(f, dst)                      # the step file last: a reader never sees a file without its blobs / .next.json
    size = dst.stat().st_size
    try:
        f.unlink()
    except OSError:
        pass
    return {"saved": True, "file": str(dst), "ckpt_step": n - 1, "bytes": size, "new_blob_bytes": nb, "blobs": len(blobs),
            "wall_s": round(time.time() - t0, 2)}


def _is_job_stack(p_) -> bool:
    try:
        return str(p_[0]).endswith(".jobwait") and len(p_) > 1 and tuple(p_[1])[1] == "_CUR"
    except (TypeError, IndexError):
        return False


def _drop_job_stack(CK, f: Path) -> dict:
    """Leave the main-thread queue's job stack (matterix_tasks.chemlab_embodied.jobwait._CUR: the states of the jobs running right now)
    out of a snapshot.  It is runtime bookkeeping, not scene state: at the baseline it holds the scene-build job, whose `nth` counts
    the builds of the PROCESS, so the file's list witness of it matched only a resume at the same build count of a process (first
    test 12-07 15:14: 'the rows of jobwait['_CUR'] differ ... (1 rows saved, 1 here)').  The sweeps' files never had it: their
    scene builds ran outside a queue job (empty list at the baseline).  The file is re-written with the same writer (write_ckpt)."""
    doc = CK.read_ckpt(f)
    out = _strip_job_stack(doc)
    if out["graph"] or out["lists"]:
        CK.write_ckpt(f, doc)
    return out


def _strip_job_stack(doc) -> dict:
    """In place: drop the job stack (jobwait._CUR) from a checkpoint document's state graph and list witness -> counts dropped."""
    st = doc.get("state") if isinstance(doc, dict) else None
    if not isinstance(st, dict) or st.get("graph") is None:
        return {"graph": 0, "lists": 0}
    g0, w0 = len(st["graph"]), len(st.get("lists") or [])
    st["graph"] = [(p_, nd) for p_, nd in st["graph"] if not _is_job_stack(p_)]
    if st.get("lists") is not None:
        st["lists"] = [(pre, rows) for pre, rows in st["lists"] if not _is_job_stack(pre)]
    return {"graph": g0 - len(st["graph"]), "lists": w0 - len(st.get("lists") or [])}


# 12-16: a kept checkpoint (RUA_CKPT_KEEP, written by the checkpoint module's
# own keep, not by save_snapshot) still holds the job stack: at its baseline the scene-build job (verb 'build', nth = the builds of
# that PROCESS so far).  Its list witness then matched only a resume at the same build count of a process, so every later reset of a
# host refused it ("the rows of jobwait['_CUR'] differ ... (1 rows saved, 1 here)") and the module replayed from call 1 in the same
# scene, without an error (cert 03:46, l4_combustion_dry_2/9).  The job stack is runtime bookkeeping (see _drop_job_stack): every
# document the checkpoint module reads in this process is read without it.  RUA_CKPT_STRIP_JOBSTACK=0 = before.
# The 12-16 resume repair (job-stack strip, kept dirs, fallback reasons) is OFF by default for owner PHYSGOLD only: the 336-step
# run on pt1214_c15h started 03:49 and must not change under way when a lane's host restarts.  RUA_CKPT_RESUME_1216=1/0
# switches all three on/off for any owner; the single switches below still win.
# 12-16 09:03: the PHYSGOLD exception is gone (it had served its purpose and caused the missing checkpoints of the night); an earlier check's
# pass.sh:19 and lane_restart.py:75 set their RUA_CKPT_* values themselves (RUA_CKPT_USE_KEPT=0: an earlier check passes its starts explicitly).
_R1216 = os.environ.get("RUA_CKPT_RESUME_1216", "1")
_PT1214 = (os.environ.get("RUA_OVERLAY") or "").startswith("pt1214")   # builds of the physics repair: the verified read-side repairs default on
STRIP_JOBSTACK = os.environ.get("RUA_CKPT_STRIP_JOBSTACK", _R1216) != "0"
STRIPPED = {"docs": 0, "graph": 0, "lists": 0}


# 12-16 07:2x: three more module lists refused kept starts at a fresh baseline.  These globals
# live as long as the PROCESS, so the writer's baseline held rows of its earlier tasks that a new host does not have ("is no list at
# this baseline" / "rows differ, 44 saved, 3 here").  What each one is (read in pt1214_c15h chemlab_embodied):
#  - clamps.CAP_FILTER_LOG (clamps.py:255, appends at :514/:516/:637/:639/:1134/:1355/:1372/:1377/:1395 and phys1214_caprest.py:95):
#    nothing in the scene code reads it (only test_caprest.py, offline) -> a LOG: dropped from the file like the job stack.
#  - phys1214_gestures._STATE['goal_stops'] (phys1214_gestures.py:563, append after a drag ended at its goal): nothing reads it
#    (_STATE reads are 'installed' :847 and 'tips' :1360 only) -> a LOG: dropped.
#    The same holds for every other list of _STATE (contact_stops :582, relaxed :683, ramps :736, parks :1165/:1218, releases :1269,
#    park_stops :1345, pulls :892, drags :968: appends only; gr14_seen :1182 is a set for the GR14_DUMP debug dump) -> LOGs: dropped.
#  - skills._POUR_SC[(src, tgt)]._pp_specs (skills.py:3975 keeps the pour's scene; plan_props.py:131-159 specs(): 'cached on it', computed
#    from the scene build's poses when missing): a CODE CACHE of an earlier task's scene in the writer (165 rows; scan 07:4x: 4 kept
#    files, l4_hotplate_recrystallization_2) -> dropped like the checkpoint module's own code caches (never restored).
#  - holder_stand._FLAST[obj] (holder_stand.py:135 written, :113 READ by keep_last moves as the hand goal's xy correction, :227 popped
#    when a holder place is planned) -> REAL STATE: never dropped.  Its rows (one [dx, dy] per env, from _n2640_corr[:, :2]) are
#    rebuilt as one whole value from the file's per-number changes and the list's witness is dropped, so the value is RESTORED into
#    a baseline that has no such key.  When a number is missing from the file (it equalled the writer's baseline, which is not
#    saved) the value cannot be rebuilt: the file stays as it is and the checkpoint module refuses it as before.
# RUA_CKPT_LIST_FIX=1 switches this on (default 0: only the newly started hosts set it; running hosts imported the old file).
# 12-16 09:03: default 1 for RUA_OVERLAY pt1214* (author test 07:3x slot 107 l4_mw_suzuki_is_2 from kept 158; an earlier check uses it on its
# lane restarts since 07:4x), 0 for every other build (the project's default build does not change without their word); the env value wins.
LIST_FIX = os.environ.get("RUA_CKPT_LIST_FIX", "1" if _PT1214 else "0") != "0"
LOG_LISTS = ((".clamps", ("CAP_FILTER_LOG",)),) + tuple((".phys1214_gestures", ("_STATE", k)) for k in (
    "goal_stops", "contact_stops", "relaxed", "ramps", "parks", "park_stops", "releases", "pulls", "drags"))
CACHE_LISTS = ((".skills", ("_POUR_SC", None, "_pp_specs")),)   # None: any key
REAL_LISTS = ((".holder_stand", ("_FLAST",), 2),)   # (module, keys up to the dict, numbers per row)
LISTFIXED = {"docs": 0, "log_graph": 0, "log_lists": 0, "rebuilt": 0, "not_rebuilt": []}


def _under(p_, mod, keys) -> bool:
    try:
        if not str(p_[0]).endswith(mod) or len(p_) < 1 + len(keys):
            return False
        return all(k is None or tuple(p_[1 + i])[1] == k for i, k in enumerate(keys))
    except (TypeError, IndexError):
        return False


def _list_fix(doc) -> dict:
    """In place: drop the LOG_LISTS from a checkpoint document's state graph and list witness, and rebuild REAL_LISTS values whole."""
    out = {"log_graph": 0, "log_lists": 0, "rebuilt": 0, "not_rebuilt": []}
    st = doc.get("state") if isinstance(doc, dict) else None
    if not isinstance(st, dict) or st.get("graph") is None:
        return out
    g0, w0 = len(st["graph"]), len(st.get("lists") or [])
    drop = LOG_LISTS + CACHE_LISTS
    st["graph"] = [(p_, nd) for p_, nd in st["graph"] if not any(_under(p_, m, k) for m, k in drop)]
    if st.get("lists") is not None:
        st["lists"] = [(pre, rows) for pre, rows in st["lists"] if not any(_under(pre, m, k) for m, k in drop)]
    out["log_graph"], out["log_lists"] = g0 - len(st["graph"]), w0 - len(st.get("lists") or [])
    for mod, keys, width in REAL_LISTS:
        for pre, saved in list(st.get("lists") or []):
            pre = tuple(pre)
            if saved is None or len(pre) != 2 + len(keys) or not _under(pre, mod, keys):
                continue
            n = len(saved)
            leaves, other = {}, False
            for p_, nd in st["graph"]:
                p_ = tuple(p_)
                if p_[:len(pre)] != pre:
                    continue
                rest = p_[len(pre):]
                if len(rest) == 2 and rest[0][0] == "i" and rest[1][0] == "i" and nd[0] == "v" and isinstance(nd[1], (int, float)):
                    leaves[(rest[0][1], rest[1][1])] = nd
                else:
                    other = True
            want = {(r, c) for r in range(n) for c in range(width)}
            if other or set(leaves) != want:
                out["not_rebuilt"].append(f"{pre[0].split('.')[-1]}{[t[1] for t in pre[1:]]}: {len(leaves)} of {len(want)} numbers in the file"
                                          + (", other changes" if other else ""))
                continue
            whole = ("L", [("L", [leaves[(r, c)] for c in range(width)]) for r in range(n)])
            g = []
            for p_, nd in st["graph"]:
                if tuple(p_)[:len(pre)] == pre:
                    if whole is not None:
                        g.append((pre, whole))
                        whole = None
                    continue
                g.append((p_, nd))
            st["graph"] = g
            st["lists"] = [(q, rows) for q, rows in st["lists"] if tuple(q) != pre]
            out["rebuilt"] += 1
    return out


def _wrap_read_ckpt(CK) -> None:
    if not (STRIP_JOBSTACK or LIST_FIX) or getattr(CK.read_ckpt, "_rua_strip", False):
        return
    orig = CK.read_ckpt

    def read_ckpt(path, *a, **k):
        doc = orig(path, *a, **k)
        if STRIP_JOBSTACK:
            n = _strip_job_stack(doc)
            if n["graph"] or n["lists"]:
                STRIPPED["docs"] += 1
                STRIPPED["graph"] += n["graph"]
                STRIPPED["lists"] += n["lists"]
        if LIST_FIX:
            m = _list_fix(doc)
            if m["log_graph"] or m["log_lists"] or m["rebuilt"] or m["not_rebuilt"]:
                LISTFIXED["docs"] += 1
                for k_ in ("log_graph", "log_lists", "rebuilt"):
                    LISTFIXED[k_] += m[k_]
                LISTFIXED["not_rebuilt"] = (LISTFIXED["not_rebuilt"] + [f"{Path(str(path)).name}: {x}" for x in m["not_rebuilt"]])[-12:]
        return doc

    read_ckpt._rua_strip = True
    read_ckpt._rua_orig = orig
    CK.read_ckpt = read_ckpt


# 12-16: kept checkpoints are offered for resuming.  pool.keep_env / launch.sh keep every 10th + the last 2
# gold-call checkpoints in KEEP_ROOT/<build>/sw<switch hash>/<owner>_s<slot>/ckpt/B, but no reset looked there: a reset took the
# newest file only among the step's sweep runs and the snapshot store (cert2 03:27, l4_tube_reduction_2/105: step 1 of the store,
# while kept steps up to 57 of the same build and switches existed).  Now every kept dir of THIS build + THIS switch hash (the same
# derivation as keep_dir.py) joins the candidate dirs; the checkpoint module takes the newest step <= n-1 over all dirs and checks
# each file as before (format, header, gold fingerprint, witnesses).  Files older than the build directory's last change (st_ctime:
# a promotion renames a new tree into the same name, e.g. pt1214phys 12-16 03:46) are left out.  RUA_CKPT_USE_KEPT=0 = before.
_OWN = os.environ.get("RUA_GUARD_OWNER") or ""
# the 05:3x ban for owners PHYSCERT* / CERT* is lifted (its fault, a kept file of another switch set used, is repaired by the
# identity check of _clean_kept); PHYSGOLD stays 0 (an earlier check passes its starts explicitly and sets RUA_CKPT_USE_KEPT=0 itself).
USE_KEPT = os.environ.get("RUA_CKPT_USE_KEPT", "0" if _OWN == "PHYSGOLD" else _R1216) != "0"
KEPT_SCAN: dict = {}
REPORT_FALLBACK = os.environ.get("RUA_CKPT_REPORT_FALLBACK", _R1216) != "0"
PREHOLD = os.environ.get("RUA_CKPT_PREHOLD", _R1216) != "0"      # writer off at the hold + .prehold.json sidecars (for PHYSGOLD too since 12-16 09:03; an earlier check sets RUA_CKPT_PREHOLD=1 itself)
KEEP_ROOT = WH.STATES / "keep"


def keep_tag_dir() -> Path | None:
    """The kept dirs' <build>/sw<hash> folder: the parent of this host's RUA_CKPT_KEEP_DIR when it names this build (derived by
    launch.sh / pool.keep_env from the launch environment), else the hash of the environment as step_reset was imported."""
    kd = os.environ.get("RUA_CKPT_KEEP_DIR")
    if kd and Path(kd).parent.parent.name == (os.environ.get("RUA_OVERLAY") or "") and Path(kd).parent.is_dir():
        return Path(kd).parent
    return _TAG0


def _tag_now() -> Path | None:
    import re
    e = os.environ
    if not e.get("RUA_OVERLAY"):
        return None
    sw = "\n".join(f"{k}={e[k]}" for k in sorted(e) if k == "EB_PHYS1214" or k.startswith("EB_PHYS1214_"))
    tag = "sw" + hashlib.sha1(sw.encode()).hexdigest()[:8]
    build = re.sub(r"[^A-Za-z0-9_.-]", "_", e["RUA_OVERLAY"])
    return KEEP_ROOT / build / tag


_TAG0 = _tag_now()


def _build_ctime() -> float:
    """st_ctime of the build directory rua_freeze/<RUA_OVERLAY> (a rename into the name sets it); no build dir -> inf (nothing kept used)."""
    try:
        return WH.SNAPSHOT.stat().st_ctime
    except (KeyError, OSError):
        return float("inf")


# 12-16 07:3x (cert 07:2x, l4_combustion_dry_3/3/pick from kept step 2): a restore switched a stack joint off
# that the file has on.  The checkpoint module's _restore writes USD (the joint prim, jointEnabled True), then the state graph
# (StackHold.joints[occ]['on'] True), then the physics (phys_restore): its centre-of-mass write goes through the stack hold's
# forwarder of set_coms_index (stack_hold.py:130-143 -> StackHold.foreign :245), which switches the occupant's joint off
# (stack_hold.py:416-428, host.out "[stack] row 3690 joint off: c6000_crucible_previous -> c6000_vessel (...: set_coms_index)").
# In the run the carrier's next SlotAttach pose write and sync (:309) switch it on again; after a restore no env step comes before
# the hold, so the pick lifted the crucible with the vessel unjoined (9.53 mm, 5 of 5).  Repair (read side only, no settle steps):
# the stack holds' bookkeeping as the file gave it (after the graph, before the physics) is remembered, and as the LAST action of the
# restore every joint the file has on and the restore switched off is enabled again on the stage, its bookkeeping (on, the foreign
# write steps, the log) set back to the file's; a joint the file has off stays off.  RUA_CKPT_STACK_FIX=1 switches it on (default 0).
# 12-16 09:03: VERIFIED by cert 07:58 (step_reset af7c093dbd73, c15h EB all, slot 126: l4_combustion_dry_3/3/pick from kept step 2
# 4/4 OK, joint on at the hold, vessel 0.0 mm; stack-free l4_hood_dilution_2/4/pick from a kept start = call 1, no fix line; evidence
# dyn/cert_keep/fx*).  Default 1 for RUA_OVERLAY pt1214*, 0 for every other build; the env value wins.
STACK_FIX = os.environ.get("RUA_CKPT_STACK_FIX", "1" if _PT1214 else "0") != "0"
STACKFIXED: dict = {"restores": 0, "back_on": []}


def _stack_holds(ex) -> list:
    st = getattr(ex, "_stack", None)
    return [st] if st is not None and hasattr(st, "joints") else []


def _wrap_stack_restore(CK) -> None:
    if not STACK_FIX or getattr(CK.phys_restore, "_rua_stack", False):
        return
    import copy
    orig_phys = CK.phys_restore

    def phys_restore(ex, state, problems, *a, **k):
        try:
            ex._rua_stack_file = [(sh, copy.deepcopy(sh.joints), copy.deepcopy(sh.last_foreign), len(sh.log)) for sh in _stack_holds(ex)]
        except Exception as exc:  # noqa: BLE001
            ex._rua_stack_file = None
            print(f"[rua] RUA_CKPT_STACK_FIX: stack state not read ({type(exc).__name__}: {exc})", flush=True)
        return orig_phys(ex, state, problems, *a, **k)

    phys_restore._rua_stack = True
    CK.phys_restore = phys_restore
    orig_restore = CK.Control._restore

    def _restore(self, ex, world, *a, **k):
        ex._rua_stack_file = None
        info = orig_restore(self, ex, world, *a, **k)
        snap, ex._rua_stack_file = getattr(ex, "_rua_stack_file", None), None
        back = []
        for sh, joints, lf, nlog in snap or []:
            try:
                import isaaclab.sim as sim_utils
                from pxr import UsdPhysics

                stage = sim_utils.get_current_stage()
                for occ, jf in joints.items():
                    j = sh.joints.get(occ)
                    if not jf.get("on") or j is None or j.get("on") or j.get("path") != jf.get("path"):
                        continue
                    prim = stage.GetPrimAtPath(j["path"])
                    if not prim.IsValid():
                        back.append(f"{occ}: joint prim {j['path']} missing, left off")
                        continue
                    UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(True)
                    j["on"] = True
                    back.append(f"{occ} -> {j['holder']}")
                if back:
                    sh.last_foreign.clear()
                    sh.last_foreign.update(lf)
                    off_rows = [r for r in sh.log[nlog:] if r.get("event") == "off"]
                    del sh.log[nlog:]
                    print(f"[rua] RUA_CKPT_STACK_FIX: stack joints the restore switched off, on again as in the file: {back} "
                          f"(off by the restore: {[r.get('why') for r in off_rows][:6]})", flush=True)
            except Exception as exc:  # noqa: BLE001
                back.append(f"failed: {type(exc).__name__}: {exc}")
                print(f"[rua] RUA_CKPT_STACK_FIX failed: {type(exc).__name__}: {exc}", flush=True)
        STACKFIXED["restores"] += 1
        STACKFIXED["back_on"] = back
        if isinstance(info, dict):
            info["stack_fix"] = back
        return info

    _restore._rua_stack = True
    CK.Control._restore = _restore


def _wrap_write_ckpt(CK) -> None:
    """12-16 (a kept start of a failed or disturbed run must not become a start for others): every checkpoint this host keeps
    BEFORE its hold gets a sidecar <file>.prehold.json.  The module writes checkpoint k only when calls 1..k were all OK, no call was
    forced and nothing was aborted (eb_checkpoint after-call: 'nothing is saved after' the first failure); GOD_ASSIST files are refused
    by their header.  Before the hold only the gold replays (no probe, no model action).  kept_dirs() offers only files with it."""
    if getattr(CK.write_ckpt, "_rua_prehold", False):
        return
    orig = CK.write_ckpt
    base = os.path.realpath(os.environ.get("EB_CKPT_DIR", "/nonexistent"))

    def write_ckpt(path, doc, *a, **k):
        r = orig(path, doc, *a, **k)
        try:
            if GATE.target is not None and not GATE.hit.is_set() and os.path.realpath(str(path)).startswith(base + os.sep):
                h_ = (doc or {}).get("header") or {}
                if int(h_.get("step") or 0) < int(GATE.target["n"]) and not h_.get("god_assist"):
                    Path(str(path) + ".prehold.json").write_text(json.dumps({
                        "task": GATE.task_id, "step": h_.get("step"), "hold": GATE.target["n"], "build": os.environ.get("RUA_OVERLAY"),
                        "identity": host_identity(),
                        "owner": os.environ.get("RUA_GUARD_OWNER"), "pid": os.getpid(), "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "why": "written by the gold replay before the hold: calls 1..step all OK (module rule), nothing after the hold"}))
        except Exception:  # noqa: BLE001 - a missing sidecar only means the file is not offered
            pass
        return r

    write_ckpt._rua_prehold = True
    CK.write_ckpt = write_ckpt


# 12-16 05:4x (cert dyn/cert_keep: an EB-all step planted in the folder of an 'all + CAV_CRUCSEAT=0' host was used): the folder
# name is not trusted.  The sidecar carries the full identity of the writing host and the offer compares all of it with this host:
#   build      RUA_OVERLAY
#   overlay    sha1 over the overlay's own files (OVERLAY.txt list: path + md5 of each file as installed)
#   env        every environment value that can change the physics or the gold replay: EB_* (not the checkpoint / job-timeout /
#              harness bookkeeping EB_CKPT*, EB_JOB_*, EB_HARNESS_*), CHEMLAB_* (not CHEMLAB_ROOT), ISAACL5_DEVICE, RUA_HOST_SCRIPT,
#              RUA_PHYSSUP_DIR
#   code       sha1 of the RUA host code that runs inside the scene (rua/isaac/*.py except the reset / pool / index bookkeeping and
#              tests) and of the files RUA_PHYSSUP_DIR and CHEMLAB_GESTURE_CLASS_TABLE name
#   task, step < hold
# Anything different or missing (an older sidecar) -> not offered; the reason goes to kept_scan / ckpt_refused.
_ENV_SKIP = ("EB_CKPT", "EB_JOB_", "EB_HARNESS_")
_CODE_SKIP = {"step_reset.py", "pool.py", "keep_dir.py", "index.py", "extend_traces.py", "verify_b1.py", "host_export.py"}
_IDENT: dict = {}


def _sha_files(paths) -> str:
    h = hashlib.sha1()
    for f in sorted(set(str(x) for x in paths)):
        try:
            h.update(f.encode() + b"\0" + hashlib.md5(Path(f).read_bytes()).hexdigest().encode() + b"\n")
        except OSError:
            h.update(f.encode() + b"\0missing\n")
    return h.hexdigest()[:16]


def host_identity() -> dict:
    if _IDENT:
        return _IDENT
    e = os.environ
    env = {k: e[k] for k in sorted(e) if (k.startswith("EB_") and not k.startswith(_ENV_SKIP)) or (k.startswith("CHEMLAB_") and k != "CHEMLAB_ROOT")
           or k in ("ISAACL5_DEVICE", "RUA_HOST_SCRIPT", "RUA_PHYSSUP_DIR")}
    build = e.get("RUA_OVERLAY") or ""
    snap = Path(e.get("EB_SNAPSHOT") or WH.SNAPSHOT)
    try:
        listed = [ln.strip() for ln in (snap / "OVERLAY.txt").read_text().splitlines()[1:] if ln.strip() and not ln.startswith((" ", "#"))]
    except OSError:
        listed = []
    ovl = _sha_files(snap / x for x in listed) if listed else "no OVERLAY.txt"
    here = Path(__file__).resolve().parent
    code = [p for p in here.glob("*.py") if p.name not in _CODE_SKIP and not p.name.startswith("test_")]
    if e.get("RUA_PHYSSUP_DIR"):
        code += list(Path(e["RUA_PHYSSUP_DIR"]).glob("*.py"))
    if e.get("CHEMLAB_GESTURE_CLASS_TABLE"):
        code.append(Path(e["CHEMLAB_GESTURE_CLASS_TABLE"]))
    _IDENT.update(build=build, overlay=ovl, overlay_files=len(listed), env=env, code=_sha_files(code))
    return _IDENT


def _clean_kept(p: Path, task: str | None = None) -> str | None:
    """None when the kept file at p may start a run on this host, else the reason."""
    sc = Path(str(p) + ".prehold.json")
    try:
        m = json.loads(sc.read_text())
        dt = sc.stat().st_mtime - p.stat().st_mtime        # written right after the file: a later file of the same name has no sidecar
    except (OSError, ValueError):
        return "no sidecar"
    if not 0.0 <= dt <= 30.0:
        return f"sidecar {dt:.0f} s away from the file"
    if "identity" not in m:
        return "old sidecar (no identity)"
    if task is not None and m.get("task") != task:
        return f"task {m.get('task')} != {task}"
    if not (int(m.get("step") or 0) < int(m.get("hold") or 0) and p.name.startswith(f"step_{int(m.get('step') or 0):04d}")):
        return "step not before its hold"
    mine, its = host_identity(), m["identity"]
    for k in ("build", "overlay", "code"):
        if its.get(k) != mine.get(k):
            return f"{k} differs ({str(its.get(k))[:40]} != {str(mine.get(k))[:40]})"
    a, b = its.get("env") or {}, mine.get("env") or {}
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if diff:
        k = diff[0]
        return f"env differs: {k}={a.get(k)!r} there, {b.get(k)!r} here" + (f" (+{len(diff) - 1} more)" if len(diff) > 1 else "")
    return None


def kept_dirs(task: str, max_step: int) -> list:
    """[(newest usable step, <keep>/<owner>_s<slot>/ckpt/B)] of this build + switch hash holding the task, newest step first."""
    root = keep_tag_dir()
    KEPT_SCAN.clear()
    KEPT_SCAN.update(root=str(root), use=USE_KEPT)
    if not USE_KEPT or root is None or not root.is_dir():
        return []
    t0 = _build_ctime()
    out = []
    KEPT_SCAN.update(dirs=0, files=0, old=0, no_sidecar=0, ok=0)
    for b in root.glob("*/ckpt/B"):
        d = b / task
        best = 0
        KEPT_SCAN["dirs"] += 1
        for p in d.glob("step_*.ckpt"):
            try:
                k = int(p.stem.split("_")[1])
                if not 1 <= k <= max_step:
                    continue
                KEPT_SCAN["files"] += 1
                if p.stat().st_mtime < t0:
                    KEPT_SCAN["old"] += 1
                elif (why := _clean_kept(p, task)) is not None:
                    KEPT_SCAN["no_sidecar"] += 1
                    if len(KEPT_SCAN.setdefault("refused", [])) < 6:
                        KEPT_SCAN["refused"].append(f"{p.parent.parent.parent.parent.name}/{p.name}: {why}")
                else:
                    KEPT_SCAN["ok"] += 1
                    best = max(best, k)
            except (ValueError, IndexError, OSError):
                continue
        if best:
            out.append((best, str(b)))
    return sorted(out, reverse=True)


def quarantine_snapshot(path: Path, why: str) -> str | None:
    if not path.exists():
        return None
    aside = path.with_name(path.name + ".refused." + time.strftime("%m%d_%H%M%S"))
    try:
        os.replace(path, aside)
        aside.with_name(aside.name + ".why").write_text(why)
    except OSError:
        return None
    return str(aside)


def _restore_info(ctl) -> dict | None:
    r = getattr(ctl, "restored", None) if ctl is not None else None
    if not isinstance(r, dict):
        return None
    return {k: r.get(k) for k in ("step", "file", "wall_s", "readback_worst", "n_problems", "graph_changes", "graph_applied", "usd_changes",
                                  "usd_applied")}


# ------------------------------------------------------------------------------------------------ equality checks / scripted gold step
def gold_call(timeout_s: float = 1800.0) -> dict:
    """Run the held gold call n for real (the gold's own scripted motion) inside the open step episode; -> its outcome.  The held thread
    returns that outcome to the chemlab turn when the episode is closed (release)."""
    if GATE.captured is None or GATE.after or GATE.run_real:
        raise ResetError("NO_EPISODE", "no held gold call to run (or it already ran)")
    GATE.run_real = True
    GATE.released.set()
    if not GATE.real_done.wait(timeout_s):
        raise ResetError("HOST_ERROR", f"the gold call did not end within {timeout_s:.0f} s")
    o = GATE.real_out
    ok, code = _ok_of(o)
    msg = getattr(o, "message", None) if not isinstance(o, dict) else o.get("message")
    sim = getattr(o, "sim_s", None) if not isinstance(o, dict) else o.get("sim_s")
    return {"ok": ok, "code": code, "message": str(msg or "")[:300], "sim_s": sim}


def _r(v, k=7):
    try:
        import numpy as np

        a = np.asarray(v, dtype=float).reshape(-1)
        return [round(float(x), k) for x in a]
    except Exception:  # noqa: BLE001
        return str(v)[:200]


def state_dump(inner, graph_diffs: bool = True) -> dict:
    """The physical + text state the read-outs use (main thread): every scene asset's root pose / velocity / joints (the checkpoint
    module's phys_capture), every handled container's where() / tilt / pose, holding, station / spot, the text world digest + lab time,
    and (when the run has a checkpoint baseline) the Python state diff against the scene's start (path -> short value)."""
    h = NS["host"]
    CK = getattr(h, "CK", None)
    ctl = (getattr(h, "_CKBOX", None) or {}).get("ctl")
    env = inner.env
    names = list(ctl.graph.asset_names()) if ctl is not None and getattr(ctl, "graph", None) is not None else list(env.scene.keys())
    out = {"assets": {}, "containers": {}, "t": time.strftime("%H:%M:%S")}
    if CK is not None:
        try:
            ph = CK.phys_capture(env, names)
        except Exception as exc:  # noqa: BLE001
            ph = {}
            out["phys_error"] = f"{type(exc).__name__}: {exc}"[:300]
        for n_, rec in ph.items():
            out["assets"][n_] = {k: _r(rec[k]) for k in ("root", "vel", "q", "qd") if k in rec}
            if "joint_names" in rec:
                out["assets"][n_]["joint_names"] = list(rec["joint_names"])
    for n_ in list(getattr(inner, "handled", []) or []):
        try:
            loc, text, _nums = inner.where(n_)
            p, q = inner.pose(n_)
            out["containers"][n_] = {"where": loc, "text": text, "tilt_deg": round(float(inner.tilt_deg(q)), 2), "pos": _r(p), "quat": _r(q)}
        except Exception as exc:  # noqa: BLE001
            out["containers"][n_] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    for k, fn in (("holding", lambda: inner.holding()), ("station", lambda: inner.station), ("spot", lambda: str(inner.spot))):
        try:
            out[k] = fn()
        except Exception as exc:  # noqa: BLE001
            out[k] = f"error {type(exc).__name__}"
    world = (GATE.captured or {}).get("world")
    if world is not None and CK is not None:
        out["world_digest"] = CK.world_digest(world)
        out["t_lab"] = round(float(world.backend.now()), 6)
        out["world_holding"] = world.robot.holding
        out["world_station"] = world.robot.station
    if graph_diffs and ctl is not None and getattr(ctl, "graph", None) is not None and world is not None:
        try:
            diffs, usd, _phys, _opq = ctl._state(inner, world)
            out["graph"] = {CK.fmt_path(p_): CK._short(nd) for p_, nd in diffs}
            out["usd_changed"] = sorted(usd)
        except Exception as exc:  # noqa: BLE001
            out["graph_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


# ------------------------------------------------------------------------------------------------ pre-pass cache (snapshot resets only)
PREPASS = {"orig": None, "cache": {}, "hits": 0, "misses": 0}


def _plugin_state_mods():
    import sys

    eg = sys.modules.get("embodied_gold")
    names = list((getattr(eg, "LOG", None) or {}).get("plugins") or [])
    return [sys.modules[n] for n in names if hasattr(sys.modules.get(n), "prepass_begin")]


def _plugin_state(mods) -> dict:
    """The plug-ins' module-level run state (`_RUN`, `_ST`, ...: every ^_[A-Z_]+$ dict) - what prepass_begin / prepass_end set."""
    import copy
    import re

    out = {}
    for m in mods:
        for k, v in vars(m).items():
            if re.fullmatch(r"_[A-Z_]+", k) and isinstance(v, dict):
                out[(m.__name__, k)] = copy.deepcopy(v)
    return out


def _install_prepass_cache() -> None:
    """embodied_gold.prepass (a full text run of the gold so plug-ins can plan; 6-58 s per reset) memoised per task, ONLY while a
    snapshot reset ('use' / 'auto') runs: the first pre-pass of a task in this process runs for real and the plug-ins' run state after
    it is kept; later snapshot resets of the task put that state back instead of running it again.  Self-checked: a plan that differed
    would change the gold's executor calls, and the resume checks every carried call (and the world before call n) against the file.
    Every other reset (snapshot None / 'make') calls the original pre-pass."""
    import sys

    eg = sys.modules.get("embodied_gold")
    if eg is None or not hasattr(eg, "prepass") or getattr(eg.prepass, "_rua_cached", False):
        return
    orig = eg.prepass

    def prepass(tid, out):
        if GATE.snap_mode not in ("use", "auto"):
            return orig(tid, out)
        hit = PREPASS["cache"].get(tid)
        if hit is not None:
            ran, state = hit
            import copy

            for (mn, k), v in state.items():
                d = getattr(sys.modules[mn], k)
                d.clear()
                d.update(copy.deepcopy(v))
            if ran:
                eg.WT.STATE.update(trace=[], requests=[], world=None, start=None)
            PREPASS["hits"] += 1
            return ran
        ran = orig(tid, out)
        try:
            PREPASS["cache"][tid] = (ran, _plugin_state(_plugin_state_mods()))
        except Exception:  # noqa: BLE001 - not copyable: no cache for this task
            pass
        PREPASS["misses"] += 1
        return ran

    prepass._rua_cached = True
    PREPASS["orig"] = orig
    eg.prepass = prepass
