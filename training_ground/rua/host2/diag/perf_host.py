"""host2 with timers: rua/host2/host.py as it is, plus a stack timer around the parts of one physics step and two
routes.  Diagnosis only - started through rua/isaac_guard.sh with RH_ENV=rua/host2/diag/env_perf.sh; nothing in the lab, a rule or
a body is changed by this file.

How: host2/host.py's source is executed up to its final ``RH.main()`` block (as it does itself with rua/isaac/host.py); then the
functions named below are replaced by timed copies.  The timer keeps a call stack, so every name gets its inclusive time and its
own ("self") time = inclusive minus the timed calls inside it; the self times of everything under ``act`` add up to the wall time
of the action.

    POST /rua/x/perf {"mode": "timers" | "off", "clear": true}   -> the numbers collected so far (and switches mode)
    <run dir>/perf_stacks_<k>_<phase>.txt                           -> sampled stacks of every action / reset phase (see Sampler)
    POST /rua/x/perf_steps {"n": 240}                                         -> n physics steps of the body at rest (AD.hold), timed

Switches (environment, read at start; all default off = host2 unchanged):
    PERF_NO_OBJ_REPORTS=1   host2's contact reporting on the labware objects is not applied at spawn (A/B of its cost only: the body
                            sessions' object contact views then read nothing - never for a check)
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

_H2 = Path(__file__).resolve().parents[1] / "host.py"
_src = _H2.read_text()
_cut = _src.rindex("\ntry:\n    RH.main()")
H = {"__name__": "rua_host2_for_perf", "__file__": str(_H2)}
exec(compile(_src[:_cut], str(_H2), "exec"), H)            # noqa: S102 - our own repo file, read-only
G, SC, AD, RH, log = H["G"], H["SC"], H["AD"], H["RH"], H["log"]
TwoHandSession = H["TwoHandSession"]


class Timer:
    def __init__(self):
        self.mode = os.environ.get("PERF_MODE") or "timers"
        self.stats = {}                                     # name -> [calls, inclusive s, self s]
        self.stack = []

    def clear(self):
        self.stats = {}

    def timed(self, fn, name):
        if getattr(fn, "_perf_name", None):
            return fn
        T = self

        def run(*a, **kw):
            if T.mode != "timers":
                return fn(*a, **kw)
            T.stack.append(0.0)
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                dt = time.perf_counter() - t0
                kids = T.stack.pop()
                if T.stack:
                    T.stack[-1] += dt
                s = T.stats.get(name)
                if s is None:
                    s = T.stats[name] = [0, 0.0, 0.0]
                s[0] += 1
                s[1] += dt
                s[2] += dt - kids

        run._perf_name = name
        run.__name__ = getattr(fn, "__name__", name)
        return run

    def wrap(self, obj, attr, name=None):
        try:
            fn = getattr(obj, attr)
        except AttributeError:
            return False
        if fn is None or getattr(fn, "_perf_name", None):
            return False
        try:
            setattr(obj, attr, self.timed(fn, name or attr))
            return True
        except (AttributeError, TypeError):
            return False

    def table(self):
        n = (self.stats.get("physx.step") or [0])[0]
        rows = {k: {"calls": v[0], "incl_s": round(v[1], 4), "self_s": round(v[2], 4),
                    "self_ms_per_physics_step": round(1000.0 * v[2] / n, 4) if n else None,
                    "incl_ms_per_physics_step": round(1000.0 * v[1] / n, 4) if n else None}
                for k, v in sorted(self.stats.items(), key=lambda kv: -kv[1][2])}
        return {"physics_steps": n, "mode": self.mode, "rows": rows}


T = Timer()
WRAPPED = {"notes": []}


def _wrap_env(proxy):
    env, ex = proxy.env, proxy.inner
    done = []
    for obj, attr, name in ((env.scene, "write_data_to_sim", "scene.write"), (env.sim, "step", "physx.step"), (env.scene, "update", "scene.update"),
                            (env.semantic_manager, "step", "post.semantics"), (ex, "step_hook", "post.step_hook"),
                            (ex, "_dclamp_step", "post.dclamps"), (ex, "_diverged_now", "post.diverged_test")):
        if T.wrap(obj, attr, name):
            done.append(name)
    try:
        from matterix_tasks.chemlab_embodied import clamps as _CL
        T.wrap(_CL, "cap_filter_step", "post.cap_filter")
    except Exception as exc:  # noqa: BLE001
        WRAPPED["notes"].append(f"cap_filter: {exc!r}")
    WRAPPED["env"] = done


_SES_G1D = (("_step", "body._step"), ("_carry_write", "body.carry_write"), ("_read", "body.read_state"), ("_contact_check", "body.contact_rule"),
            ("_jac", "body.ik_jacobian"), ("_solve", "body.ik_solve"), ("hand_pose", "body.hand_pose"), ("ext_force", "body.ext_force"),
            ("balance", "body.balance"), ("_ik_model", "body.ik_model_plan"), ("_plan", "body.plan"), ("gripped", "body.gripped"),
            ("observe", "body.observe"), ("_timing", "body.plan_timing"), ("held_loads", "body.held_loads"))
_SES_H2 = (("_tick", "body._tick"), ("_apply", "body.apply_targets"), ("_ik", "body.ik"), ("_body_hit", "body.contact_rule_body"),
           ("_gripped", "body.gripped"), ("_ext_force", "body.ext_force"), ("_holding", "body.holding"), ("_com_b", "body.com"),
           ("_hand_meas", "body.hand_meas"), ("_refs", "body.refs"), ("_plan", "body.plan"), ("_check_goal", "body.check_goal"),
           ("observe", "body.observe"), ("_arm_partner", "body.arm_partner"), ("_watch0", "body.watch0"), ("_grip_load", "body.grip_load"))


def _wrap_body(bs):
    cls = type(bs)
    g1d = hasattr(cls, "_carry_write")
    done = []
    for attr, name in (_SES_G1D if g1d else _SES_H2):
        if T.wrap(cls, attr, name):
            done.append(name)
    wc = getattr(bs, "wc", None)
    if wc is not None:
        T.wrap(type(wc), "pairs", "contact_report.pairs")
    robot = getattr(bs, "robot", None)
    for o in (robot, getattr(robot, "art", None)):          # the G1-D adapter hands the session an _ArtView of the articulation
        if o is not None:
            for attr in ("write_data_to_sim", "update"):
                T.wrap(type(o), attr, f"asset.articulation_{attr}")
    for vname in ("cv_hand", "cv_obj", "cv_body", "cv", "ov", "bv"):
        v = getattr(bs, vname, None)
        if v is not None:
            T.wrap(type(v), "get_net_contact_forces", "contact_views.net")
            T.wrap(type(v), "get_contact_force_matrix", "contact_views.matrix")
    if not g1d:
        for o, _p in list(getattr(bs, "objects", {}).values())[:1]:
            T.wrap(type(o), "write_data_to_sim", "asset.object_write")
            T.wrap(type(o), "update", "asset.object_update")
    WRAPPED["body"] = done


# ---- class-level wraps (before any instance)
T.wrap(SC.SimProxy, "step", "proxy.step")
T.wrap(SC.SimProxy, "_post", "proxy.post")
T.wrap(SC.SimProxy, "_write_supports", "proxy.supports")
T.wrap(TwoHandSession, "_on_env_step", "ses.on_env_step")
T.wrap(TwoHandSession, "_hits", "ses.hits")
T.wrap(TwoHandSession, "_readout", "ses.readout")

_init0 = SC.SimProxy.__init__


def _init(self, inner, on_env_step=None):
    _init0(self, inner, on_env_step)
    try:
        _wrap_env(self)
    except Exception as exc:  # noqa: BLE001
        WRAPPED["notes"].append(f"env wrap: {exc!r}")


SC.SimProxy.__init__ = _init

_make0 = AD.make_session


def _make(*a, **kw):
    bs = _make0(*a, **kw)
    try:
        _wrap_body(bs)
    except Exception as exc:  # noqa: BLE001
        WRAPPED["notes"].append(f"body wrap: {exc!r}")
    return bs


AD.make_session = _make

_act0 = TwoHandSession._act_main
_act_timed = T.timed(_act0, "act")
_PROF = {"n": 0, "walls": []}
OUT = H["OUT"]


class Sampler(threading.Thread):
    """A wall-clock stack sampler of the simulator's thread (cProfile is not used: under Python 3.12 it counts every thread into one
    call graph).  While a phase is open (an action, the swap, the session start) the thread's stack is read every `dt` seconds and
    counted; closing the phase writes <run dir>/perf_stacks_<k>_<phase>.txt, one line per distinct stack: "outermost;...;innermost N"."""

    def __init__(self, dt=0.004):
        super().__init__(daemon=True, name="perf-sampler")
        self.dt, self.ident_, self.phase, self.counts = dt, None, None, {}

    def run(self):
        while True:
            time.sleep(self.dt)
            ph, tid = self.phase, self.ident_
            if ph is None or tid is None:
                continue
            f = sys._current_frames().get(tid)
            st = []
            while f is not None and len(st) < 90:
                co = f.f_code
                st.append(f"{co.co_filename}:{co.co_firstlineno}({co.co_name})")
                f = f.f_back
            k = tuple(reversed(st))
            self.counts[k] = self.counts.get(k, 0) + 1

    enabled = os.environ.get("PERF_SAMPLER", "1") != "0"      # (the sampler costs wall time itself: off for headline timings)

    def open(self, name):
        if self.phase is not None or not self.enabled:
            return False
        self.ident_, self.counts, self.phase = threading.main_thread().ident, {}, name
        return True

    def close(self):
        name, self.phase = self.phase, None
        counts, self.counts = self.counts, {}
        _PROF["n"] += 1
        try:
            with open(OUT / f"perf_stacks_{_PROF['n']:03d}_{name}.txt", "w") as f:
                f.write(f"# dt {self.dt} samples {sum(counts.values())}\n")
                for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
                    f.write(";".join(k) + f" {v}\n")
        except Exception as exc:  # noqa: BLE001
            WRAPPED["notes"].append(f"stack dump: {exc!r}")


SAMPLER = Sampler()
SAMPLER.start()


def sampled(fn, name):
    """fn as a sampled phase (a nested phase runs inside the open one); its wall time goes to the list /rua/x/perf returns."""
    def run(*a, **kw):
        mine = SAMPLER.open(name)
        t0 = time.time()
        try:
            return fn(*a, **kw)
        finally:
            if mine:
                SAMPLER.close()
                _PROF["walls"].append([name, round(time.time() - t0, 2)])
    return run


TwoHandSession._act_main = sampled(_act_timed, "act")
H["swap_in"] = sampled(H["swap_in"], "swap_in")
H["SR"].reset_to_step = sampled(H["SR"].reset_to_step, "reset_to_step")      # the scene build (runs on the simulator's thread)
for _n in ("_start", "facts", "state"):
    setattr(TwoHandSession, _n, sampled(getattr(TwoHandSession, _n), "ses" + _n if _n[0] == "_" else "ses_" + _n))

if os.environ.get("PERF_NO_OBJ_REPORTS") == "1":
    SC._ContactPart.on_spawn = staticmethod(lambda prim_path, cfg, kind, tags: None)
    log("perf: PERF_NO_OBJ_REPORTS=1 - host2's contact reporting on labware objects is NOT applied (timing A/B only)")


def r_perf(req):
    out = T.table()
    out["wrapped"] = WRAPPED
    out["rate"] = SC.STATE.get("rate")
    out["walls"] = list(_PROF["walls"])
    out["gc"] = {"time_s": [round(x, 3) for x in _GC["t"]], "runs": list(_GC["n"])}
    try:
        from rua.host2 import fastpaths as _FP
        out["fastpaths"] = _FP.report()
    except Exception as exc:  # noqa: BLE001
        out["fastpaths"] = repr(exc)
    if req.get("clear"):
        T.clear()
        _PROF["walls"] = []
        _GC["t"], _GC["n"] = [0.0, 0.0, 0.0], [0, 0, 0]
    if req.get("mode"):
        T.mode = req["mode"]
    if "sampler" in req:
        SAMPLER.enabled = bool(req["sampler"])
    out["sampler"] = SAMPLER.enabled
    return out


def r_perf_steps(req):
    """n physics steps with the body at rest (the adapter's hold), timed like an action."""
    s = G["_need_ep"](req)
    n = int(req.get("n", 240))

    def f():
        t0 = time.time()
        sampled(T.timed(lambda: AD.hold(s.bs, n), "act"), "steps")()
        return {"n": n, "wall_s": round(time.time() - t0, 3), "physics_dt_s": float(AD.physics_dt)}
    return s._main(f)


_GC = {"t": [0.0, 0.0, 0.0], "n": [0, 0, 0], "t0": 0.0}


def _gc_cb(phase, info):
    if phase == "start":
        _GC["t0"] = time.perf_counter()
    else:
        g = int(info.get("generation", 0))
        _GC["t"][g] += time.perf_counter() - _GC["t0"]
        _GC["n"][g] += 1


def r_ubench(req):
    """In-host micro-benchmark on the simulator's main thread: the cost of small tensor operations and of Python calls here, the
    trace / profile hooks in force, the collector's state and the time it took since the last call of this route."""
    s = G["_need_ep"](req)

    def f():
        import gc
        import sys
        import tracemalloc

        import torch

        dev = s.inner.env.device
        out = {"device": str(dev)}
        a = torch.zeros((1,), dtype=torch.bool, device=dev)
        b = torch.ones((1,), dtype=torch.bool, device=dev)
        pp = torch.rand((1, 3), device=dev)

        def t(name, fn, n=5000):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            out[name + "_us"] = round((time.perf_counter() - t0) / n * 1e6, 2)
        t("and", lambda: a & b)
        t("any_bool", lambda: bool(a.any()))
        t("clone", lambda: a.clone())
        t("zeros", lambda: torch.zeros((1, 3), dtype=torch.float32, device=dev))
        t("norm", lambda: pp.norm(dim=-1))
        t("py_call", lambda: None, 50000)
        out.update(threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(), grad=torch.is_grad_enabled(),
                   profile=repr(sys.getprofile()), trace=repr(sys.gettrace()), tracemalloc=tracemalloc.is_tracing(),
                   monitoring={i: sys.monitoring.get_tool(i) for i in range(6)} if hasattr(sys, "monitoring") else None,
                   switch_interval=sys.getswitchinterval(), gc_enabled=gc.isenabled(), gc_threshold=gc.get_threshold(),
                   gc_count=gc.get_count(), gc_stats=gc.get_stats(), gc_frozen=gc.get_freeze_count(),
                   gc_time_s=[round(x, 3) for x in _GC["t"]], gc_runs=list(_GC["n"]), py_threads=threading.active_count())
        _GC["t"], _GC["n"] = [0.0, 0.0, 0.0], [0, 0, 0]
        if req.get("gc_test"):
            t0 = time.perf_counter()
            gc.collect(0)
            out["gc0_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            t0 = time.perf_counter()
            gc.collect(1)
            out["gc1_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            t0 = time.perf_counter()
            gc.collect(2)
            out["gc2_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
            out["gc_objects"] = len(gc.get_objects())
        return out
    return s._main(f)


def r_py(req):
    """Diagnosis only (this perf host, never the delivered host): run a snippet on the simulator's thread with s (the episode's
    session), env, proxy and out (a dict to fill) in scope; returns out."""
    s = G["_need_ep"](req)

    def f():
        out = {}
        exec(req["code"], {"s": s, "env": s.inner.env, "proxy": s.proxy, "out": out, "T": T})   # noqa: S102
        return out
    return s._main(f)


import gc as _gc  # noqa: E402

_gc.callbacks.append(_gc_cb)
G["ROUTES_POST"].update({"/rua/x/perf": r_perf, "/rua/x/perf_steps": r_perf_steps, "/rua/x/ubench": r_ubench, "/rua/x/py": r_py})
log(f"perf host: timers on (mode {T.mode})")
exec(compile("\n" * (_src[:_cut].count("\n")) + _src[_cut:], str(_H2), "exec"), H)   # noqa: S102 - host2's own final block (RH.main())
