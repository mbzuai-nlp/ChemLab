"""`scripted` executor: `chemlab robot <verb>` carried out by the existing Matterix embodied executor in Isaac.

The physical work is the embodied training ground's own executor (Matterix `chemlab_embodied`: ``integrated.IntegratedExecutor`` with
the 97 panel gestures, motion planning, holders, clamps, the five stations, CPU PhysX), exactly the class the embodied acceptance
sweeps ran (``scripts/chemlab_embodied_batch.py`` of a freeze, config B = ``--scene all --gestures``).  This file only adapts it to
the harness contract (executors/base.py):

    chemlab validates the verb  ->  WorldHook  ->  ScriptedExecutor.execute(verb, args, ctx)
        ->  IntegratedExecutor.execute(world, verb, args, kwargs, plan) / .goto(world, station) / .instrument(world, iid, phase, req)
        ->  chemlab Outcome (ok | code + message + effect)  ->  Result.from_outcome  ->  chemlab applies the effect to the ledger.

What the physics did comes back in the Outcome the IsaacExecutor already writes for chemlab (``effect``: dropped / spill / broken /
location / containers / transfer ...), so the ledger stays the single truth and the task checker judges the physical outcome.  Codes
are the executor's own (UNREACHABLE, PICK_FAILED, KNOCKED, DROPPED, GESTURE_FAILED, SIM_DIVERGED, ...); ``CODE_MAP`` below only
renames the few executor-internal spellings to the contract's names (none by default: every UPPER_SNAKE code is allowed).

The inner executor is built by the embodied env (``robot_harness.envs.embodied``) inside the Isaac process, per task, and bound with
``bind(inner)``; the env is what owns the scene, the main-thread queue and the freeze.  ``ScriptedExecutor`` itself holds no Isaac
state, so it can be constructed by ``executors.make('scripted')`` anywhere (it refuses with EXECUTOR_ERROR until bound).
"""
from __future__ import annotations

import os
import time

from .base import Ctx, Executor, Frame, Result

# executor-internal code -> contract name (identity unless listed).  The IsaacExecutor already speaks chemlab codes.
CODE_MAP = {
    'POUR_INCOMPLETE': 'POUR_FAILED',
}


class ScriptedExecutor(Executor):
    name = 'scripted'
    hooks_instruments = True      # panel / manual gestures around agent operations on instruments (config B)
    has_camera = True             # frames come from the env's frame source (see envs/embodied/frames.py); placeholder if none renders

    def __init__(self, inner=None, frame_source=None, keyframes: bool = False, **cfg):
        self.inner = inner
        self.frame_source = frame_source
        self.keyframes = bool(keyframes)       # one scene frame after every verb (logged; costs a render per verb)
        self.cfg = dict(cfg)
        self.task_id = None
        self.n_calls = 0
        self.sim_s = 0.0
        self.codes = {}

    # ---- binding (the embodied env calls this after it built the scene of the task)
    def bind(self, inner, frame_source=None):
        self.inner = inner
        if frame_source is not None:
            self.frame_source = frame_source
        return self

    scene_builder = None
    """Set by the embodied host (envs/embodied/host.py): ``scene_builder(task_id, world) -> (inner executor, frame source)`` builds the
    task's Isaac scene on the main thread.  With it, the harness's own runner (core/runner.run_episode, run inside the host process)
    gets a physical scene per episode from ``start_episode`` - the same path the text harness takes, only the executor differs."""

    def start_episode(self, task_id, world, episode_dir, info):
        if self.scene_builder is not None and world is not None:
            inner, fs = self.scene_builder(task_id, world)
            self.bind(inner, frame_source=fs)
        self.task_id = task_id
        self.n_calls, self.sim_s, self.codes = 0, 0.0, {}

    def end_episode(self, summary):
        return {'executor': self.name, 'executor_calls': self.n_calls, 'physics_sim_s': round(self.sim_s, 2), 'executor_codes': dict(self.codes)}

    # ---- the contract
    def _finish(self, out, verb, ctx: Ctx) -> Result:
        res = Result.from_outcome(out)
        if not res.ok:
            res.status = CODE_MAP.get(res.status, res.status)
        self.n_calls += 1
        self.sim_s += float(res.sim_s or 0.0)
        self.codes[res.status] = self.codes.get(res.status, 0) + 1
        if self.keyframes and self.frame_source is not None and ctx.frames_dir:
            try:
                res.frames += self.frame_source.capture(self.inner, ctx.frames_dir, ctx.episode_dir, tag='%s_%03d' % (verb, self.n_calls),
                                                        t_lab_s=ctx.t_lab_s)
            except Exception as exc:  # noqa: BLE001 - a frame is never a reason to fail the verb
                res.details['frame_error'] = '%s: %s' % (type(exc).__name__, exc)
        return res

    def execute(self, verb, args, ctx: Ctx) -> Result:
        if self.inner is None:
            return Result.failure('EXECUTOR_ERROR', 'the embodied executor is not running (no Isaac scene bound).')
        t0 = time.time()
        if verb == 'goto':
            out = self.inner.goto(ctx.world, args[0] if args else ctx.plan.get('to'))
        else:
            out = self.inner.execute(ctx.world, verb, list(args), dict(ctx.kwargs), dict(ctx.plan))
        res = self._finish(out, verb, ctx)
        res.details.setdefault('wall_s', round(time.time() - t0, 2))
        return res

    def instrument(self, iid, phase, request, ctx: Ctx):
        fn = getattr(self.inner, 'instrument', None) if self.inner is not None else None
        if not callable(fn):
            return None
        return self._finish(fn(ctx.world, iid, phase, dict(request)), 'instrument', ctx)

    def look_frames(self, target, ctx: Ctx):
        if self.frame_source is None or self.inner is None:
            return []
        os.makedirs(ctx.frames_dir, exist_ok=True)
        self.n_looks = getattr(self, 'n_looks', 0) + 1
        return self.inner.queue.submit(self.frame_source.capture, self.inner, ctx.frames_dir, ctx.episode_dir,
                                       tag='look%03d_%s' % (self.n_looks, target or 'scene'), t_lab_s=ctx.t_lab_s, target=target, timeout=600.0)
