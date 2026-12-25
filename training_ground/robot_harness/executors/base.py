"""The robot_harness executor contract (changes by agreement only, announced in executors/CONTRACT.md).

`chemlab robot <verb>` is carried out by a pluggable backend.  The LLM never sees which one: it types the same chemlab commands
and gets the same reply format (``ok: ...`` / ``refused: CODE message`` with exit 3).

How it plugs into chemlab (no Chemistry-Sim edit): chemlab already has a physical-executor hook under the material world
(Chemistry-Sim/chemlab/chemlab/world/executor.py, ``LabWorld.executor``; None = text mode, byte-identical).  The world validates
every robot verb exactly as in text mode, then calls the executor, then applies the verb's effect (ok) or the executor's
reported physical effect + raises the refusal (not ok).  ``install(world, executor, ...)`` below puts a harness Executor on that
hook through ``WorldHook``, which translates this contract to chemlab's Outcome protocol.

    executor.execute(verb, args, ctx) -> Result

* ``verb``  one robot verb: goto, pick, place, uncap, recap, pour, pipette, swirl, vent, drain, fit-paper, fit-needle,
            remove-needle, scrape, or a plugin verb (connect, valve, clamp, ...).  'instrument' for the optional instrument hook
            (``Executor.instrument``).  Verbs that only read (look, status, stations) never reach an executor.
* ``args``  the positional arguments as typed (``goto``: [station]).
* ``ctx``   Ctx: the live world, the resolved plan (what chemlab resolved before acting: containers, locations, SI amounts;
            the plan keys per verb are listed in world/executor.py's module doc), the --options, robot station/holding, lab time,
            the episode's frame directory.

Result.status is ``'ok'`` or a chemlab refusal code (FAILURE_CODES below or any other UPPER_SNAKE code).  On a failure the
``world_delta`` says what physically happened (chemlab effect kinds: transfer / spill / dropped / broken / location /
containers / instrument_call / station; None = nothing moved); chemlab applies it to the material ledger (the ledger stays the
single truth for checkers), charges the verb's lab time as a failed attempt and the agent sees ``refused: CODE message`` with
exit 3 and a side-effects line.  On ``ok`` chemlab applies the verb's normal effect (world_delta must be None on ok).

Lab time: the lab clock (budgets, checkers) is always charged chemlab's own layout.DURATION_S per verb, for every backend, so
scores stay comparable across backends.  ``Result.sim_s`` is the physics/simulated seconds the backend actually took (logged,
reported; never charged to the lab clock).

Frames: a backend with cameras writes images under ``ctx.frames_dir`` and returns ``Frame`` records (path relative to the
episode directory).  The harness logs them per step and the episode viewer shows them; the ``shell_vision`` profile turns the
frames of ``Executor.look_frames`` into image parts for a multimodal model.  Text backends return no frames.

Oracle (today's text world) installs nothing (``Executor.installs_hook = False``), so oracle runs are byte-identical to plain
chemlab.
"""
from __future__ import annotations

import abc
import dataclasses
import os
import time
from dataclasses import dataclass, field
from typing import Any

CONTRACT_VERSION = '1.0'          # bump + note in CONTRACT.md on any change

STATUS_OK = 'ok'

# Refusal codes a backend should prefer (the LLM already sees chemlab codes in this style).  Any UPPER_SNAKE code is allowed;
# these are the ones the harness reports by name in acceptance tables.  value = default message when the backend gives none.
FAILURE_CODES = {
    'UNREACHABLE': 'the arm cannot reach it from here (no collision-free motion).',
    'NO_IK': 'no arm pose reaches that target.',
    'GESTURE_FAILED': 'the gesture did not reach its goal.',
    'PICK_FAILED': 'the gripper did not get a hold of it.',
    'MISPLACED': 'it did not end up where it was to be placed.',
    'DROPPED': 'it slipped out of the gripper.',
    'PAYLOAD_EXCEEDED': 'it is heavier than the arm may carry.',
    'DOOR_SHUT': 'a door is in the way.',
    'NOT_AT_STATION': 'the robot is not at that station.',
    'UNCAP_FAILED': 'the cap did not come off.',
    'RECAP_FAILED': 'the cap did not go on.',
    'POUR_FAILED': 'the pour did not go as asked.',
    'COLLISION': 'the arm hit something and stopped.',
    'TIMEOUT': 'the motion did not finish in time.',
    'SKILL_FAILED': 'the skill policy did not complete the step.',
    'CARRY_LOST': 'what was carried was lost on the way.',
    'TELEPORT_FAILED': 'the base did not move.',
    'EXECUTOR_ERROR': 'the physical executor failed; the robot did not do it.',
    'PHYSICAL_FAILURE': 'the robot could not do it.',
}

# chemlab exit codes (Chemistry-Sim/chemlab/chemlab/errors.py): every executor failure becomes exit 3 ("defined execution
# error", printed as `refused: CODE message`), never 2 (usage) or 4 (crash) - the command was valid, the robot failed.
EXIT_REFUSED = 3


@dataclass
class Frame:
    """One camera image a backend produced.  ``path`` is relative to the episode directory (written under ctx.frames_dir)."""
    path: str
    camera: str = 'wrist'
    t_lab_s: float | None = None
    mime: str = 'image/png'
    width: int | None = None
    height: int | None = None
    note: str = ''

    def to_json(self):
        return dataclasses.asdict(self)


@dataclass
class Result:
    status: str = STATUS_OK                 # 'ok' or an UPPER_SNAKE refusal code
    message: str = ''                       # what the agent reads after `refused: CODE` (failures); extra note on ok (logged only)
    world_delta: dict | None = None         # failures: chemlab effect dict (world/executor.py apply_effect kinds); None = nothing moved
    lab_time_s: float | None = None         # informational: lab seconds the backend thinks it took (the clock uses DURATION_S)
    sim_s: float = 0.0                      # simulated / physics seconds actually spent
    frames: list = field(default_factory=list)   # list[Frame]
    fix: str = ''                           # optional hint line shown with the refusal
    details: dict = field(default_factory=dict)  # backend-specific diagnostics (logged, never shown to the agent)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @classmethod
    def success(cls, **kw) -> 'Result':
        return cls(STATUS_OK, **kw)

    @classmethod
    def failure(cls, code: str, message: str = '', world_delta: dict | None = None, **kw) -> 'Result':
        if not code or code == STATUS_OK:
            raise ValueError('a failure needs a refusal code')
        return cls(code, message or FAILURE_CODES.get(code, ''), world_delta, **kw)

    # ---- chemlab Outcome <-> Result (backends that already speak chemlab's protocol, e.g. Matterix IsaacExecutor)
    def to_outcome(self):
        from chemlab.world.executor import Outcome
        details = dict(self.details)
        if self.frames:
            details['frames'] = [f.to_json() if isinstance(f, Frame) else f for f in self.frames]
        if self.ok:
            return Outcome.success(sim_s=self.sim_s, details=details, message=self.message)
        return Outcome.failure(self.status, self.message or FAILURE_CODES.get(self.status, ''), effect=self.world_delta,
                               sim_s=self.sim_s, details=details, fix=self.fix or None)

    @classmethod
    def from_outcome(cls, out) -> 'Result':
        if out is None or out is True:
            return cls.success()
        if out is False:
            return cls.failure('PHYSICAL_FAILURE')
        d = dict(out)
        details = dict(d.get('details') or {})
        frames = [Frame(**f) if isinstance(f, dict) else f for f in details.pop('frames', []) or []]
        ok = bool(d.get('ok', True))
        return cls(STATUS_OK if ok else (d.get('code') or 'PHYSICAL_FAILURE'), d.get('message', ''),
                   None if ok else d.get('effect'), None, float(d.get('sim_s') or 0.0), frames, d.get('fix') or '', details)


@dataclass
class Ctx:
    world: Any                              # chemlab LabWorld (live; read it, do not mutate it - report via world_delta)
    plan: dict                              # chemlab's resolved plan (world/executor.py module doc); {} for instrument calls
    kwargs: dict                            # the verb's --options as typed
    station: str | None                     # robot station before the verb
    holding: str | None                     # container in the gripper before the verb
    t_lab_s: float                          # lab time at the call
    task_id: str | None = None
    episode_dir: str | None = None
    frames_dir: str | None = None           # write images here (exists); return Frame(path relative to episode_dir)
    step: int | None = None                 # the agent's turn number (harness), None outside an episode
    phase: str | None = None                # instrument hook: 'before' | 'after'
    instrument: str | None = None           # instrument hook: the instrument id


class Executor(abc.ABC):
    """A robot backend.  Subclass, set ``name``, implement ``execute``; the rest is optional."""
    name = 'base'
    installs_hook = True          # False: the harness leaves LabWorld.executor = None (oracle: plain chemlab, byte-identical)
    hooks_instruments = False     # True: ``instrument`` is called around agent operations on instruments (panel presses etc.)
    has_camera = False            # True: ``look_frames`` returns frames (shell_vision profile)

    # ---- lifecycle (harness calls these; default: nothing)
    def start_episode(self, task_id: str, world, episode_dir: str, info: dict) -> None:
        """A fresh lab exists (after reset, before the agent's first command; after a curriculum prefix if any)."""

    def end_episode(self, summary: dict) -> dict | None:
        """The episode is over (checker already ran).  May return extra fields for the episode log (e.g. sim totals)."""
        return None

    def close(self) -> None:
        """Release the backend (Isaac app, servers).  Called once at the end of the run."""

    # ---- the contract
    @abc.abstractmethod
    def execute(self, verb: str, args: list, ctx: Ctx) -> Result:
        """Carry out one validated robot verb.  Return Result.success() or Result.failure(code, message, world_delta)."""

    def instrument(self, iid: str, phase: str, request: dict, ctx: Ctx) -> Result | None:
        """Optional (hooks_instruments=True): around an agent operation on an instrument (world/executor.py 'instrument hook').
        'before' + failure: the operation is not sent, the agent gets the refusal; 'after': informational only."""
        return None

    def look_frames(self, target: str | None, ctx: Ctx) -> list:
        """Optional (has_camera=True): camera frames for `chemlab robot look TARGET --image` (shell_vision profile)."""
        return []


class NoCamera(Exception):
    """Raised / reported when a profile asks for images from a backend without cameras."""
    TEXT = 'no camera in text mode: this backend has no images (use `chemlab robot look TARGET` for the text view).'


# ================================================================================================ the chemlab hook
class WorldHook:
    """chemlab's PhysicalExecutor protocol (execute / goto / instrument) over a harness Executor.  Collects every call's Result
    for the harness logger (``drain()``)."""

    def __init__(self, executor: Executor, task_id=None, episode_dir=None, step_ref=None):
        self.ex = executor
        self.task_id = task_id
        self.episode_dir = episode_dir
        self.frames_dir = os.path.join(episode_dir, 'frames') if episode_dir else None
        if self.frames_dir:
            os.makedirs(self.frames_dir, exist_ok=True)
        self.step_ref = step_ref or (lambda: None)
        self.calls = []                    # [{'verb', 'args', 'status', 'message', 'sim_s', 'frames', 'world_delta', 'wall_s'}]
        if executor.hooks_instruments:
            self.instrument = self._instrument     # chemlab checks callable(getattr(ex, 'instrument'))

    def _ctx(self, world, plan, kwargs, phase=None, iid=None):
        r = world.robot
        return Ctx(world=world, plan=dict(plan or {}), kwargs=dict(kwargs or {}), station=r.station, holding=r.holding,
                   t_lab_s=world.backend.now(), task_id=self.task_id, episode_dir=self.episode_dir, frames_dir=self.frames_dir,
                   step=self.step_ref(), phase=phase, instrument=iid)

    def _run(self, verb, args, ctx, fn):
        t0 = time.time()
        res = fn()
        if not isinstance(res, Result):
            res = Result.from_outcome(res)
        if res.ok and res.world_delta:
            res.details['ignored_world_delta_on_ok'] = res.world_delta
            res.world_delta = None
        self.calls.append({'verb': verb, 'args': list(args), 'status': res.status, 'message': res.message, 'sim_s': res.sim_s,
                           'world_delta': res.world_delta, 'frames': [f.to_json() if isinstance(f, Frame) else f for f in res.frames],
                           'wall_s': round(time.time() - t0, 3), 'step': ctx.step, 'phase': ctx.phase})
        return res.to_outcome()

    # chemlab protocol -------------------------------------------------------------------------------------------------
    def execute(self, world, verb, args, kwargs, plan):
        ctx = self._ctx(world, plan, kwargs)
        return self._run(verb, args, ctx, lambda: self.ex.execute(verb, list(args), ctx))

    def goto(self, world, station):
        r = world.robot
        plan = {'verb': 'goto', 'from': r.station, 'to': station}
        ctx = self._ctx(world, plan, {})
        return self._run('goto', [station], ctx, lambda: self.ex.execute('goto', [station], ctx))

    def _instrument(self, world, iid, phase, request):
        ctx = self._ctx(world, {}, {}, phase=phase, iid=iid)
        return self._run('instrument', [iid, phase], ctx,
                         lambda: self.ex.instrument(iid, phase, dict(request), ctx) or Result.success())

    def drain(self):
        out, self.calls = self.calls, []
        return out


def install(world, executor: Executor, task_id=None, episode_dir=None, step_ref=None):
    """Put ``executor`` under the world's robot verbs.  Returns the WorldHook (or None for backends that install nothing)."""
    if not executor.installs_hook:
        world.executor = None
        return None
    hook = WorldHook(executor, task_id=task_id, episode_dir=episode_dir, step_ref=step_ref)
    world.executor = hook
    return hook


def uninstall(world):
    world.executor = None
