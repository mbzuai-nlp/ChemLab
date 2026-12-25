# Executor contract (v1.0, 2026-11-27)

Code: `executors/base.py` (the docstring there is the full spec). Changes only by agreement; every change gets a line in the
changelog at the bottom and a `CONTRACT_VERSION` bump.

## In one screen
```python
from robot_harness.executors.base import Executor, Result, Frame, Ctx

class ScriptedExecutor(Executor):
    name = 'scripted'
    hooks_instruments = True      # optional: also called around agent operations on instruments (panel presses, ...)
    has_camera = True             # optional: look_frames() for `chemlab robot look X --image`

    def start_episode(self, task_id, world, episode_dir, info): ...   # fresh lab (after reset / curriculum prefix)
    def execute(self, verb, args, ctx: Ctx) -> Result: ...
    def instrument(self, iid, phase, request, ctx) -> Result | None: ...
    def look_frames(self, target, ctx) -> list[Frame]: ...
    def end_episode(self, summary) -> dict | None: ...                 # extra fields for the episode log
    def close(self): ...
```
- **Where it runs:** in the env process (matterix python, cwd `Chemistry-Sim/chemlab`), on chemlab's existing hook
  `LabWorld.executor` (`chemlab/world/executor.py`). The harness calls `executors.base.install(world, executor, ...)` after
  every reset; `WorldHook` translates to chemlab's Outcome protocol. No Chemistry-Sim edit.
- **Order per verb:** chemlab validates (same refusals as text) -> `execute(verb, args, ctx)` -> ok: chemlab applies the verb's
  normal effect; failure: chemlab applies `world_delta`, charges the verb's lab time as a failed attempt, the agent sees
  `refused: <CODE> <message>` (exit 3) + a side-effects line.
- **verb / args:** robot verb as typed (`goto` included: args = [station]; plugin verbs: connect, valve, clamp, ...).
  Read-only verbs (look, status, stations) never reach an executor. `ctx.plan` = chemlab's resolved plan (keys per verb in
  `world/executor.py` module doc), `ctx.kwargs` = --options.
- **Result.status:** `'ok'` or an UPPER_SNAKE code. Prefer the names in `base.FAILURE_CODES` (UNREACHABLE, NO_IK,
  GESTURE_FAILED, PICK_FAILED, MISPLACED, DROPPED, PAYLOAD_EXCEEDED, DOOR_SHUT, NOT_AT_STATION, UNCAP_FAILED, RECAP_FAILED,
  POUR_FAILED, COLLISION, TIMEOUT, SKILL_FAILED, CARRY_LOST, TELEPORT_FAILED, EXECUTOR_ERROR, PHYSICAL_FAILURE). An exception
  in `execute` becomes EXECUTOR_ERROR (nothing moved).
- **world_delta** (failures only; ignored and logged on ok): chemlab effect kinds — `transfer`, `spill`, `dropped`, `broken`,
  `location`, `containers` (several at once, incl. `toppled`), `instrument_call`, `station`; `None` = nothing moved. The
  material ledger is the single truth; never mutate `ctx.world` directly.
- **Lab time:** the lab clock is always chemlab's `layout.DURATION_S` (same for every backend). Put the real physics time in
  `Result.sim_s` (logged + reported); `lab_time_s` is informational.
- **Frames:** write images under `ctx.frames_dir` (exists), return `Frame(path=<relative to ctx.episode_dir>, camera, t_lab_s,
  mime)`; key frames per verb are optional. The logger stores them per step; the viewer shows them.
- **Wrapping an existing chemlab-protocol executor** (Matterix `IsaacExecutor` returns chemlab Outcomes): `Result.from_outcome(o)`
  / `Result.to_outcome()` convert both ways (frames travel in `details['frames']`).
- **oracle** = `installs_hook = False`: `LabWorld.executor` stays None, byte-identical to plain chemlab.
- Registry: `executors.make(name, **cfg)`; names `oracle | scripted | vla | lowlevel` map to `executors/<name>.py`,
  classes `OracleExecutor | ScriptedExecutor | VLAExecutor | LowLevelExecutor` (constructor takes keyword config from the
  run YAML `executor_cfg:`).

## Changelog
- 1.0 first version.
