"""The episode reward.  Two profiles by task level.

Simple levels (L1-L3: one or a few instrument steps):

    R = 0                                                             any safety event or spill
    R = clip(w_pass * passed + w_partial * partial - t_pen - i_pen, floor, 1)       otherwise

Staged levels (L4-L6: long world tasks, sparse at the end):

    R = severe_reward (-0.2)                                          a severe safety event (world/safety.py; the env ends the
                                                                      episode at once)
    P = kappa ** gates_failed * ((1 - beta) * s_gain + beta * gain)   partial credit: the score gained blended with the progress
    R = clip(w_pass * passed + w_partial * P - t_pen - i_pen
             - min(minor_cap, minor_weight * minor), floor, 1)        otherwise

* passed  - every check of the task's checker passed (0/1); a pass needs no safety event at all (the checkers' own rule);
* partial - the task's own score (0-1: yield x purity for L5, the template's weighted parts for L4, the fraction of checks gated
            by the main check for L2/L3, 0/1 for L1); the fraction of passed checks when a task has none;
* gain    - progress the episode made: (phi_end - phi_start) / (1 - phi_start), phi = the task's milestones read from the world's
            truth (labtasks/common.milestone; phi_start where the agent took over: the task world, or the expert's state in a
            curriculum start).  Without milestones, P = kappa ** gates_failed * s_gain;
* s_gain  - the score gained the same way, (partial - score_start) / (1 - score_start) (score_start: the task's score where the
            agent took over, 0 in a task world, more in a curriculum start; unknown for a task without a score function: 0), so
            submitting at once after a curriculum start earns nothing;
* gates_failed - failed checks marked as method gates that are due: c.add(..., gate=True) is due once the episode gained score
            (a result exists), gate='<milestone>' once that milestone is reached (the step must have happened by then); a gate
            whose step simply was not reached yet does not count, so stopping early is not taken for a wrong method.  kappa < 1
            keeps a wrong method below a right one that got less far;
* t_pen   - time_weight * min(1, max(0, used - ref) / budget), only when the task passed (time_on_success): lab seconds beyond the
            gold's; ref is the gold's lab time (registry), or for a fresh seed its template's (registry.template_lab_time); no
            ref known: 0;
* i_pen   - min(invalid_cap, invalid_weight * invalid): actions that were no valid tool call + chemlab requests refused as bad
            usage (exit 2, nothing was sent; also polling refused by the episode's poll guard).  Requests an instrument refused
            (exit 3) are not penalized: recovery tasks are about meeting those errors;
* minor   - minor safety events and spills (world/safety.py), the task's expected_events left out.

Properties (checked by experiments/training_ground/tg_reward.py): doing nothing gives 0; a failed episode gets at most w_pass;
a severe event is below every episode without one; with beta = 0, a wrong method with a perfect score (0.5 x 0.3 = 0.15) is
below a right method at score 0.4 (0.2).  The weights are design choices of this harness (assumption), not measured; beta is
meant to be annealed to 0 by the trainer as a template's pass rate rises; every weight is configurable.
"""
from dataclasses import asdict, dataclass

from ..world import safety as SAFETY


@dataclass
class RewardConfig:
    w_pass: float = 0.5
    w_partial: float = 0.5
    time_weight: float = 0.05
    time_on_success: bool = True       # the time penalty only when the task passed (a failed episode is not paid for stopping early)
    invalid_weight: float = 0.01
    invalid_cap: float = 0.1
    safety_zero: bool = True           # simple levels: any safety event or spill -> 0
    floor: float = 0.0                 # None: no floor (penalties can make R negative)
    ref_lab_time: bool = True          # waste counted beyond the gold's lab time when the registry knows it
    staged_levels: tuple = (4, 5, 6)   # levels with the staged profile (6: the L6 whole-lab tasks); () = every level simple
    beta: float = 0.3                  # weight of the milestone progress in partial credit (anneal to 0 as the pass rate rises)
    gate_kappa: float = 0.3            # partial credit x kappa per failed method gate
    severe_reward: float = -0.2        # a severe safety event
    minor_weight: float = 0.05         # per minor safety event or spill
    minor_cap: float = 0.15

    def to_dict(self):
        return asdict(self)


def partial_credit(res):
    s = res.get('score')
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return max(0.0, min(1.0, float(s)))
    checks = res.get('checks') or []
    return sum(1 for c in checks if c.get('ok')) / len(checks) if checks else 0.0


def progress_gain(res):
    """(phi_end - phi_start) / (1 - phi_start) clipped to [0, 1], or None when the task has no milestones."""
    phi = res.get('progress')
    if not isinstance(phi, (int, float)):
        return None
    p0 = res.get('progress_start')
    p0 = float(p0) if isinstance(p0, (int, float)) else 0.0
    if p0 >= 1.0 - 1e-9:
        return 1.0 if phi >= 1.0 - 1e-9 else 0.0
    return max(0.0, min(1.0, (float(phi) - p0) / (1.0 - p0)))


def score_gain(res, partial):
    s0 = res.get('score_start')
    if not isinstance(s0, (int, float)) or s0 <= 0:
        return partial
    if s0 >= 1.0 - 1e-9:
        return 1.0 if partial >= 1.0 - 1e-9 else 0.0
    return max(0.0, min(1.0, (partial - float(s0)) / (1.0 - float(s0))))


def gates_failed(res, s_gain=None):
    """Failed method gates that are due (see the module doc); s_gain: the score gained (default: the score)."""
    if s_gain is None:
        s_gain = partial_credit(res)
    reached = {m['name'] for m in res.get('milestones') or [] if m.get('met') and m.get('open')}
    names = {m['name'] for m in res.get('milestones') or []}
    n = 0
    for c in res.get('checks') or []:
        g = c.get('gate')
        if not g or c.get('ok'):
            continue
        if g is True:
            n += s_gain > 1e-9
        else:
            n += g in reached or g not in names            # a gate naming no milestone of the task counts (rl.milestones flags it)
    return n


def compute(res, cfg=None, ref_lab_s=None, level=None):
    """(reward, parts) of a judged episode (Episode.judge()); level: the task's (default res['level'])."""
    cfg = cfg or RewardConfig()
    level = res.get('level') if level is None else level
    staged = level in tuple(cfg.staged_levels or ())
    passed = 1.0 if res.get('passed') else 0.0
    partial = partial_credit(res)
    used = float(res.get('lab_time_s') or 0.0)
    budget = float(res.get('budget_s') or 0.0) or 1.0
    if cfg.ref_lab_time and ref_lab_s is None:
        ref, t_pen = None, 0.0               # no gold lab time known: no time penalty, not 'every second'
    else:
        ref = float(ref_lab_s or 0.0) if cfg.ref_lab_time else 0.0
        t_pen = cfg.time_weight * min(1.0, max(0.0, used - ref) / budget)
    if cfg.time_on_success and not passed:
        t_pen = 0.0
    i_pen = min(cfg.invalid_cap, cfg.invalid_weight * int(res.get('invalid') or 0))
    events = SAFETY.counted(res.get('safety_events') or [], res.get('expected_events') or ())
    severe = sum(1 for _, s in events if s == 'severe')
    minor = len(events) - severe
    parts = {'profile': 'staged' if staged else 'simple', 'passed': passed, 'partial': round(partial, 6),
             'time_penalty': round(t_pen, 6), 'invalid_penalty': round(i_pen, 6), 'invalid': int(res.get('invalid') or 0),
             'lab_time_s': used, 'ref_lab_s': ref, 'budget_s': budget, 'safety': bool(events), 'severe': severe, 'minor': minor}
    if not staged:
        base = cfg.w_pass * passed + cfg.w_partial * partial
        r = base - t_pen - i_pen
        if cfg.floor is not None:
            r = max(cfg.floor, r)
        r = min(1.0, r)
        if events and cfg.safety_zero:
            r = 0.0
        parts.update({'base': round(base, 6), 'reward': round(r, 6)})
        return r, parts
    gain = progress_gain(res)
    s_gain = score_gain(res, partial)
    n_gates = gates_failed(res, s_gain)
    g = cfg.gate_kappa ** n_gates
    p = g * (s_gain if gain is None else (1.0 - cfg.beta) * s_gain + cfg.beta * gain)
    m_pen = min(cfg.minor_cap, cfg.minor_weight * minor)
    base = cfg.w_pass * passed + cfg.w_partial * p
    if severe:
        r = float(cfg.severe_reward)
    else:
        r = base - t_pen - i_pen - m_pen
        if cfg.floor is not None:
            r = max(cfg.floor, r)
        r = min(1.0, r)
    parts.update({'score_start': res.get('score_start'), 'score_gain': round(s_gain, 6),
                  'progress': res.get('progress'), 'progress_start': res.get('progress_start'),
                  'progress_gain': None if gain is None else round(gain, 6), 'gates_failed': n_gates, 'gate_factor': round(g, 6),
                  'beta': cfg.beta, 'partial_blend': round(p, 6), 'minor_penalty': round(m_pen, 6), 'base': round(base, 6),
                  'reward': round(r, 6)})
    return r, parts
