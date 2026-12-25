"""Curriculum starts cut by progress, not by turns (env server --prefix-cut progress).

A start at fraction f lets a recorded expert solution (the "gold") do the first part of a task; the model takes over from there.
The plain cut (ChemLabEnv._run_prefix, --prefix-cut turns, the default) replays the first floor(f * n) of the gold's n shell turns.
Golds pack long work into one turn (a whole drying loop can be turn 35 of 38), so "0.75" can end at progress 0.125.  Here rung f starts after the shortest gold prefix whose milestone progress is >= f x the gold's final progress
(the progress after the last gold turn, before the submit).  Since f < 1 the turns after the gold reaches its final progress
(the report) always stay with the model, and at least one gold turn is always left.  A piece that cannot be split and jumps
far over the target: the nearest boundary (before the jump when that is closer; cut_index).

Loops: a gold turn that is a top-level ``for VAR in WORDS; do ... done`` over literal words (or $(seq A B) / {A..B} with integer
literals) and gains progress is unrolled into one turn per iteration (``for VAR in w; do BODY; done``, same shell, same
order, so the same lab state at every original turn boundary; a ``break`` in the body sets a per-loop flag that skips the later
iterations, exactly as the loop would).  while / until loops, nested loops with break / continue, if blocks, function calls and
single long commands (a wait, a measurement) cannot be split: the cut falls on the nearest turn boundary and the table marks
the task when the progress there is more than OVERSHOOT away from the rung ('atomic_far@f').

The per-task cut data come from a gold replay (build_prefix_cuts.py, cached next to the data set, <set>.prefix_cuts.json):
{task_id: {gold_sha, n_turns, unroll: [turn indices], n_pieces, P: [progress after 0..n_pieces pieces], ...}}.  The env server
sends a plan {task_id, frac, k, unroll, gold_sha} to the worker before the reset (TurnRewardEnv.prefix_plan); the worker re-derives
the pieces from the task's own gold (a changed gold -> the plain cut, logged as prefix_cut 'turns_fallback').
"""
import hashlib
import json
import math
import re

RUNGS = (0.25, 0.5, 0.75)
OVERSHOOT = 0.2          # report: actual progress at the cut more than this away from the rung (atomic jump)

_FOR_RE = re.compile(r'^for\s+([A-Za-z_]\w*)\s+in\s+(.+?)\s*;\s*do\s*$')
_SEQ_RE = re.compile(r'^\$\(\s*seq\s+(-?\d+)\s+(?:(-?\d+)\s+)?(-?\d+)\s*\)$')
_BRACE_RE = re.compile(r'^\{(-?\d+)\.\.(-?\d+)\}$')
_WORD_RE = re.compile(r'^[A-Za-z0-9_.:/+@%=,-]+$')
_LOOP_KW = re.compile(r'(^\s*|[;&|(]\s*|\bdo\s+|\bthen\s+|\belse\s+)(for|while|until|select)\s', re.M)
_BREAK_OK = re.compile(r'\bthen\s+break\s*;\s*fi\b|^\s*break\s*$', re.M)


def gold_sha(cmds):
    return hashlib.sha1('\x00'.join(cmds).encode('utf-8', 'surrogateescape')).hexdigest()[:16]


def _words(spec):
    m = _SEQ_RE.match(spec)                                  # seq FIRST [INCREMENT] LAST
    if m:
        a, s, b = int(m.group(1)), int(m.group(2) or 1), int(m.group(3))
        if s == 0 or abs(b - a) // abs(s) > 200:
            return None
        return [str(x) for x in range(a, b + (1 if s > 0 else -1), s)]
    m = _BRACE_RE.match(spec)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return [str(x) for x in (range(a, b + 1) if b >= a else range(a, b - 1, -1))]
    ws = spec.split()
    return ws if ws and all(_WORD_RE.match(w) for w in ws) else None


def unroll_turn(cmd, tag):
    """[piece texts] of one gold turn that is a simple for loop, or None when it cannot be split safely.  tag: unique per loop
    (the break flag's name)."""
    lines = cmd.split('\n')
    lead = []
    while lines and (lines[0].strip().startswith('#') or not lines[0].strip()):
        lead.append(lines.pop(0))
    if len(lines) < 3 or lines[-1].strip() != 'done':
        return None
    m = _FOR_RE.match(lines[0].strip())
    if not m:
        return None
    var, words = m.group(1), _words(m.group(2).strip())
    if not words:
        return None
    body = '\n'.join(lines[1:-1])
    if re.search(r'\bdone\b', body) and not _LOOP_KW.search(body):
        return None                                          # a 'done' that is not a nested loop's: not a simple body
    n_break = len(re.findall(r'\bbreak\b', body))
    n_cont = len(re.findall(r'\bcontinue\b', body))
    if (n_break or n_cont) and _LOOP_KW.search(body):
        return None                                          # break / continue could belong to a nested loop
    if re.search(r'\b(break|continue)\s+\d', body):
        return None
    if n_break and len(_BREAK_OK.findall(body)) != n_break:
        return None                                          # a break in some other form (quoted text, a pipeline ...)
    flag = '__cut_brk_%s' % tag
    if n_break:
        body = _BREAK_OK.sub(lambda mm: mm.group(0).replace('break', '{ %s=1; break; }' % flag), body)
    out = []
    for j, w in enumerate(words):
        loop = 'for %s in %s; do\n%s\ndone' % (var, w, body)
        if n_break:
            loop = 'if [ -z "${%s:-}" ]; then %s; fi' % (flag, loop)
        out.append('\n'.join(lead + [loop]) if j == 0 and lead else loop)
    from chemlab.rl.experts import complete
    if not all(complete(p + '\n') for p in out):
        return None
    return out


def unroll_gold(cmds, only=None):
    """[(original turn index, piece text)]: every turn in ``only`` (default: every turn that unroll_turn accepts) split into its
    iterations, the others as they are."""
    out = []
    for i, c in enumerate(cmds):
        parts = unroll_turn(c, str(i)) if (only is None or i in only) else None
        if parts is None and only is not None and i in only:
            raise ValueError('turn %d no longer unrolls' % i)
        out += [(i, p) for p in (parts or [c])]
    return out


def cut_index(P, frac):
    """Pieces in the prefix of rung frac: the shortest prefix whose progress is >= frac x the final progress; when the piece
    that crosses the target is atomic and lands farther above it than the boundary before it is below, that earlier boundary
    (the nearest one; ties go to the crossing).  At most len(P) - 2 (one gold piece always left; with frac < 1 the report
    turns after the last progress gain stay with the model)."""
    pf = P[-1] or 0.0
    target = float(frac) * pf
    k = next(i for i, p in enumerate(P) if (p or 0.0) >= target - 1e-9)
    if k > 0 and (P[k] or 0.0) - target > target - (P[k - 1] or 0.0) + 1e-9:
        k -= 1
    return max(0, min(k, len(P) - 2))


def turns_cut(n, frac):
    """The plain cut: floor(frac * n) gold turns (ChemLabEnv._run_prefix)."""
    return int(math.floor(max(0.0, min(1.0, float(frac))) * n))


def load_table(paths):
    tab = {}
    for p in [x for x in (paths or '').split(',') if x]:
        tab.update(json.load(open(p))['tasks'])
    return tab


def plan_for(tab, task_id, frac):
    """The plan the env worker needs for a progress cut of task_id at rung frac, or None (not in the table / no progress)."""
    e = tab.get(task_id)
    if not e or not (e.get('P') or [0])[-1]:
        return None
    return {'task_id': task_id, 'frac': float(frac), 'k': cut_index(e['P'], frac), 'unroll': list(e.get('unroll') or []),
            'gold_sha': e['gold_sha'], 'n_pieces': e['n_pieces']}


def half_target(tab, task_id, frac):
    """(env server --half-share) the milestone progress gain at which the expert start of rung frac begins for
    task_id, i.e. what an agent that starts from scratch has to reach to stand where the rung-frac start hands over:
    (P[k] - P[0]) / (1 - P[0]) with k = cut_index (the same number as TurnRewardEnv's P of an episode from scratch).  None when
    the task is not in the table, its gold gains no progress, or the cut lies at the start (nothing to reach)."""
    e = tab.get(task_id) if tab else None
    if not e or not (e.get('P') or [0])[-1]:
        return None
    P = [float(p or 0.0) for p in e['P']]
    p0 = P[0]
    if p0 >= 1.0 - 1e-9:
        return None
    g = (P[cut_index(P, frac)] - p0) / (1.0 - p0)
    return round(g, 6) if g > 1e-6 else None


def run_prefix(env, task, frac, default):
    """ChemLabEnv._run_prefix with the progress cut when the env server set a matching plan (env.prefix_plan, used once);
    else the plain cut.  Sets env.prefix_cut_used: 'turns' | 'progress' | 'turns_fallback:<why>'.  The text for the
    agent is the default one (same wording), with n = the number of pieces."""
    plan, env.prefix_plan = getattr(env, 'prefix_plan', None), None
    env.prefix_cut_used = 'turns'
    if not plan or plan.get('task_id') != task['id'] or abs(float(plan['frac']) - float(frac)) > 1e-9:
        return default(task, frac)
    from chemlab.rl.episode import clip_text, fmt_hms
    from chemlab.rl.experts import split_gold
    cmds = split_gold(task['gold'])
    why = None
    if gold_sha(cmds) != plan['gold_sha']:
        why = 'gold_changed'
    else:
        try:
            pieces = [p for _, p in unroll_gold(cmds, only=set(plan['unroll']))]
        except ValueError:
            why = 'unroll_failed'
        else:
            if len(pieces) != plan['n_pieces']:
                why = 'pieces_changed'
    if why:
        env.prefix_cut_used = 'turns_fallback:' + why
        return default(task, frac)
    env.prefix_cut_used = 'progress'
    turns = []
    for c in pieces[:int(plan['k'])]:
        turns.append(env.ep.act({'tool': 'bash', 'command': c}))
        if env.ep.out_of_time() or '[the shell ended' in (turns[-1].get('stderr') or ''):
            break
    lines = ['', '[curriculum start: the first %d of the %d steps of this task were done for you, by an expert\'s commands in '
             'this same shell (its variables and functions are still defined). Their output follows; continue from here.]'
             % (len(turns), len(pieces))]
    for t in turns:
        lines += ['$ ' + t['action'].get('command', ''), clip_text(t['observation'], 600)]
    lines.append('[end of the expert\'s steps; lab time used so far %s of %s]' % (fmt_hms(env.ep.lab_time()), fmt_hms(env.ep.budget_s)))
    return turns, clip_text('\n'.join(lines), max(env.max_obs_chars, 32000))
