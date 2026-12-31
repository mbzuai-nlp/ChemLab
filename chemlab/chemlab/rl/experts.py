"""Expert trajectories for SFT: every gold, run turn by turn in the agent's terminal, recorded as (observation, action) turns.

    python -m chemlab.rl.experts record [--levels 1,2,3,4,5] [--l1-pool] [--l4-variants N] [--workers 24] [--out DIR] [--mode bash|tools]
    python -m chemlab.rl.experts replay FILE.jsonl [--limit N]          # re-check: the recorded actions reproduce the score
    python -m chemlab.rl.experts chat FILE.jsonl --fmt openai|anthropic|text   # print one trajectory as chat messages
    python -m chemlab.rl.experts split TASK_ID                          # the shell turns a gold is cut into

Shell form (default, ``--mode bash``): what the gold does in the shell, one turn per command.  The gold (a bash script) is cut
into its top-level commands (split_gold: a command spans lines when bash needs more - a function, a loop, a quoted jq
program, a here-doc; comment lines go with the command after them; ``set -e`` is left out, because the terminal never ends on
an error and every turn reports its exit code).  The commands are then typed one per turn into the persistent shell of an
Episode (rl/shell.py; the agent sandbox; the same lab, task world and intro as ChemLabEnv / the session): jq, pipes,
variables, functions and files are recorded exactly as the gold uses them, with the output the agent sees (clipped as the env
clips it), the exit code, the lab time and the chemlab requests of the turn.  A final ``submit`` closes the turns.
When the turn-by-turn run does not pass, the gold also runs as one script (``gold_script`` in the trajectory) to tell a gold
that fails anyway from one the cutting broke.

Tool form (``--mode tools``, kept as an option): every chemlab request of the gold is one ``chemlab`` turn (argv, reply, exit
code, lab time; taken on the host side, where the core handles it); files the script writes into the work dir (report.json,
reading.txt ...) become ``write_file`` turns at the point they appear, with the numbers the script computed with jq; scratch
files the checker does not need are left out.

Verification: the recorded actions are replayed in a fresh Episode (shell form: a new persistent shell in the sandbox; tool
form: in-process, no shell) and judged again; the trajectory keeps passed/score of both runs and how many observations came
out identical, turn by turn.  Files: one JSONL per level (data/trajectories/L<N>.jsonl; one trajectory per line), stats.json
(turns, tokens, lab time per level) and gold_lab_times.json (into rl/data only when the default directory is written).

Tokens: counted with the Qwen3.8 tokenizer when it is in the local Hugging Face cache (tokenizers library), else estimated as
characters / 4 (assumption); stats.json says which.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .. import additions
from .episode import DEFAULT_MAX_OBS_CHARS, Episode, clip_text, fmt_hms
from .reward import compute
from .tools import action_text, tool_schema

DATA = Path(__file__).resolve().parent / 'data'
TRAJ_DIR = DATA / 'trajectories'
RUN_ROOT = Path(__file__).resolve().parents[2] / 'build' / 'rl_experts'
QWEN_TOKENIZER_GLOB = 'models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots/*/tokenizer.json'
_tok = {}


def tokenizer():
    """(count(text) -> int, name).  The local Qwen tokenizer if the tokenizers library and the cached file exist."""
    if 'fn' not in _tok:
        _tok['fn'], _tok['name'] = (lambda s: (len(s) + 3) // 4), 'chars/4 estimate'
        try:
            from tokenizers import Tokenizer
            hub = Path(os.environ.get('HF_HUB_CACHE') or Path.home() / '.cache' / 'huggingface' / 'hub')
            files = sorted(hub.glob(QWEN_TOKENIZER_GLOB))
            if files:
                tk = Tokenizer.from_file(str(files[-1]))
                _tok['fn'] = lambda s: len(tk.encode(s, add_special_tokens=False).ids) if s else 0
                _tok['name'] = 'Qwen3.8 tokenizer (%s)' % files[-1].parent.name[:12]
        except Exception:                                                   # noqa: BLE001 - the estimate is the fallback
            pass
    return _tok['fn'], _tok['name']


def _snapshot(work):
    out = {}
    for p in work.rglob('*'):
        if p.is_file() and not p.is_symlink():
            try:
                b = p.read_bytes()
            except OSError:
                continue
            out[str(p.relative_to(work))] = (hashlib.sha1(b).hexdigest(), b)
    return out


def _changed(before, after):
    return [(k, v[1]) for k, v in sorted(after.items()) if before.get(k, (None,))[0] != v[0]]


def _obs(out, err, code, lab_s, budget_s, limit=DEFAULT_MAX_OBS_CHARS):
    """(observation, clipped): the text ChemLabEnv shows for this reply (Episode.act, same clipping)."""
    body = out
    if err:
        body += ('' if not body or body.endswith('\n') else '\n') + err
    b = body.rstrip('\n')
    return (clip_text(b, limit) + ('\n' if body.strip() else '') +
            '[exit %s | lab time %s of %s]' % (code, fmt_hms(lab_s), fmt_hms(budget_s))), bool(limit and limit > 0 and len(b) > limit)


def record_gold(task, run_dir, *, sandbox=True, timeout=3600):
    """Run the task's gold in an Episode (sandbox) and return (intro, raw turns, judged result, episode)."""
    from .env import budget_for
    ep = Episode(task, run_dir, sandbox=sandbox, mode='tools', max_obs_chars=0, budget_s=budget_for(task), shell='fresh')
    intro = ep.start()
    work = ep.lab.work
    events = []
    state = {'snap': _snapshot(work)}
    core = ep.lab.server.core                                               # what the sandboxed client reaches
    orig = core.handle

    def handle(argv, caller):
        cur = _snapshot(work)
        for path, data in _changed(state['snap'], cur):
            events.append({'tool': 'write_file', 'path': path, 'data': data, 'lab_time_s': ep.lab_time()})
        t_lab = ep.lab_time()
        reply = orig(argv, caller)
        events.append({'tool': 'chemlab', 'argv': list(argv[1:]), 'out': reply.out, 'err': reply.err, 'exit': reply.exit_code,
                       'lab_time_s': ep.lab_time(), 'dt_lab_s': ep.lab_time() - t_lab})
        state['snap'] = _snapshot(work)
        return reply

    core.handle = handle
    t0 = time.monotonic()
    try:
        r = ep.lab.sh(task['gold'], timeout=timeout)
    finally:
        core.handle = orig
    for path, data in _changed(state['snap'], _snapshot(work)):
        events.append({'tool': 'write_file', 'path': path, 'data': data, 'lab_time_s': ep.lab_time()})
    wall = time.monotonic() - t0
    res = ep.judge(final=True)
    res['gold_exit'] = r.exit_code
    res['gold_wall_s'] = round(wall, 3)
    return intro, events, res, ep


def to_turns(task, events, budget_s, keep_all_files=False, limit=DEFAULT_MAX_OBS_CHARS):
    """Episode actions + observations from the recorded events (scratch files dropped unless keep_all_files)."""
    instr = task['instruction']
    later_args = []
    for i, e in enumerate(events):
        later_args.append(' '.join(' '.join(x['argv']) for x in events[i + 1:] if x['tool'] == 'chemlab'))
    # a write that a later write of the same file replaces, with no chemlab command naming the file in between, is dropped
    # (e.g. the empty file bash creates for `... | jq ... > reading.txt` before the pipeline runs)
    superseded = set()
    for i, e in enumerate(events):
        if e['tool'] != 'write_file':
            continue
        name = os.path.basename(e['path'])
        for x in events[i + 1:]:
            if x['tool'] == 'chemlab' and name in ' '.join(x['argv']):
                break
            if x['tool'] == 'write_file' and x['path'] == e['path']:
                superseded.add(i)
                break
    turns = []
    for i, e in enumerate(events):
        if e['tool'] == 'chemlab':
            act = {'tool': 'chemlab', 'argv': e['argv']}
            obs, clipped = _obs(e['out'], e['err'], e['exit'], e['lab_time_s'], budget_s, limit)
            turns.append({'action': act, 'observation': obs, 'exit': e['exit'], 'lab_time_s': round(e['lab_time_s'], 3),
                          'dt_lab_s': round(e['dt_lab_s'], 3), 'clipped': clipped, 'reply_chars': len(e['out']) + len(e['err'])})
        else:
            name = os.path.basename(e['path'])
            if i in superseded:
                continue
            if not keep_all_files and name not in instr and e['path'] not in instr and name not in later_args[i]:
                continue
            if b'\x00' in e['data'][:4096]:
                continue                                                    # binary files are not something an agent writes
            content = e['data'].decode('utf-8', 'replace')
            act = {'tool': 'write_file', 'path': e['path'], 'content': content}
            obs = _obs('wrote %d bytes to %s\n' % (len(content.encode('utf-8')), e['path']), '', 0, e['lab_time_s'], budget_s, limit)[0]
            turns.append({'action': act, 'observation': obs, 'exit': 0, 'lab_time_s': round(e['lab_time_s'], 3), 'dt_lab_s': 0.0})
    last = turns[-1]['lab_time_s'] if turns else 0.0
    turns.append({'action': {'tool': 'submit'}, 'observation': _obs('submitted; the task is checked now.\n', '', 0, last, budget_s, limit)[0],
                  'exit': 0, 'lab_time_s': last, 'dt_lab_s': 0.0})
    return turns


def replay(task, turns, run_dir, *, mode='tools', limit=DEFAULT_MAX_OBS_CHARS, with_turns=False):
    """Replay tool-form actions in a fresh Episode (tool mode, in-process, the env's clipping); returns (result, observations).
    Shell-form turns: replay_shell."""
    from .env import budget_for
    ep = Episode(task, run_dir, sandbox=False, mode=mode, max_obs_chars=limit, budget_s=budget_for(task), shell='fresh')
    ep.start()
    obs = []
    try:
        for t in turns:
            r = ep.act(t['action'])
            obs.append(r['observation'])
            if with_turns:
                t['_replay'] = r
        res = ep.judge(final=True)
    finally:
        ep.close()
    return res, obs


def dejson(turns, limit=DEFAULT_MAX_OBS_CHARS):
    """A copy of turns where a chemlab turn whose --json reply was clipped asks for the plain-text form instead (--json only
    changes how chemlab prints the reply: the text form is a short summary with the key numbers); None when there is none."""
    out, n = [], 0
    for t in turns:
        a = t['action']
        if t.get('clipped') and a['tool'] == 'chemlab' and '--json' in a['argv']:
            t = dict(t, action={'tool': 'chemlab', 'argv': [x for x in a['argv'] if x != '--json']}, dejson=True)
            n += 1
        out.append(t)
    return out if n else None


# ---------------------------------------------------------------------------------------------- shell form
ERREXIT_RE = re.compile(r'^\s*set\s+-([A-Za-z]*e[A-Za-z]*)\s*$')
# comment blocks that talk about the task's making (seeds, files of the code base, the checker) are not the agent's words
META_COMMENT_RE = re.compile(r'\bseeds?\b|world_template|\bround \d|\.py\b|\.json\b|\bchecker\b|\bgold\b|\bevaluator\b|\btruth\b', re.I)
_complete_cache = {}


def complete(text):
    """True when ``text`` is a complete bash command list: ``bash -n`` accepts it, it does not end in a line continuation, and
    no here-document is cut off.  A text with another syntax error counts as complete (more lines would not mend it)."""
    if text in _complete_cache:
        return _complete_cache[text]
    m = re.search(r'(\\+)$', text.rstrip('\n'))
    if m and len(m.group(1)) % 2 == 1:
        ok = False
    else:
        r = subprocess.run(['/usr/bin/bash', '-n'], input=text.encode('utf-8', 'surrogateescape'), capture_output=True)
        err = r.stderr.decode('utf-8', 'replace')
        ok = not ('unexpected end of file' in err or 'unexpected EOF while looking for matching' in err
                  or 'delimited by end-of-file' in err)
    _complete_cache[text] = ok
    return ok


def split_gold(script, *, keep_comments=True, drop_errexit=True):
    """The shell turns of a gold: [command text], one per top-level command (see the module doc).  Comment lines before a
    command are part of its text (a block that talks about the task's making - META_COMMENT_RE - is dropped); a command that
    reads ``PIPESTATUS`` stays with the command before it (the status of a pipeline does not carry over to the next turn)."""
    out, buf, comments = [], [], []
    for line in script.split('\n'):
        st = line.strip()
        if not buf:
            if not st:
                if comments and not keep_comments:
                    comments = []
                continue
            if st.startswith('#') and not st.startswith('#!'):
                comments.append(line)
                continue
            if st.startswith('#!'):
                continue
            m = ERREXIT_RE.match(line)
            if drop_errexit and m:
                rest = m.group(1).replace('e', '')
                if not rest:
                    continue
                line = 'set -%s' % rest
        buf.append(line)
        text = '\n'.join(buf)
        if complete(text + '\n'):
            lead = comments if keep_comments and not any(META_COMMENT_RE.search(c) for c in comments) else []
            cmd = '\n'.join(lead + [text])
            if 'PIPESTATUS' in text and out:
                out[-1] = out[-1] + '\n' + cmd
            else:
                out.append(cmd)
            buf, comments = [], []
    if buf:                                                                 # an incomplete tail: the gold's own syntax error
        out.append('\n'.join(comments + buf))
    return out


def _shell_stats(cmds):
    """What the shell turns do: pipes, jq, variables, functions, loops, files written, lines."""
    def has(rx):
        return sum(1 for c in cmds if re.search(rx, c, re.M))
    return {'pipe_turns': has(r'(?<![|])\|(?![|])'), 'jq_turns': has(r'\bjq\b'), 'var_turns': has(r'^\s*(export\s+)?[A-Za-z_]\w*=|\$\(|\$[A-Za-z_{]'),
            'function_turns': has(r'^\s*(function\s+)?[A-Za-z_][\w-]*\s*\(\)\s*\{'), 'loop_turns': has(r'^\s*(for|while|until)\b'),
            'redirect_turns': has(r'[^>&0-9]>{1,2}\s*[A-Za-z_./$"]'), 'multiline_turns': sum(1 for c in cmds if '\n' in c.strip()),
            'comment_turns': sum(1 for c in cmds if c.lstrip().startswith('#'))}


def _clipped(out, err, limit):
    body = out + (('' if not out or out.endswith('\n') else '\n') + err if err else '')
    return bool(limit and limit > 0 and len(body.rstrip('\n')) > limit)


def record_shell(task, run_dir, *, sandbox=True, timeout=3600, limit=DEFAULT_MAX_OBS_CHARS, commands=None):
    """Run the gold turn by turn in the persistent shell of an Episode.  Returns (intro, turns, judged result, episode)."""
    from .env import budget_for
    cmds = split_gold(task['gold']) if commands is None else list(commands)
    ep = Episode(task, run_dir, sandbox=sandbox, mode='bash', shell='persistent', max_obs_chars=limit, budget_s=budget_for(task),
                 cmd_timeout_s=timeout)
    intro = ep.start()
    turns = []
    t0 = time.monotonic()
    try:
        queue = cmds + [None]
        while queue:
            c = queue.pop(0)
            r = ep.act({'tool': 'bash', 'command': c} if c is not None else {'tool': 'submit'})
            turns.append({'action': {'tool': 'bash', 'command': c} if c is not None else {'tool': 'submit'},
                          'observation': r['observation'], 'exit': r['exit'], 'lab_time_s': r['lab_time_s'], 'dt_lab_s': r['dt_lab_s'],
                          'requests': r['requests'], 'reply_chars': len(r['stdout']) + len(r['stderr']),
                          'clipped': _clipped(r['stdout'], r['stderr'], limit), 'wall_s': r['wall_s']})
            if c is not None and '[the shell ended' in (r.get('stderr') or ''):
                queue = [None]                      # the gold ended its script here (exit): submit, as the script would
        wall = time.monotonic() - t0
        res = ep.judge(final=True)
    finally:
        ep.close()
    res['gold_wall_s'] = round(wall, 3)
    res['gold_exit'] = turns[-2]['exit'] if len(turns) > 1 else 0
    return intro, turns, res, ep


def replay_shell(task, turns, run_dir, *, timeout=3600, limit=DEFAULT_MAX_OBS_CHARS, shell='persistent', stop_at_budget=False):
    """Replay shell turns in a fresh Episode (a new persistent shell in the sandbox; shell='fresh': a new bash per turn);
    returns (result, turn dicts of the replay).  stop_at_budget: end as ChemLabEnv does once the lab-time budget is used up."""
    from .env import budget_for
    ep = Episode(task, run_dir, sandbox=True, mode='bash', shell=shell, max_obs_chars=limit, budget_s=budget_for(task),
                 cmd_timeout_s=timeout)
    ep.start()
    out = []
    try:
        for t in turns:
            if stop_at_budget and ep.out_of_time():
                break
            out.append(ep.act(t['action']))
        res = ep.judge(final=True)
    finally:
        ep.close()
    return res, out


def gold_script_result(task, run_dir, *, sandbox=True, timeout=3600):
    """The gold as one script (bash -c in the sandbox) in a fresh Episode: its judged summary (diagnosis of a failed shell form)."""
    from .env import budget_for
    ep = Episode(task, run_dir, sandbox=sandbox, mode='bash', shell='fresh', budget_s=budget_for(task))
    ep.start()
    try:
        r = ep.lab.sh(task['gold'], timeout=timeout)
        res = ep.judge(final=True)
    finally:
        ep.close()
    res['gold_exit'] = r.exit_code
    return res


def _summary(res):
    r, parts = compute(res)
    return {'passed': bool(res.get('passed')), 'score': res.get('score'), 'reward': round(r, 6),
            'checks_passed': sum(1 for c in res.get('checks') or [] if c['ok']), 'checks_total': len(res.get('checks') or []),
            'failed_checks': [c['check'] for c in res.get('checks') or [] if not c['ok']][:6],
            'lab_time_s': res.get('lab_time_s'), 'requests': res.get('requests'), 'refused': res.get('refused'),
            'safety_events': len(res.get('safety_events') or [])}


def record_one(task_id, run_root=None, *, sandbox=True, keep_runs=False, source=None, mode='bash'):
    """Record + replay one task (mode 'bash': shell form, 'tools': tool form); returns the trajectory dict (never raises: errors
    go into 'error')."""
    import shutil
    from .tasks import resolve
    count, tok_name = tokenizer()
    run_root = Path(run_root or RUN_ROOT)
    out = {'task_id': task_id, 'source': source}
    t0 = time.monotonic()
    suffixes = ('_gold', '_replay', '_replay2', '_replay3', '_script')
    try:
        task = resolve(task_id)
        if task.get('level') == 6:
            raise ValueError('%s is a level-6 task (held-out evaluation): L6 golds are never recorded as expert trajectories' % task_id)
        if mode == 'bash':
            turns, gres, rres, ident, same, extra, intro, ep = _record_bash(task, task_id, run_root, sandbox)
        else:
            turns, gres, rres, ident, same, extra, intro, ep = _record_tools(task, task_id, run_root, sandbox)
        for t in turns:
            t['action_text'] = action_text(t['action'])
        obs_chars = len(intro) + sum(len(t['observation']) for t in turns)
        act_chars = sum(len(t['action_text']) for t in turns)
        tok_obs = count(intro) + sum(count(t['observation']) for t in turns)
        tok_act = sum(count(t['action_text']) for t in turns)
        stats = {'turns': len(turns), 'chemlab_turns': sum(1 for t in turns if t['action']['tool'] == 'chemlab'),
                 'bash_turns': sum(1 for t in turns if t['action']['tool'] == 'bash'),
                 'write_turns': sum(1 for t in turns if t['action']['tool'] == 'write_file'),
                 'chemlab_requests': gres.get('requests'),
                 'refused_turns': sum(1 for t in turns if t['exit'] not in (0, None)),
                 'clipped_turns': sum(1 for t in turns if t.get('clipped')),
                 'dejson_turns': sum(1 for t in turns if t.get('dejson')),
                 'max_reply_chars': max([t.get('reply_chars', 0) for t in turns] or [0]),
                 'obs_chars': obs_chars, 'action_chars': act_chars, 'tokens_obs': tok_obs, 'tokens_action': tok_act,
                 'tokens_total': tok_obs + tok_act, 'tokenizer': tok_name, 'lab_time_s': gres.get('lab_time_s'),
                 'gold_wall_s': gres.get('gold_wall_s'), 'gold_exit': gres.get('gold_exit'),
                 'load_wall_s': round(ep.load_wall_s, 3), 'record_wall_s': None}
        if mode == 'bash':
            stats.update(_shell_stats([t['action']['command'] for t in turns if t['action']['tool'] == 'bash']))
            stats['max_turn_wall_s'] = max([t.get('wall_s') or 0 for t in turns] or [0])
        out.update({
            'level': task['level'], 'kind': task.get('kind'), 'class': task.get('class'), 'instruments': list(task['instruments']),
            'mode': mode, 'instruction': task['instruction'], 'budget_s': ep.budget_s, 'intro': intro, 'turns': turns,
            'gold': _summary(gres), 'replay': dict(_summary(rres), same_result=same, obs_identical=ident, obs_total=len(turns), **extra),
            'stats': stats})
        if mode == 'bash' and not gres.get('passed'):                       # did the cutting break it, or does the gold fail anyway?
            out['gold_script'] = _summary(gold_script_result(task, run_root / ('%s_script' % task_id[:80]), sandbox=sandbox))
        out['stats']['record_wall_s'] = round(time.monotonic() - t0, 2)
    except Exception as exc:                                                # noqa: BLE001
        import traceback
        out['error'] = '%s: %s' % (type(exc).__name__, exc)
        out['traceback'] = traceback.format_exc()[-2000:]
    finally:
        if not keep_runs:
            for suffix in suffixes:
                shutil.rmtree(run_root / ('%s%s' % (task_id[:80], suffix)), ignore_errors=True)
    return out


def _same(a, b):
    return abs((a.get('score') or 0) - (b.get('score') or 0)) < 1e-9 and bool(a.get('passed')) == bool(b.get('passed'))


def _record_bash(task, task_id, run_root, sandbox):
    intro, turns, gres, ep = record_shell(task, run_root / ('%s_gold' % task_id[:80]), sandbox=sandbox)
    rres, rturns = replay_shell(task, turns, run_root / ('%s_replay' % task_id[:80]))
    ident = sum(1 for t, r in zip(turns, rturns) if t['observation'] == r['observation'])
    first_diff = next((i for i, (t, r) in enumerate(zip(turns, rturns)) if t['observation'] != r['observation']), None)
    extra = {'first_obs_diff': first_diff, 'turns_replayed': len(rturns)}
    return turns, gres, rres, ident, _same(rres, gres), extra, intro, ep


def _record_tools(task, task_id, run_root, sandbox):
    intro, events, gres, ep = record_gold(task, run_root / ('%s_gold' % task_id[:80]), sandbox=sandbox)
    turns = to_turns(task, events, ep.budget_s)
    rres, robs = replay(task, turns, run_root / ('%s_replay' % task_id[:80]))
    same = _same(rres, gres)
    kept_all = False
    if not same:                                                            # maybe a dropped scratch file mattered: keep all files
        turns2 = to_turns(task, events, ep.budget_s, keep_all_files=True)
        if len(turns2) != len(turns):
            rres2, robs2 = replay(task, turns2, run_root / ('%s_replay2' % task_id[:80]))
            if _same(rres2, gres):
                turns, rres, robs, same, kept_all = turns2, rres2, robs2, True, True
    ident = sum(1 for t, o in zip(turns, robs) if t['observation'] == o)
    dj = dejson(turns) if same else None
    if dj:                                                                  # clipped JSON replies: the text form, if the score holds
        rres3, robs3 = replay(task, dj, run_root / ('%s_replay3' % task_id[:80]), with_turns=True)
        if _same(rres3, gres):
            for t in dj:
                r = t.pop('_replay')
                if t.get('dejson'):
                    t['observation'] = r['observation']
                    t['reply_chars'] = len(r['stdout']) + len(r['stderr'])
                    t['clipped'] = t['reply_chars'] > DEFAULT_MAX_OBS_CHARS
            turns, rres = dj, rres3
            ident = sum(1 for t, o in zip(turns, robs3) if t['observation'] == o)
        else:
            for t in dj:
                t.pop('_replay', None)
    return turns, gres, rres, ident, same, {'kept_scratch_files': kept_all}, intro, ep


def _worker_init():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(k, '1')


def _job(args):
    tid, run_root, sandbox, source, mode = args
    return record_one(tid, Path(run_root) / str(os.getpid()), sandbox=sandbox, source=source, mode=mode)


def collect_ids(levels, l1_pool=False, l4_variants=0, seed=0, l23_variants=0):
    """[(task id, source)]: registered tasks of the levels, + the L1 training and dev items of the registry, + generator variants
    (L4: l4_variants per trainable template, L2/L3: l23_variants per trainable source task; training seeds, and half as many dev
    seeds)."""
    from .tasks import registered
    from . import registry
    # level 6 (labtasks/level6.py) is held-out evaluation: its golds are never recorded as expert trajectories
    ids = [(t['id'], 'registered') for t in registered().values() if t['level'] in levels and t['level'] != 6]
    have = {i for i, _ in ids}
    if l1_pool and 1 in levels:
        _, splits = registry.load()
        for name in ('train', 'dev'):
            for tid in splits['sets'].get(name, {}).get('L1', []):
                if tid not in have:
                    ids.append((tid, 'l1_%s_pool' % name))
                    have.add(tid)
    for lv in (2, 3, 4):
        k = l4_variants if lv == 4 else l23_variants
        if not k or lv not in levels:
            continue
        for name, n, dev in (('train', k, False), ('dev', max(1, k // 2), True)):
            for tid in registry.train_variant_ids('l%d' % lv, n, seed=seed, dev=dev):
                if tid not in have:
                    ids.append((tid, 'l%d_%s_variant' % (lv, name)))
                    have.add(tid)
    return ids


def record_all(ids, out_dir=None, workers=16, sandbox=True, log=print, merge=False, mode='bash'):
    import concurrent.futures as cf
    import multiprocessing as mp
    if out_dir is None:
        additions.no_write('recording into the package')
    out_dir = Path(out_dir or TRAJ_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = RUN_ROOT / time.strftime('%Y%m%d-%H%M%S')
    results = []
    t0 = time.monotonic()
    # long tasks first so the pool does not end on one L5
    order = sorted(ids, key=lambda x: (-int(x[0][1]) if x[0][:1] == 'l' and x[0][1:2].isdigit() else 0))
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('forkserver'), initializer=_worker_init) as ex:
        futs = {ex.submit(_job, (tid, str(run_root), sandbox, src, mode)): tid for tid, src in order}
        for n, f in enumerate(cf.as_completed(futs), 1):
            tr = f.result()
            results.append(tr)
            if 'error' in tr or not tr['replay']['same_result'] or not tr['gold']['passed']:
                log('[%d/%d] %s: %s' % (n, len(futs), tr['task_id'], tr.get('error') or 'gold passed %s score %s / replay passed %s score %s' % (
                    tr['gold']['passed'], tr['gold']['score'], tr['replay']['passed'], tr['replay']['score'])))
            elif n % 50 == 0:
                log('[%d/%d] %.0f s' % (n, len(futs), time.monotonic() - t0))
    from . import registry
    reg, _ = registry.load()
    for tr in results:
        tr['split'] = registry.split_of(tr['task_id'], tr.get('source'))
    times = dict(registry.gold_lab_times())
    times.update({tr['task_id']: tr['stats']['lab_time_s'] for tr in results if 'stats' in tr and tr['gold']['passed']})
    times_file = registry.GOLD_TIMES_FILE if out_dir.resolve() == TRAJ_DIR.resolve() else out_dir / 'gold_lab_times.json'
    times_file.write_text(json.dumps(dict(sorted(times.items())), indent=0))      # rl/data only when the default directory is written
    import shutil
    shutil.rmtree(run_root, ignore_errors=True)
    if merge:                                                               # keep the other recorded trajectories
        new_ids = {tr['task_id'] for tr in results}
        for f in sorted(out_dir.glob('*.jsonl')):
            for line in f.open(encoding='utf-8'):
                tr = json.loads(line)
                if tr['task_id'] not in new_ids:
                    results.append(tr)
    for f in out_dir.glob('*.jsonl'):
        f.unlink()
    by_level = {}
    for tr in sorted(results, key=lambda t: t['task_id']):
        by_level.setdefault(tr.get('level', 0), []).append(tr)
    for lv, trs in by_level.items():
        with open(out_dir / (('L%s.jsonl' % lv) if lv else 'errors.jsonl'), 'w', encoding='utf-8') as f:
            for tr in trs:
                f.write(json.dumps(tr, ensure_ascii=False) + '\n')
    stats = summarize(results)
    stats['wall_s'] = round(time.monotonic() - t0, 1)
    stats['workers'] = workers
    stats['sandbox'] = sandbox
    stats['mode'] = mode
    stats['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (out_dir / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return results, stats


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    i = int(k)
    return xs[i] if i + 1 >= len(xs) else xs[i] + (xs[i + 1] - xs[i]) * (k - i)


def summarize(results):
    out = {'tokenizer': tokenizer()[1], 'levels': {}, 'errors': [], 'gold_failed': [], 'replay_mismatch': []}
    by = {}
    for tr in results:
        if 'error' in tr:
            out['errors'].append({'task': tr['task_id'], 'error': tr['error']})
            continue
        if not tr['gold']['passed']:
            out['gold_failed'].append({'task': tr['task_id'], 'failed_checks': tr['gold']['failed_checks']})
        if not tr['replay']['same_result']:
            out['replay_mismatch'].append({'task': tr['task_id'], 'gold': [tr['gold']['passed'], tr['gold']['score']],
                                           'replay': [tr['replay']['passed'], tr['replay']['score']],
                                           'replay_failed_checks': tr['replay']['failed_checks']})
        by.setdefault((tr['level'], tr.get('source') or 'registered'), []).append(tr)
    for (lv, src), trs in sorted(by.items()):
        st = [t['stats'] for t in trs]

        def agg(key):
            xs = [s[key] for s in st if isinstance(s.get(key), (int, float))]
            return {'mean': round(sum(xs) / len(xs), 2) if xs else None, 'median': _pct(xs, 0.5), 'p90': _pct(xs, 0.9),
                    'max': max(xs) if xs else None, 'sum': round(sum(xs), 1) if xs else 0}
        out['levels']['L%d/%s' % (lv, src)] = {
            'trajectories': len(trs), 'gold_passed': sum(1 for t in trs if t['gold']['passed']),
            'replay_same_result': sum(1 for t in trs if t['replay']['same_result']),
            'obs_identical_turns': '%d/%d' % (sum(t['replay']['obs_identical'] for t in trs), sum(t['replay']['obs_total'] for t in trs)),
            'mean_gold_score': round(sum((t['gold']['score'] or 0) for t in trs) / len(trs), 4),
            'turns': agg('turns'), 'chemlab_turns': agg('chemlab_turns'), 'write_turns': agg('write_turns'),
            'refused_turns': agg('refused_turns'), 'with_clipped_turns': sum(1 for s in st if s.get('clipped_turns')),
            'with_dejson_turns': sum(1 for s in st if s.get('dejson_turns')),
            'max_reply_chars': agg('max_reply_chars'), 'tokens_total': agg('tokens_total'), 'tokens_obs': agg('tokens_obs'),
            'mode': sorted({t.get('mode', 'tools') for t in trs}), 'bash_turns': agg('bash_turns'), 'chemlab_requests': agg('chemlab_requests'),
            'shell_turns_with': {k: sum(s.get(k) or 0 for s in st) for k in ('pipe_turns', 'jq_turns', 'var_turns', 'loop_turns',
                                                                             'function_turns', 'redirect_turns', 'multiline_turns', 'comment_turns')},
            'max_turn_wall_s': agg('max_turn_wall_s'),
            'tokens_action': agg('tokens_action'), 'lab_time_s': agg('lab_time_s'), 'gold_wall_s': agg('gold_wall_s'),
            'load_wall_s': agg('load_wall_s')}
    return out


# ---------------------------------------------------------------------------------------------- chat format
SYSTEM = {
    'bash': ('You work in a simulated chemistry laboratory from a terminal: a bash shell that stays open for the whole task.  Every '
             'instrument, container and the robot arm are reached with the chemlab command (start with chemlab help, chemlab list, '
             'chemlab list --inventory, chemlab describe INST); jq, grep, sed, awk and bc are there for the numbers.  Do the task, '
             'write the files it asks for into your work directory (your home directory), then submit.'),
    'tools': ('You operate a simulated chemistry laboratory through tools.  Every instrument, container and the robot arm are reached '
              'with the chemlab command (start with chemlab help, chemlab list, chemlab list --inventory, chemlab describe INST).  '
              'Do the task, write the files it asks for into your work directory, then call submit.'),
}


def to_chat(tr, fmt='openai', system=None):
    """A trajectory as chat messages for SFT: system (optional), user = the first observation, then per turn the action and its
    observation.  fmt 'openai' (assistant tool_calls / role tool), 'anthropic' (tool_use / tool_result blocks) or 'text' (no
    function calling: the assistant message is the action in the plain-string protocol - in shell form the command itself - and
    the next user message is the observation)."""
    msgs = []
    if system:
        msgs.append({'role': 'system', 'content': system})
    msgs.append({'role': 'user', 'content': tr['intro']})
    for i, t in enumerate(tr['turns']):
        a = t['action']
        name, args = a['tool'], {k: v for k, v in a.items() if k != 'tool'}
        cid = 'call_%d' % (i + 1)
        if fmt == 'openai':
            msgs.append({'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}}]})
            msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': t['observation']})
        elif fmt == 'anthropic':
            msgs.append({'role': 'assistant', 'content': [{'type': 'tool_use', 'id': cid, 'name': name, 'input': args}]})
            msgs.append({'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': cid, 'content': t['observation']}]})
        elif fmt == 'text':
            msgs.append({'role': 'assistant', 'content': t.get('action_text') or action_text(a)})
            msgs.append({'role': 'user', 'content': t['observation']})
        else:
            raise ValueError('fmt must be openai, anthropic or text')
    return msgs


def export(levels, splits, fmt='openai', out=None, keep_clipped=False, traj_dir=None):
    """SFT file: one JSON line per usable trajectory {task_id, level, split, mode, tools, messages}.  Usable: gold passed, replay
    reproduced the score, split in ``splits``, and (unless keep_clipped) no observation was clipped.  Returns (n written, n skipped
    by reason)."""
    traj_dir = Path(traj_dir or TRAJ_DIR)
    n, skipped = 0, {}
    with open(out, 'w', encoding='utf-8') as f:
        for lv in levels:
            p = traj_dir / ('L%d.jsonl' % lv)
            if not p.exists():
                continue
            for line in p.open(encoding='utf-8'):
                tr = json.loads(line)
                why = ('error' if 'turns' not in tr else 'split %s' % tr.get('split') if tr.get('split') not in splits else
                       'gold failed' if not tr['gold']['passed'] else 'replay differs' if not tr['replay']['same_result'] else
                       'clipped observation' if tr['stats'].get('clipped_turns') and not keep_clipped else None)
                if why:
                    skipped[why] = skipped.get(why, 0) + 1
                    continue
                mode = tr.get('mode', 'tools')
                row = {'task_id': tr['task_id'], 'level': tr['level'], 'split': tr['split'], 'mode': mode,
                       'messages': to_chat(tr, fmt, system=SYSTEM[mode])}
                if fmt != 'text':
                    row['tools'] = tool_schema(mode, fmt)
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                n += 1
    return n, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.rl.experts')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('record')
    p.add_argument('--levels', default='1,2,3,4,5')
    p.add_argument('--only', nargs='*', help='task ids (instead of the levels)')
    p.add_argument('--l1-pool', action='store_true', help='also the L1 training pool (l1_single.train())')
    p.add_argument('--l4-variants', type=int, default=0, help='also N seeded variants per L4 template (training seeds)')
    p.add_argument('--l23-variants', type=int, default=0, help='also N seeded variants per L2/L3 generator (training seeds)')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out')
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--merge', action='store_true', help='replace only these tasks in the existing files (with --only)')
    p.add_argument('--retry-errors', action='store_true', help='record again the tasks of errors.jsonl (merged into the files)')
    p.add_argument('--mode', default='bash', choices=('bash', 'tools'),
                   help='bash (default): the shell form, one turn per gold command; tools: one chemlab request per turn + write_file')
    p = sub.add_parser('retag', help='set the split of every recorded trajectory from the current registry')
    p.add_argument('--dir', help='trajectory directory (default rl/data/trajectories)')
    p = sub.add_parser('replay')
    p.add_argument('file')
    p.add_argument('--limit', type=int)
    p = sub.add_parser('chat')
    p.add_argument('file')
    p.add_argument('--task')
    p.add_argument('--fmt', default='openai', choices=('openai', 'anthropic', 'text'))
    p = sub.add_parser('export', help='an SFT file in chat format from the recorded trajectories')
    p.add_argument('--levels', default='1,2,3,4')
    p.add_argument('--splits', default='train', help='comma-separated: train,dev,...')
    p.add_argument('--fmt', default='openai', choices=('openai', 'anthropic', 'text'))
    p.add_argument('--keep-clipped', action='store_true')
    p.add_argument('--dir', help='trajectory directory (default rl/data/trajectories)')
    p.add_argument('--out', required=True)
    p = sub.add_parser('split', help='print the shell turns a gold is cut into')
    p.add_argument('task')
    a = ap.parse_args(argv)
    if a.cmd == 'split':
        from .tasks import resolve
        for i, c in enumerate(split_gold(resolve(a.task)['gold']), 1):
            print('--- turn %d\n%s' % (i, c))
        return 0
    if a.cmd == 'retag':
        from . import registry
        n = 0
        for f in sorted(Path(a.dir or TRAJ_DIR).glob('L*.jsonl')):
            trs = [json.loads(x) for x in f.open(encoding='utf-8')]
            for tr in trs:
                new = registry.split_of(tr['task_id'], tr.get('source'))
                n += new != tr.get('split')
                tr['split'] = new
            with open(f, 'w', encoding='utf-8') as out:
                for tr in trs:
                    out.write(json.dumps(tr, ensure_ascii=False) + '\n')
        print('%d trajectories changed split' % n)
        return 0
    if a.cmd == 'export':
        n, sk = export([int(x) for x in a.levels.split(',')], set(a.splits.split(',')), a.fmt, a.out, a.keep_clipped, traj_dir=a.dir)
        print('%d trajectories -> %s; skipped: %s' % (n, a.out, sk))
        return 0
    if a.cmd == 'record':
        if a.retry_errors:
            ef = Path(a.out or TRAJ_DIR) / 'errors.jsonl'
            ids = [(tr['task_id'], tr.get('source') or 'registered') for tr in map(json.loads, ef.open(encoding='utf-8'))] if ef.exists() else []
            a.merge = True
        elif a.only:
            ids = [(x, 'registered') for x in a.only]
        else:
            ids = collect_ids({int(x) for x in a.levels.split(',')}, l1_pool=a.l1_pool, l4_variants=a.l4_variants,
                              l23_variants=a.l23_variants)
        print('recording %d golds with %d workers (%s form)' % (len(ids), a.workers, 'shell' if a.mode == 'bash' else 'tool'), flush=True)
        res, stats = record_all(ids, a.out, workers=a.workers, sandbox=not a.no_sandbox, merge=a.merge, mode=a.mode)
        for k, v in stats['levels'].items():
            print('%-22s %4d traj, gold passed %d, replay same %d, obs identical %s, turns median %s max %s, tokens median %s max %s, '
                  'lab time median %s s' % (k, v['trajectories'], v['gold_passed'], v['replay_same_result'], v['obs_identical_turns'],
                                            v['turns']['median'], v['turns']['max'], v['tokens_total']['median'], v['tokens_total']['max'],
                                            v['lab_time_s']['median']))
        print('errors %d, gold failed %d, replay mismatch %d; %.0f s' % (len(stats['errors']), len(stats['gold_failed']),
                                                                        len(stats['replay_mismatch']), stats['wall_s']))
        return 0
    if a.cmd == 'replay':
        from .tasks import resolve
        n = bad = 0
        for line in open(a.file, encoding='utf-8'):
            tr = json.loads(line)
            if 'turns' not in tr:
                continue
            rd = RUN_ROOT / 'replay_check' / tr['task_id'][:80]
            if tr.get('mode') == 'bash':
                res, rt = replay_shell(resolve(tr['task_id']), tr['turns'], rd)
                obs = [t['observation'] for t in rt]
            else:
                res, obs = replay(resolve(tr['task_id']), tr['turns'], rd)
            ident = sum(1 for t, o in zip(tr['turns'], obs) if t['observation'] == o)
            ok = _same(res, tr['gold'])
            n += 1
            bad += not ok
            print('%s %s gold %s/%s replay %s/%s; observations identical %d/%d' % (
                'OK ' if ok else 'BAD', tr['task_id'], tr['gold']['passed'], tr['gold']['score'], res['passed'], res.get('score'),
                ident, len(tr['turns'])))
            if a.limit and n >= a.limit:
                break
        print('%d replayed, %d differ' % (n, bad))
        return 1 if bad else 0
    if a.cmd == 'chat':
        for line in open(a.file, encoding='utf-8'):
            tr = json.loads(line)
            if a.task in (None, tr['task_id']):
                print(json.dumps(to_chat(tr, a.fmt, system=SYSTEM[tr.get('mode', 'tools')]), ensure_ascii=False, indent=1))
                return 0
        return 1


if __name__ == '__main__':
    sys.exit(main())
