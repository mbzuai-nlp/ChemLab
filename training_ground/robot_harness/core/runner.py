"""Episode runner: tasks x (executor, agent, profile) with budgets, per-step logs, episode.json, a static viewer per episode.

    robot_harness/run.sh run CONFIG.yaml [--tasks a,b] [--out DIR] [--set agent_cfg.max_turns=30 ...]
    robot_harness/run.sh episode --spec SPEC.json --task TASK --out DIR          (one episode; ``run`` calls it per process)

Config keys (configs/*.yaml): name, tasks (list | file | sample:...), purpose (eval | train), executor, executor_cfg, agent,
agent_cfg, profile, profile_cfg, world_seed (null = the task's own; L6 default 101 as l6_eval), budgets (overrides), inproc
(true: all episodes in this process with one executor - embodied backends; L6 always gets its own process), workers
(parallel episode processes when not inproc), max_obs_chars, cmd_timeout_s.

Outputs per episode (DIR/<task>/): episode.json (EPISODE_KEYS), steps.jsonl (per step: command, reply, exit, lab time, world
delta, executor calls, failure codes, frames, agent numbers), frames/ (embodied), run/ (chemlab's check.json, transcript.json,
core_log.jsonl), viewer.html; per run: DIR/summary.json + summary.md.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .paths import CHEMLAB_ROOT, MATTERIX_PY, REPO, setup_chemlab

EPISODE_KEYS = ('task', 'level', 'split', 'executor', 'agent', 'profile', 'world_seed', 'ended', 'passed', 'score', 'phi', 'reward',
                'commands', 'turns', 'invalid', 'refused', 'failure_codes', 'lab_time_s', 'sim_s', 'wall_s', 'tokens_in',
                'tokens_out', 'budgets', 'gates_failed', 'checks_failed', 'safety', 'executor_calls', 'executor_failures')
L6_DEFAULT_SEED = 101


def _abs(p):
    return p if p is None or os.path.isabs(p) else os.path.join(os.environ.get('RH_CWD', os.getcwd()), p)


def load_config(path, sets=()):
    import yaml
    path = _abs(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for s in sets:
        k, _, v = s.partition('=')
        try:
            v = yaml.safe_load(v)
        except Exception:                                   # noqa: BLE001
            pass
        d = cfg
        ks = k.split('.')
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = v
    return cfg


# ================================================================================================ one episode (in-process)
def run_episode(spec, task_id, out_dir, executor=None, split=None):
    setup_chemlab()
    from ..agents import make as make_agent
    from ..agents.prompts import system_prompt
    from ..executors import make as make_executor
    from ..profiles import make as make_profile
    from .budgets import budgets_for
    from .session import Session
    from .viewer import write_viewer
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    own_ex = executor is None
    if own_ex:
        executor = make_executor(spec.get('executor', 'oracle'), **(spec.get('executor_cfg') or {}))
    profile = make_profile(spec.get('profile', 'shell'), **(spec.get('profile_cfg') or {}))
    agent = make_agent(spec.get('agent', 'gold'), **(spec.get('agent_cfg') or {}))
    t0 = time.monotonic()
    from ..envs.text.env import is_l6, load_task, split_of
    task = load_task(task_id)
    refs = spec.get('refs_dir') or str(out_dir.parent / '_refs')
    budgets = budgets_for(task, refs, spec.get('budgets'))
    seed = spec.get('world_seed')
    if seed is None and is_l6(task_id):
        seed = L6_DEFAULT_SEED
    s = Session(task_id, out_dir, executor, budgets=budgets, world_seed=seed, max_obs_chars=spec.get('max_obs_chars', 16000),
                cmd_timeout_s=spec.get('cmd_timeout_s', 600))
    reason, err = None, None
    try:
        intro = s.start()
        if hasattr(agent, 'bind'):
            agent.bind(s)
        agent.root = str(out_dir)
        if agent.drives:
            reason = agent.run(s, profile, system_prompt(profile.system_extra()), intro)
        else:
            agent.start(system_prompt(profile.system_extra()), intro, profile.tools())
            out = None
            while True:
                reason = s.over_budget(getattr(agent, 'budget_tokens', agent.tokens_in + agent.tokens_out))
                if reason:
                    break
                call = agent.act(out)
                if 'stop' in call:
                    reason = call['stop']
                    if call.get('detail'):
                        err = call['detail']
                    break
                out = profile.handle(call, s)
                s.record({'call': call, 'tokens_in': agent.tokens_in, 'tokens_out': agent.tokens_out, **(agent.last_extra or {}),
                          'images': [f.path for f in out.images], **out.extra}, reply=out.text)
                if out.done:
                    reason = 'submit'
                    break
    except Exception as exc:                                # noqa: BLE001 - the episode is judged on what the lab is now
        reason, err = 'harness_error', traceback.format_exc()[-3000:]
    try:
        res = s.finish(reason, budgets.get('ref_lab_s'))
    except Exception:                                       # noqa: BLE001
        res = {'passed': False, 'score': None, 'finish_error': traceback.format_exc()[-3000:]}
    finally:
        if own_ex:
            try:
                executor.close()
            except Exception:                               # noqa: BLE001
                pass
    if hasattr(agent, 'transcript'):
        (out_dir / 'messages.json').write_text(json.dumps(agent.transcript(), indent=1, ensure_ascii=False, default=str))
    ep = {'task': task_id, 'level': task.get('level'), 'split': split or split_of(task_id), 'executor': spec.get('executor', 'oracle'),
          'agent': spec.get('agent', 'gold'), 'profile': spec.get('profile', 'shell'),
          'model': (spec.get('agent_cfg') or {}).get('model'), 'world_seed': seed, 'ended': reason, 'error': err,
          'commands': sum(1 for x in s.steps if x['tool'] == 'bash'), 'turns': len(s.steps),
          'refused': sum(1 for x in s.steps if x['exit'] == 3),
          'wall_s': round(time.monotonic() - t0, 2), 'tokens_in': agent.tokens_in, 'tokens_out': agent.tokens_out,
          'budget_tokens': getattr(agent, 'budget_tokens', None), 'budgets': budgets, 'run_name': spec.get('name'), **res}
    (out_dir / 'episode.json').write_text(json.dumps(ep, indent=1, ensure_ascii=False, default=str))
    try:
        write_viewer(out_dir)
    except Exception:                                       # noqa: BLE001
        (out_dir / 'viewer_error.txt').write_text(traceback.format_exc())
    agent.close()
    return ep


# ================================================================================================ a run
def _child_env():
    env = dict(os.environ)
    env.pop('CHEMLAB_INVENTORY_STATE', None)
    env['PYTHONPATH'] = REPO + os.pathsep + CHEMLAB_ROOT + os.pathsep + env.get('PYTHONPATH', '')
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.setdefault(k, '1')
    return env


def _episode_proc(spec_path, task_id, out_dir, split, log):
    cmd = [MATTERIX_PY, '-m', 'robot_harness.core.runner', 'episode', '--spec', str(spec_path), '--task', task_id,
           '--out', str(out_dir), '--split', split or '']
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / 'proc.log', 'w') as lf:
        p = subprocess.run(cmd, cwd=CHEMLAB_ROOT, env=_child_env(), stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log('episode %s exited %d (see %s/proc.log)' % (task_id, p.returncode, out_dir))
    f = Path(out_dir) / 'episode.json'
    return json.loads(f.read_text()) if f.exists() else {'task': task_id, 'ended': 'process_error', 'passed': False,
                                                         'returncode': p.returncode}


def run(cfg, out=None, log=print):
    setup_chemlab()
    from .report import write_summary
    from .tasks import select
    name = cfg.get('name') or 'run'
    out = Path(out or cfg.get('out') or (Path(REPO) / 'robot_harness' / 'acceptance' / 'results' / time.strftime('%m%d_%H%M%S') / name))
    out.mkdir(parents=True, exist_ok=True)
    spec = copy.deepcopy(cfg)
    spec.setdefault('refs_dir', str(out.parent / '_refs'))
    spec_path = out / 'spec.json'
    spec_path.write_text(json.dumps(spec, indent=1))
    tasks = select(cfg['tasks'], cfg.get('purpose', 'eval'))
    (out / 'tasks.json').write_text(json.dumps(tasks, indent=1))
    log('%s: %d tasks -> %s' % (name, len(tasks), out))
    eps = []
    inproc = bool(cfg.get('inproc'))
    if inproc:
        from ..executors import make as make_executor
        ex = make_executor(cfg.get('executor', 'oracle'), **(cfg.get('executor_cfg') or {}))
        try:
            for t in tasks:
                if t['task_id'].startswith('l6_'):
                    eps.append(_episode_proc(spec_path, t['task_id'], out / t['task_id'], t['split'], log))
                else:
                    eps.append(run_episode(spec, t['task_id'], out / t['task_id'], executor=ex, split=t['split']))
                log('  %s: %s' % (t['task_id'], _short(eps[-1])))
        finally:
            ex.close()
    else:
        with ThreadPoolExecutor(max_workers=max(1, int(cfg.get('workers', 1)))) as pool:
            futs = [(t, pool.submit(_episode_proc, spec_path, t['task_id'], out / t['task_id'], t['split'], log)) for t in tasks]
            for t, f in futs:
                eps.append(f.result())
                log('  %s: %s' % (t['task_id'], _short(eps[-1])))
    write_summary(out, eps)
    return eps


def _short(e):
    return 'passed=%s score=%s ended=%s commands=%s lab=%s wall=%s codes=%s' % (
        e.get('passed'), _r(e.get('score')), e.get('ended'), e.get('commands'), _r(e.get('lab_time_s')), _r(e.get('wall_s')),
        e.get('failure_codes'))


def _r(x):
    return round(x, 3) if isinstance(x, float) else x


def main(argv=None):
    ap = argparse.ArgumentParser(prog='robot_harness')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('run')
    a.add_argument('config')
    a.add_argument('--tasks')
    a.add_argument('--out')
    a.add_argument('--set', action='append', default=[])
    b = sub.add_parser('episode')
    b.add_argument('--spec', required=True)
    b.add_argument('--task', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--split', default='')
    args = ap.parse_args(argv)
    if args.cmd == 'run':
        cfg = load_config(args.config, args.set)
        if args.tasks:
            cfg['tasks'] = args.tasks
        run(cfg, _abs(args.out))
    else:
        spec = json.loads(Path(args.spec).read_text())
        ep = run_episode(spec, args.task, _abs(args.out), split=args.split or None)
        print(_short(ep))


if __name__ == '__main__':
    main()
