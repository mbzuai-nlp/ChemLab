"""python -m chemlab.rl tools [--mode bash|tools] [--fmt openai|anthropic|neutral]   the tool schema (JSON; default bash)
python -m chemlab.rl episode TASK_ID [--expert] [--mode bash|tools] [--shell persistent|fresh] [--world-seed N]
    one ChemLabEnv episode: the recorded expert's actions (--expert, from data/trajectories/; the env takes the trajectory's
    mode unless --mode says otherwise), else commands typed on stdin (one per line in bash mode; a command over several
    lines: start it with a line `<<<` and end it with a line `>>>`; tool mode: `write_file PATH` takes the following lines up
    to a line `EOF`); prints observations, reward and checks.
"""
import argparse
import json
import sys

from .env import ChemLabEnv
from .tools import tool_schema, to_bash_action


def _expert_actions(task_id):
    """(actions, mode) of the recorded expert trajectory."""
    from .experts import TRAJ_DIR
    for f in sorted(TRAJ_DIR.glob('L*.jsonl')):
        for line in f.open(encoding='utf-8'):
            if ('"task_id": "%s"' % task_id) in line:
                tr = json.loads(line)
                if tr.get('task_id') == task_id and 'turns' in tr:
                    return [t['action'] for t in tr['turns']], tr.get('mode', 'tools')
    raise SystemExit('no recorded expert trajectory for %s' % task_id)


def _stdin_actions(mode):
    buf, end = None, None
    for line in sys.stdin:
        line = line.rstrip('\n')
        if buf is not None:
            if line == end:
                yield '\n'.join(buf)
                buf = None
            else:
                buf.append(line)
            continue
        if mode == 'tools' and line.startswith('write_file '):
            buf, end = [line], 'EOF'
            continue
        if mode == 'bash' and line.strip() == '<<<':
            buf, end = [], '>>>'
            continue
        if line.strip():
            yield line


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.rl')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('tools')
    p.add_argument('--mode', default='bash', choices=('bash', 'tools'))
    p.add_argument('--fmt', default='openai')
    p = sub.add_parser('episode')
    p.add_argument('task')
    p.add_argument('--expert', action='store_true')
    p.add_argument('--mode', choices=('bash', 'tools'), help='default: the expert trajectory\'s mode, else bash')
    p.add_argument('--shell', default='persistent', choices=('persistent', 'fresh'))
    p.add_argument('--world-seed', type=int)
    p.add_argument('--quiet', action='store_true', help='print only the actions and the result')
    a = ap.parse_args(argv)
    if a.cmd == 'tools':
        print(json.dumps(tool_schema(a.mode, a.fmt), ensure_ascii=False, indent=1))
        return 0
    acts, tmode = _expert_actions(a.task) if a.expert else (None, None)
    mode = a.mode or tmode or 'bash'
    if acts and tmode == 'bash' and mode == 'tools':
        raise SystemExit('the expert trajectory of %s is in shell form: run it with --mode bash' % a.task)
    env = ChemLabEnv(mode=mode, shell=a.shell)
    obs = env.reset(a.task, world_seed=a.world_seed)
    print(obs)
    if acts is None:
        acts = _stdin_actions(mode)
    info, total = {}, 0.0
    for act in acts:
        if mode == 'bash' and isinstance(act, dict):
            act = to_bash_action(act)
        obs, r, done, info = env.step(act)
        total += r
        print('>>> %s' % (act if isinstance(act, str) else json.dumps(act, ensure_ascii=False))[:300])
        print(obs if not a.quiet else obs.rsplit('\n', 1)[-1])
        if done:
            break
    if not env.done:
        obs, r, done, info = env.step('submit')
        total += r
    res = info.get('result') or {}
    for c in res.get('checks') or []:
        print('%s %s  %s' % ('PASS' if c['ok'] else 'FAIL', c['check'], c['detail'][:140]))
    print('done: %s; passed %s, score %s; episode reward %.4f %s' % (info.get('done_reason'), res.get('passed'), res.get('score'), total,
                                                                    json.dumps(info.get('reward_parts'))))
    env.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
