import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import all_tasks, find
from .common import LEVELS
from ..compile.tasks.common import CHEMLAB_ROOT, run_task
from .. import additions
from ..hosts import data_problem


def _list_labs():
    """list --level 6 with no lab switched on: every whole laboratory lists its own tasks, each in a program of its own (a lab's tasks
    are only there while its stock is switched on)."""
    import subprocess
    from . import level6 as L6
    for n in sorted(L6.LABS):
        env = dict(os.environ, CHEMLAB_INVENTORY=str(L6.inventory_of(n)))
        r = subprocess.run([sys.executable, '-m', 'chemlab.labtasks', 'list', '--level', '6'], cwd=str(CHEMLAB_ROOT), env=env,
                           stdout=subprocess.PIPE, text=True)
        sys.stdout.write(r.stdout)
        sys.stdout.flush()
    return 0


REST = ('contract: ', 'runtime message: ', 'fix: ', 'instrument changed: ', 'side effects: ', 'see: ', 'request: ', 'note: ')   # what follows the error itself in a refusal of the lab


def _ended_early(res, out, timeout):
    """A script that broke off: its exit code, its last error line and where everything it printed stands.  '': it ran to its end."""
    if not res.get('exit_code'):
        return ''
    printed = Path(out) / 'transcript.json'
    err = json.loads(printed.read_text(encoding='utf-8'))['shell'][-1]['stderr'].splitlines()
    err = [x.strip() for x in err if x.strip() and not x.startswith(REST)]
    how = 'was stopped after %d s (--timeout)' % timeout if res['timed_out'] else 'ended with exit code %s' % res['exit_code']
    return 'the script %s%s\neverything it printed: %s' % (how, '; its last error line: %s' % err[-1][:300] if err else '', printed)


def _setup_error(exc):
    """One line for a task that cannot set up its lab: what is wrong, and where the task's own file says it."""
    at = [f for f in traceback.extract_tb(exc.__traceback__) if additions.TASK_FILE.match(Path(f.filename).stem)]
    return 'the task cannot set up its lab: %s%s' % (exc, ' (%s, line %d)' % (Path(at[-1].filename).name, at[-1].lineno) if at else '')


def main(argv=None):
    a0 = sys.argv[1:] if argv is None else list(argv)
    if a0[:1] == ['session']:                      # interactive sessions: python -m chemlab.labtasks session start|cmd|check|stop
        from .session import main as session_main
        return session_main(a0[1:])
    ap = argparse.ArgumentParser(prog='python -m chemlab.labtasks', epilog='Each has its own --help, for example: python -m chemlab.labtasks session --help')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list', help='the fixed tasks, one a line')
    p.add_argument('--level', type=int)
    p = sub.add_parser('show', help='the text of a task')
    p.add_argument('task')
    p = sub.add_parser('run', help='run a script in the lab of a task and check it: --solution FILE, --gold (the reference solution) or --noact')
    p.add_argument('task')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--gold', action='store_true')
    g.add_argument('--noact', action='store_true')
    g.add_argument('--solution')
    p.add_argument('--out')
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--timeout', type=int, default=3600)
    sub.add_parser('session', help='keep a lab open and work in it by hand or with your own agent: start, cmd, status, check, stop')
    a = ap.parse_args(argv)
    if additions.problem():
        print('error: %s' % additions.problem(), file=sys.stderr)
        return 2
    if a.cmd == 'run' and data_problem():
        print('error: %s' % data_problem(), file=sys.stderr)
        return 2
    if a.cmd in ('run', 'show'):                    # level 6: the task's lab inventory switched on before the world is imported
        from . import level6 as L6
        try:
            L6.ensure_switch(a.task, log=lambda m: print(m, file=sys.stderr))
        except L6.SwitchError as exc:
            print('error: %s' % exc, file=sys.stderr)
            return 2
    if a.cmd == 'list':
        try:
            if a.level == 6 and not os.environ.get('CHEMLAB_INVENTORY'):
                return _list_labs()
            for t in all_tasks(only='l6_' if a.level == 6 else ''):
                if a.level and t['level'] != a.level:
                    continue
                print('%-28s L%d  %-70s %s' % (t['id'], t['level'], t['kind'][:70], ', '.join(t['instruments'])))
            sys.stdout.flush()
        except BrokenPipeError:                      # `... list | head`
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    try:
        t = find(a.task)
    except KeyError as exc:
        from ..rl.tasks import KeptForTests, resolve  # a training task: an item of the L1 pool, or a new variant l<N>_<template>_s<seed>
        try:
            t = resolve(a.task)
        except KeptForTests as exc2:
            print('error: %s' % exc2, file=sys.stderr)
            return 2
        except KeyError:
            why = data_problem() or ('no such task: %s\nfix: python -m chemlab.labtasks list shows the fixed tasks; a variant is l<N>_<template>_s<seed>'
                                     '; a task of your own: %s' % (a.task, 'python -m chemlab.additions shows what stands in your folder' if additions.folders()
                                                                   else 'is %s set in this terminal?' % additions.ENV))
            print('error: %s' % (why if exc.args[0] == a.task else exc.args[0]), file=sys.stderr)
            return 2
    if a.cmd == 'show':
        print('%s (level %d: %s)\n\n%s\n\ninstruments: %s' % (t['id'], t['level'], LEVELS[t['level']], t['instruction'], ', '.join(t['instruments'])))
        return 0
    sol = t['gold'] if a.gold else '' if a.noact else Path(a.solution).read_text()
    out = Path(a.out) if a.out else CHEMLAB_ROOT / 'build' / 'labtasks' / t['id'] / time.strftime('%Y%m%d-%H%M%S')
    from ..world.world import WorldError
    try:
        res = run_task(t, out, solution=sol, timeout=a.timeout, sandbox=not a.no_sandbox)
    except WorldError as exc:
        print('error: %s' % _setup_error(exc), file=sys.stderr)
        return 2
    for x in res['checks']:
        print('%s %s  %s' % ('PASS' if x['ok'] else 'FAIL', x['check'], x['detail'][:160]))
    early = _ended_early(res, out, a.timeout)
    if early and not res['passed']:
        print(early)
    if 'score' in res:
        print('score (reward): %s' % res['score'])
    print('passed: %s; requests %d (%d refused); %.0f s lab time; %.1f s wall; results in %s' % (
        res['passed'], res['requests'], res['refused'], res['sim_time_s'], res['wall_s'], out))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
