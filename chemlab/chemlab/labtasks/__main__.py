import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import all_tasks, find
from .common import LEVELS
from ..compile.tasks.common import CHEMLAB_ROOT, run_task


def main(argv=None):
    a0 = sys.argv[1:] if argv is None else list(argv)
    if a0[:1] == ['session']:                      # interactive sessions: python -m chemlab.labtasks session start|cmd|check|stop
        from .session import main as session_main
        return session_main(a0[1:])
    ap = argparse.ArgumentParser(prog='python -m chemlab.labtasks')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--level', type=int)
    p = sub.add_parser('show')
    p.add_argument('task')
    p = sub.add_parser('run')
    p.add_argument('task')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--gold', action='store_true')
    g.add_argument('--noact', action='store_true')
    g.add_argument('--solution')
    p.add_argument('--out')
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--timeout', type=int, default=3600)
    a = ap.parse_args(argv)
    if a.cmd in ('run', 'show'):                    # level 6: the task's lab inventory switched on before the world is imported
        from . import level6 as L6
        try:
            L6.ensure_switch(a.task, log=lambda m: print(m, file=sys.stderr))
        except L6.SwitchError as exc:
            print('error: %s' % exc, file=sys.stderr)
            return 2
    if a.cmd == 'list':
        try:
            for t in all_tasks():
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
        from ..rl.tasks import resolve               # a training task: an item of the L1 pool, or a new variant l<N>_<template>_s<seed>
        try:
            t = resolve(a.task)
        except KeyError:
            why = 'no such task: %s\nfix: python -m chemlab.labtasks list shows the fixed tasks; a variant is l<N>_<template>_s<seed>' % a.task
            print('error: %s' % (why if exc.args[0] == a.task else exc.args[0]), file=sys.stderr)
            return 2
    if a.cmd == 'show':
        print('%s (level %d: %s)\n\n%s\n\ninstruments: %s' % (t['id'], t['level'], LEVELS[t['level']], t['instruction'], ', '.join(t['instruments'])))
        return 0
    sol = t['gold'] if a.gold else '' if a.noact else Path(a.solution).read_text()
    out = Path(a.out) if a.out else CHEMLAB_ROOT / 'build' / 'labtasks' / t['id'] / time.strftime('%Y%m%d-%H%M%S')
    res = run_task(t, out, solution=sol, timeout=a.timeout, sandbox=not a.no_sandbox)
    for x in res['checks']:
        print('%s %s  %s' % ('PASS' if x['ok'] else 'FAIL', x['check'], x['detail'][:160]))
    if 'score' in res:
        print('score (reward): %s' % res['score'])
    print('passed: %s; requests %d (%d refused); %.0f s lab time; %.1f s wall; results in %s' % (
        res['passed'], res['requests'], res['refused'], res['sim_time_s'], res['wall_s'], out))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
