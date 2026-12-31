"""Level 2 (single-instrument SOPs): randomized variants of the 143 level-2 class acceptance tasks, for training.

The generators live in labtasks/gen/g_<class>.py (one per source task; see labtasks/gen/__init__.py for the format, the tags and the
score).  A variant is ``make(source_id, seed)``: id ``l2g_<source>_s<seed>``, ``variant`` = the drawn parameters, tags
``instruments`` / ``class`` / ``manufacturer`` / ``models`` for the splits.  ``variants(n, seed)`` draws a training set round robin
over the generators (a fresh seed per task).  TASKS (the CLI listing) holds one fixed variant per generator (seed 1).

    python -m chemlab.labtasks.l2_gen list                      # generators: source, class, instruments, what varies
    python -m chemlab.labtasks.l2_gen show SOURCE SEED          # instruction, parameters, gold
    python -m chemlab.labtasks.l2_gen run SOURCE SEED --gold|--noact|--source|--solution FILE [--no-sandbox] [--out DIR]
    python -m chemlab.labtasks.l2_gen validate --n 300 [--seed S] [--no-sandbox] [--workers W] [--out FILE]
    python -m chemlab.labtasks.l2_gen coverage                  # every level-2 source task: generator or the reason it has none
"""
import sys

from ..hosts import say_skipped
from . import gen as G

LEVEL = 2


def make(src, seed, task_id=None):
    t = G.make(src, seed, task_id)
    if t['level'] != LEVEL:
        raise KeyError('%s is a level-%d source task' % (src, t['level']))
    return t


def variants(n, seed=0, sources=None):
    return G.variants(n, seed, LEVEL, sources)


def _fixed():
    try:
        return [make(s, 1) for s in G.generators(LEVEL)]
    except Exception as exc:                                                    # noqa: BLE001 - never break the world-task listing
        say_skipped('labtasks.l%d_gen: generators not loaded (%s: %s)' % (LEVEL, type(exc).__name__, exc))
        return []


TASKS = _fixed()


def main(argv=None, level=LEVEL):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog='python -m chemlab.labtasks.l%d_gen' % level)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    sub.add_parser('coverage')
    p = sub.add_parser('show')
    p.add_argument('source')
    p.add_argument('seed', type=int)
    p = sub.add_parser('run')
    p.add_argument('source')
    p.add_argument('seed', type=int)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--gold', action='store_true')
    g.add_argument('--noact', action='store_true')
    g.add_argument('--source-gold', dest='source_gold', action='store_true')
    g.add_argument('--solution')
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--out')
    p = sub.add_parser('validate')
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-sandbox', action='store_true')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out')
    a = ap.parse_args(argv)
    G.load()
    if a.cmd == 'list':
        for s in G.generators(level):
            cls, t = G.sources()[s]
            print('%-34s %-18s %-40s %s' % (s, cls, ','.join(t['instruments'])[:40], G.REG[s]['axes']))
        print('%d generators' % len(G.generators(level)))
        return 0
    if a.cmd == 'coverage':
        cov = G.coverage(level)
        for s, why in cov.items():
            print('%-34s %s' % (s, why))
        print('%d / %d source tasks have a generator' % (sum(1 for v in cov.values() if v == 'generator'), len(cov)))
        return 0
    if a.cmd == 'show':
        t = G.make(a.source, a.seed)
        print('%s (level %d, %s; %s)\n\n%s\n\nvariant: %s\n\ngold:\n%s' % (t['id'], t['level'], t['class'], ', '.join(t['manufacturer']), t['instruction'],
                                                                          json.dumps(t['variant'], default=str), t['gold']))
        return 0
    if a.cmd == 'run':
        t = G.make(a.source, a.seed)
        mode = 'gold' if a.gold else 'noact' if a.noact else 'source' if a.source_gold else None
        if mode:
            r = G.run(t, mode, sandbox=not a.no_sandbox, out=a.out)
        else:
            from .gen import run as _run
            t = dict(t, gold=Path(a.solution).read_text())
            r = _run(t, 'gold', sandbox=not a.no_sandbox, out=a.out)
        print(json.dumps(r, indent=1, default=str))
        return 0 if r.get('passed') else 1
    out = a.out or str(Path(G.HERE).parents[2] / 'build' / 'labtasks' / ('l%dg_validate%s.json' % (level, '' if not a.no_sandbox else '_nosandbox')))
    summary, rows = G.validate(level, a.n, a.seed, sandbox=not a.no_sandbox, workers=a.workers, out=out)
    print(json.dumps(summary, indent=1))
    return 0 if summary['total']['good'] == summary['total']['n'] else 1


if __name__ == '__main__':
    sys.exit(main())
