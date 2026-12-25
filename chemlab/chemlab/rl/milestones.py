"""Check a world task's milestones and method gates on its gold: the gold stopped after 0 / 25 / 50 / 75 / 100 % of its shell
turns (a curriculum start at that fraction, then submit), and NoAct.

    python -m chemlab.rl.milestones l4_acid_base_extraction_1 [more ids] [--fracs 0,0.25,0.5,0.75,1] [--workers 8] [--json]
                                    [--keep-heldout]     (seeds >= 100 of a test-only template: keep its held-out instruments)

Per task and fraction: phi (the milestones' progress at the end), which milestones are reached, the score, pass, the failed
gates and the staged reward measured from the task's start (start_frac=0 semantics: the expert's steps count as the agent's).
What a template's milestones should show (the contract every task is checked against):
  * the full gold: phi 1.0, every milestone reached, passed, no failed gate;
  * NoAct (fraction 0): phi 0 (or its task-world value, which the reward subtracts), reward 0;
  * phi does not fall as the fraction grows, and rises somewhere before the end (L5: before 75 %);
  * no gate is due and failed before the end: a gate whose step the stopped gold has not reached yet must not count
    (gate=True is due once score was gained; tie it to the milestone by which the step must have happened with
    gate='<milestone name>' when that comes earlier or later than the first score).
"""
import argparse
import json
import sys
import time


def _one(args):
    tid, frac, keep_heldout = args
    from .env import ChemLabEnv
    from .reward import RewardConfig, compute
    from .tasks import resolve
    env = ChemLabEnv(ref_lab_times='registry')
    t0 = time.monotonic()
    try:
        env.reset(resolve(tid, drop_heldout=not keep_heldout))
        if frac:                                    # the expert's first turns as the agent's own (not a curriculum start)
            env._run_prefix(env.ep.task, frac)
        _, _, _, info = env.step('submit')
        res = info['result']
        r, parts = compute(res, RewardConfig(), env.ref_lab_s(tid), res.get('level'))
        return {'task': tid, 'frac': frac, 'phi': res.get('progress'), 'phi_start': res.get('progress_start'),
                'milestones': [(m['name'], m['met'] and m['open'], m['v']) for m in res.get('milestones') or []],
                'milestones_error': res.get('milestones_error'), 'score': res.get('score'), 'passed': res.get('passed'),
                'gates_failed': [c['check'] for c in res.get('checks') or [] if c.get('gate') and not c.get('ok')],
                'gates_due_failed': parts.get('gates_failed', 0),
                'gates': sum(1 for c in res.get('checks') or [] if c.get('gate')), 'reward': round(r, 4),
                'gate_names_unknown': sorted({c['gate'] for c in res.get('checks') or [] if isinstance(c.get('gate'), str)}
                                             - {m['name'] for m in res.get('milestones') or []}),
                'failed': [c['check'] for c in res.get('checks') or [] if not c.get('ok')][:4],
                'events': [e.get('rule', e['kind']) for e in res.get('safety_events') or []][:3], 'wall_s': round(time.monotonic() - t0, 1)}
    except Exception as exc:                                                # noqa: BLE001
        return {'task': tid, 'frac': frac, 'error': '%s: %s' % (type(exc).__name__, exc)}
    finally:
        env.close()


def check(ids, fracs=(0.0, 0.25, 0.5, 0.75, 1.0), workers=8, keep_heldout=False):
    import concurrent.futures as cf
    import multiprocessing as mp
    jobs = [(t, f, keep_heldout) for t in ids for f in fracs]
    with cf.ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=mp.get_context('forkserver')) as ex:
        rows = list(ex.map(_one, jobs))
    out = {}
    for r in rows:
        out.setdefault(r['task'], []).append(r)
    return out


def verdict(rows):
    """Problems with a task's milestone curve (empty list = fine)."""
    probs = []
    rows = sorted(rows, key=lambda r: r['frac'])
    if any('error' in r for r in rows):
        return ['error: %s' % next(r['error'] for r in rows if 'error' in r)]
    if any(r.get('milestones_error') for r in rows):
        return ['milestones crashed: %s' % next(r['milestones_error'] for r in rows if r.get('milestones_error'))]
    if rows[0]['phi'] is None:
        return ['no milestones']
    full = rows[-1]
    if full['frac'] >= 1.0:
        if full['phi'] < 0.999:
            probs.append('gold phi %.3f < 1 (not reached: %s)' % (full['phi'], ', '.join(n for n, ok, _ in full['milestones'] if not ok)))
        if not full['passed']:
            probs.append('gold does not pass: %s' % '; '.join(full['failed']))
        if full['gates_failed']:
            probs.append('gold fails gates: %s' % '; '.join(full['gates_failed']))
    unknown = sorted({g for r in rows for g in r.get('gate_names_unknown') or []})
    if unknown:
        probs.append('gate names no milestone: %s' % ', '.join(unknown))
    early = ['%.0f%%' % (100 * r['frac']) for r in rows if r['frac'] < 1.0 and r.get('gates_due_failed')]
    if early:
        probs.append('a gate counts before its step (the gold stopped early is taken for a wrong method) at %s' % ', '.join(early))
    if rows[0]['frac'] == 0.0 and rows[0]['reward'] > 1e-9:
        probs.append('NoAct reward %.3f > 0' % rows[0]['reward'])
    phis = [r['phi'] for r in rows]
    if any(b < a - 1e-6 for a, b in zip(phis, phis[1:])):
        probs.append('phi falls: %s' % ' '.join('%.2f' % p for p in phis))
    mid = [r['phi'] for r in rows if 0 < r['frac'] < 1]
    if mid and max(mid) <= (rows[0]['phi'] or 0) + 1e-6:
        probs.append('phi flat until the end: %s' % ' '.join('%.2f' % p for p in phis))
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.rl.milestones', description=__doc__.split('\n\n')[0])
    ap.add_argument('ids', nargs='+')
    ap.add_argument('--fracs', default='0,0.25,0.5,0.75,1')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--keep-heldout', action='store_true', help='keep held-out instruments in the lab (seeds of test-only templates)')
    a = ap.parse_args(argv)
    out = check(a.ids, tuple(float(x) for x in a.fracs.split(',')), a.workers, a.keep_heldout)
    if a.json:
        print(json.dumps({t: {'rows': rows, 'problems': verdict(rows)} for t, rows in out.items()}, ensure_ascii=False, indent=1))
        return 0
    bad = 0
    for t, rows in out.items():
        rows = sorted(rows, key=lambda r: r['frac'])
        probs = verdict(rows)
        bad += bool(probs)
        print('== %s  %s' % (t, 'OK' if not probs else 'PROBLEMS: ' + ' | '.join(probs)))
        for r in rows:
            if 'error' in r:
                print('  %4.0f%%  error %s' % (100 * r['frac'], r['error']))
                continue
            print('  %4.0f%%  phi %s  score %s  passed %s  R %.3f  gates failed %d/%d (due %d)  reached: %s%s' % (
                100 * r['frac'], r['phi'], r['score'], r['passed'], r['reward'], len(r['gates_failed']), r['gates'], r['gates_due_failed'],
                ' '.join(n for n, ok, _ in r['milestones'] if ok) or '-', ('  events: %s' % r['events']) if r['events'] else ''))
    print('%d of %d tasks with problems' % (bad, len(out)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
