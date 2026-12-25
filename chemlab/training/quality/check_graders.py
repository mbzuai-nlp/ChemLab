"""Try the L4 graders on real tasks: the recorded solution must give q = 1 and pass, an empty episode q = 0.

For every L4 task named with --ids or --only one lab is run in this process's workers (no graphics card, the task's own world):
  gold  : the task's recorded solution, one shell turn per command, then submit -> q, passed, score, lab time
  empty : submit at once -> q
One row a task goes into --out; the command ends with 0 when every task is as it should be.

    $LAB_PY quality/check_graders.py --ids $WORK/data/val.ids.json --out $WORK/graders.json [--workers 3]
    $LAB_PY quality/check_graders.py --only l4_...,l4_... --out graders.json [--merge]

--merge keeps the rows of tasks not run this time.  Keep --workers small: a slow command under load can run into --timeout.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)


def _paths():
    for p in (HERE, TRAINING):
        if p not in sys.path:
            sys.path.insert(0, p)
    import lab_path
    lab_path.use()


def task_list(ids_files):
    ids = []
    for f in filter(None, ids_files.split(',')):
        ids += [t for t in json.load(open(f)) if t.startswith('l4_') and t not in ids]
    return ids


def _clean(v):
    if isinstance(v, float):
        return round(v, 6) if math.isfinite(v) else str(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (int, str, bool, type(None))):
        return v
    return repr(v)[:200]


def _episode(tid, cmds, root, timeout_s):
    """Run cmds (+ submit) on a fresh env; returns (grade, result, lab_s, ref_lab_s, err)."""
    import quality
    from chemlab.rl.env import ChemLabEnv
    env = ChemLabEnv(reply_style='compact', cmd_timeout_s=timeout_s, run_root=root, max_turns=5000, ref_lab_times='registry')
    try:
        env.reset(tid)
        done, info = False, {}
        for c in cmds:
            _, _, done, info = env.step({'name': 'bash', 'arguments': {'command': c}})
            if done:
                break
        if not done:
            _, _, done, info = env.step({'name': 'submit', 'arguments': {}})
        res = info.get('result') or {}
        g = quality.grade(env.ep.task, env.ep.lab)
        return g, res, env.ep.lab_time(), env.ref_lab_s(tid), None
    finally:
        try:
            env.close()
        except Exception:                                                     # noqa: BLE001
            pass


def run_one(args):
    tid, timeout_s = args
    _paths()
    import qlib
    from chemlab.rl.experts import split_gold
    from chemlab.rl.tasks import resolve
    root = tempfile.mkdtemp(prefix='qchk_')
    row = {'task': tid, 'family': tid.rsplit('_s', 1)[0]}
    t0 = time.time()
    try:
        cmds = split_gold(resolve(tid)['gold'])
        for name, seq in (('gold', cmds), ('empty', [])):
            try:
                g, res, lab_s, ref_s, _ = _episode(tid, seq, os.path.join(root, name), timeout_s)
                veto = bool(res.get('safety_events'))
                q = None if g is None else g['q']
                row[name + '_q'] = q
                row[name + '_passed'] = bool(res.get('passed'))
                row[name + '_final'] = None if q is None else round(qlib.final(q, res.get('passed'), veto), 6)
                row[name + '_err'] = None
                row[name + '_parts'] = None if g is None else _clean(g['parts'])
                if name == 'gold':
                    row['kind'] = None if g is None else g['kind']
                    row['gold_score'] = res.get('score')
                    row['gold_veto'] = veto
                    fails = [x['check'] for x in res.get('checks') or [] if not x['ok']]
                    row['gold_failed'] = fails or None
                    row['gold_lab_s'] = round(lab_s, 1)
                    row['ref_lab_s'] = ref_s
                    row['gold_turns'] = len(seq)
                elif q == 0:
                    row['empty_parts'] = None                     # parts only when the empty q is not 0
            except Exception as exc:                                          # noqa: BLE001
                row[name + '_err'] = '%s: %s' % (type(exc).__name__, str(exc)[:300])
    except Exception as exc:                                                  # noqa: BLE001
        row['gold_err'] = '%s: %s' % (type(exc).__name__, str(exc)[:300])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    row['wall_s'] = round(time.time() - t0, 1)
    keys = ['task', 'family', 'kind', 'gold_q', 'gold_passed', 'gold_score', 'gold_final', 'gold_veto', 'gold_parts', 'gold_err',
            'gold_failed', 'empty_q', 'empty_passed', 'empty_final', 'empty_err', 'empty_parts', 'gold_lab_s', 'ref_lab_s', 'gold_turns',
            'wall_s']
    return {k: row.get(k) for k in keys}


def ok(r):
    return r.get('gold_q') == 1.0 and r.get('gold_passed') is True and r.get('empty_q') == 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--ids', default='', help='json lists of task ids, comma-separated (val.ids.json, train.ids.json of prepare.sh)')
    ap.add_argument('--only', default='', help='comma-separated task ids')
    ap.add_argument('--merge', action='store_true', help='keep the rows of the existing file for tasks not run now')
    ap.add_argument('--timeout', type=float, default=120.0, help='per-command time limit (s), as in training')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    todo = [t for t in a.only.split(',') if t] or task_list(a.ids)
    if not todo:
        ap.error('no tasks: give --ids or --only')
    old = json.load(open(a.out)) if (a.merge and os.path.exists(a.out)) else []
    rows = {}
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_one, [(t, a.timeout) for t in todo]):
            rows[r['task']] = r
            print('%-50s gold q=%s pass=%s lab=%s ref=%s | empty q=%s %s%s' % (
                r['task'][:50], r['gold_q'], r['gold_passed'], r['gold_lab_s'], r['ref_lab_s'], r['empty_q'],
                'OK' if ok(r) else 'FAIL', ' err=' + str(r['gold_err'] or r['empty_err']) if (r['gold_err'] or r['empty_err']) else ''),
                flush=True)
    out = [x for x in old if x['task'] not in rows] + [rows[t] for t in todo if t in rows]
    out.sort(key=lambda x: x['task'])
    tmp = a.out + '.tmp'
    json.dump(out, open(tmp, 'w'), indent=1)
    os.replace(tmp, a.out)
    n = len(out)
    print('rows %d: gold passed %d, gold q=1 %d, empty q=0 %d, all ok %d' % (
        n, sum(x.get('gold_passed') is True for x in out), sum(x.get('gold_q') == 1.0 for x in out),
        sum(x.get('empty_q') == 0.0 for x in out), sum(ok(x) for x in out)))
    return 0 if all(ok(x) for x in out) else 1


if __name__ == '__main__':
    _paths()
    sys.exit(main())
