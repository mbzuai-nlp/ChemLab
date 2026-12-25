"""Sweeps of the  checks (world/executor.py, world/snapshot.py) over the L4/L5 world golds.

    python tests_world/executor_sweeps.py golds --executor cli  --out D/base  [--workers 16] [--ids FILE]
            every gold through `python -m chemlab.labtasks run ID --gold --out D/base/ID` (today's path, no executor)
    python tests_world/executor_sweeps.py golds --executor none --out D/none        the same run_task, executor None
    python tests_world/executor_sweeps.py golds --executor mock --out D/mock        an always-ok MockExecutor
    python tests_world/executor_sweeps.py compare D/base D/mock                     check result and score per task
    python tests_world/executor_sweeps.py resume --out D/resume [--workers 16] [--ids ...] [--fracs 0.25,0.5,0.75]
            snapshot after k shell turns (rl/experts.split_gold), restore into a fresh episode of the task, run the rest: the
            check result and score must equal the uninterrupted gold
    python tests_world/executor_sweeps.py gold TASK OUT [--executor none|mock|mock-rate:P:SEED[:IP]]   one gold
            (IP, round E2: the failure rate of the instrument hook's 'before' calls, gesture_missed)

The ids default to every L4/L5 world task whose id starts l4_ / l5_ (391 on 2026-10-29).  At most 16 workers.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
PY = sys.executable
SAME_KEYS = ('passed', 'checks', 'score', 'progress', 'milestones')
MAX_WORKERS = 16


def world_ids():
    from chemlab.labtasks import all_tasks
    return [t['id'] for t in all_tasks() if t['level'] in (4, 5) and t['id'][:3] in ('l4_', 'l5_')]


# ------------------------------------------------------------------------------------------------ one gold
def gold(tid, out, mode='mock'):
    """One gold through compile.tasks.common.run_task (the path of `python -m chemlab.labtasks run ID --gold`), with a physical
    executor put on the task lab's world right after make_lab.  Writes OUT/check.json and OUT/physical.json."""
    from chemlab.labtasks import find
    from chemlab.compile.tasks import common
    from chemlab.world.executor import MockExecutor
    out = Path(out)
    labs = []
    orig = common.make_lab

    def make_lab(task, run_dir, sandbox=True):
        lab = orig(task, run_dir, sandbox)
        if mode != 'none' and lab.backend.world is not None:
            if mode.startswith('mock-rate:'):
                parts = mode.split(':')                 # mock-rate:P:SEED[:IP] - IP: failure rate of the instrument hook
                p, seed = parts[1], parts[2]
                ip = float(parts[3]) if len(parts) > 3 else 0.0
                lab.backend.world.executor = MockExecutor(rate=float(p), seed=int(seed), instrument_rate=ip, instrument_seed=int(seed))
            else:
                lab.backend.world.executor = MockExecutor()
        labs.append(lab)
        return lab
    common.make_lab = make_lab
    try:
        t = find(tid)
        res = common.run_task(t, out, solution=t['gold'], timeout=3600, sandbox=True)
    finally:
        common.make_lab = orig
    w = labs[0].backend.world if labs else None
    log = list(getattr(w.robot, 'physical_log', []) if w is not None else [])
    phys = {'task': tid, 'mode': mode, 'calls': len(log), 'verbs': dict(Counter(r['verb'] for r in log)),
            'instrument_ops': dict(Counter('%s %s' % (r.get('instrument'), (r['plan'] or {}).get('capability')) for r in log
                                           if r['verb'] == 'instrument' and r.get('phase') == 'before')),
            'failed': [{'n': r['n'], 'verb': r['verb'], 'code': r['outcome']['code'], 'applied': r['applied']} for r in log
                       if not r['outcome']['ok']],
            'plan_keys': {v: sorted(set().union(*[set(r['plan']) for r in log if r['verb'] == v])) for v in {r['verb'] for r in log}}}
    entries = labs[0].core.log.entries if labs else []
    phys['exits'] = dict(Counter(str(e.get('exit')) for e in entries))
    phys['unexpected'] = [{'argv': e.get('argv'), 'outcome': e.get('outcome'), 'internal': str(e.get('internal'))[:1500]}
                          for e in entries if e.get('exit') not in (0, 2, 3)]
    (out / 'physical.json').write_text(json.dumps(phys, indent=1, default=str))
    return res, phys


def golds(ids, out, mode, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    procs, queue, done = [], list(ids), []
    t0 = time.monotonic()
    while queue or procs:
        while queue and len(procs) < min(workers, MAX_WORKERS):
            tid = queue.pop(0)
            if mode == 'cli':
                argv = [PY, '-m', 'chemlab.labtasks', 'run', tid, '--gold', '--out', str(out / tid)]
            else:
                argv = [PY, str(Path(__file__).resolve()), 'gold', tid, str(out / tid), '--executor', mode]
            log = open(out / ('%s.log' % tid), 'w')
            procs.append((tid, subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(0.5)
        for p in list(procs):
            if p[1].poll() is not None:
                p[2].close()
                procs.remove(p)
                done.append((p[0], p[1].returncode))
    (out / '_done.json').write_text(json.dumps({'mode': mode, 'tasks': len(done), 'wall_s': round(time.monotonic() - t0, 1),
                                                'exit': dict(done)}, indent=1))
    return done


def _canon_text(text):
    """A check detail with the dicts and sets it prints in a fixed order: their order follows str hashing, which changes from
    one process to the next (PYTHONHASHSEED), so two runs of the same gold may print {'a': 1, 'b': 2} or {'b': 2, 'a': 1}."""
    import ast
    import re

    def one(m):
        try:
            v = ast.literal_eval(m.group(0))
        except Exception:                                                   # noqa: BLE001 - not a literal (or cut at 300 chars)
            return m.group(0)
        if isinstance(v, dict):
            return repr(dict(sorted(v.items(), key=lambda kv: repr(kv[0]))))
        if isinstance(v, set):
            return repr(sorted(v, key=repr))
        return m.group(0)
    return re.sub(r'\{[^{}]*\}', one, str(text))


def canon(res):
    """The check result with order-free details (see _canon_text)."""
    out = {k: res.get(k) for k in SAME_KEYS}
    out['checks'] = [dict(x, detail=_canon_text(x.get('detail', ''))) for x in res.get('checks') or []]
    return out


def compare(a, b, ids=None):
    a, b = Path(a), Path(b)
    ids = ids or sorted(p.parent.name for p in a.glob('*/check.json'))
    rows = []
    for tid in ids:
        pa, pb = a / tid / 'check.json', b / tid / 'check.json'
        if not pa.exists() or not pb.exists():
            rows.append({'task': tid, 'same': False, 'why': 'missing %s' % ('A' if not pa.exists() else 'B')})
            continue
        ra, rb = json.loads(pa.read_text()), json.loads(pb.read_text())
        diff = [k for k in SAME_KEYS if ra.get(k) != rb.get(k)]
        ca, cb = canon(ra), canon(rb)
        cdiff = [k for k in SAME_KEYS if ca.get(k) != cb.get(k)]
        rows.append({'task': tid, 'same': not cdiff, 'strict_same': not diff, 'diff': cdiff, 'strict_diff': diff, 'passed': (ra.get('passed'), rb.get('passed')),
                     'score': (ra.get('score'), rb.get('score')), 'sim_time_s': (ra.get('sim_time_s'), rb.get('sim_time_s')),
                     'requests': (ra.get('requests'), rb.get('requests'))})
    return rows


# ------------------------------------------------------------------------------------------------ snapshot / resume
def _episode(task, run_dir, limit, timeout):
    from chemlab.rl.env import budget_for
    from chemlab.rl.episode import Episode
    return Episode(task, run_dir, sandbox=True, mode='bash', shell='persistent', max_obs_chars=limit, budget_s=budget_for(task),
                   cmd_timeout_s=timeout)


def _play(ep, cmds, submit):
    """Type the commands (as rl/experts.record_shell does: an `exit` in a turn ends the script); returns the observations."""
    obs, queue, ended = [], list(cmds) + ([None] if submit else []), False
    while queue:
        c = queue.pop(0)
        r = ep.act({'tool': 'bash', 'command': c} if c is not None else {'tool': 'submit'})
        obs.append(r['observation'])
        if c is not None and '[the shell ended' in (r.get('stderr') or ''):
            ended = True
            queue = [None] if submit else []
    return obs, ended


def resume_compare(task, ks, root, limit=None, timeout=3600):
    """The gold uninterrupted (rl/experts.record_shell), then for each k: the first k shell turns in one episode, a snapshot,
    a fresh episode of the task restored from it, the remaining turns and submit.  Check result and score must be equal."""
    from chemlab.rl import experts as X
    from chemlab.rl.episode import DEFAULT_MAX_OBS_CHARS
    from chemlab.world import snapshot as SNAP
    limit = DEFAULT_MAX_OBS_CHARS if limit is None else limit
    root = Path(root)
    cmds = X.split_gold(task['gold'])
    t0 = time.monotonic()
    _, turns, ref, _ = X.record_shell(task, root / 'full', timeout=timeout, limit=limit)
    ref_obs = [t['observation'] for t in turns]
    out = {'task': task['id'], 'turns': len(cmds), 'ref': {k: ref.get(k) for k in ('passed', 'score', 'progress', 'lab_time_s')},
           'ref_wall_s': round(time.monotonic() - t0, 1), 'rows': []}
    for k in ks:
        row = {'k': k}
        try:
            a = _episode(task, root / ('k%d_before' % k), limit, timeout)
            a.start()
            pre, ended = _play(a, cmds[:k], submit=False)
            t1 = time.monotonic()
            snap = SNAP.episode_snapshot(a)
            row['snapshot_s'] = round(time.monotonic() - t1, 3)
            row['snapshot'] = SNAP.describe(snap['lab'])
            a.close()
            b = _episode(task, root / ('k%d_after' % k), limit, timeout)
            b.start()
            t1 = time.monotonic()
            SNAP.episode_restore(b, snap)
            row['restore_s'] = round(time.monotonic() - t1, 3)
            post, _ = _play(b, [] if ended else cmds[k:], submit=True)
            res = b.judge(final=True)
            b.close()
            same = {key: canon(ref).get(key) == canon(res).get(key) for key in SAME_KEYS}
            row.update({'ok': all(same.values()), 'same': same, 'strict_same': all(ref.get(k) == res.get(k) for k in SAME_KEYS), 'score': res.get('score'), 'passed': res.get('passed'),
                        'lab_time_s': (ref.get('lab_time_s'), res.get('lab_time_s')), 'invalid': (ref.get('invalid'), res.get('invalid')),
                        'prefix_obs_same': sum(1 for x, y in zip(ref_obs[:k], pre) if x == y), 'prefix_obs': len(pre),
                        'obs_same': sum(1 for x, y in zip(ref_obs[k:], post) if x == y), 'obs': len(post),
                        'first_obs_diff': next((k + i for i, (x, y) in enumerate(zip(ref_obs[k:], post)) if x != y), None)})
            if not row['ok']:
                row['diff'] = {key: {'ref': ref.get(key), 'resumed': res.get(key)} for key in SAME_KEYS if not same[key]}
        except Exception as exc:                                            # noqa: BLE001
            import traceback
            row.update({'ok': False, 'error': '%s: %s' % (type(exc).__name__, exc), 'traceback': traceback.format_exc()[-3000:]})
        out['rows'].append(row)
    out['ok'] = all(r['ok'] for r in out['rows'])
    out['wall_s'] = round(time.monotonic() - t0, 1)
    return out


def resume_one(tid, out, fracs):
    from chemlab.rl import experts as X
    from chemlab.rl.tasks import resolve
    task = resolve(tid)
    n = len(X.split_gold(task['gold']))
    ks = sorted({max(1, min(n - 1, int(round(f * n)))) for f in fracs})
    row = resume_compare(task, ks, Path(out) / tid)
    row['fracs'] = list(fracs)
    (Path(out) / ('%s.json' % tid)).write_text(json.dumps(row, indent=1, default=str))
    return row


def resume_many(ids, out, fracs, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    procs, queue = [], list(ids)
    while queue or procs:
        while queue and len(procs) < min(workers, MAX_WORKERS):
            tid = queue.pop(0)
            log = open(out / ('%s.log' % tid), 'w')
            argv = [PY, str(Path(__file__).resolve()), 'resume-one', tid, str(out), '--fracs', ','.join(str(f) for f in fracs)]
            procs.append((tid, subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(0.5)
        for p in list(procs):
            if p[1].poll() is not None:
                p[2].close()
                procs.remove(p)
    rows = []
    for tid in ids:
        p = out / ('%s.json' % tid)
        rows.append(json.loads(p.read_text()) if p.exists() else {'task': tid, 'ok': False, 'error': 'no result (see the log)'})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('gold')
    p.add_argument('task')
    p.add_argument('out')
    p.add_argument('--executor', default='mock')
    p = sub.add_parser('golds')
    p.add_argument('--executor', required=True, help='cli | none | mock | mock-rate:P:SEED')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--ids')
    p = sub.add_parser('compare')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--ids')
    p = sub.add_parser('resume')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--ids', required=True, help='a file with one task id per line, or ids separated by commas')
    p.add_argument('--fracs', default='0.25,0.5,0.75')
    p = sub.add_parser('resume-one')
    p.add_argument('task')
    p.add_argument('out')
    p.add_argument('--fracs', default='0.25,0.5,0.75')
    a = ap.parse_args(argv)

    def ids_of(x):
        if not x:
            return world_ids()
        return [s for s in (Path(x).read_text().split() if os.path.exists(x) else x.split(',')) if s]
    if a.cmd == 'gold':
        res, phys = gold(a.task, a.out, a.executor)
        print('passed: %s; score %s; executor calls %d %s' % (res['passed'], res.get('score'), phys['calls'], phys['verbs']))
        return 0 if res['passed'] else 1
    if a.cmd == 'golds':
        done = golds(ids_of(a.ids), a.out, a.executor, a.workers)
        print('%d tasks, %d exit 0' % (len(done), sum(1 for _, c in done if c == 0)))
        return 0
    if a.cmd == 'compare':
        rows = compare(a.a, a.b, ids_of(a.ids) if a.ids else None)
        bad = [r for r in rows if not r['same']]
        for r in bad:
            print('DIFF', json.dumps(r, default=str))
        print('%d tasks compared: %d identical check result and score (%d byte for byte; the others differ only in the order of '
              'a printed dict or set), %d differ; passed %d / %d' % (
                  len(rows), len(rows) - len(bad), sum(1 for r in rows if r.get('strict_same')), len(bad),
                  sum(1 for r in rows if (r.get('passed') or (0, 0))[1]), len(rows)))
        return 0 if not bad else 1
    if a.cmd in ('resume', 'resume-one'):
        fracs = [float(f) for f in a.fracs.split(',')]
        if a.cmd == 'resume-one':
            row = resume_one(a.task, a.out, fracs)
            print(json.dumps({'task': row['task'], 'ok': row['ok']}))
            return 0 if row['ok'] else 1
        rows = resume_many(ids_of(a.ids), a.out, fracs, a.workers)
        for r in rows:
            print('%-44s %s  %s' % (r['task'], 'OK  ' if r.get('ok') else 'FAIL', ' '.join(
                'k=%s/%s:%s' % (x.get('k'), r.get('turns'), 'ok' if x.get('ok') else 'FAIL') for x in r.get('rows', [])) or r.get('error', '')))
        print('%d tasks, %d ok' % (len(rows), sum(1 for r in rows if r.get('ok'))))
        return 0 if all(r.get('ok') for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
