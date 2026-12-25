"""Build the progress-cut table of --prefix-cut progress (prefix_cut.py): replay every L4 gold of a data set turn by turn (the
task's own world seed, the lab's Python, no graphics card), record milestone progress after each turn, unroll the simple for loops that gain
progress, replay again to check that the unrolled gold reaches the same state at every original turn boundary and the same
result, and write <set>.prefix_cuts.json next to the data set + <set>.prefix_cuts_report.txt (tasks whose cut misses a rung by
more than prefix_cut.OVERSHOOT, loops that could not be split, golds that do not pass).

    $LAB_PY build_prefix_cuts.py --ids $WORK/data/train.pool.json --out $WORK/data/train.prefix_cuts.json --cache $WORK/cuts_cache -j 6
--ids: a parquet (extra_info.task_id), a pool json ({task_id: level}) or a text file of ids; only l4_* ids are used.
Replays are cached per task in --cache (reused when the gold has not changed).  Keep -j modest: a slow command
of a recorded solution must not run into its time limit (3600 s here).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import lab_path

HERE = os.path.dirname(os.path.abspath(__file__))
CHEMLAB_ROOT = lab_path.chemlab_root()


def replay(tid, out, unroll):
    """One gold replay (pieces = the gold's turns, those in ``unroll`` split per iteration); writes out (json)."""
    sys.path.insert(0, CHEMLAB_ROOT)
    sys.path.insert(0, HERE)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    import prefix_cut as PC
    from chemlab.rl.env import ChemLabEnv
    from chemlab.rl.experts import split_gold
    from chemlab.rl.tasks import resolve
    t0 = time.time()
    task = resolve(tid)
    cmds = split_gold(task['gold'])
    pieces = PC.unroll_gold(cmds, only=set(unroll))
    env = ChemLabEnv(mode='bash', cmd_timeout_s=3600, max_turns=100000)
    env.reset(task)
    ep = env.ep
    P, rows = [ep.progress_now()], []
    for j, c in pieces:
        tw = time.time()
        r = ep.act({'tool': 'bash', 'command': c})
        P.append(ep.progress_now())
        rows.append({'turn': j, 'exit': r['exit'], 'lab_s': round(ep.lab_time(), 1), 'wall_s': round(time.time() - tw, 2),
                     'ended': '[the shell ended' in (r.get('stderr') or '')})
        if rows[-1]['ended']:
            break
    _, _, _, info = env.step('submit')
    res = info.get('result') or {}
    json.dump({'task': tid, 'gold_sha': PC.gold_sha(cmds), 'unroll': sorted(unroll), 'n_turns': len(cmds),
               'n_pieces': len(pieces), 'P': P, 'rows': rows,
               'heads': [c.strip().split('\n')[0][:100] for _, c in pieces], 'multi': [c.count('\n') for _, c in pieces],
               'passed': bool(res.get('passed')), 'score': res.get('score'), 'progress_final': res.get('progress'),
               'failed': [c.get('check') for c in res.get('checks') or [] if not c.get('ok')],
               'checks': [(c.get('check'), c.get('ok')) for c in res.get('checks') or []],
               'wall_s': round(time.time() - t0, 1)}, open(out, 'w'))
    env.close()


def read_ids(path):
    if path.endswith('.parquet'):
        import pyarrow.parquet as pq
        ids = [r['extra_info']['task_id'] for r in pq.read_table(path, columns=['extra_info']).to_pylist()]
    elif path.endswith('.json'):
        ids = list(json.load(open(path)))
    else:
        ids = open(path).read().split()
    return sorted({t for t in ids if t.startswith('l4_')})


def entry(tid, base, unr, cmds_sha):
    """The table entry of one task from its turn replay (base) and, when loops were unrolled, the unrolled replay (unr)."""
    import prefix_cut as PC
    flags = []
    if not base['passed']:
        flags.append('gold_fails')
    use = base
    if unr is not None:
        # the unrolled replay must give the same progress at every original turn boundary and the same result
        ends = {}
        for i, r in enumerate(unr['rows']):
            ends[r['turn']] = i + 1
        nb = len(base['rows'])                             # turns the gold ran (fewer when its script exits early)
        same = (unr['passed'] == base['passed'] and unr['score'] == base['score'] and unr['checks'] == base['checks']
                and all(t in ends and abs((unr['P'][ends[t]] or 0) - (base['P'][t + 1] or 0)) < 1e-6 for t in range(nb)))
        if same:
            use = unr
        else:
            flags.append('unroll_mismatch')
    P = use['P']
    pf = P[-1] or 0.0
    if not pf:
        flags.append('no_progress')
    cuts = {}
    for f in PC.RUNGS:
        kt = PC.turns_cut(base['n_turns'], f)
        c = {'turns_k': kt, 'turns_progress': round((base['P'][min(kt, len(base['P']) - 1)] or 0) / pf, 4) if pf else None}
        if pf:
            k = PC.cut_index(P, f)
            c.update(k=k, progress=round((P[k] or 0) / pf, 4))
            if abs(c['progress'] - f) > PC.OVERSHOOT:
                flags.append('atomic_far@%g' % f)
        cuts[str(f)] = c
    return {'gold_sha': cmds_sha, 'n_turns': base['n_turns'], 'unroll': use.get('unroll') or [], 'n_pieces': use['n_pieces'],
            'P': [round(p or 0.0, 6) for p in P], 'P_turns': [round(p or 0.0, 6) for p in base['P']], 'passed': base['passed'],
            'cuts': cuts, 'flags': flags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('-j', type=int, default=6)
    ap.add_argument('--replay', nargs=3, metavar=('TID', 'OUT', 'UNROLL'), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.replay:
        tid, out, un = a.replay
        return replay(tid, out, [int(x) for x in un.split(',') if x])
    sys.path.insert(0, CHEMLAB_ROOT)
    sys.path.insert(0, HERE)
    import prefix_cut as PC
    from chemlab.rl.experts import split_gold
    from chemlab.rl.tasks import resolve
    os.makedirs(a.cache, exist_ok=True)
    ids = read_ids(a.ids)
    cmds = {t: split_gold(resolve(t)['gold']) for t in ids}
    sha = {t: PC.gold_sha(c) for t, c in cmds.items()}

    def cached(path, t, unroll):
        try:
            d = json.load(open(path))
        except (OSError, ValueError):
            return None
        return d if d.get('gold_sha', sha[t]) == sha[t] and sorted(d.get('unroll') or []) == sorted(unroll) else None

    def run(t, unroll):
        path = os.path.join(a.cache, '%s%s.json' % (t, '.unrolled' if unroll else ''))
        d = cached(path, t, unroll)
        if d is None:
            log = open(path[:-5] + '.log', 'w')
            subprocess.run([sys.executable, os.path.abspath(__file__), '--ids', '-', '--out', '-', '--cache', '-', '--replay', t,
                            path, ','.join(map(str, unroll))], cwd=CHEMLAB_ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            d = cached(path, t, unroll)
        return d

    with ThreadPoolExecutor(a.j) as ex:
        base = dict(zip(ids, ex.map(lambda t: run(t, []), ids)))
        # loops worth splitting: a simple for loop over literal words that gains progress
        want = {}
        for t in ids:
            b = base[t]
            if b is None:
                continue
            want[t] = [i for i, c in enumerate(cmds[t]) if i + 1 < len(b['P']) and (b['P'][i + 1] or 0) > (b['P'][i] or 0) + 1e-9
                       and PC.unroll_turn(c, str(i)) is not None]
        unr = dict(zip([t for t in want if want[t]], ex.map(lambda t: run(t, want[t]), [t for t in want if want[t]])))
    tasks, missing = {}, []
    for t in ids:
        if base[t] is None:
            missing.append(t)
            continue
        tasks[t] = entry(t, base[t], unr.get(t), sha[t])
    loops_kept = {t: [i for i, c in enumerate(cmds[t]) if i + 1 < len(tasks[t]['P_turns'])
                      and tasks[t]['P_turns'][i + 1] - tasks[t]['P_turns'][i] > PC.OVERSHOOT
                      and c.lstrip().split('\n')[0].startswith(('for ', 'while ', 'until ')) and i not in tasks[t]['unroll']]
                  for t in tasks}
    json.dump({'built': time.strftime('%Y-%m-%d %H:%M'), 'ids': a.ids, 'rungs': list(PC.RUNGS), 'missing': missing,
               'tasks': tasks}, open(a.out, 'w'), indent=0)
    rep = a.out[:-len('.json')] + '_report.txt' if a.out.endswith('.json') else a.out + '.report.txt'
    with open(rep, 'w') as f:
        f.write('prefix cut table %s (%s): %d tasks, %d without a replay %s\n' % (a.out, time.strftime('%Y-%m-%d %H:%M'), len(tasks),
                                                                               len(missing), missing[:20]))
        f.write('unrolled loops: %d tasks\n' % sum(1 for e in tasks.values() if e['unroll']))
        for t, e in sorted(tasks.items()):
            kept = loops_kept.get(t)
            if e['flags'] or kept:
                f.write('%s  flags=%s  unrolled=%s  loops_not_split=%s  progress@rung=%s\n' % (
                    t, ','.join(e['flags']) or '-', e['unroll'] or '-', kept or '-',
                    ' '.join('%s:%s->%s' % (r, c.get('turns_progress'), c.get('progress')) for r, c in e['cuts'].items())))
    print('wrote %s (%d tasks, %d missing) and %s' % (a.out, len(tasks), len(missing), rep))


if __name__ == '__main__':
    main()
