"""Benchmark of the EnvPool on this machine: start-up, reset (lab load) time per level, step throughput, memory per env.

    python -m chemlab.rl.bench [--n 8 32 128] [--levels 1 2 3 4 5] [--mode bash|tools] [--tools-n 32] [--traj-dir DIR] [--out DIR]

Per pool size N: the pool starts N workers; for each level, every env resets on a task of that level (the recorded expert
trajectories of data/trajectories/, the task ids cycled over the envs) and replays that gold's actions - by default in bash mode
(each env's persistent terminal in the sandbox; tool-form actions are typed as the equivalent command lines), all envs at
once.  Measured: reset wall time per env (lab build + task world + intro), the batch's wall time, steps/s summed over the pool
(the actions of the golds: the real mix of reads, robot moves, waits that run the clock), the per-step latency, the score
check (the replayed gold must reproduce its score), and memory per worker after an L5 reset (RSS, USS = private, PSS).  With
--tools-n, an L2 row in tool mode (function calls, in-process, no shell; needs tool-form trajectories: `experts record --mode
tools`, given with --tools-traj-dir) shows what the shell costs.
The machine is shared: the load average at the start and end of every run is recorded with the numbers.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

from .pool import EnvPool
from .tools import to_bash_action

HERE = Path(__file__).resolve().parent
TRAJ = HERE / 'data' / 'trajectories'
OUT = HERE / 'data' / 'bench'


def load_trajectories(levels, per_level=128, traj_dir=None, mode=None):
    """{level: [{'task_id', 'actions', 'score', 'passed', 'mode'}]} of passing, reproducible registered golds (mode: only that form)."""
    out = {}
    for lv in levels:
        f = Path(traj_dir or TRAJ) / ('L%d.jsonl' % lv)
        trs = []
        if f.exists():
            for line in f.open(encoding='utf-8'):
                tr = json.loads(line)
                if mode and tr.get('mode', 'tools') != mode:
                    continue
                if 'turns' in tr and tr['gold']['passed'] and tr['replay']['same_result'] and tr.get('source', 'registered') == 'registered':
                    trs.append({'task_id': tr['task_id'], 'actions': [t['action'] for t in tr['turns']], 'score': tr['gold']['score'],
                                'passed': tr['gold']['passed'], 'mode': tr.get('mode', 'tools')})
                if len(trs) >= per_level:
                    break
        out[lv] = trs
    return out


def _q(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    i = int(k)
    return round(xs[i] if i + 1 >= len(xs) else xs[i] + (xs[i + 1] - xs[i]) * (k - i), 4)


def bench_pool(n, trajs, levels, mode='bash', log=print, shell='persistent'):
    res = {'n': n, 'mode': mode if mode == 'tools' else 'bash/%s' % shell, 'load_start': os.getloadavg(), 'levels': {}}
    t0 = time.monotonic()
    pool = EnvPool(n, mode=mode, intro=('list',), shell=shell)
    res['start_wall_s'] = round(pool.start_wall_s, 2)
    log('N=%d %s: %d workers up in %.1f s' % (n, mode, n, pool.start_wall_s))
    try:
        warm = trajs.get(min(levels)) or next((v for v in trajs.values() if v), [])
        if warm:                                                            # the first reset imports chemlab in the worker: measured apart
            tw = time.monotonic()
            rs = pool.reset([warm[i % len(warm)]['task_id'] for i in range(n)], errors='return')
            res['cold_reset_batch_wall_s'] = round(time.monotonic() - tw, 2)
            res['cold_reset_wall_s_p50'] = _q([r[1]['reset_wall_s'] for r in rs if not isinstance(r, Exception)], .5)
        for lv in levels:
            trs = trajs.get(lv) or []
            if not trs:
                continue
            if mode == 'tools':
                trs = [t for t in trs if t['mode'] == 'tools']                  # shell-form turns have no tool-mode equivalent
                if not trs:
                    log('  L%d: no tool-form trajectories: skipped' % lv)
                    continue
            pick = [trs[i % len(trs)] for i in range(n)]
            tb = time.monotonic()
            rs = pool.reset([p['task_id'] for p in pick], errors='return')
            t_reset = time.monotonic() - tb
            ok = [i for i, r in enumerate(rs) if not isinstance(r, Exception)]
            reset_walls = [rs[i][1]['reset_wall_s'] for i in ok]
            load_walls = [rs[i][1]['load_wall_s'] for i in ok]
            mem = pool.memory() if lv == max(levels) else None
            ts = time.monotonic()
            conv = (lambda a: a) if mode == 'tools' else to_bash_action     # bash: tool-form actions as command lines
            outs = pool.steps([[conv(a) for a in pick[i]['actions']] if i in ok else None for i in range(n)], errors='return')
            t_steps = time.monotonic() - ts
            steps, lat, same, lab_s, errs = 0, [], 0, 0.0, []
            for i in ok:
                o = outs[i]
                if isinstance(o, Exception) or o is None:
                    errs.append(str(o)[:200])
                    continue
                steps += len(o)
                lat += [x[3]['step_wall_s'] for x in o]
                last = o[-1][3]
                lab_s += last.get('lab_time_s') or 0.0
                r = last.get('result') or {}
                if r and r.get('passed') == pick[i]['passed'] and abs((r.get('score') or 0) - (pick[i]['score'] or 0)) < 1e-9:
                    same += 1
            row = {'envs': n, 'tasks_distinct': len({p['task_id'] for p in pick}), 'reset_batch_wall_s': round(t_reset, 3),
                   'reset_wall_s': {'mean': round(statistics.mean(reset_walls), 4) if reset_walls else None, 'p50': _q(reset_walls, .5),
                                    'p90': _q(reset_walls, .9), 'max': max(reset_walls) if reset_walls else None},
                   'lab_load_wall_s': {'mean': round(statistics.mean(load_walls), 4) if load_walls else None, 'p50': _q(load_walls, .5),
                                       'p90': _q(load_walls, .9)},
                   'resets_per_s': round(len(ok) / t_reset, 2) if t_reset else None,
                   'steps': steps, 'steps_wall_s': round(t_steps, 3), 'steps_per_s': round(steps / t_steps, 1) if t_steps else None,
                   'step_latency_s': {'mean': round(statistics.mean(lat), 5) if lat else None, 'p50': _q(lat, .5), 'p90': _q(lat, .9),
                                      'p99': _q(lat, .99), 'max': max(lat) if lat else None},
                   'lab_hours_simulated': round(lab_s / 3600, 2), 'lab_s_per_wall_s': round(lab_s / t_steps, 1) if t_steps else None,
                   'replays_same_score': '%d/%d' % (same, len(ok)), 'errors': errs[:3] + [str(rs[i])[:200] for i in range(n) if i not in ok][:3]}
            if mem:
                rss = [m['rss_mb'] for m in mem if 'rss_mb' in m]
                uss = [m['uss_mb'] for m in mem if 'uss_mb' in m]
                pss = [m['pss_mb'] for m in mem if 'pss_mb' in m]
                row['memory_mb_after_reset'] = {'rss_mean': round(statistics.mean(rss), 1), 'uss_mean': round(statistics.mean(uss), 1),
                                                'pss_mean': round(statistics.mean(pss), 1), 'rss_max': round(max(rss), 1),
                                                'pss_total_gb': round(sum(pss) / 1024, 2)}
            mem2 = pool.memory()
            rss2 = [m['rss_mb'] for m in mem2 if 'rss_mb' in m]
            pss2 = [m['pss_mb'] for m in mem2 if 'pss_mb' in m]
            row['memory_mb_after_episode'] = {'rss_mean': round(statistics.mean(rss2), 1), 'pss_mean': round(statistics.mean(pss2), 1),
                                              'rss_max': round(max(rss2), 1), 'pss_total_gb': round(sum(pss2) / 1024, 2)}
            res['levels']['L%d' % lv] = row
            log('  L%d: reset p50 %.2f s (batch %.1f s), %d steps in %.1f s = %.0f steps/s, latency p50 %.4f s p99 %.3f s, '
                'replays %s, PSS/env %.0f MB' % (lv, row['reset_wall_s']['p50'] or 0, t_reset, steps, t_steps, row['steps_per_s'] or 0,
                                                 row['step_latency_s']['p50'] or 0, row['step_latency_s']['p99'] or 0,
                                                 row['replays_same_score'], row['memory_mb_after_episode']['pss_mean']))
    finally:
        pool.close()
    res['load_end'] = os.getloadavg()
    res['total_wall_s'] = round(time.monotonic() - t0, 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m chemlab.rl.bench')
    ap.add_argument('--n', type=int, nargs='+', default=[8, 32, 128])
    ap.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--mode', default='bash', choices=('bash', 'tools'), help='the mode of the main runs (default: bash)')
    ap.add_argument('--shell', default='persistent', choices=('persistent', 'fresh'), help='bash mode: one terminal per episode '
                    '(default) or a new bash per command')
    ap.add_argument('--tools-n', type=int, default=0, help='also an L2 row in tool mode with this many envs (tool-form trajectories)')
    ap.add_argument('--traj-dir', help='trajectories to replay (default rl/data/trajectories)')
    ap.add_argument('--tools-traj-dir', help='tool-form trajectories for --tools-n (default: --traj-dir)')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--md-only', action='store_true', help='rewrite bench.md from bench.json')
    a = ap.parse_args(argv)
    if a.md_only:
        out = Path(a.out)
        d = json.loads((out / 'bench.json').read_text())
        (out / 'bench.md').write_text(to_md(d['meta'], d['runs']))
        print((out / 'bench.md').read_text())
        return 0
    if max(a.n + [a.tools_n]) > 128:
        ap.error('at most 128 labs at a time')
    trajs = load_trajectories(a.levels, per_level=max(a.n), traj_dir=a.traj_dir, mode='tools' if a.mode == 'tools' else None)
    if not any(trajs.values()):
        ap.error('no recorded examples to replay in %s: make some first, python -m chemlab.rl.experts record --levels 1' % (a.traj_dir or TRAJ))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {'cpus': os.cpu_count(), 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'trajectories': {'L%d' % k: len(v) for k, v in trajs.items()}}
    try:
        import psutil
        vm = psutil.virtual_memory()
        meta['mem_total_gb'] = round(vm.total / 2 ** 30, 1)
        meta['mem_available_gb_at_start'] = round(vm.available / 2 ** 30, 1)
    except ImportError:
        pass
    runs = []
    for n in a.n:
        runs.append(bench_pool(n, trajs, a.levels, mode=a.mode, shell=a.shell))
        (out / 'bench.json').write_text(json.dumps({'meta': meta, 'runs': runs}, indent=1))
    if a.tools_n:
        tt = load_trajectories([2], per_level=a.tools_n, traj_dir=a.tools_traj_dir or a.traj_dir, mode='tools')
        runs.append(bench_pool(a.tools_n, tt, [2], mode='tools'))
        (out / 'bench.json').write_text(json.dumps({'meta': meta, 'runs': runs}, indent=1))
    (out / 'bench.md').write_text(to_md(meta, runs))
    print((out / 'bench.md').read_text())
    return 0


def to_md(meta, runs):
    lines = ['# EnvPool benchmark (generated by `python -m chemlab.rl.bench`)', '',
             'Machine: %s CPUs, %s GB RAM (%s GB available at start), shared with other jobs (load average per run below).  %s.' % (
                 meta['cpus'], meta.get('mem_total_gb'), meta.get('mem_available_gb_at_start'), meta['time']), '',
             '| N | mode | level | reset p50 / p90 s | reset batch s | steps/s (batch) | steps/s (envs kept busy) | step latency p50 / p99 s | '
             'lab h simulated per wall s | PSS/env MB | PSS total GB | replays same score | load avg start-end |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        for lv, x in r['levels'].items():
            busy = r['n'] / x['step_latency_s']['mean'] if x['step_latency_s']['mean'] else None
            lines.append('| %d | %s | %s | %s / %s | %s | %s | %s | %s / %s | %.2f | %s | %s | %s | %.0f-%.0f |' % (
                r['n'], r['mode'], lv, x['reset_wall_s']['p50'], x['reset_wall_s']['p90'], x['reset_batch_wall_s'], x['steps_per_s'],
                ('%.0f' % busy) if busy else '-', x['step_latency_s']['p50'], x['step_latency_s']['p99'], (x['lab_s_per_wall_s'] or 0) / 3600,
                x['memory_mb_after_episode']['pss_mean'], x['memory_mb_after_episode']['pss_total_gb'], x['replays_same_score'],
                r['load_start'][0], r['load_end'][0]))
    lines += ['', 'steps/s (batch): all steps of the level / wall time of the batch, where every env replays one whole gold and the batch '
              'waits for the slowest (long waits make a few steps cost seconds).  steps/s (envs kept busy): N / mean step latency, what '
              'the pool delivers when every env always has work (a trainer refilling envs as episodes end).  Step latency includes '
              'the final submit (the checker).  Lab time advances only with waits and long actions; L1 tasks use none.', '']
    for r in runs:
        lines.append('- N=%d %s: workers started in %.1f s; first (cold: imports) reset p50 %s s, batch %s s; whole run %.0f s.' % (
            r['n'], r['mode'], r['start_wall_s'], r.get('cold_reset_wall_s_p50'), r.get('cold_reset_batch_wall_s'), r['total_wall_s']))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    import sys
    sys.exit(main())
