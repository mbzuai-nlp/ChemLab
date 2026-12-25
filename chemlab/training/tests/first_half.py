"""First-half episodes of training (env_server.py --half-share).   python3 tests/first_half.py
  the target from the table of cuts, their own history in the curriculum
With a real server and lab ($LAB_PY tests/first_half.py --server --table train.prefix_cuts.json [--port N] [--task TASK]): the episode ends
when its progress reaches the target, with the bonus; submitting or stopping earlier earns nothing; the group has its own history;
a from-scratch and a judged episode on the same worker are never cut
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import prefix_cut as PC                                                      # noqa: E402
import episode_rules as RULES                                                        # noqa: E402

ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-100s %s %s' % (name, 'OK' if cond else 'FAIL', extra if not cond else ''), flush=True)


def part_a():
    tab = {'a': {'P': [0.0, 0.0, 0.25, 0.5, 0.5, 0.75, 1.0, 1.0]},            # exact boundary at 0.5: k = 3
           'b': {'P': [0.0, 0.1, 0.9, 1.0]},                                  # atomic jump 0.1 -> 0.9: nearest boundary, tie -> crossing
           'c': {'P': [0.2, 0.2, 0.6, 1.0]},                                  # starts at 0.2: the gain (0.6 - 0.2) / 0.8
           'd': {'P': [0.0, 0.0, 1.0]},                                       # one jump: the cut stays at the start
           'e': {'P': [0.0, 0.0, 0.0]}}                                       # no progress at all
    check('target: exact boundary', PC.half_target(tab, 'a', 0.5) == 0.5, PC.half_target(tab, 'a', 0.5))
    check('target: atomic jump -> the progress at the cut actually used', PC.half_target(tab, 'b', 0.5) == round(tab['b']['P'][PC.cut_index(tab['b']['P'], 0.5)], 6),
          PC.half_target(tab, 'b', 0.5))
    check('target: gain above the start progress', abs(PC.half_target(tab, 'c', 0.5) - 0.5) < 1e-9, PC.half_target(tab, 'c', 0.5))
    check('target: cut at the start -> None', PC.half_target(tab, 'd', 0.5) is None, PC.half_target(tab, 'd', 0.5))
    check('target: no progress / unknown task / no table -> None', PC.half_target(tab, 'e', 0.5) is None
          and PC.half_target(tab, 'zz', 0.5) is None and PC.half_target(None, 'a', 0.5) is None)
    c = RULES.TaskCurriculum({'t1': 4, 't2': 4})
    before = json.dumps(c.to_json(), sort_keys=True)
    check('curriculum: a group of one episode is not recorded', c.record_half('t1', 0.5, [True]) == {} and json.dumps(c.to_json(), sort_keys=True) == before)
    ev = c.record_half('t1', 0.5, [True, False, False, True])
    check('curriculum: record_half -> its own key, rate 0.5', ev == {'rate': 0.5, 'half': 0.5} and c.hist == {'t1|half0.5': [0.5]}, (ev, c.hist))
    check('curriculum: nothing unlocked / annealed / down-weighted by it', c.earliest == {} and c.process_on('t1', 0.0) and c.process_on('t1', 0.75)
          and c.weight('t1', 0.0) == 1.0 and c.last('t1', 0.0) is None)
    for _ in range(4):
        c.record_half('t1', 0.5, [False, False])
    check('curriculum: all-fail first-half groups do not down-weight the task', c.weight('t1', 0.0) == 1.0 and c.weight('t1', 0.75) == 1.0
          and not c.all_fail('t1', 0.0))
    c2 = RULES.TaskCurriculum({'t1': 4}).load(json.loads(json.dumps(c.to_json())))
    check('curriculum: the key survives save / load', c2.hist == c.hist)
    r1, r2 = random.Random(5), random.Random(5)
    fresh, withhalf = RULES.TaskCurriculum({'t1': 4, 't2': 4}), RULES.TaskCurriculum({'t1': 4, 't2': 4})
    for _ in range(4):
        withhalf.record_half('t1', 0.5, [False, False])
    a = [fresh.choose('t1', 4, sc, r1) for sc in (False, True) * 100]
    b = [withhalf.choose('t1', 4, sc, r2) for sc in (False, True) * 100]
    check('curriculum: choose() draws the same (task, start) sequence with first-half histories present', a == b and len(set(a)) > 2)


# ---------------------------------------------------------------- part B: a local env server
def post(port, path, obj, timeout=900):
    r = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(obj).encode(),
                               headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


def part_b(port, task, table):
    import lab_path
    root = lab_path.use()
    from chemlab.rl.experts import split_gold
    from chemlab.rl.tasks import resolve
    tab = PC.load_table(table)
    if task is None:
        task = sorted(t for t in tab if tab[t]['cuts']['0.5'].get('k', 0) >= 3)[0]
    ent = tab[task]
    pieces = [p for _, p in PC.unroll_gold(split_gold(resolve(task)['gold']), only=set(ent['unroll']))]
    P = [float(x or 0.0) for x in ent['P']]
    target = PC.half_target(tab, task, 0.5)
    gains = [(p - P[0]) / (1.0 - P[0]) for p in P]
    want_turn = next(i for i, g in enumerate(gains) if g >= target - 1e-9)       # pieces needed to reach the target
    print('task %s: %d pieces, target %.4f, the gold reaches it after piece %d (cut index %d)' % (
        task, len(pieces), target, want_turn, PC.cut_index(P, 0.5)), flush=True)
    check('the gold needs at least 3 pieces to reach the target (test precondition)', want_turn >= 3, want_turn)
    tmp = tempfile.mkdtemp(prefix='chemlab_first_half_')
    log = os.path.join(tmp, 'episodes.jsonl')
    json.dump({task: 4}, open(os.path.join(tmp, 'pool.json'), 'w'))
    json.dump({task: 0.75}, open(os.path.join(tmp, 'ladder.json'), 'w'))      # earliest start 0.75: every prefix group draws 0.75
    cmd = [sys.executable, os.path.join(HERE, 'env_server.py'), '--port', str(port), '--n', '1', '--log', log, '--turn-rewards', '--graded',
           '--pool', os.path.join(tmp, 'pool.json'), '--ladder-init', os.path.join(tmp, 'ladder.json'),
           '--curriculum-ladder', '0,0.25,0.5,0.75', '--max-turns', '4:301', '--val-max-turns', '4:501', '--long-tags', 'train_l4_scratch',
           '--stall-turns', '4:200@train_l4_scratch', '--repeat-cost', '0.005', '--rb-refund-mode', 'penalties', '--rb-pen-cap', '0.02,0.25',
           '--rb-forced-pass-scale', '0.8', '--reply-style', 'compact', '--cmd-timeout-s', '120', '--prefix-cmd-timeout-s', '600',
           '--prefix-cut', 'progress', '--prefix-cut-table', table, '--half-share', '1.0']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
    srv = subprocess.Popen(cmd, cwd=root, stdout=open(os.path.join(tmp, 'srv.log'), 'w'),
                           stderr=subprocess.STDOUT, env=env)
    print('env server pid %d, log %s' % (srv.pid, tmp), flush=True)
    keep_tmp = False
    try:
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen('http://127.0.0.1:%d/health' % port, timeout=5) as f:
                    if json.loads(f.read()).get('ok'):
                        break
            except Exception:
                pass
            if srv.poll() is not None or time.time() - t0 > 600:
                check('env server up', False, open(os.path.join(tmp, 'srv.log')).read()[-2000:])
                return
            time.sleep(2)
        check('env server up (%.0f s)' % (time.time() - t0), True)
        check('the server log names the mode', 'first-half episodes (training only): share 1.00' in open(os.path.join(tmp, 'srv.log')).read())

        def episode(tag, script, group=None, n=3, submit=False, finish_stats=None):
            req = {'task_id': task, 'tag': tag}
            if group:
                req.update(group=group, n=n, global_steps=7)
            r = post(port, '/reset', req)
            steps = []
            for i, c in enumerate(script, 1):
                o = post(port, '/step', {'ep': r['ep'], 'action': {'name': 'bash', 'arguments': {'command': c}}})
                steps.append(o)
                if o['done']:
                    break
            if submit and not (steps and steps[-1]['done']):
                steps.append(post(port, '/step', {'ep': r['ep'], 'action': {'name': 'submit', 'arguments': {}}}))
            fin = post(port, '/finish', {'ep': r['ep'], 'stats': finish_stats or {'stop': 'env'}})
            return r, steps, fin, [json.loads(x) for x in open(log)][-1]

        # 0. reference: a validation episode from scratch (first message, the gold passes) - also first use of the slot
        r0, st0, fin0, row0 = episode('dev_l4', pieces, submit=True)
        check('reference (dev_l4): the whole gold passes, q graded, no half field', row0['passed'] and 'half' not in row0
              and (row0.get('rb') or {}).get('q_kind') not in (None, 'half') and row0['done_reason'] == 'submit',
              {k: row0.get(k) for k in ('passed', 'done_reason', 'half')})
        ref_P = [s.get('progress_score') for s in st0]
        check('reference: the agent-side progress equals the table at every piece', all(abs(a - b) < 1e-6 for a, b in zip(ref_P, gains[1:])),
              list(zip(ref_P, gains[1:]))[:6])

        # 1. first-half episode, the gold piece by piece: ended by the env at the target
        r, st, fin, row = episode('train1024t600', pieces, group='g1')
        rb = row.get('rb') or {}
        check('half: starts from scratch (start_frac 0, no expert prefix, the first message of a from-scratch episode)',
              not (r['info'].get('start_frac') or 0) and not (r['info'].get('prefix_turns') or 0) and '[curriculum start' not in r['obs']
              and r['obs'].split('\n')[0] == r0['obs'].split('\n')[0] and len(r['obs']) == len(r0['obs']), (r['info'], len(r['obs']), len(r0['obs'])))
        check('half: ended on turn %d, the first whose progress reaches the target' % want_turn,
              len(st) == want_turn and st[-1]['done'] and not any(s['done'] for s in st[:-1]), (len(st), [s['done'] for s in st]))
        check('half: done_reason half, forced, info.half, the reply says the episode is over',
              row['done_reason'] == 'half' and row['forced'] is True and st[-1]['info'].get('half') is True
              and st[-1]['info'].get('done_reason') == 'half' and '[episode over: this training episode ends at this point of the task]' in st[-1]['obs'],
              (row['done_reason'], st[-1]['info']))
        check('half: row.half = {rung 0.5, target, reached True}, start_frac 0, not passed, level 4',
              row.get('half') == {'rung': 0.5, 'target': target, 'reached': True} and not row['start_frac'] and row['passed'] is False
              and row['level'] == 4 and row['prefix_cut'] is None, row.get('half'))
        check('half: outcome = bonus 0.5, nothing graded (q None, q_kind half)', rb.get('outcome') == 0.5 and rb.get('q') is None
              and rb.get('q_kind') == 'half', {k: rb.get(k) for k in ('outcome', 'q', 'q_kind')})
        p_end = rb['P'][-2]                                                   # the agent's last own turn (the last entry is the forced submit's)
        want_ret = 0.2 * rb['sum_dP'] + 0.5 - (rb.get('penalties') or 0.0)
        check('half: return = 0.2 x P (%.3f) + 0.5 - penalties (%.3f) = %.4f; the turn rewards sum to it' % (rb['sum_dP'], rb.get('penalties') or 0, want_ret),
              abs(rb['return'] - want_ret) < 1e-6 and abs(sum(rb['r']) - rb['return']) < 1e-6 and abs(fin['rb_return'] - rb['return']) < 1e-9
              and p_end >= target - 1e-9, (rb['return'], sum(rb['r']), p_end))
        check('half: the /step replies carry the same rewards (sum of turn_reward = return)', abs(sum(s['turn_reward'] for s in st) - rb['return']) < 1e-6,
              sum(s['turn_reward'] for s in st))
        check('half: process weight on (w_proc 0.2)', rb.get('w_proc') == 0.2, rb.get('w_proc'))
        check('half: /finish reply: passed False, half reached, outcome 0.5', fin.get('passed') is False and (fin.get('half') or {}).get('reached') is True
              and fin.get('outcome') == 0.5, fin)

        # 2. first-half episode, two gold pieces then the agent's own submit: not reached
        r, st, fin, row = episode('train1024t600', pieces[:2], group='g1', submit=True)
        rb = row.get('rb') or {}
        check('own submit before the target: done_reason submit, half.reached False, outcome 0, nothing graded',
              row['done_reason'] == 'submit' and row['half']['reached'] is False and rb.get('outcome') == 0.0 and rb.get('q') is None
              and rb.get('q_kind') == 'half' and row['passed'] is False, (row['done_reason'], row.get('half'), rb.get('outcome'), rb.get('q_kind')))
        check('own submit: return = 0.2 x P - penalties (floor -0.2)', abs(rb['return'] - max(-0.2, 0.2 * rb['sum_dP'] - (rb.get('penalties') or 0.0))) < 1e-6,
              (rb['return'], rb['sum_dP'], rb.get('penalties')))

        # 3. first-half episode ended by /finish (the agent loop's forced ending, e.g. the no-call limit): not reached
        r, st, fin, row = episode('train1024t600', pieces[:2], group='g1', finish_stats={'stop': 'no_tool_call'})
        rb = row.get('rb') or {}
        check('/finish before the target: done_reason forced_submit, half.reached False, outcome 0', row['done_reason'] == 'forced_submit'
              and row['half']['reached'] is False and rb.get('outcome') == 0.0 and rb.get('q_kind') == 'half' and not row.get('infra'),
              (row['done_reason'], row.get('half'), rb.get('outcome')))

        # 4. the curriculum: the group (3 episodes: 1 reached) under its own key, the (task, start) histories untouched
        cur = json.load(open(os.path.join(tmp, 'curriculum.json')))
        check('curriculum.json: hist == {task|half0.5: [0.3333]}', cur['hist'] == {'%s|half0.5' % task: [0.3333]}, cur['hist'])
        ev = [json.loads(x) for x in open(os.path.join(tmp, 'curriculum.jsonl'))]
        check('curriculum.jsonl: one group line with half 0.5, start 0, 1 of 3', len(ev) == 1 and ev[0].get('half') == 0.5 and ev[0]['start'] == 0.0
              and ev[0]['passes'] == 1 and ev[0]['counted'] == 3 and 'unlocked' not in ev[0], ev)

        # 5. the from-scratch slot (long tag): never a first-half episode
        r, st, fin, row = episode('train_l4_scratch', pieces, group='g2', n=1, submit=True)
        check('long tag train_l4_scratch: a normal from-scratch episode (no half field), the whole gold runs and passes with q graded',
              'half' not in row and row['passed'] and len(st) == len(pieces) + 1 and row['done_reason'] == 'submit'
              and (row.get('rb') or {}).get('q_kind') != 'half' and (row.get('rb') or {}).get('outcome', 0) > 0.5,
              (row.get('half'), row['passed'], len(st), row['done_reason']))

        # 6. validation right after first-half episodes on the same slot: never cut
        r, st, fin, row = episode('train1024t600', pieces[:1], group='g3', n=1, submit=True)      # leaves the slot in half mode
        check('(a first-half episode ran on the slot just before)', 'half' in row)
        r, st, fin, row = episode('dev_l4', pieces, submit=True)
        check('dev_l4 on the same slot: not cut (no half field, %d turns), passes' % len(st), 'half' not in row and row['passed']
              and len(st) == len(pieces) + 1 and row['done_reason'] == 'submit', (row.get('half'), row['passed'], len(st)))
        if not ok:
            keep_tmp = True
    finally:
        srv.terminate()                       # by PID (Popen), never pkill
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
        print('env server %d stopped (rc %s)' % (srv.pid, srv.returncode), flush=True)
        if keep_tmp:
            print('kept for inspection: %s' % tmp)
        else:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', action='store_true')
    ap.add_argument('--port', type=int, default=18994)
    ap.add_argument('--task', default=None)
    ap.add_argument('--table', default='')
    a = ap.parse_args()
    if a.server and not os.path.isfile(a.table):
        ap.error('--server needs --table (build_prefix_cuts.py makes one)')
    part_a()
    if a.server:
        part_b(a.port, a.task, a.table)
    print('ALL OK' if ok else 'SOME FAILED')
    sys.exit(0 if ok else 1)
