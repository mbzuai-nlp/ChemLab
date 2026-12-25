"""The stop of training episodes that make no progress (env_server.py --stall-turns).   python3 tests/stall.py
  the option, which episodes it covers (training yes, judging never, long ones only when named), the counter
With a real server and lab ($LAB_PY tests/stall.py --server [--port N] [--task TASK] [--k 8]): a training episode is ended after K turns
without progress; a judged one is not; turns of the expert start do not count; a long one only when named
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import episode_rules as RULES                                                        # noqa: E402

ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-92s %s %s' % (name, 'OK' if cond else 'FAIL', extra), flush=True)


def part_a():
    check('parse "" -> off', RULES.parse_stall('') == ({}, set()))
    check('parse "4:200"', RULES.parse_stall('4:200') == ({4: 200}, set()))
    check('parse "3:150,4:200@train_l4_scratch,train_x"', RULES.parse_stall('3:150,4:200@train_l4_scratch,train_x') == ({3: 150, 4: 200},
                                                                                                         {'train_l4_scratch', 'train_x'}))
    try:
        RULES.parse_stall('4:0')
        check('parse "4:0" refused', False)
    except ValueError:
        check('parse "4:0" refused', True)
    st, tags = RULES.parse_stall('4:200')
    long_ = {'train_l4_scratch'}
    check('applies: train1024t600 L4 -> 200', RULES.stall_applies('train1024t600', 4, st, tags, long_) == 200)
    check('applies: train L3 -> 0 (level not named)', RULES.stall_applies('train1024t600', 3, st, tags, long_) == 0)
    check('applies: dev_l4 / dev_l4_half / dev_l13 -> 0 (validation)', all(RULES.stall_applies(t, 4, st, tags, long_) == 0
                                                                       for t in ('dev_l4', 'dev_l4_half', 'dev_l13')))
    check('applies: long tag train_l4_scratch not named -> 0', RULES.stall_applies('train_l4_scratch', 4, st, tags, long_) == 0)
    st2, tags2 = RULES.parse_stall('4:200@train_l4_scratch')
    check('applies: long tag train_l4_scratch named -> 200', RULES.stall_applies('train_l4_scratch', 4, st2, tags2, long_) == 200)
    check('applies: named but validation tag stays 0', RULES.stall_applies('dev_l4', 4, *RULES.parse_stall('4:200@dev_l4'), long_) == 0)
    check('applies: off -> 0', RULES.stall_applies('train1024t600', 4, {}, set(), long_) == 0)
    check('applies: empty / None tag -> 0', RULES.stall_applies(None, 4, st, tags, long_) == 0)

    def cut_turn(series, n):
        c = RULES.StallCounter(n)
        for i, p in enumerate(series, 1):
            if c.feed(p):
                return i
        return None
    n = 5
    s1 = [0.0, 0.2, 0.2, 0.4] + [0.4] * 10            # last new best at turn 4 -> cut at 4 + 5 = 9
    check('counter: progress then 5 idle -> cut at turn 9', cut_turn(s1, n) == 9, cut_turn(s1, n))
    check('counter: no progress at all -> cut at turn 5', cut_turn([0.0] * 10, n) == 5, cut_turn([0.0] * 10, n))
    s2 = [0.2, 0.2, 0.2, 0.2, 0.3] + [0.3] * 3        # a new best on turn 5 resets: no cut within 8 turns
    check('counter: a new best on the 5th turn resets', cut_turn(s2, n) is None, cut_turn(s2, n))
    s3 = [0.4, 0.2, 0.4, 0.2, 0.4, 0.4]                # back to the old best is not progress -> cut at 1 + 5 = 6
    check('counter: drop and return to the old best is not progress', cut_turn(s3, n) == 6, cut_turn(s3, n))
    check('counter: N-1 idle turns are not cut', cut_turn([0.1] + [0.1] * 4, n) is None)


# ---------------------------------------------------------------- part B: a local env server
def post(port, path, obj, timeout=900):
    r = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(obj).encode(),
                               headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


def part_b(port, task, k):
    import lab_path
    root = lab_path.use()
    from chemlab.rl.experts import split_gold
    from chemlab.rl.tasks import resolve
    gold = split_gold(resolve(task)['gold'])
    tmp = tempfile.mkdtemp(prefix='chemlab_stall_')
    log = os.path.join(tmp, 'episodes.jsonl')
    cmd = [sys.executable, os.path.join(HERE, 'env_server.py'), '--port', str(port), '--n', '2', '--log', log, '--turn-rewards', '--graded',
           '--max-turns', '4:301', '--val-max-turns', '4:501', '--long-tags', 'train_l4_scratch,train_long2',
           '--stall-turns', '4:%d@train_l4_scratch' % k, '--fixed-start-tag', 'train_pre:0.5', '--rb-forced-pass-scale', '0.8',
           '--reply-style', 'compact', '--cmd-timeout-s', '120']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
    srv = subprocess.Popen(cmd, cwd=root, stdout=open(os.path.join(tmp, 'srv.log'), 'w'),
                           stderr=subprocess.STDOUT, env=env)
    print('env server pid %d, log %s' % (srv.pid, tmp), flush=True)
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

        def episode(tag, n_gold, n_idle):
            """returns (reset info, [(turn, P, done, info)], finish reply)"""
            r = post(port, '/reset', {'task_id': task, 'tag': tag})
            steps = []
            script = gold[:n_gold] + ['echo idle turn %d' % i for i in range(n_idle)]
            for i, c in enumerate(script, 1):
                o = post(port, '/step', {'ep': r['ep'], 'action': {'name': 'bash', 'arguments': {'command': c}}})
                steps.append((i, o.get('progress_score'), o['done'], o.get('info') or {}, o['obs'][-120:]))
                if o['done']:
                    break
            fin = post(port, '/finish', {'ep': r['ep'], 'stats': {'stop': 'env'}})
            return r, steps, fin

        def expected_cut(steps_p):
            best, run = 0.0, 0
            for i, p in steps_p:
                if p > best + 1e-9:
                    best, run = p, 0
                else:
                    run += 1
                if run >= k:
                    return i
            return None

        def rows():
            return [json.loads(x) for x in open(log)]

        # 1. validation tag: the gold (but its last command) then idle commands: never cut, whatever the gold's own gaps
        n_gold = len(gold) - 1
        r, steps, fin = episode('dev_l4', n_gold, k + 3)
        row = rows()[-1]
        check('dev: gold + idle not cut (%d turns, not done before /finish)' % len(steps),
              len(steps) == n_gold + k + 3 and not any(d for _, _, d, _, _ in steps), [(i, d) for i, _, d, _, _ in steps][-3:])
        check('dev: ends by /finish as forced_submit, no rb.stall', row['done_reason'] == 'forced_submit' and not (row.get('rb') or {}).get('stall'),
              row['done_reason'])
        dev_p = [p for _, p, _, _, _ in steps]
        first = next((i for i, p in enumerate(dev_p, 1) if p and p > 0), None)
        check('dev: the gold makes milestone progress (first on turn %s)' % first, first is not None and first <= n_gold, dev_p[:n_gold])
        n_gold = first or 1
        # 2. a training episode: the gold up to its first progress, then idle commands
        r, steps, fin = episode('train1024t600', n_gold, k + 3)
        last = steps[-1]
        # the P series the counter saw: the agent turns' P (the step that ended carries the forced submit's P, use the turn's own)
        # (the ending step's progress_score is the forced submit's P; the agent turn itself must have been no progress: -1)
        want = expected_cut([(i, p) for i, p, d, inf, _ in steps[:-1]] + [(last[0], -1.0)]) if last[2] else None
        row = rows()[-1]
        rb = row.get('rb') or {}
        check('train: progress first (best P %s), then cut by the stall stop on turn %s (P %s)' % (
              max(p for _, p, _, _, _ in steps[:-1]), want, [p for _, p, _, _, _ in steps]),
              want is not None and max(p for _, p, _, _, _ in steps[:-1]) > 0 and want == n_gold + k and last[0] == want and last[2] and last[3].get('stall') is True, (last[0], last[3]))
        check('train: episodes.jsonl done_reason stall, forced, rb.stall_turn = %s, rb.stall_n = %d' % (want, k),
              row['done_reason'] == 'stall' and row['forced'] is True and rb.get('stall') is True and rb.get('stall_turn') == want
              and rb.get('stall_n') == k and row['env_turns'] == want, {x: row.get(x) for x in ('done_reason', 'forced', 'env_turns')})
        check('train: the reply says why', 'no new milestone progress in %d turns' % k in last[4], last[4])
        check('train: the forced pass scale path (rb.forced True)', rb.get('forced') is True, rb.get('forced'))
        # 3. training episode from an expert prefix: only agent turns count, from the hand-over
        r, steps, fin = episode('train_pre', 0, k + 3)
        pt = (r.get('info') or {}).get('prefix_turns')
        row = rows()[-1]
        check('prefix: reset ran an expert prefix (prefix_turns %s)' % pt, bool(pt) and pt > 0, r.get('info'))
        check('prefix: cut at exactly %d agent turns (prefix not counted)' % k, steps[-1][0] == k and steps[-1][2]
              and row['done_reason'] == 'stall' and (row.get('rb') or {}).get('stall_turn') == k, [(i, p, d) for i, p, d, _, _ in steps])
        # 4. long tags: named -> cut, not named -> not cut
        r, steps, fin = episode('train_l4_scratch', 0, k + 2)
        check('long tag named after @ (train_l4_scratch): cut at turn %d' % k, steps[-1][0] == k and steps[-1][2], [(i, d) for i, _, d, _, _ in steps])
        r, steps, fin = episode('train_long2', 0, k + 2)
        check('long tag not named (train_long2): not cut', not any(d for _, _, d, _, _ in steps) and rows()[-1]['done_reason'] == 'forced_submit',
              rows()[-1]['done_reason'])
    finally:
        srv.terminate()                       # by PID (Popen), never pkill
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
        print('env server %d stopped (rc %s)' % (srv.pid, srv.returncode), flush=True)
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', action='store_true')
    ap.add_argument('--port', type=int, default=18993)
    ap.add_argument('--task', default='l4_wet_standard_s274754912')
    ap.add_argument('--k', type=int, default=8)   # > the default task's gold gap before its first progress (7 turns)
    a = ap.parse_args()
    part_a()
    if a.server:
        part_b(a.port, a.task, a.k)
    print('ALL OK' if ok else 'SOME FAILED')
    sys.exit(0 if ok else 1)
