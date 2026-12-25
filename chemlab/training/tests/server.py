"""The environment server from end to end with --turn-rewards --graded, three tasks and a curriculum:   $LAB_PY tests/server.py [FOLDER]
  the episodes of a group share one (task, start); a group is counted when it is complete; the progress reward goes off for a
  (task, start) that passes often enough; five times the same command -> the episode ends, graded; an episode that broke is not counted;
  the L1 to L3 check runs only when it is due, once a task; the turn rewards add up to the return in episodes.jsonl
"""
import json, os, subprocess, sys, tempfile, time, urllib.request
TR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='chemlab_server_')
os.makedirs(D, exist_ok=True)
A, B, L1 = 'l4_acid_insoluble_s881', 'l4_crystal_identity_s197', 'l1_ta_dsc2500__close-lid'
json.dump({A: 4, B: 4, L1: 1}, open(D + '/pool.json', 'w'))
json.dump({'hist': {'%s|0' % B: [0.5]}, 'earliest': {}, 'retired': []}, open(D + '/cur_init.json', 'w'))
LOG = D + '/episodes.jsonl'
for f in (LOG, D + '/curriculum.jsonl', D + '/curriculum.json'):
    if os.path.exists(f):
        os.remove(f)
PORT = 18977
URL = 'http://127.0.0.1:%d' % PORT
srv = subprocess.Popen([sys.executable, TR + '/env_server.py', '--port', str(PORT), '--n', '6', '--log', LOG, '--turn-rewards', '--graded',
                        '--pool', D + '/pool.json', '--curriculum-init', D + '/cur_init.json', '--forget-every', '40',
                        '--forget-first', '0', '--max-turns', '1:101,2:151,3:151,4:301', '--val-max-turns', '1:101,2:151,3:151,4:501',
                        '--long-tags', 'train_l4_scratch', '--repeat-cost', '0.005', '--rb-refund-mode', 'penalties',
                        '--rb-pen-cap', '0.02,0.25', '--rb-forced-pass-scale', '0.8', '--curriculum-ladder', '0,0.25,0.5,0.75',
                        '--cmd-timeout-s', '30'], stdout=open(D + '/server.log', 'w'), stderr=subprocess.STDOUT)
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-76s %s %s' % (name, 'OK' if cond else 'FAIL', extra), flush=True)


def post(path, obj):
    req = urllib.request.Request(URL + path, data=json.dumps(obj).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def run_ep(tid, tag, group=None, n=2, cmds=(), stats=None, gs=None):
    r = post('/reset', {'task_id': tid, 'tag': tag, 'group': group, 'n': n, 'global_steps': gs})
    if r.get('skip'):
        return r, None
    ep, total, done, last = r['ep'], 0.0, False, None
    for c in cmds:
        s = post('/step', {'ep': ep, 'action': {'name': 'bash', 'arguments': {'command': c}}})
        total += s['turn_reward'] + sum(v for _, v in s.get('turn_refunds') or [])
        last = s
        if s['done']:
            done = True
            break
    f = post('/finish', {'ep': ep, 'stats': stats or {'stop': 'env' if done else 'turn_cap'}})
    total += f.get('turn_reward') or 0.0
    total += sum(v for _, v in f.get('turn_refunds') or [])
    return r, dict(total=total, last=last, fin=f)


try:
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + '/health', timeout=2)
            break
        except Exception:
            time.sleep(1)
    # prefix-slot group: one (task, start) per uid, start > 0, gold task
    r1, e1 = run_ep(A, 'train', group='G1', cmds=['ls'])
    r2, e2 = run_ep(A, 'train', group='G1', cmds=['pwd'], stats={'stop': 'hang_guard'})
    s1, s2 = r1['info'], r2['info']
    check('group G1: both episodes on the same (task, start), start > 0 (prefix slot)',
          s1['task_id'] == s2['task_id'] and s1['start_frac'] == s2['start_frac'] and s1['start_frac'] > 0, (s1['task_id'], s1['start_frac']))
    # scratch group on B: annealed by the init state (last group 0.5 > 0.3)
    r3, e3 = run_ep(A, 'train_l4_scratch', group='G2', cmds=['ls'])
    r4, e4 = run_ep(A, 'train_l4_scratch', group='G2', cmds=['ls'])
    check('scratch group: start 0', r3['info']['start_frac'] == 0.0 and r4['info']['task_id'] == r3['info']['task_id'])
    rB = None
    for i in range(12):                     # scratch groups of one episode until the curriculum draws B (annealed pair)
        rx, ex = run_ep(A, 'train_l4_scratch', group='GB%d' % i, n=1, cmds=['ls'])
        if rx['info']['task_id'] == B:
            rB = rx
            break
    # loop termination
    r5, e5 = run_ep(A, 'check', cmds=['chemlab status'] * 6)
    check('loop: done on the 5th identical /step, done_reason loop', e5['last']['done'] and e5['last']['info'].get('done_reason') == 'loop'
          and e5['last']['info'].get('loop') and e5['fin']['done_reason'] == 'loop', e5['last']['info'])
    # forgetting check
    sk1, _ = run_ep(L1, 'dev_l13', gs=101, cmds=['ls'])
    sk2, e7 = run_ep(L1, 'dev_l13', gs=120, cmds=['ls'])
    sk3, _ = run_ep(L1, 'dev_l13', gs=120, cmds=['ls'])
    check('dev_l13: skipped at 101, one episode at 120, the second session skipped',
          sk1.get('skip') and not sk2.get('skip') and sk3.get('skip'))
    time.sleep(1)
    eps = [json.loads(l) for l in open(LOG)]
    by = {e['ep']: e for e in eps}
    for name, r, e in (('G1 a', r1, e1), ('G1 b (infra)', r2, e2), ('G2 a', r3, e3), ('loop', r5, e5), ('forget', sk2, e7)):
        row = by[r['ep']]
        check('%s: sum of turn rewards == rb return' % name, abs(e['total'] - row['rb']['return']) < 1e-9,
              (round(e['total'], 6), row['rb']['return']))
    check('infra flag in episodes.jsonl (hang guard) and in /finish', by[r2['ep']]['infra'] and e2['fin']['infra']
          and not by[r1['ep']]['infra'])
    g2task = r3['info']['task_id']
    w2 = by[r3['ep']]['rb']['w_proc']
    check('annealing: w_proc 0 for (B, 0) (init last group 0.5), 0.2 otherwise',
          w2 == (0.0 if g2task == B else 0.2) and by[r1['ep']]['rb']['w_proc'] == 0.2, (g2task, w2))
    check('annealing: the drawn (B, 0) episode runs with w_proc 0', rB is not None and by[rB['ep']]['rb']['w_proc'] == 0.0)
    check('q graded on the forced loop ending and on the episode end', by[r5['ep']]['rb'].get('q') is not None
          and by[r5['ep']]['done_reason'] == 'loop' and by[r5['ep']]['forced'])
    recs = [json.loads(l) for l in open(D + '/curriculum.jsonl')]
    g1 = [x for x in recs if x['requested'] == A and x['start'] > 0]
    check('curriculum: G1 recorded once complete; the infra episode not counted (counted 1 < 2 -> no rate)',
          len(g1) == 1 and g1[0]['counted'] == 1 and 'rate' not in g1[0], g1)
    g2 = [x for x in recs if x['start'] == 0.0 and x['level'] == 4 and x['n'] == 2]
    st = json.load(open(D + '/curriculum.json'))
    check('curriculum: G2 recorded (2 counted, rate 0) and persisted',
          len(g2) == 1 and g2[0]['counted'] == 2 and g2[0]['rate'] == 0.0 and '%s|0' % g2task in st['hist'], g2)
finally:
    srv.terminate()
    srv.wait(30)
print('ALL OK' if ok else 'SOME FAILED')
