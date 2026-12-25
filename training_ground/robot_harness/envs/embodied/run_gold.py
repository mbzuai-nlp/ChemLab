"""Gold replay through the embodied host, turn by turn (the gold agent of the acceptance matrix, embodied side).

    python3 run_gold.py --url http://127.0.0.1:18960 --tasks l4_ed_desalt_1,... --out RESULTS.jsonl [--no_shim]

Each task: /reset (gold_shim on: the embodied-gold plug-in chain, as every sweep ran the golds), the gold's shell turns one per /step
(the same split the text harness's gold agent uses: rl.experts.split_gold), then submit.  One JSON line per task: passed, score,
turns, lab time, wall, executor calls, failure codes, and the host's episode summary.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from robot_harness.envs.embodied.client import EmbodiedEnvClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18960')
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no_shim', action='store_true')
    ap.add_argument('--resume', default='', help='task:step,... start these tasks from that recorded checkpoint (host --ckpt_resume)')
    a = ap.parse_args()
    env = EmbodiedEnvClient(a.url)
    print(env.wait_up(), flush=True)
    for tid in [t for t in a.tasks.split(',') if t]:
        t0 = time.time()
        turns = env._call('/gold', {'task_id': tid})['turns']
        rs = dict(x.split(':') for x in a.resume.split(',') if x)
        env.reset(tid, gold_shim=not a.no_shim, **({'resume_step': int(rs[tid])} if tid in rs else {}))
        codes, n_calls, last = {}, 0, None
        for k, c in enumerate(turns):
            obs, r, done, info = env.step({'name': 'bash', 'arguments': {'command': c}})
            for p in info.get('physical') or []:
                n_calls += 1
                if not p['ok']:
                    codes[p['code']] = codes.get(p['code'], 0) + 1
            print('[gold] %s turn %d/%d exit=%s lab=%s phys=%d %s' % (tid, k + 1, len(turns), info.get('exit'), info.get('lab_time_s'),
                                                                     len(info.get('physical') or []), codes or ''), flush=True)
            last = (obs, r, done, info)
            if done or '[the shell ended' in obs:      # the gold script itself ends here (`exit` in the gold), as lab.sh(gold) would
                break
        if not (last and last[2]):
            obs, r, done, info = env.step({'name': 'submit', 'arguments': {}})
        fin = env.finish()
        s = fin.get('summary') or {}
        row = {'task': tid, 'agent': 'gold', 'backend': s.get('executor'), 'gestures': s.get('gestures'), 'gold_shim': not a.no_shim,
               'passed': s.get('passed'), 'score': s.get('score'), 'turns': s.get('turns'), 'lab_time_s': s.get('lab_time_s'),
               'wall_s': round(time.time() - t0, 1), 'executor_calls': s.get('executor_calls'), 'failed_by_code': s.get('failed_by_code'),
               'all_ok': s.get('all_ok'), 'resume': s.get('resume'), 'carried_calls': s.get('carried_calls'),
               'live_calls': s.get('live_calls'), 'failed_checks': s.get('failed_checks'), 'summary': s}
        with open(a.out, 'a') as f:
            f.write(json.dumps(row, default=str) + '\n')
        print('[gold] %s passed=%s score=%s calls=%s failed=%s wall=%.0f s' % (tid, row['passed'], row['score'], row['executor_calls'],
                                                                              row['failed_by_code'], row['wall_s']), flush=True)


if __name__ == '__main__':
    main()
