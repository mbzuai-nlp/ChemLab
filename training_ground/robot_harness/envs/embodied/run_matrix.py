"""Embodied rows of the acceptance matrix through the harness's own runner inside the Isaac host (host.py /run_episode).

    python3 run_matrix.py --url http://127.0.0.1:18962 --results robot_harness/acceptance/results/<ts> \
        --agent react --profile shell --tasks l4_leak_hunt_1 [--agent_cfg JSON] [--budgets JSON] [--name scripted__react__shell]

Writes <results>/<name>/<task>/ (episode.json, steps.jsonl, frames/, viewer.html - the same layout core/runner.py writes for the
text backends, so acceptance/merge.py folds them in) and prints one line per episode.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from robot_harness.envs.embodied.client import EmbodiedEnvClient  # noqa: E402

REACT = {'base_url': 'http://127.0.0.1:30411/v1', 'model': 'Qwen3.5-4B', 'max_turns': 60, 'temperature': 0.7, 'top_p': 0.8, 'seed': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18960')
    ap.add_argument('--results', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--agent', default='react')
    ap.add_argument('--agent_cfg', default='')
    ap.add_argument('--profile', default='shell')
    ap.add_argument('--budgets', default='{}')
    ap.add_argument('--cmd_timeout_s', type=float, default=7200)
    ap.add_argument('--name', default='')
    ap.add_argument('--resume', default='', help='task:step,...')
    ap.add_argument('--gold_shim', default='auto', choices=['auto', 'on', 'off'])
    a = ap.parse_args()
    env = EmbodiedEnvClient(a.url)
    h = env.wait_up()
    name = a.name or '%s__%s__%s' % (h['executor'], a.agent, a.profile)
    acfg = json.loads(a.agent_cfg) if a.agent_cfg else (dict(REACT) if a.agent == 'react' else {})
    spec = {'name': name, 'agent': a.agent, 'agent_cfg': acfg, 'profile': a.profile, 'budgets': json.loads(a.budgets),
            'cmd_timeout_s': a.cmd_timeout_s}
    rs = dict(x.split(':') for x in a.resume.split(',') if x)
    for tid in [t for t in a.tasks.split(',') if t]:
        out_dir = os.path.abspath(os.path.join(a.results, name, tid))
        os.makedirs(out_dir, exist_ok=True)
        req = {'spec': spec, 'task_id': tid, 'out_dir': out_dir}
        if a.gold_shim != 'auto':
            req['gold_shim'] = a.gold_shim == 'on'
        if tid in rs:
            req['resume_step'] = int(rs[tid])
        t0 = time.time()
        try:
            ep = env._call('/run_episode', req)['episode']
        except Exception as exc:  # noqa: BLE001
            print('[matrix] %s %s ERROR %s' % (name, tid, exc), flush=True)
            continue
        print('[matrix] %s %s passed=%s score=%s commands=%s lab=%s codes=%s ended=%s wall=%.0f s' % (
            name, tid, ep.get('passed'), ep.get('score'), ep.get('commands'), ep.get('lab_time_s'), ep.get('failure_codes'),
            ep.get('ended'), time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
