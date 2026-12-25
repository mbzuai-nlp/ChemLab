"""The graded form on real tasks: the recorded solution, then submit -> q 1, passed, outcome 1; submit at once -> q 0, outcome 0; five
times the same command while the lab stands still -> loop.   $LAB_PY tests/grade_solutions.py [TASK ...]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import turn_reward_env as RB

TIDS = sys.argv[1:] or ['l4_acid_insoluble_s881', 'l4_ce_benzoate_addition_s119', 'l4_crystal_identity_s197']
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-70s %s %s' % (name, 'OK' if cond else 'FAIL', extra))


def env():
    RB.TurnRewardEnv.graded = True
    RB.TurnRewardEnv.refund_mode, RB.TurnRewardEnv.pen_cap, RB.TurnRewardEnv.forced_pass_scale = 'penalties', (0.02, 0.25), 0.8
    RB.TurnRewardEnv.repeat_cost = 0.005
    return RB.TurnRewardEnv(mode='bash', max_obs_chars=4000, ref_lab_times='registry', max_turns={4: 501})


for tid in TIDS:
    e = env()
    e.reset(tid, start_frac=1.0)
    o, r, d, info = e.step({'name': 'submit', 'arguments': {}})
    rb = info['rb']
    check('%s gold: q 1, passed, outcome 1' % tid, d and abs((rb.get('q') or 0) - 1.0) < 1e-6 and info['result']['passed']
          and abs(rb['outcome'] - 1.0) < 1e-9, (rb.get('q'), rb.get('q_kind'), rb.get('outcome'), info['result']['passed']))
    e.close()
    e = env()
    e.reset(tid)
    o, r, d, info = e.step({'name': 'submit', 'arguments': {}})
    check('%s empty: q 0, outcome 0' % tid, d and (info['rb'].get('q') or 0) == 0 and info['rb']['outcome'] == 0,
          (info['rb'].get('q'), info['rb'].get('q_kind')))
    e.close()
e = env()
e.reset(TIDS[0])
loops = []
for _ in range(5):
    o, r, d, info = e.step({'name': 'bash', 'arguments': {'command': 'chemlab status'}})
    loops.append(info['rb']['loop'])
check('real replies: loop on the 5th chemlab status', loops == [False] * 4 + [True], loops)
check('real replies: repeats of the unchanged status cost 0.005 each', info['rb']['rep_kinds']['ro'] == 4, info['rb']['rep_kinds'])
e.close()
print('ALL OK' if ok else 'SOME FAILED')
