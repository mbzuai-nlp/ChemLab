"""The plain turn rewards on scripted turns: minor and severe safety events, the invalid cap, the two severe modes.   $LAB_PY tests/turn_rewards.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import turn_reward_env as RB
from chemlab.rl import reward as R
from chemlab.rl.env import ChemLabEnv

def run(level, script, severe_mode='cancel'):
    """script: [(P_after, n_inv, n_minor, n_severe, done, parts_or_None)]"""
    env = RB.TurnRewardEnv.__new__(RB.TurnRewardEnv)
    env.reward_cfg = R.RewardConfig(); env.severe_mode = severe_mode
    env._rb = {'P': 0.0, 'paid_inv': 0.0, 'paid_minor': 0.0, 'frozen': False, 'turns': 0, 'sum_r': 0.0, 'sum_dP': 0.0, 'peek_s': 0.0}
    class Ep: task = {'level': level}
    env.ep = Ep()
    it = iter(script); cur = {}
    def fake_step(self, a):
        cur['x'] = next(it)
        P, ni, nm, ns, done, parts = cur['x']
        return '', 0.0, done, ({'reward_parts': parts} if done else {})
    ChemLabEnv.step = fake_step
    env._counts = lambda: (cur['x'][1], cur['x'][2], cur['x'][3], cur['x'][2] + cur['x'][3])
    RB.peek_result = lambda ep: {}
    RB.blended_p = lambda res, cfg, lv: cur['x'][0]
    rs = []
    for _ in script:
        rs.append(env.step('x')[3]['rb'])
    return rs

def parts_staged(P, passed, n_inv, minor, severe, tpen=0.0):
    cfg = R.RewardConfig()
    return {'profile': 'staged', 'partial_blend': P, 'passed': passed, 'time_penalty': tpen, 'invalid_penalty': min(cfg.invalid_cap, 0.01 * n_inv),
            'minor_penalty': min(cfg.minor_cap, 0.05 * minor), 'severe': severe, 'safety': bool(minor or severe), 'partial': P}

def parts_simple(P, passed, n_inv, safety, tpen=0.0):
    return {'profile': 'simple', 'partial': P, 'passed': passed, 'time_penalty': tpen, 'invalid_penalty': min(0.1, 0.01 * n_inv), 'safety': safety}

ok = True
def check(name, rs, parts, expect_turns=None, severe_mode='cancel'):
    global ok
    s = sum(x['turn_reward'] for x in rs)
    ref = RB.episode_return_of(parts, severe_mode=severe_mode)
    good = abs(s - ref) < 1e-9 and (expect_turns is None or all(abs(a - b) < 1e-9 for a, b in zip([x['turn_reward'] for x in rs], expect_turns)))
    ok &= good
    print('%-34s sum=%.4f ref=%.4f turns=%s %s' % (name, s, ref, [round(x['turn_reward'], 4) for x in rs], 'OK' if good else 'FAIL'))

# L4: progress 0.2 -> 0.5, a minor event at turn 3, 12 invalid commands overall (cap 0.1), pass with P 1.0 and time penalty 0.01
sc = [(0.2, 0, 0, 0, False, None), (0.5, 5, 0, 0, False, None), (0.5, 12, 1, 0, False, None), (1.0, 12, 1, 0, True, parts_staged(1.0, 1, 12, 1, 0, 0.01))]
check('L4 minor+invalid cap+pass', run(4, sc), sc[-1][5], [0.1, 0.15 - 0.05, -0.05 - 0.05, 0.25 + 0.5 - 0.01])
# L4 severe at turn 3 after progress 0.4: cancel -> return -0.2 - pens
sc = [(0.4, 1, 0, 0, False, None), (0.4, 1, 0, 0, False, None), (0.6, 1, 0, 1, True, parts_staged(0.6, 0, 1, 0, 1))]
check('L4 severe cancel', run(4, sc), sc[-1][5], [0.2 - 0.01, 0.0, -0.2 - 0.2])
check('L4 severe keep', run(4, sc, 'keep'), sc[-1][5], [0.2 - 0.01, 0.0, -0.2 + 0.1], severe_mode='keep')
# L2: partial 0.5 at turn 1, a spill at turn 2 (safety_zero), invalid at turn 3, end
sc = [(0.5, 0, 0, 0, False, None), (0.5, 0, 1, 0, False, None), (1.0, 1, 1, 0, False, None), (1.0, 1, 1, 0, True, parts_simple(1.0, 0, 1, True))]
check('L2 safety_zero', run(2, sc), sc[-1][5], [0.25, -0.25, -0.01, 0.0])
# L2 no events: partial 0 -> 0.5 -> 0.25 (undone) -> pass
sc = [(0.5, 0, 0, 0, False, None), (0.25, 0, 0, 0, False, None), (1.0, 0, 0, 0, True, parts_simple(1.0, 1, 0, False))]
check('L2 undo then pass', run(2, sc), sc[-1][5], [0.25, -0.125, 0.375 + 0.5])
print('ALL OK' if ok else 'SOME FAILED')
