"""The three switches of the plain form on scripted turns: refund_mode, pen_cap, forced_pass_scale (turn_reward_env.py).
Each case: the rewards after the refunds are as expected and add up to episode_return_of(parts, ...).
    $LAB_PY tests/refunds.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import turn_reward_env as RB
from chemlab.rl import reward as R
from chemlab.rl.env import ChemLabEnv

CFG = R.RewardConfig()


def run(level, script, refund_mode='final', pen_cap=None, forced_scale=1.0, forced_next=False, repeat_cost=0.0):
    """script: [dict(P, inv, minor=0, severe=0, done=False, parts=None, reason='submit', cmd='', obs='')] -> (rb dicts,
    per-turn rewards with the refunds applied to the turns they name)."""
    env = RB.TurnRewardEnv.__new__(RB.TurnRewardEnv)
    env.reward_cfg = CFG; env.severe_mode = 'cancel'
    env.refund_mode, env.pen_cap, env.forced_pass_scale, env.repeat_cost = refund_mode, pen_cap, forced_scale, repeat_cost
    env.doc_obs_chars = env.obs_chars = 0
    env.rb_forced_next = False
    env._rb = {'P': 0.0, 'paid_inv': 0.0, 'paid_minor': 0.0, 'frozen': False, 'turns': 0, 'sum_r': 0.0, 'sum_dP': 0.0,
               'peek_s': 0.0, 'n_repeat': 0, 'ro_seen': {}, 'paid_repeat': 0.0, 'pens': []}

    class Ep:
        task = {'level': level}
    env.ep = Ep()
    it = iter(script); cur = {}

    def fake_step(self, a):
        x = cur['x'] = next(it)
        info = {}
        if x.get('done'):
            info = {'reward_parts': x['parts'], 'done_reason': x.get('reason', 'submit')}
        return x.get('obs', ''), 0.0, bool(x.get('done')), info
    ChemLabEnv.step = fake_step
    env._counts = lambda: (cur['x']['inv'], cur['x'].get('minor', 0), cur['x'].get('severe', 0),
                           cur['x'].get('minor', 0) + cur['x'].get('severe', 0))
    RB.peek_result = lambda ep: {}
    RB.blended_p = lambda res, cfg, lv: cur['x']['P']
    rs, turns = [], []
    for x in script:
        if x.get('done') and forced_next:
            env.rb_forced_next = True
        rb = env.step({'name': 'bash', 'arguments': {'command': x.get('cmd', 'x')}})[3]['rb']
        rs.append(rb)
        for k, v in rb['refunds']:
            turns[k] += v
        turns.append(rb['turn_reward'])
    return rs, turns


def parts_staged(P, passed, n_inv, minor, severe, tpen=0.0):
    return {'profile': 'staged', 'partial_blend': P, 'passed': passed, 'time_penalty': tpen,
            'invalid_penalty': min(CFG.invalid_cap, 0.01 * n_inv), 'minor_penalty': min(CFG.minor_cap, 0.05 * minor),
            'severe': severe, 'safety': bool(minor or severe), 'partial': P}


def parts_simple(P, passed, n_inv, safety, tpen=0.0):
    return {'profile': 'simple', 'partial': P, 'passed': passed, 'time_penalty': tpen,
            'invalid_penalty': min(0.1, 0.01 * n_inv), 'safety': safety}


ok = True


def check(name, res, parts, expect_turns, expect_refunds=None, **ref_kw):
    global ok
    rs, turns = res
    s = sum(turns)
    ref = RB.episode_return_of(parts, **ref_kw)
    good = (abs(s - ref) < 1e-9 and abs(rs[-1]['sum_r'] - s) < 1e-9 and len(turns) == len(expect_turns)
            and all(abs(a - b) < 1e-9 for a, b in zip(turns, expect_turns)))
    if expect_refunds is not None:
        got = rs[-1]['refunds']
        good &= len(got) == len(expect_refunds) and all(k == k2 and abs(v - v2) < 1e-9 for (k, v), (k2, v2) in zip(got, expect_refunds))
    ok &= good
    print('%-58s G0=%.4f ref=%.4f turns=%s refunds=%s %s' % (name, s, ref, [round(t, 4) for t in turns],
                                                            [[k, round(v, 4)] for k, v in rs[-1]['refunds']], 'OK' if good else 'FAIL'))


# ---- the floor, P 0.0667, penalties 0.09 / 0.09 / 0.07 -> -0.2167 -> floor -0.2
P = 0.2 / 3
sc = [dict(P=P, inv=4, minor=1), dict(P=P, inv=8, minor=2), dict(P=P, inv=10, minor=3),
      dict(P=P, inv=10, minor=3, done=True, parts=parts_staged(P, 0, 10, 3, 0))]
need = -0.2 - (0.5 * P - 0.25)
check('final: excess on the final turn', run(4, sc), sc[-1]['parts'],
      [0.5 * P - 0.09, -0.09, -0.07, need], [])
check('penalties: excess shrinks turn 2 (most recent penalty)', run(4, sc, refund_mode='penalties'), sc[-1]['parts'],
      [0.5 * P - 0.09, -0.09, -0.07 + need, 0.0], [[2, need]])
# a larger excess spills over two penalty turns: P 0, pens 0.10 / 0.10 / 0.05 (-0.25) -> 0.05 back: turn 2 all 0.05
sc2 = [dict(P=0.0, inv=5, minor=1), dict(P=0.0, inv=10, minor=2), dict(P=0.0, inv=10, minor=3), dict(P=0.0, inv=10, minor=3,
       done=True, parts=parts_staged(0.0, 0, 10, 3, 0))]
check('penalties: P 0, -0.25 -> -0.2 from the latest penalty turns', run(4, sc2, refund_mode='penalties'), sc2[-1]['parts'],
      [-0.10, -0.10, 0.0, 0.0], [[2, 0.05]])
# the final turn's own penalty is refunded first (it is the most recent)
sc3 = [dict(P=0.0, inv=5, minor=1), dict(P=0.0, inv=10, minor=2), dict(P=0.0, inv=10, minor=3, done=True,
       parts=parts_staged(0.0, 0, 10, 3, 0))]
check('penalties: the final turn pays its own penalty back first', run(4, sc3, refund_mode='penalties'), sc3[-1]['parts'],
      [-0.10, -0.10, 0.0], [])

# ---- penalty cap (0.02 + 0.25 * sum 0.5 dP) for episodes that do not pass
cap = (0.02, 0.25)
c1 = 0.02 + 0.25 * 0.5 * P                               # 0.02833: penalties 0.25 -> 0.02833, refund 0.2217 latest first
check('cap, no pass: penalties 0.25 -> 0.0283 (turn 2, 1 all back, turn 0 part)',
      run(4, sc, refund_mode='penalties', pen_cap=cap), sc[-1]['parts'],
      [0.5 * P - c1, 0.0, 0.0, 0.0], [[0, 0.09 - c1], [1, 0.09], [2, 0.07]], pen_cap=cap)
scp = [dict(P=0.4, inv=2), dict(P=0.6, inv=6, minor=1), dict(P=1.0, inv=6, minor=1, done=True, parts=parts_staged(1.0, 1, 6, 1, 0, 0.01))]
check('cap: a passed episode is not capped', run(4, scp, refund_mode='penalties', pen_cap=cap), scp[-1]['parts'],
      [0.2 - 0.02, 0.1 - 0.04 - 0.05, 0.2 + 0.5 - 0.01], [], pen_cap=cap)
scs = [dict(P=0.4, inv=4), dict(P=0.4, inv=8, minor=1, severe=1, done=True, parts=parts_staged(0.4, 0, 8, 1, 1))]
check('cap: a severe episode is not capped', run(4, scs, refund_mode='penalties', pen_cap=cap), scs[-1]['parts'],
      [0.2 - 0.04, -0.2 - 0.2 - 0.04 - 0.05], [], pen_cap=cap)
scl = [dict(P=0.5, inv=1), dict(P=0.5, inv=4, minor=1), dict(P=0.5, inv=5, minor=1, done=True, parts=parts_simple(0.5, 0, 5, True))]
check('cap: L2 with a spill (progress taken back) pays at most 0.02', run(2, scl, refund_mode='penalties', pen_cap=cap),
      scl[-1]['parts'], [0.25 - 0.01, -0.25 - 0.03 + 0.02, 0.0], [[1, 0.02]], pen_cap=cap)
# repeat cost counts as a penalty: L4, 3 read-only repeats (0.005 each) + 2 invalid, P 0.2, no pass
ro = 'chemlab list'
scr = [dict(P=0.2, inv=0, cmd=ro, obs='a'), dict(P=0.2, inv=0, cmd=ro, obs='a'), dict(P=0.2, inv=1, cmd=ro, obs='a'),
       dict(P=0.2, inv=2, cmd=ro, obs='a'), dict(P=0.2, inv=2, done=True, parts=parts_staged(0.2, 0, 2, 0, 0))]
c2 = 0.02 + 0.25 * 0.1                                   # 0.045; paid 0.005 + 0.015 + 0.015 = 0.035 (< cap): untouched
check('cap: repeat cost counted, under the cap -> untouched', run(4, scr, 'penalties', cap, repeat_cost=0.005),
      scr[-1]['parts'], [0.1, -0.005, -0.015, -0.015, 0.0], [], pen_cap=cap, repeat_paid=0.015)
scr2 = scr[:-1] + [dict(P=0.2, inv=4, cmd=ro, obs='a'), dict(P=0.2, inv=4, done=True, parts=parts_staged(0.2, 0, 4, 0, 0))]
# paid 0.005 + 0.015 + 0.015 + 0.025 = 0.06 > 0.045: 0.015 back from turn 4 (0.025 -> 0.01)
check('cap: repeat + invalid over the cap -> latest turn shrunk', run(4, scr2, 'penalties', cap, repeat_cost=0.005),
      scr2[-1]['parts'], [0.1, -0.005, -0.015, -0.015, -0.01, 0.0], [[4, 0.015]], pen_cap=cap, repeat_paid=0.02)

# ---- forced pass x 0.8
scf = [dict(P=0.5, inv=0), dict(P=1.0, inv=0, done=True, parts=parts_staged(1.0, 1, 0, 0, 0))]
check('voluntary submit: full pass bonus 0.5', run(4, scf, forced_scale=0.8), scf[-1]['parts'], [0.25, 0.25 + 0.5], [])
check('forced submit (server /finish): bonus 0.4', run(4, scf, forced_scale=0.8, forced_next=True), scf[-1]['parts'],
      [0.25, 0.25 + 0.4], [], forced=True, forced_pass_scale=0.8)
sct = [dict(P=0.5, inv=0), dict(P=1.0, inv=0, done=True, reason='turn_cap', parts=parts_staged(1.0, 1, 0, 0, 0))]
check('env turn cap: bonus 0.4', run(4, sct, forced_scale=0.8), sct[-1]['parts'], [0.25, 0.25 + 0.4], [],
      forced=True, forced_pass_scale=0.8)
check('scale 1.0 (default): forced submit keeps 0.5', run(4, scf, forced_next=True), scf[-1]['parts'], [0.25, 0.75], [])
print('ALL OK' if ok else 'SOME FAILED')
