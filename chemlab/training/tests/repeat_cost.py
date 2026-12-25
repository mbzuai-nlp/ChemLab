"""A read-only query repeated with an unchanged reply costs a little, inside the cap of the invalid penalty; help replies have their own length.   $LAB_PY tests/repeat_cost.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import turn_reward_env as RB
from chemlab.rl import reward as R
from chemlab.rl.env import ChemLabEnv


def run(script, repeat_cost=0.005, doc=12000, other=4000):
    """script: [(command, obs, n_inv_after, done)] -> per-turn rb dicts and the clip size set before each step."""
    env = RB.TurnRewardEnv.__new__(RB.TurnRewardEnv)
    env.reward_cfg = R.RewardConfig(); env.severe_mode = 'cancel'
    env.repeat_cost, env.doc_obs_chars, env.obs_chars, env.max_obs_chars = repeat_cost, doc, other, other
    env._rb = {'P': 0.0, 'paid_inv': 0.0, 'paid_minor': 0.0, 'frozen': False, 'turns': 0, 'sum_r': 0.0, 'sum_dP': 0.0, 'peek_s': 0.0,
               'n_repeat': 0, 'ro_seen': {}, 'paid_repeat': 0.0}
    class Ep: task = {'level': 4}; max_obs_chars = other
    env.ep = Ep()
    it = iter(script); cur = {}; caps = []
    def fake_step(self, a):
        cur['x'] = next(it); caps.append(self.ep.max_obs_chars)
        cmd, obs, ni, done = cur['x']
        parts = {'profile': 'staged', 'partial_blend': 0.0, 'passed': 0, 'time_penalty': 0.0} if done else None
        return obs, 0.0, done, ({'reward_parts': parts} if done else {})
    ChemLabEnv.step = fake_step
    env._counts = lambda: (cur['x'][2], 0, 0, 0)
    RB.peek_result = lambda ep: {}
    RB.blended_p = lambda res, cfg, lv: 0.0
    out = [env.step({'name': 'bash', 'arguments': {'command': c}})[3]['rb'] for c, *_ in script]
    return out, caps


ok = True
def check(name, cond, detail):
    global ok
    ok &= bool(cond)
    print('%-58s %s %s' % (name, 'OK' if cond else 'FAIL', detail))

A = 'chemlab describe mt_xpr204e'
s = [(A, 'D1', 0, False), (A, 'D1', 0, False), ('chemlab list', 'L', 0, False), (A, 'D2', 0, False), (A, 'D2', 0, False),
     ('chemlab run mt_xpr204e tare', 'ok', 0, False), (A, 'D2', 0, True)]
rb, caps = run(s)
pens = [round(x['pen_repeat'], 4) for x in rb]
check('repeats with unchanged reply cost 0.005; changed reply is free', pens == [0, 0.005, 0, 0, 0.005, 0, 0.005], pens)
check('a repeat never counts as invalid', all(x['n_invalid'] == 0 for x in rb), [x['n_invalid'] for x in rb])
check('documentation replies clip at 12k, others at 4k', caps == [12000, 12000, 12000, 12000, 12000, 4000, 12000], caps)
# shared cap: 8 invalid (0.08) then 6 repeats (0.03) -> total capped at 0.10
s = [('bad', 'x', 8, False), (A, 'D', 8, False)] + [(A, 'D', 8, False)] * 5 + [('bad2', 'y', 9, True)]
rb, _ = run(s)
tot = rb[-1]['sum_r']
check('invalid + repeat penalties share the 0.10 cap', abs(tot + 0.10) < 1e-9, 'return %.4f' % tot)
check('reference return with repeats', abs(RB.episode_return_of({'profile': 'staged', 'partial_blend': 0.0, 'passed': 0,
      'time_penalty': 0.0, 'invalid_penalty': 0.09, 'minor_penalty': 0.0, 'severe': 0}, repeat_paid=0.005 * 5) - tot) < 1e-9, '')
rb, _ = run([(A, 'D', 0, False), (A, 'D', 0, True)], repeat_cost=0.0)
check('repeat_cost 0: no cost (repeats still counted)', rb[-1]['pen_repeat'] == 0 and rb[-1]['n_repeat'] == 1, '')
check('pipes and status are read-only, run is not', RB.is_read_only_command('chemlab describe x | grep door')
      and RB.is_read_only_command('chemlab status x') and not RB.is_read_only_command('chemlab run x tare')
      and not RB.is_read_only_command('ls'), '')
print('ALL OK' if ok else 'SOME FAILED')
