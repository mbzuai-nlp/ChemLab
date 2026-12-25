"""The graded form on scripted turns (the lab, the progress and the grader are stand-ins): 0.5 q + 0.5 pass, a forced ending, the
progress reward and its end, severe and minor safety events with their notice, repeats, the cap on penalties, loops, L1 to L3.
    $LAB_PY tests/graded_reward.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import quality
import turn_reward_env as RB
from chemlab.rl import reward as R
from chemlab.rl.env import ChemLabEnv

CFG = R.RewardConfig()
ok = True
F = '\n[exit %s | lab time 0:01:00 of 2:00:00]'


def run(level, script, w_proc=0.2, forced_next=False, pen_cap=(0.02, 0.25), q=None, loop_n=5):
    """script: [dict(P, inv=0, minor=0, severe=0, ev=[events added this turn], cmd, obs, exit=0, dt=0, done, parts, reason)]
    -> (rb dicts, turn rewards after refunds, observations, grade calls)."""
    env = RB.TurnRewardEnv.__new__(RB.TurnRewardEnv)
    env.reward_cfg = CFG
    env.severe_mode = 'cancel'
    env.refund_mode, env.pen_cap, env.forced_pass_scale, env.repeat_cost = 'penalties', pen_cap, 0.8, 0.005
    env.doc_obs_chars = env.obs_chars = 0
    env.graded, env.process_weight, env.loop_turns, env.say_notices = True, w_proc, loop_n, True
    env.rb_forced_next = False
    import episode_rules as RULES
    env._rb = {'P': 0.0, 'paid_inv': 0.0, 'paid_minor': 0.0, 'frozen': False, 'turns': 0, 'sum_r': 0.0, 'sum_dP': 0.0,
               'peek_s': 0.0, 'n_repeat': 0, 'ro_seen': {}, 'paid_repeat': 0.0, 'pens': [], 'rep': RULES.RepeatTracker(),
               'loop': RULES.LoopDetector(loop_n), 'rep_kinds': {'ro': 0, 'refused': 0}, 'notices': 0, 'q': None,
               'w_proc': float(w_proc)}
    events = []

    class Ep:
        task = {'level': level, 'id': 'l4_fake_s1001'}
        lab = None

        def events(self):
            return list(events)
    env.ep = Ep()
    it = iter(script)
    cur = {}
    calls = []

    def fake_step(self, a):
        x = cur['x'] = next(it)
        events.extend(x.get('ev', []))
        info = {'exit': x.get('exit', 0), 'dt_lab_s': x.get('dt', 0.0)}
        if x.get('done'):
            info.update(reward_parts=x['parts'], done_reason=x.get('reason', 'submit'))
        return x.get('obs', 'ok' + F % x.get('exit', 0)), 0.0, bool(x.get('done')), info
    ChemLabEnv.step = fake_step
    env._counts = lambda: (cur['x'].get('inv', 0), cur['x'].get('minor', 0), cur['x'].get('severe', 0),
                           cur['x'].get('minor', 0) + cur['x'].get('severe', 0))
    RB.peek_result = lambda ep: {'progress': cur['x']['P'], 'progress_start': 0.0}
    RB.blended_p = lambda res, cfg, lv: cur['x']['P']

    def grade(task, lab):
        calls.append(task['id'])
        return None if q == 'none' else {'q': q, 'kind': 'test', 'parts': {}}
    quality.grade = grade
    rs, turns, obs = [], [], []
    for x in script:
        if x.get('done') and forced_next:
            env.rb_forced_next = True
        o, _, _, info = env.step({'name': 'bash', 'arguments': {'command': x.get('cmd', 'chemlab do %d' % len(rs))}})
        rb = info['rb']
        rs.append(rb)
        obs.append(o)
        for k, v in rb['refunds']:
            turns[k] += v
        turns.append(rb['turn_reward'])
    return rs, turns, obs, calls


def staged(P, passed, partial=None, tpen=0.0, severe=0):
    return {'profile': 'staged', 'passed': passed, 'partial': P if partial is None else partial, 'progress_gain': P,
            'score_gain': P, 'time_penalty': tpen, 'severe': severe, 'partial_blend': P}


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-80s %s %s' % (name, 'OK' if cond else 'FAIL', extra))


def near(a, b):
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b)) and len(a) == len(b)


# q integration
sc = [dict(P=0.5), dict(P=1.0, done=True, parts=staged(1.0, 1))]
rs, t, _, calls = run(4, sc, q=0.9)
check('q: own submit, passed: 0.2 dP per turn + 0.5 q + 0.5 pass', near(t, [0.1, 0.1 + 0.45 + 0.5]) and calls == ['l4_fake_s1001']
      and abs(rs[-1]['q'] - 0.9) < 1e-9 and abs(rs[-1]['outcome'] - 0.95) < 1e-9 and abs(rs[-1]['process'] - 0.2) < 1e-9, t)
rs, t, _, _ = run(4, sc, q=0.9, w_proc=0.0)
check('annealed (task, start): no process reward, outcome unchanged', near(t, [0.0, 0.95]) and rs[-1]['w_proc'] == 0.0, t)
rs, t, _, _ = run(4, sc, q=1.0, forced_next=True)
check('forced ending that passed: pass half x 0.8 (0.4), q graded', near(t, [0.1, 0.1 + 0.5 + 0.4]) and rs[-1]['forced'], t)
sct = [dict(P=0.5), dict(P=1.0, done=True, reason='turn_cap', parts=staged(1.0, 1))]
rs, t, _, _ = run(4, sct, q=1.0)
check('env turn cap counts as forced (x 0.8)', near(t, [0.1, 0.1 + 0.9]), t)
scn = [dict(P=0.3), dict(P=0.3, done=True, parts=staged(0.3, 0))]
rs, t, _, _ = run(4, scn, q=0.4, forced_next=True)
check('forced ending, not passed: 0.5 q only', near(t, [0.06, 0.2]), t)
scs = [dict(P=0.6, done=True, parts=staged(0.6, 0, partial=0.7))]
rs, t, _, _ = run(4, scs, q='none')
check('no adapter: q = the task score', abs(rs[-1]['q'] - 0.7) < 1e-9 and near(t, [0.12 + 0.35]), t)
# severe
scv = [dict(P=0.5), dict(P=0.5, severe=1, done=True, reason='safety', parts=staged(0.5, 0, severe=1))]
rs, t, _, calls = run(4, scv, q=0.9)
check('severe: -0.2, process credit taken back, q not graded', near(t, [0.1, -0.1 - 0.2]) and calls == [], t)
# minor safety + notice
ev = {'kind': 'safety', 'rule': 'open_corrosive_or_toxic_outside_hood', 'container': 'bottle_x', 't': 1}
scm = [dict(P=0.2), dict(P=0.2, minor=1, ev=[ev]), dict(P=0.2, minor=1), dict(P=0.2, minor=1, done=True, parts=staged(0.2, 0))]
rs, t, o, _ = run(4, scm, q=0.5, pen_cap=None)
check('minor safety: -0.05 on its turn', near(t, [0.04, -0.05, 0.0, 0.25]), t)
check('lab notice appended to that turn only (text from world/safety.py)',
      o[1].endswith('\nlab notice: an open corrosive or toxic container outside the fume hood (bottle_x); see chemlab safety')
      and 'lab notice' not in o[0] + o[2] + o[3] and rs[-1]['notices'] == 1, o[1][-140:])
check('notice comes after the footer, the reply itself untouched', o[1].startswith('ok\n[exit 0 | lab time'))
# repeats
scr = [dict(P=0.0, cmd='chemlab status gc', obs='idle' + F % 0), dict(P=0.0, cmd='chemlab status gc', obs='idle' + F % 0),
       dict(P=0.0, cmd='chemlab run gc --x', exit=2, inv=1), dict(P=0.0, cmd='chemlab run gc --x', exit=2, inv=2),
       dict(P=0.0, cmd='chemlab pipette a b', inv=2), dict(P=0.0, cmd='chemlab pipette a b', inv=2),
       dict(P=0.0, inv=2, done=True, parts=staged(0.0, 0))]
rs, t, _, _ = run(4, scr, q=0.0, pen_cap=None)
check('repeat: read-only unchanged -0.005, refused resend -0.005 on top of its invalid -0.01, pipetting again free',
      near(t, [0.0, -0.005, -0.01, -0.015, 0.0, 0.0, 0.0]) and rs[-1]['rep_kinds'] == {'ro': 1, 'refused': 1}, t)
# penalty cap
rs, t, _, _ = run(4, scr, q=0.0, pen_cap=(0.02, 0.25))
check('cap 0.02 + 0.25 x 0 for a failed episode: 0.03 paid -> 0.02, most recent first', abs(sum(t) + 0.02) < 1e-9
      and near(t, [0.0, -0.005, -0.01, -0.005, 0.0, 0.0, 0.0]), t)
scp = [dict(P=0.5, inv=5), dict(P=1.0, inv=10, done=True, parts=staged(1.0, 1))]
rs, t, _, _ = run(4, scp, q=1.0)
check('a passed episode is not capped', near(t, [0.1 - 0.05, 0.1 - 0.05 + 1.0]), t)
# loop flag
scl = [dict(P=0.0, cmd='chemlab status gc', obs='busy' + F % 0)] * 5
rs, _, _, _ = run(4, scl, q=0.0)
check('loop flag on the 5th identical turn (no lab time, same reply)', [r['loop'] for r in rs] == [False] * 4 + [True])
# L2 unchanged profile
sc2 = [dict(P=0.5), dict(P=1.0, done=True, parts={'profile': 'simple', 'passed': 1, 'partial': 1.0, 'time_penalty': 0.0})]
rs, t, _, calls = run(2, sc2, q=0.9)
check('L2: 0.5 partial (as dP) + 0.5 pass, no q', near(t, [0.25, 0.25 + 0.5]) and calls == [] and rs[-1]['q'] is None, t)
print('ALL OK' if ok else 'SOME FAILED')
