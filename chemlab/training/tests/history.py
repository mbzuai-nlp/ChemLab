"""chemlab history and chemlab safety in a running L4 task: past turns with the numbers the short old turns show, the full reply of a
turn, a search, the rules; they count as read-only queries.   $LAB_PY tests/history.py [TASK]
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
import turn_reward_env as RB
import episode_rules as RULES

TID = sys.argv[1] if len(sys.argv) > 1 else 'l4_acid_insoluble_s881'
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-70s %s %s' % (name, 'OK' if cond else 'FAIL', extra))


RB.TurnRewardEnv.graded = True
e = RB.TurnRewardEnv(mode='bash', max_obs_chars=4000, ref_lab_times='registry', max_turns={4: 501})
e.reset(TID)
step = lambda c: e.step({'name': 'bash', 'arguments': {'command': c}})
o1, _, _, i1 = step('chemlab list')
o2, _, _, i2 = step('echo hello-marker')
o3, _, _, i3 = step('chemlab history')
check('history lists past turns with the env turn numbers', i1['turn'] == 1 and i2['turn'] == 2
      and ' 1 ' in o3 and 'hello-marker' in o3 and 'chemlab list' in o3, o3[:300])
o4, _, _, _ = step('chemlab history 1')
check('history N: the full reply of turn N', o4.startswith('turn 1') and o1.split('\n')[0][:40] in o4, o4[:200])
o5, _, _, _ = step('chemlab history --grep hello')
check('history --grep finds the marker', 'turn 2' in o5, o5[:200])
o6, _, _, i6 = step('chemlab safety')
check('chemlab safety answers (exit 0) and lists the rules', i6['exit'] == 0 and 'fume hood' in o6, o6[:300])
o7, _, _, i7 = step('chemlab security')
check('chemlab security is an alias', i7['exit'] == 0 and 'fume hood' in o7)
check('history / safety count as read-only queries', RULES.is_read_only('chemlab history 3') and RULES.is_read_only('chemlab safety'))
o8, _, _, i8 = step('chemlab safety')
check('an unchanged repeated chemlab safety costs the 0.005 read-only repeat', i8['rb']['repeat'] == 'ro')
e.close()
print('ALL OK' if ok else 'SOME FAILED')
