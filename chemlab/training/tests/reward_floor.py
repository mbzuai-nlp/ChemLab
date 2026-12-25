"""No episode without a severe event returns less than -0.2; a severe one can.  Same scripted turns as turn_rewards.py.   $LAB_PY tests/reward_floor.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab_path
lab_path.use()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import turn_rewards as U                                  # reuse run / parts_staged (its own checks run silently)
import turn_reward_env as RB

ok = True
def check(name, rs, parts, expect_turns, expect_g0):
    global ok
    turns = [x['turn_reward'] for x in rs]
    s = sum(turns)
    ref = RB.episode_return_of(parts)
    good = (abs(s - ref) < 1e-9 and abs(s - expect_g0) < 1e-9
            and all(abs(a - b) < 1e-9 for a, b in zip(turns, expect_turns)))
    ok &= good
    print('%-44s G0=%.4f ref=%.4f expect=%.4f turns=%s %s' % (name, s, ref, expect_g0, [round(t, 4) for t in turns],
                                                             'OK' if good else 'FAIL'))

# flow_conversion pattern: 3 minor events (cap 0.15), 10 invalid (cap 0.10), P 0.0667 -> -0.2167 before the floor -> -0.2
P = 0.2 / 3
sc = [(P, 4, 1, 0, False, None), (P, 8, 2, 0, False, None), (P, 10, 3, 0, False, None),
      (P, 10, 3, 0, True, U.parts_staged(P, 0, 10, 3, 0))]
check('L4 minor+invalid caps, no severe -> floor', U.run(4, sc), sc[-1][5],
      [0.5 * P - 0.04 - 0.05, -0.04 - 0.05, -0.02 - 0.05, -0.2 - (0.5 * P - 0.25)], -0.2)   # last turn: the excess back
# same penalties but a severe event at the end: unchanged, below -0.2
sc = [(P, 4, 1, 0, False, None), (P, 8, 2, 0, False, None), (P, 10, 3, 1, True, U.parts_staged(P, 0, 10, 3, 1))]
check('L4 severe after penalties -> below -0.2', U.run(4, sc), sc[-1][5], [0.5 * P - 0.04 - 0.05, -0.04 - 0.05, -0.2 - 0.5 * P - 0.02 - 0.05],
      -0.2 - 0.10 - 0.15)
# above the floor: untouched
sc = [(0.4, 2, 0, 0, False, None), (0.4, 2, 0, 0, True, U.parts_staged(0.4, 0, 2, 0, 0))]
check('L4 no floor needed', U.run(4, sc), sc[-1][5], [0.2 - 0.02, 0.0], 0.18)
print('ALL OK' if ok else 'SOME FAILED')
