"""Some L4 graders (quality/) on real tasks: the recorded solution gives q = 1; with one flag of the task's own check turned to false,
as after a typical mistake, q falls by the right amount, or stays when the flag is only housekeeping.  Minutes per task.
    $LAB_PY tests/graders.py [family ...]
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, 'quality')]
import lab_path                                                              # noqa: E402
lab_path.use()
import quality                                                               # noqa: E402
import qlib                                                                  # noqa: E402
from chemlab.compile.tasks.common import Check                               # noqa: E402
from chemlab.rl.env import ChemLabEnv                                        # noqa: E402
from chemlab.rl.experts import split_gold                                    # noqa: E402

CASES = {
    'l4_crystal_identity': ('l4_crystal_identity_s197', [({'ok_mp': False}, 0.5), ({'ok_vol': False}, 0.5)]),
    'l4_scintillator_identity': ('l4_scintillator_identity_s635', [({'ok_lt': False}, 0.5)]),
    'l4_plating_charge': ('l4_plating_charge_s826', [({'stirred': False}, 0.7)]),
    'l4_gpc_mw': ('l4_gpc_mw_s973', [({'ok_cal': False}, 0.5), ({'ok_conc': False}, 0.5)]),
    'l4_cem_vapour_dose': ('l4_cem_vapour_dose_s321401590', [({'ok_dose': False}, 0.5)]),
    'l4_rotavap_concentrate': ('l4_rotavap_concentrate_s448199502', [({'const': False}, 0.5)]),
    # (flips, q wanted, words of the template check that must fail with the flip (None: not checked))
    'l4_hplc_hydrolysis_kinetics': ('l4_hplc_hydrolysis_kinetics_s824356787',
                                    [({'ok_hl': False}, 0.5, ('half-life consistent',)), ({'capped': False}, 1.0, ('capped at the end',))]),
    'l4_flow_conversion': ('l4_flow_conversion_s698', [({'ok_res': False}, 0.5, ('residence_s = chip volume',))]),
    'l4_tam_stability': ('l4_tam_stability_s173693313',
                         [(lambda n: dict(n, rep=dict(n['rep'], half_life_h=1.2 * float(n['rep']['half_life_h']))), 0.5, ('half-life (',)),
                          ({'out': False}, 1.0, ('ampoule raised',))]),
    'l4_ed_desalt': ('l4_ed_desalt_s613610759', [({'ok_p': False}, 0.5, ('remaining_percent =',))]),
}
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print('%-90s %s %s' % (name, 'OK' if cond else 'FAIL', extra), flush=True)


def flipped(task, flips):
    """A copy of task whose `numbers` (as the adapters find it through qlib.tclosure) returns the flags in flips."""
    numbers_orig = qlib.tclosure(task, 'numbers')

    def numbers(c):
        n = numbers_orig(c)
        if callable(flips):                  # a function of the numbers (e.g. a changed report)
            return flips(dict(n))
        n = dict(n)
        n.update(flips)
        return n

    def score(c):
        return numbers(c)
    t = dict(task)
    t['score'] = score                       # searched first by tclosure; check / milestones stay the originals
    return t


def _check_with(task, ft):
    """The template's check function run with ft's numbers: rebuilt from the original check's code with the 'numbers' cell
    replaced (the closure is the template's own, only that one free variable differs)."""
    import types
    chk = task['check']
    code = chk.__code__
    cells = []
    for name, cell in zip(code.co_freevars, chk.__closure__ or ()):
        cells.append(types.CellType(ft['score'].__closure__[[n for n in ft['score'].__code__.co_freevars].index('numbers')].cell_contents)
                     if name == 'numbers' else cell)
    return types.FunctionType(code, chk.__globals__, chk.__name__, chk.__defaults__, tuple(cells))


def main(fams):
    root = tempfile.mkdtemp(prefix='uq1203_')
    try:
        for fam in fams:
            tid, cases = CASES[fam]
            env = ChemLabEnv(reply_style='compact', cmd_timeout_s=60, run_root=os.path.join(root, fam), max_turns=5000)
            env.reset(tid)
            done, info = False, {}
            for cmd in split_gold(env.ep.task['gold']):
                _, _, done, info = env.step({'name': 'bash', 'arguments': {'command': cmd}})
                if done:
                    break
            if not done:
                _, _, done, info = env.step({'name': 'submit', 'arguments': {}})
            res = info.get('result') or {}
            task, lab = env.ep.task, env.ep.lab
            g = quality.grade(task, lab)
            check('%s gold passes' % tid, res.get('passed') is True, [x['check'] for x in res.get('checks') or [] if not x['ok']])
            check('%s gold q = 1.0' % tid, g['q'] == 1.0, g)
            for case in cases:
                flips, want = case[0], case[1]
                label = 'report changed' if callable(flips) else flips
                g2 = quality.grade(flipped(task, flips), lab)
                check('%s %s -> q %.2f' % (tid, label, want), abs(g2['q'] - want) < 1e-6, g2['q'])
                if len(case) > 2 and case[2]:   # the template's own check of that value fails with the flip (not a pass)
                    ft = flipped(task, flips)
                    ft['check'] = _check_with(task, ft)
                    c2 = Check(ft, lab)
                    ft['check'](c2)
                    hit = [it for it in c2.items if all(w in it['check'] for w in case[2])]
                    check('%s %s: template check %r fails' % (tid, label, case[2][0]), bool(hit) and not any(it['ok'] for it in hit),
                          [(it['check'][:60], it['ok']) for it in hit])
            if fam == 'l4_plating_charge':
                c = Check(task, lab)
                s_gold = task['score'](c)
                s_ns = flipped(task, {'stirred': False})
                # the template's own score with the stirring flag false: same arithmetic as l4_echem.score
                n = s_ns['score'](c)
                s_calc = round(0.45 * (n['ok_conv'] and n['ok_src'] and n['stirred']) + 0.2 * (n['ok_mg'] and n['ok_w'])
                               + 0.15 * n['ok_cr'] + 0.1 * n['ok_stop'] + 0.1 * n['caps'], 4)
                check('%s template score gold 1.0, unstirred 0.55' % tid, s_gold == 1.0 and abs(s_calc - 0.55) < 1e-9, (s_gold, s_calc))
                import inspect
                check('l4_echem plating score gates the main term on stirred', "n['ok_src'] and n['stirred']" in inspect.getsource(task['score']))
            env.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print('ALL OK' if ok else 'SOME FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] or list(CASES)))
