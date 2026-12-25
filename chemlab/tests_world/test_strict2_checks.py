"""L4 checker gaps closed: the gold passes and a half-done solution that misses exactly the new requirement
fails on that requirement; an unmeasured right guess earns nothing.  In-process (no sandbox), about 2 minutes.

    ~/miniconda3/envs/matterix/bin/python -m pytest -q tests_world/test_strict2_checks.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# task id -> (half-done solution from the gold, the check that must fail)
HALVES = {
    'l4_mw_ester_target_1': (lambda g: g.replace('stir=600rpm', 'stir=300rpm'), 'every programme stirred at 600 rpm'),
    'l4_gc_rrf_assay_1': (lambda g: g[:g.rindex('200C@20C/min:0min')] + '200C@20C/min:1min' + g[g.rindex('200C@20C/min:0min') + 17:],
                          'the calibration and the sample were run with the same GC method'),
    'l4_loss_on_drying_1': (lambda g: g.replace('set-temp 60C', 'set-temp 80C'), 'every oven stay at 60'),
    'l4_evaporation_loss_1': (lambda g: g.replace('r run ika_plate_rctdigital stir 300rpm\n', ''), 'stirred while it was heated'),
}


def guess(report):
    return "cat > report.json <<'J'\n%s\nJ\n" % json.dumps(report)


class Strict2Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp(prefix='strict2_checks_')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def _run(self, t, sol, tag):
        from chemlab.compile.tasks.common import run_task
        return run_task(t, os.path.join(self.out, t['id'], tag), solution=sol, sandbox=False, timeout=3600)

    def test_gold_passes_half_fails(self):
        from chemlab.labtasks import find
        for tid, (make, must_fail) in HALVES.items():
            with self.subTest(task=tid):
                t = find(tid)
                g = self._run(t, t['gold'], 'gold')
                self.assertTrue(g['passed'], [x for x in g['checks'] if not x['ok']])
                h = self._run(t, make(t['gold']), 'half')
                self.assertFalse(h['passed'])
                failed = [x['check'] for x in h['checks'] if not x['ok']]
                self.assertTrue(any(x.startswith(must_fail) for x in failed), failed)

    def test_unmeasured_guess_scores_nothing(self):
        from chemlab.labtasks import find
        cases = {'l4_identify_solid_1': lambda v: {'identity': v['case'], 'melting_onset_C': 80.0, 'ir_strongest_band_cm1': 1700},
                 'l4_wet_standard_3': lambda v: {'wet': v['wet'], 'water_percent': {k: 0 for k in ('khp_std_a', 'khp_std_b', 'khp_std_c')}},
                 'l4_reagent_qc_1': lambda v: {'identity_confirmed': True, 'purity_area_percent': 99.5, 'released': True}}
        for tid, rep in cases.items():
            with self.subTest(task=tid):
                t = find(tid)
                r = self._run(t, guess(rep(t['variant'])), 'guess')
                self.assertFalse(r['passed'])
                self.assertLessEqual(r.get('score') or 0.0, 0.1)


if __name__ == '__main__':
    unittest.main()
