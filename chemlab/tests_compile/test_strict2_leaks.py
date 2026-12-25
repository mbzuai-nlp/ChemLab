"""Help leakage: class tasks whose answer was the `chemlab help` example got other parameters; the gold
passes and the help example's values now fail.  ec01's scan crosses the world's Fe(III)/Fe(II) couple (peaks near 0.742 / 0.80 V vs
SHE).  In-process (no sandbox), a few seconds.
"""
import json
import os
import shutil
import sys
import unittest

from helpers import RUNS, ROOT

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# task id -> (the gold with the help example's values put back, a check that must fail)
HELP = {
    'ec01_gamry_cv': (lambda g: g.replace('--from 1.1V --to 0.5V --rate 100mV/s --step 1mV', '--from 0.6V --to -0.2V --rate 50mV/s --step 2mV'),
                      'cv from 1.1 V to 0.5 V and back'),
    'co04_blade_coat': (lambda g: g.replace('gap 75um', 'gap 100um'), 'gap 75'),
    'gf02_gauge_adjust': (lambda g: g.replace('reference=1028mbar', 'reference=1013mbar'), 'atmosphere reference 1028 mbar'),
    'ti03_kf_water': (lambda g: g.replace('current=200mA drift-comp=0ug/min hold=10s', 'current=400mA drift-comp=0ug/min hold=1s'), 'current 200 mA'),
    'rx02_electrolysis': (lambda g: g.replace('current 20mA', 'current 10mA'), 'current 20 mA'),
    'th04_recover_safety_limit': (lambda g: g.replace('safety-limit 105C', 'safety-limit 120C'), 'safety limit not above the 105'),
}


def _tasks():
    from chemlab.labtasks.l2_l3_existing import TASKS
    return {t['id']: t for t in TASKS}


class Strict2Leaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = _tasks()
        cls.out = os.path.join(RUNS, 'strict2_leaks')
        shutil.rmtree(cls.out, ignore_errors=True)

    def _run(self, tid, sol, tag):
        from chemlab.compile.tasks.common import run_task
        return run_task(self.tasks[tid], os.path.join(self.out, tid, tag), solution=sol, sandbox=False, timeout=1800)

    def test_gold_passes_help_example_fails(self):
        for tid, (make, must_fail) in HELP.items():
            with self.subTest(task=tid):
                t = self.tasks[tid]
                g = self._run(tid, t['gold'], 'gold')
                self.assertTrue(g['passed'], [x for x in g['checks'] if not x['ok']])
                self.assertEqual(g.get('score'), 1.0)
                sol = make(t['gold'])
                self.assertNotEqual(sol, t['gold'])
                h = self._run(tid, sol, 'help')
                self.assertFalse(h['passed'])
                failed = [x['check'] for x in h['checks'] if not x['ok']]
                self.assertTrue(any(x.startswith(must_fail) for x in failed), failed)

    def test_ec01_scan_shows_the_couple(self):
        self._run('ec01_gamry_cv', self.tasks['ec01_gamry_cv']['gold'], 'peaks')
        with open(os.path.join(self.out, 'ec01_gamry_cv', 'peaks', 'work', 'cv_fe.json')) as f:
            s = json.load(f)['data']['samples']
        half = len(s) // 2
        red = min(s[:half + 1], key=lambda x: x['measured_current_a'])
        ox = max(s[half:], key=lambda x: x['measured_current_a'])
        self.assertAlmostEqual(red['measured_potential_v'], 0.742, delta=0.01)
        self.assertAlmostEqual(ox['measured_potential_v'], 0.800, delta=0.01)
        self.assertLess(red['measured_current_a'], -1e-6)
        self.assertGreater(ox['measured_current_a'], 1e-6)


if __name__ == '__main__':
    unittest.main()
