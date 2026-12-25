"""Checker audit: half-done solutions of the class acceptance tasks must fail.

The trial runs found checkers that passed solutions which skipped part of the instruction (ti03 drift compensation / hold,
rx04 stirring / 5 min hold, ba07 method, qa01 curve name, t07 the A3/A4 split, sp04 a pause sent with `chemlab call`).  For each, the
gold still passes with score 1 and a half-done variant of the gold now fails.  Runs in-process (no sandbox) for speed.
"""
import os
import shutil
import sys
import unittest

from helpers import RUNS, ROOT

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OLD_T07 = r'''chemlab run flex transfer --volume 600 --from reservoir:A3 --to tuberack:A3; rc=$?
if [ $rc -eq 3 ]; then
  chemlab run flex status
  chemlab run flex transfer --volume 600 --from reservoir:A4 --to tuberack:A3 --new-tip never
  chemlab run flex drop-tip
fi'''

# task id -> (half-done solution made from the gold, the check that must fail)
HALVES = {
    'ti03_kf_water': (lambda g: g.replace('drift-comp=0ug/min hold=10s', 'drift-comp=5ug/min hold=5s'), 'no drift compensation'),   # hold 10 s
    'rx04_parr_heat_cool_open': (lambda g: g.replace(' --hold 5min', ''), 'held at 120'),
    'ba07_itc_titration': (lambda g: g.replace('feedback=high stir=750rpm', 'feedback=low stir=500rpm'), 'method: 37'),   # 37 C
    'qa01_icpe_calibrate_quantify': (lambda g: g.replace('cal_cu', 'cu1'), 'curve cal_cu'),
    't07_empty_source_recovery': (lambda g: OLD_T07, 'the opened bottle A3 was used up first'),
    'sp04_sieve_pause': (lambda g: g.replace('chemlab wait 30\n', '').replace('chemlab wait 20\n', 'chemlab wait 5\n'), 'paused about 30 s'),
}


def _tasks():
    from chemlab.labtasks.l2_l3_existing import TASKS
    return {t['id']: t for t in TASKS}


class StrictHalfDone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = _tasks()
        cls.out = os.path.join(RUNS, 'strict_halfdone')
        shutil.rmtree(cls.out, ignore_errors=True)

    def _run(self, tid, sol, tag):
        from chemlab.compile.tasks.common import run_task
        return run_task(self.tasks[tid], os.path.join(self.out, tid, tag), solution=sol, sandbox=False, timeout=1800)

    def test_gold_passes_half_fails(self):
        for tid, (make, must_fail) in HALVES.items():
            with self.subTest(task=tid):
                t = self.tasks[tid]
                g = self._run(tid, t['gold'], 'gold')
                self.assertTrue(g['passed'], [x for x in g['checks'] if not x['ok']])
                self.assertEqual(g.get('score'), 1.0)
                h = self._run(tid, make(t['gold']), 'half')
                self.assertFalse(h['passed'])
                failed = [x['check'] for x in h['checks'] if not x['ok']]
                self.assertTrue(any(x.startswith(must_fail) for x in failed), failed)


if __name__ == '__main__':
    unittest.main()
