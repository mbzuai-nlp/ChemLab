"""Set points: an instrument that takes whole degrees says what it took and is not an error; a wait with the heating off is refused
before anything is set and costs no lab time.  Half a minute.

    cd chemlab/tests_compile && python -m unittest test_set_rounding
"""
import shutil
import unittest

from helpers import run, run_json, tmpdir

from chemlab.glab import GenericLab, single

PLATE = 'ika_plate_rctdigital'


class Rounding(unittest.TestCase):
    def lab(self, *ids):
        d = tmpdir()
        lab = GenericLab(d + '/lab', single(list(ids)))
        self.addCleanup(shutil.rmtree, d, True)
        self.addCleanup(lab.stop)
        return lab

    def test_set_temp_says_what_the_knob_took(self):
        lab = self.lab(PLATE, 'binder_fd056')
        for iid in (PLATE, 'binder_fd056'):
            run(lab, 'run %s power on' % iid)
            code, js = run_json(lab, 'run %s set-temp 61.26C' % iid)
            self.assertEqual(code, 0, js)
            self.assertAlmostEqual(js['asked_k'], 61.26 + 273.15, 3)
            self.assertAlmostEqual(js['set_point_k'], 61.0 + 273.15, 3)
            t = run(lab, 'run %s set-temp 61.26C' % iid)
            self.assertIn('was rounded to 61.0', t.out)

    def test_a_whole_degree_has_no_note(self):
        lab = self.lab(PLATE)
        run(lab, 'run %s power on' % PLATE)
        r = run(lab, 'run %s set-temp 60C' % PLATE)
        self.assertEqual(r.exit_code, 0, r.err)
        self.assertNotIn('rounded', r.out)

    def test_the_wait_ends_at_the_rounded_set_point(self):
        lab = self.lab(PLATE)
        run(lab, 'run %s power on' % PLATE)
        run(lab, 'run %s heat on' % PLATE)
        r = run(lab, 'run %s set-temp 40.4C --wait' % PLATE)
        self.assertEqual(r.exit_code, 0, r.out + r.err)

    def test_stirring_speed(self):
        lab = self.lab(PLATE)
        run(lab, 'run %s power on' % PLATE)
        r = run(lab, 'run %s stir 333rpm' % PLATE)
        self.assertEqual(r.exit_code, 0, r.err)
        self.assertIn('rounded 333', r.out)


class WaitWithoutHeating(unittest.TestCase):
    def test_refused_at_once(self):
        d = tmpdir()
        ids = [PLATE, 'linari_rtadvanced']
        lab = GenericLab(d + '/lab', single(ids))
        try:
            for iid in ids:
                run(lab, 'run %s power on' % iid)
                run(lab, 'run %s heat off' % iid)
                t0 = lab.backend.now()
                for c in ('set-temp 40C --wait', 'wait-temp --to 40C'):
                    r = run(lab, 'run %s %s' % (iid, c))
                    self.assertEqual(r.exit_code, 3, (iid, c, r.out))
                    self.assertIn('HEATING_OFF', r.err)
                    if c.startswith('set-temp'):                        # a statement of fact; what to do is the reader's to find
                        self.assertNotIn('fix:', r.err)
                    self.assertIn('instrument changed: no', r.err)
                    self.assertEqual(lab.backend.now(), t0)
        finally:
            lab.stop()
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
